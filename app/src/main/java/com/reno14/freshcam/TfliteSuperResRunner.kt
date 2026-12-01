package com.reno14.freshcam

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.roundToInt

class TfliteSuperResRunner(
    private val context: Context,
    private val esrganAsset: String = "real_esrgan_x4plus.tflite",
    private val edsrAsset: String = "pl_f28b5.tflite"
) {
    companion object {
        private const val TAG = "Reno14TfliteSR"
    }

    private data class LoadedModel(
        val assetName: String,
        val interpreter: Interpreter,
        val inH: Int,
        val inW: Int,
        val outH: Int,
        val outW: Int,
        val inputDataType: DataType,
        val outputDataType: DataType,
        val inScale: Float,
        val inZeroPoint: Int,
        val outScale: Float,
        val outZeroPoint: Int,
        val normalizeZeroToOne: Boolean,
        val isTiledX4: Boolean
    )

    @Volatile
    private var esrganModel: LoadedModel? = null

    @Volatile
    private var edsrModel: LoadedModel? = null

    @Volatile
    private var esrganChecked = false

    @Volatile
    private var edsrChecked = false

    @Volatile
    private var lastError: String = ""

    private val lock = Any()

    fun getLastErrorSummary(): String = lastError

    private fun assetExistsInRoot(name: String): Boolean {
        return try {
            val rootAssets = context.assets.list("") ?: emptyArray()
            if (rootAssets.contains(name)) return true
            context.assets.open(name).use { true }
        } catch (_: Throwable) {
            false
        }
    }

    private fun mapAssetToBuffer(name: String): MappedByteBuffer? {
        try {
            context.assets.openFd(name).use { afd ->
                FileInputStream(afd.fileDescriptor).channel.use { ch ->
                    return ch.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                }
            }
        } catch (_: Throwable) {
        }

        return try {
            val cacheDir = File(context.cacheDir, "sr_models").apply { mkdirs() }
            val cachedFile = File(cacheDir, name)
            if (!cachedFile.exists() || cachedFile.length() < 64L) {
                context.assets.open(name).use { input ->
                    FileOutputStream(cachedFile).use { output ->
                        val buf = ByteArray(65536)
                        while (true) {
                            val read = input.read(buf)
                            if (read <= 0) break
                            output.write(buf, 0, read)
                        }
                        output.flush()
                    }
                }
            }
            if (!cachedFile.exists() || cachedFile.length() < 64L) {
                lastError = "$name:file_vuoto"
                return null
            }
            FileInputStream(cachedFile).channel.use { ch ->
                ch.map(FileChannel.MapMode.READ_ONLY, 0L, cachedFile.length())
            }
        } catch (t: Throwable) {
            lastError = "$name:${t.javaClass.simpleName}"
            Log.w(TAG, "Impossibile mappare $name: ${t.message}")
            null
        }
    }

    private fun openModel(assetName: String, forceTiledX4: Boolean): LoadedModel? {
        if (!assetExistsInRoot(assetName)) {
            lastError = "$assetName:non_presente_in_apk"
            return null
        }
        val mapped = mapAssetToBuffer(assetName) ?: return null
        val interpreter = try {
            val opts = Interpreter.Options().apply {
                numThreads = 2
            }
            Interpreter(mapped, opts)
        } catch (t: Throwable) {
            lastError = "$assetName:${t.javaClass.simpleName}:${(t.message ?: "init").take(35)}"
            Log.e(TAG, "Errore creazione Interpreter per $assetName", t)
            return null
        }

        return try {
            val inTensor = interpreter.getInputTensor(0)
            val outTensor = interpreter.getOutputTensor(0)
            val inShape = inTensor.shape()
            val outShape = outTensor.shape()

            val inH = if (inShape.size >= 3 && inShape[1] > 0) inShape[1] else if (forceTiledX4) 128 else 540
            val inW = if (inShape.size >= 3 && inShape[2] > 0) inShape[2] else if (forceTiledX4) 128 else 960
            val outH = if (outShape.size >= 3 && outShape[1] > 0) outShape[1] else inH * (if (forceTiledX4) 4 else 2)
            val outW = if (outShape.size >= 3 && outShape[2] > 0) outShape[2] else inW * (if (forceTiledX4) 4 else 2)

            val inType = inTensor.dataType()
            val outType = outTensor.dataType()
            val inQ = inTensor.quantizationParams()
            val outQ = outTensor.quantizationParams()

            val inScale = if (inQ.scale > 0f) inQ.scale else 1.0f / 255.0f
            val outScale = if (outQ.scale > 0f) outQ.scale else 1.0f / 255.0f

            val is4x = forceTiledX4 || (outW >= inW * 3 && outH >= inH * 3) || (inW == 128 && inH == 128)
            val normZeroOne = true

            LoadedModel(
                assetName = assetName,
                interpreter = interpreter,
                inH = inH,
                inW = inW,
                outH = outH,
                outW = outW,
                inputDataType = inType,
                outputDataType = outType,
                inScale = inScale,
                inZeroPoint = inQ.zeroPoint,
                outScale = outScale,
                outZeroPoint = outQ.zeroPoint,
                normalizeZeroToOne = normZeroOne,
                isTiledX4 = is4x
            )
        } catch (t: Throwable) {
            lastError = "$assetName:${t.javaClass.simpleName}"
            try { interpreter.close() } catch (_: Throwable) {}
            null
        }
    }

    private fun getOrLoadModel(preferEsrgan4x: Boolean): LoadedModel? {
        return synchronized(lock) {
            if (preferEsrgan4x) {
                esrganModel?.let { return@synchronized it }
                if (!esrganChecked) {
                    esrganChecked = true
                    esrganModel = openModel(esrganAsset, forceTiledX4 = true)
                        ?: openModel(edsrAsset, forceTiledX4 = true)
                }
                esrganModel
            } else {
                edsrModel?.let { return@synchronized it }
                if (!edsrChecked) {
                    edsrChecked = true
                    edsrModel = openModel(edsrAsset, forceTiledX4 = false)
                        ?: openModel(esrganAsset, forceTiledX4 = true)
                }
                edsrModel
            }
        }
    }

    private fun safeFloatByte(v: Float, fallback: Int = 0): Int {
        if (!v.isFinite()) return fallback
        return v.roundToInt().coerceIn(0, 255)
    }

    private fun quantizeChannel(channel0to255: Int, model: LoadedModel): Byte {
        val normVal = channel0to255 / 255.0f
        val q = (normVal / model.inScale).roundToInt() + model.inZeroPoint
        return when (model.inputDataType) {
            DataType.UINT8 -> q.coerceIn(0, 255).toByte()
            DataType.INT8 -> q.coerceIn(-128, 127).toByte()
            else -> 0
        }
    }

    private fun dequantizeTo255(rawByte: Byte, model: LoadedModel): Int {
        val q = when (model.outputDataType) {
            DataType.UINT8 -> rawByte.toInt() and 0xFF
            DataType.INT8 -> rawByte.toInt()
            else -> rawByte.toInt() and 0xFF
        }
        val realVal = (q - model.outZeroPoint) * model.outScale
        return safeFloatByte(realVal * 255.0f)
    }

    private fun runTile(model: LoadedModel, tileIn: Bitmap): Bitmap {
        val w = model.inW
        val h = model.inH
        val ow = model.outW
        val oh = model.outH
        val totalIn = w * h * 3
        val totalOut = ow * oh * 3

        val pixels = IntArray(w * h)
        tileIn.getPixels(pixels, 0, w, 0, 0, w, h)

        val isQuantizedInput = model.inputDataType == DataType.UINT8 || model.inputDataType == DataType.INT8
        val isQuantizedOutput = model.outputDataType == DataType.UINT8 || model.outputDataType == DataType.INT8

        val inBuf = ByteBuffer.allocateDirect(totalIn * if (isQuantizedInput) 1 else 4)
            .order(ByteOrder.nativeOrder())

        if (isQuantizedInput) {
            for (p in pixels) {
                inBuf.put(quantizeChannel((p ushr 16) and 0xFF, model))
                inBuf.put(quantizeChannel((p ushr 8) and 0xFF, model))
                inBuf.put(quantizeChannel(p and 0xFF, model))
            }
        } else {
            val inScale = if (model.normalizeZeroToOne) 1.0f / 255.0f else 1.0f
            val fIn = inBuf.asFloatBuffer()
            var idx = 0
            for (p in pixels) {
                fIn.put(idx++, (((p ushr 16) and 0xFF) * inScale))
                fIn.put(idx++, (((p ushr 8) and 0xFF) * inScale))
                fIn.put(idx++, ((p and 0xFF) * inScale))
            }
        }
        inBuf.rewind()

        val outBuf = ByteBuffer.allocateDirect(totalOut * if (isQuantizedOutput) 1 else 4)
            .order(ByteOrder.nativeOrder())

        model.interpreter.run(inBuf, outBuf)
        outBuf.rewind()

        val outPx = IntArray(ow * oh)
        if (isQuantizedOutput) {
            val outBytes = ByteArray(totalOut)
            outBuf.get(outBytes)
            var oIdx = 0
            for (i in outPx.indices) {
                val r = dequantizeTo255(outBytes[oIdx++], model)
                val g = dequantizeTo255(outBytes[oIdx++], model)
                val b = dequantizeTo255(outBytes[oIdx++], model)
                outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        } else {
            val outScale = if (model.normalizeZeroToOne) 255.0f else 1.0f
            val fOut = outBuf.asFloatBuffer()
            var oIdx = 0
            for (i in outPx.indices) {
                val r = safeFloatByte(fOut.get(oIdx++) * outScale)
                val g = safeFloatByte(fOut.get(oIdx++) * outScale)
                val b = safeFloatByte(fOut.get(oIdx++) * outScale)
                outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        return Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888).apply {
            setPixels(outPx, 0, ow, 0, 0, ow, oh)
        }
    }

    private fun blendTilesSmoothly(
        source: Bitmap,
        model: LoadedModel,
        cols: Int,
        rows: Int,
        outW: Int,
        outH: Int
    ): Bitmap {
        val srcW = source.width.coerceAtLeast(1)
        val srcH = source.height.coerceAtLeast(1)

        val baseBitmap = Bitmap.createScaledBitmap(source, outW, outH, true)
        val basePx = IntArray(outW * outH)
        baseBitmap.getPixels(basePx, 0, outW, 0, 0, outW, outH)
        if (baseBitmap !== source && !baseBitmap.isRecycled) baseBitmap.recycle()

        val accR = FloatArray(outW * outH)
        val accG = FloatArray(outW * outH)
        val accB = FloatArray(outW * outH)
        val accW = FloatArray(outW * outH)

        for (i in basePx.indices) {
            val bp = basePx[i]
            val bw = 0.25f
            accR[i] = ((bp ushr 16) and 0xFF) * bw
            accG[i] = ((bp ushr 8) and 0xFF) * bw
            accB[i] = (bp and 0xFF) * bw
            accW[i] = bw
        }

        val overlapRatio = 0.20f
        val stepX = (srcW.toFloat() / cols).coerceAtLeast(1f)
        val stepY = (srcH.toFloat() / rows).coerceAtLeast(1f)
        val padX = (stepX * overlapRatio).roundToInt()
        val padY = (stepY * overlapRatio).roundToInt()

        for (ry in 0 until rows) {
            for (rx in 0 until cols) {
                val x0 = ((rx * stepX).roundToInt() - padX).coerceIn(0, srcW - 1)
                val y0 = ((ry * stepY).roundToInt() - padY).coerceIn(0, srcH - 1)
                val x1 = (((rx + 1) * stepX).roundToInt() + padX).coerceIn(x0 + 1, srcW)
                val y1 = (((ry + 1) * stepY).roundToInt() + padY).coerceIn(y0 + 1, srcH)

                val crop = Bitmap.createBitmap(source, x0, y0, x1 - x0, y1 - y0)
                val tileIn = Bitmap.createScaledBitmap(crop, model.inW, model.inH, true)
                if (crop !== source && !crop.isRecycled) crop.recycle()

                val tileOut = runTile(model, tileIn)
                if (!tileIn.isRecycled) tileIn.recycle()

                val tileScaled = Bitmap.createScaledBitmap(
                    tileOut,
                    max(1, ((x1 - x0).toFloat() / srcW * outW).roundToInt()),
                    max(1, ((y1 - y0).toFloat() / srcH * outH).roundToInt()),
                    true
                )
                if (!tileOut.isRecycled) tileOut.recycle()

                val dstX0 = (x0.toFloat() / srcW * outW).roundToInt().coerceIn(0, outW - 1)
                val dstY0 = (y0.toFloat() / srcH * outH).roundToInt().coerceIn(0, outH - 1)
                val tw = tileScaled.width
                val th = tileScaled.height
                val tPx = IntArray(tw * th)
                tileScaled.getPixels(tPx, 0, tw, 0, 0, tw, th)
                if (!tileScaled.isRecycled) tileScaled.recycle()

                val invTw = if (tw > 1) 1.0f / (tw - 1) else 1.0f
                val invTh = if (th > 1) 1.0f / (th - 1) else 1.0f

                for (ty in 0 until th) {
                    val oy = dstY0 + ty
                    if (oy < 0 || oy >= outH) continue
                    val ny = (ty * invTh) * 2.0f - 1.0f
                    val wy = max(0.08f, 1.0f - ny * ny)
                    val rowDst = oy * outW
                    val rowSrc = ty * tw

                    for (tx in 0 until tw) {
                        val ox = dstX0 + tx
                        if (ox < 0 || ox >= outW) continue
                        val nx = (tx * invTw) * 2.0f - 1.0f
                        val wx = max(0.08f, 1.0f - nx * nx)
                        val weight = wx * wy

                        val tp = tPx[rowSrc + tx]
                        val idx = rowDst + ox
                        accR[idx] += ((tp ushr 16) and 0xFF) * weight
                        accG[idx] += ((tp ushr 8) and 0xFF) * weight
                        accB[idx] += (tp and 0xFF) * weight
                        accW[idx] += weight
                    }
                }
            }
        }

        val outFinal = IntArray(outW * outH)
        for (i in outFinal.indices) {
            val wSum = accW[i]
            if (wSum > 0.0001f) {
                val r = safeFloatByte(accR[i] / wSum)
                val g = safeFloatByte(accG[i] / wSum)
                val b = safeFloatByte(accB[i] / wSum)
                outFinal[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            } else {
                outFinal[i] = basePx[i]
            }
        }

        return Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888).apply {
            setPixels(outFinal, 0, outW, 0, 0, outW, outH)
        }
    }

    fun enhanceBitmap(
        source: Bitmap,
        preferEsrgan4x: Boolean,
        blendStrength: Float = 1.0f
    ): Pair<Bitmap?, String> {
        val model = getOrLoadModel(preferEsrgan4x) ?: return null to ""
        return try {
            val srcW = source.width.coerceAtLeast(1)
            val srcH = source.height.coerceAtLeast(1)
            val outW = max(srcW, model.outW)
            val outH = max(srcH, model.outH)

            val srResult = if (model.isTiledX4) {
                blendTilesSmoothly(source, model, cols = 3, rows = 3, outW = outW, outH = outH)
            } else {
                val tileIn = prepareAspectCroppedBitmap(source, model.inW, model.inH)
                val tileOut = runTile(model, tileIn)
                if (!tileIn.isRecycled) tileIn.recycle()
                if (tileOut.width == outW && tileOut.height == outH) {
                    tileOut
                } else {
                    Bitmap.createScaledBitmap(tileOut, outW, outH, true).also {
                        if (!tileOut.isRecycled) tileOut.recycle()
                    }
                }
            }

            val finalBitmap = if (blendStrength >= 0.99f) {
                srResult
            } else {
                val base = Bitmap.createScaledBitmap(source, outW, outH, true)
                val count = outW * outH
                val basePx = IntArray(count)
                val srPx = IntArray(count)
                base.getPixels(basePx, 0, outW, 0, 0, outW, outH)
                srResult.getPixels(srPx, 0, outW, 0, 0, outW, outH)
                if (!srResult.isRecycled) srResult.recycle()

                val a = if (blendStrength.isFinite()) blendStrength.coerceIn(0.1f, 1.0f) else 1.0f
                val inv = 1.0f - a
                for (i in 0 until count) {
                    val bp = basePx[i]
                    val sp = srPx[i]
                    val r = safeFloatByte(((bp ushr 16) and 0xFF) * inv + ((sp ushr 16) and 0xFF) * a)
                    val g = safeFloatByte(((bp ushr 8) and 0xFF) * inv + ((sp ushr 8) and 0xFF) * a)
                    val b = safeFloatByte((bp and 0xFF) * inv + (sp and 0xFF) * a)
                    basePx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
                base.setPixels(basePx, 0, outW, 0, 0, outW, outH)
                base
            }

            val label = if (model.isTiledX4) "QuickSRNet 4x" else "TFLite 2x"
            finalBitmap to label
        } catch (t: Throwable) {
            lastError = "${model.assetName}:${t.javaClass.simpleName}:${(t.message ?: "run").take(35)}"
            Log.e(TAG, "Errore durante inferenza ${model.assetName}", t)
            null to ""
        }
    }

    private fun prepareAspectCroppedBitmap(source: Bitmap, targetW: Int, targetH: Int): Bitmap {
        val srcW = source.width.coerceAtLeast(1)
        val srcH = source.height.coerceAtLeast(1)
        val targetAspect = targetW.toFloat() / targetH.toFloat()
        val srcAspect = srcW.toFloat() / srcH.toFloat()

        var cropW = srcW
        var cropH = srcH
        if (srcAspect > targetAspect) {
            cropW = (srcH * targetAspect).roundToInt().coerceIn(1, srcW)
        } else if (srcAspect < targetAspect) {
            cropH = (srcW / targetAspect).roundToInt().coerceIn(1, srcH)
        }

        val sx = ((srcW - cropW) / 2).coerceAtLeast(0)
        val sy = ((srcH - cropH) / 2).coerceAtLeast(0)
        val cropped = if (cropW == srcW && cropH == srcH) {
            source
        } else {
            Bitmap.createBitmap(source, sx, sy, cropW, cropH)
        }

        val scaled = Bitmap.createScaledBitmap(cropped, targetW, targetH, true)
        if (cropped !== source && !cropped.isRecycled) {
            cropped.recycle()
        }
        return scaled
    }

    fun close() {
        synchronized(lock) {
            try { esrganModel?.interpreter?.close() } catch (_: Throwable) {} finally { esrganModel = null }
            try { edsrModel?.interpreter?.close() } catch (_: Throwable) {} finally { edsrModel = null }
        }
    }
}
