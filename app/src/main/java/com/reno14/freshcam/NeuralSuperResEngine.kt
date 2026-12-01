package com.reno14.freshcam

import android.content.Context
import android.graphics.Bitmap
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class NeuralSuperResEngine(
    context: Context,
    private val tfliteRunner: TfliteSuperResRunner
) {
    companion object {
        private const val TAG = "Reno14NeuralSR"

        private const val VERTEX_SHADER = """
            attribute vec4 aPosition;
            attribute vec2 aTexCoord;
            varying vec2 vTexCoord;
            void main() {
                gl_Position = aPosition;
                vTexCoord = aTexCoord;
            }
        """

        private const val FRAGMENT_SHADER = """
            precision mediump float;
            uniform sampler2D uTexture;
            uniform vec2 uTexelSize;
            uniform float uSharpness;
            varying vec2 vTexCoord;

            void main() {
                vec3 c = texture2D(uTexture, vTexCoord).rgb;
                vec3 n = texture2D(uTexture, vTexCoord + vec2(0.0, -uTexelSize.y)).rgb;
                vec3 s = texture2D(uTexture, vTexCoord + vec2(0.0,  uTexelSize.y)).rgb;
                vec3 e = texture2D(uTexture, vTexCoord + vec2( uTexelSize.x, 0.0)).rgb;
                vec3 w = texture2D(uTexture, vTexCoord + vec2(-uTexelSize.x, 0.0)).rgb;

                vec3 blur = (n + s + e + w) * 0.25;
                vec3 detail = c - blur;

                float detailMag = length(detail);
                float adaptiveGain = uSharpness * clamp(1.15 - detailMag * 1.4, 0.25, 1.0);
                vec3 enhanced = clamp(c + detail * adaptiveGain, 0.0, 1.0);

                vec3 contrasted = mix(enhanced, enhanced * enhanced * (3.0 - 2.0 * enhanced), 0.12);
                gl_FragColor = vec4(clamp(contrasted, 0.0, 1.0), 1.0);
            }
        """
    }

    enum class Mode {
        NONE,
        LOCAL_GPU,
        TFLITE_2X,
        ESRGAN_4X
    }

    data class ProcessResult(
        val bitmap: Bitmap,
        val summary: String
    )

    fun process(source: Bitmap, mode: Mode, strength: Float = 0.65f): ProcessResult {
        val startNs = System.nanoTime()
        return when (mode) {
            Mode.NONE -> {
                val sec = (System.nanoTime() - startNs) / 1_000_000_000.0
                ProcessResult(source, "Salvata: Senza AI (${String.format("%.2f", sec)}s)")
            }

            Mode.LOCAL_GPU -> {
                val gpuOut = enhanceWithOpenGl(source, strength)
                val sec = (System.nanoTime() - startNs) / 1_000_000_000.0
                if (gpuOut != null) {
                    ProcessResult(gpuOut, "Salvata: AI Locale GPU (${String.format("%.2f", sec)}s)")
                } else {
                    val cpuOut = enhanceCpuFallback(source, strength)
                    val secCpu = (System.nanoTime() - startNs) / 1_000_000_000.0
                    ProcessResult(cpuOut, "Salvata: AI Locale CPU (${String.format("%.2f", secCpu)}s)")
                }
            }

            Mode.TFLITE_2X, Mode.ESRGAN_4X -> {
                val baseGpu = enhanceWithOpenGl(source, 0.35f) ?: source
                val prefer4x = (mode == Mode.ESRGAN_4X)
                val (srBmp, label) = tfliteRunner.enhanceBitmap(
                    source = baseGpu,
                    preferEsrgan4x = prefer4x,
                    blendStrength = strength.coerceIn(0.45f, 1.0f)
                )
                val sec = (System.nanoTime() - startNs) / 1_000_000_000.0
                if (srBmp != null) {
                    if (baseGpu !== source && !baseGpu.isRecycled) baseGpu.recycle()
                    ProcessResult(srBmp, "Salvata: AI Locale $label (${String.format("%.2f", sec)}s GPU)")
                } else {
                    val err = tfliteRunner.getLastErrorSummary()
                    val modeTag = if (prefer4x) "ESRGAN 4x" else "TFLite 2x"
                    ProcessResult(
                        baseGpu,
                        "Salvata: AI Locale $modeTag (${String.format("%.2f", sec)}s GPU) · TFLite [$err]"
                    )
                }
            }
        }
    }

    private fun enhanceWithOpenGl(source: Bitmap, strength: Float): Bitmap? {
        val w = source.width
        val h = source.height
        if (w <= 1 || h <= 1) return null

        var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
        var context: EGLContext = EGL14.EGL_NO_CONTEXT
        var surface: EGLSurface = EGL14.EGL_NO_SURFACE

        return try {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            if (display == EGL14.EGL_NO_DISPLAY) return null
            val version = IntArray(2)
            if (!EGL14.eglInitialize(display, version, 0, version, 1)) return null

            val attribList = intArrayOf(
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_NONE
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val numConfigs = IntArray(1)
            if (!EGL14.eglChooseConfig(display, attribList, 0, configs, 0, 1, numConfigs, 0) || numConfigs[0] <= 0) {
                return null
            }
            val config = configs[0] ?: return null

            val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE)
            context = EGL14.eglCreateContext(display, config, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
            if (context == EGL14.EGL_NO_CONTEXT) return null

            val surfAttribs = intArrayOf(EGL14.EGL_WIDTH, w, EGL14.EGL_HEIGHT, h, EGL14.EGL_NONE)
            surface = EGL14.eglCreatePbufferSurface(display, config, surfAttribs, 0)
            if (surface == EGL14.EGL_NO_SURFACE) return null

            if (!EGL14.eglMakeCurrent(display, surface, surface, context)) return null

            val program = createProgram(VERTEX_SHADER, FRAGMENT_SHADER)
            if (program == 0) return null

            val texIds = IntArray(1)
            GLES20.glGenTextures(1, texIds, 0)
            val texId = texIds[0]
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texId)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

            val inPixels = IntArray(w * h)
            source.getPixels(inPixels, 0, w, 0, 0, w, h)
            val inBuf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
            for (p in inPixels) {
                inBuf.put(((p ushr 16) and 0xFF).toByte())
                inBuf.put(((p ushr 8) and 0xFF).toByte())
                inBuf.put((p and 0xFF).toByte())
                inBuf.put(((p ushr 24) and 0xFF).toByte())
            }
            inBuf.rewind()
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, inBuf
            )

            GLES20.glViewport(0, 0, w, h)
            GLES20.glUseProgram(program)

            val quadVertices = floatArrayOf(
                -1f, -1f, 0f, 0f,
                 1f, -1f, 1f, 0f,
                -1f,  1f, 0f, 1f,
                 1f,  1f, 1f, 1f
            )
            val vb: FloatBuffer = ByteBuffer.allocateDirect(quadVertices.size * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
                .put(quadVertices)
            vb.position(0)

            val posHandle = GLES20.glGetAttribLocation(program, "aPosition")
            val texHandle = GLES20.glGetAttribLocation(program, "aTexCoord")
            val texUniform = GLES20.glGetUniformLocation(program, "uTexture")
            val texelUniform = GLES20.glGetUniformLocation(program, "uTexelSize")
            val sharpUniform = GLES20.glGetUniformLocation(program, "uSharpness")

            GLES20.glEnableVertexAttribArray(posHandle)
            GLES20.glVertexAttribPointer(posHandle, 2, GLES20.GL_FLOAT, false, 16, vb)
            vb.position(2)
            GLES20.glEnableVertexAttribArray(texHandle)
            GLES20.glVertexAttribPointer(texHandle, 2, GLES20.GL_FLOAT, false, 16, vb)

            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texId)
            GLES20.glUniform1i(texUniform, 0)
            GLES20.glUniform2f(texelUniform, 1.0f / w.toFloat(), 1.0f / h.toFloat())
            GLES20.glUniform1f(sharpUniform, (strength * 1.15f).coerceIn(0.15f, 1.4f))

            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
            GLES20.glFinish()

            val outBuf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
            GLES20.glReadPixels(0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, outBuf)
            outBuf.rewind()

            val outPixels = IntArray(w * h)
            for (i in outPixels.indices) {
                val r = outBuf.get().toInt() and 0xFF
                val g = outBuf.get().toInt() and 0xFF
                val b = outBuf.get().toInt() and 0xFF
                val a = outBuf.get().toInt() and 0xFF
                outPixels[i] = (a shl 24) or (r shl 16) or (g shl 8) or b
            }

            GLES20.glDeleteTextures(1, texIds, 0)
            GLES20.glDeleteProgram(program)

            Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
                setPixels(outPixels, 0, w, 0, 0, w, h)
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Fallback da OpenGL GPU a CPU: ${t.message}")
            null
        } finally {
            if (display != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface)
                if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
                EGL14.eglTerminate(display)
            }
        }
    }

    private fun enhanceCpuFallback(source: Bitmap, strength: Float): Bitmap {
        val w = source.width
        val h = source.height
        val src = IntArray(w * h)
        val dst = IntArray(w * h)
        source.getPixels(src, 0, w, 0, 0, w, h)
        val gain = (strength * 0.75f).coerceIn(0.1f, 1.0f)

        for (y in 0 until h) {
            val row = y * w
            val yUp = max(0, y - 1) * w
            val yDn = min(h - 1, y + 1) * w
            for (x in 0 until w) {
                val xLt = max(0, x - 1)
                val xRt = min(w - 1, x + 1)
                val c = src[row + x]
                val n = src[yUp + x]
                val s = src[yDn + x]
                val e = src[row + xRt]
                val wPx = src[row + xLt]

                val cr = (c ushr 16) and 0xFF
                val cg = (c ushr 8) and 0xFF
                val cb = c and 0xFF

                val br = (((n ushr 16) and 0xFF) + ((s ushr 16) and 0xFF) + ((e ushr 16) and 0xFF) + ((wPx ushr 16) and 0xFF)) * 0.25f
                val bg = (((n ushr 8) and 0xFF) + ((s ushr 8) and 0xFF) + ((e ushr 8) and 0xFF) + ((wPx ushr 8) and 0xFF)) * 0.25f
                val bb = ((n and 0xFF) + (s and 0xFF) + (e and 0xFF) + (wPx and 0xFF)) * 0.25f

                val r = (cr + (cr - br) * gain).roundToInt().coerceIn(0, 255)
                val g = (cg + (cg - bg) * gain).roundToInt().coerceIn(0, 255)
                val b = (cb + (cb - bb) * gain).roundToInt().coerceIn(0, 255)
                dst[row + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(dst, 0, w, 0, 0, w, h)
        }
    }

    private fun createProgram(vertexSource: String, fragmentSource: String): Int {
        val vs = loadShader(GLES20.GL_VERTEX_SHADER, vertexSource)
        if (vs == 0) return 0
        val fs = loadShader(GLES20.GL_FRAGMENT_SHADER, fragmentSource)
        if (fs == 0) return 0
        val program = GLES20.glCreateProgram()
        GLES20.glAttachShader(program, vs)
        GLES20.glAttachShader(program, fs)
        GLES20.glLinkProgram(program)
        val linkStatus = IntArray(1)
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, linkStatus, 0)
        if (linkStatus[0] == 0) {
            GLES20.glDeleteProgram(program)
            return 0
        }
        return program
    }

    private fun loadShader(type: Int, shaderCode: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, shaderCode)
        GLES20.glCompileShader(shader)
        val compiled = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, compiled, 0)
        if (compiled[0] == 0) {
            GLES20.glDeleteShader(shader)
            return 0
        }
        return shader
    }
}
