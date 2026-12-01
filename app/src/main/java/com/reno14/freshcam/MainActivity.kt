package com.reno14.freshcam

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.android.material.chip.ChipGroup
import java.io.ByteArrayOutputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var statusBanner: TextView
    private lateinit var modeChipGroup: ChipGroup
    private lateinit var btnFlash: Button
    private lateinit var btnCapture: Button

    private lateinit var srRunner: TfliteSuperResRunner
    private lateinit var neuralEngine: NeuralSuperResEngine
    private lateinit var cameraExecutor: ExecutorService

    private var imageCapture: ImageCapture? = null
    private var flashEnabled = false

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            statusBanner.text = "Permesso fotocamera negato"
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        statusBanner = findViewById(R.id.statusBanner)
        modeChipGroup = findViewById(R.id.modeChipGroup)
        btnFlash = findViewById(R.id.btnFlash)
        btnCapture = findViewById(R.id.btnCapture)

        srRunner = TfliteSuperResRunner(applicationContext)
        neuralEngine = NeuralSuperResEngine(applicationContext, srRunner)
        cameraExecutor = Executors.newSingleThreadExecutor()

        btnFlash.setOnClickListener {
            flashEnabled = !flashEnabled
            btnFlash.text = if (flashEnabled) "Flash: ON" else "Flash: OFF"
            imageCapture?.flashMode = if (flashEnabled) {
                ImageCapture.FLASH_MODE_ON
            } else {
                ImageCapture.FLASH_MODE_OFF
            }
        }

        btnCapture.setOnClickListener {
            takePhoto()
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            try {
                val cameraProvider = providerFuture.get()
                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }

                imageCapture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .setFlashMode(if (flashEnabled) ImageCapture.FLASH_MODE_ON else ImageCapture.FLASH_MODE_OFF)
                    .build()

                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageCapture
                )
                statusBanner.text = "FreshCam v34 pronta (AI Locale GPU + TFLite)"
            } catch (t: Throwable) {
                statusBanner.text = "Errore avvio camera: ${t.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun selectedMode(): NeuralSuperResEngine.Mode {
        return when (modeChipGroup.checkedChipId) {
            R.id.chipNoAi -> NeuralSuperResEngine.Mode.NONE
            R.id.chipSr2x -> NeuralSuperResEngine.Mode.TFLITE_2X
            R.id.chipSr4x -> NeuralSuperResEngine.Mode.ESRGAN_4X
            else -> NeuralSuperResEngine.Mode.LOCAL_GPU
        }
    }

    private fun takePhoto() {
        val capture = imageCapture ?: return
        val mode = selectedMode()

        btnCapture.isEnabled = false
        statusBanner.text = "Acquisizione in corso..."

        capture.takePicture(
            cameraExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    try {
                        val rawBitmap = imageProxyToBitmap(image)
                        val rotated = rotateBitmap(rawBitmap, image.imageInfo.rotationDegrees)
                        if (rotated !== rawBitmap && !rawBitmap.isRecycled) rawBitmap.recycle()

                        val processed = neuralEngine.process(
                            source = rotated,
                            mode = mode,
                            strength = 0.75f
                        )
                        val finalBitmap = processed.bitmap
                        if (finalBitmap !== rotated && !rotated.isRecycled) rotated.recycle()

                        val savedUri = saveBitmapToGallery(finalBitmap)
                        if (!finalBitmap.isRecycled) finalBitmap.recycle()

                        runOnUiThread {
                            btnCapture.isEnabled = true
                            if (savedUri != null) {
                                statusBanner.text = processed.summary
                                Toast.makeText(this@MainActivity, "Foto salvata", Toast.LENGTH_SHORT).show()
                            } else {
                                statusBanner.text = "Errore salvataggio foto"
                            }
                        }
                    } catch (t: Throwable) {
                        runOnUiThread {
                            btnCapture.isEnabled = true
                            statusBanner.text = "Errore elaborazione: ${t.message}"
                        }
                    } finally {
                        image.close()
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    runOnUiThread {
                        btnCapture.isEnabled = true
                        statusBanner.text = "Errore scatto: ${exception.message}"
                    }
                }
            }
        )
    }

    private fun imageProxyToBitmap(image: ImageProxy): Bitmap {
        if (image.format == ImageFormat.JPEG) {
            val buffer = image.planes[0].buffer
            val bytes = ByteArray(buffer.remaining())
            buffer.get(bytes)
            return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        }

        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer

        val ySize = yBuffer.remaining()
        val uSize = uBuffer.remaining()
        val vSize = vBuffer.remaining()

        val nv21 = ByteArray(ySize + uSize + vSize)
        yBuffer.get(nv21, 0, ySize)
        vBuffer.get(nv21, ySize, vSize)
        uBuffer.get(nv21, ySize + vSize, uSize)

        val yuvImage = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
        val out = ByteArrayOutputStream()
        yuvImage.compressToJpeg(Rect(0, 0, image.width, image.height), 92, out)
        val jpegBytes = out.toByteArray()
        return BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size)
    }

    private fun rotateBitmap(source: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return source
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    private fun saveBitmapToGallery(bitmap: Bitmap): android.net.Uri? {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "FreshCam_v34_${System.currentTimeMillis()}.jpg")
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/FreshCam")
            }
        }
        val resolver = contentResolver
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        return try {
            resolver.openOutputStream(uri)?.use { stream ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 95, stream)
            }
            uri
        } catch (_: Throwable) {
            null
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        srRunner.close()
        cameraExecutor.shutdown()
    }
}
