package com.schuecopoc.vision

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.media.ExifInterface
import android.os.Build
import android.util.Log
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.bridge.ReadableArray
import com.facebook.react.bridge.ReadableMap
import com.facebook.react.bridge.WritableNativeArray
import com.facebook.react.bridge.WritableNativeMap
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.ArrayDeque
import java.util.Collections
import java.util.concurrent.FutureTask
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class YoloxImageProcessorModule(reactContext: ReactApplicationContext) :
  ReactContextBaseJavaModule(reactContext) {

  companion object {
    private const val DEFAULT_MODEL_FILE_NAME = "new_combined.onnx"
    private const val MIN_FEATURES = 6
    private const val TAG = "YoloxImageProcessor"
    private const val SESSION_WAIT_TIMEOUT_MS = 30_000L

    private const val MAX_POOLED_BITMAPS_PER_KEY = 2
    private const val MAX_POOLED_PIXEL_COUNT = 640 * 640

    private const val ANNOTATION_STROKE_WIDTH = 4f
    private const val ANNOTATION_TEXT_SIZE = 22f
    private const val ANNOTATION_LABEL_PADDING_X = 8f
    private const val ANNOTATION_LABEL_PADDING_Y = 6f
    private const val MAX_ANNOTATION_LABEL_CHARS = 26
  }

  private data class Detection(
    val bbox: FloatArray,
    val score: Float,
    val classId: Int,
    val className: String,
  )

  private data class AnnotationDetection(
    val bbox: FloatArray,
    val classId: Int,
    val className: String,
  )

  private data class GridStride(val gridX: Int, val gridY: Int, val stride: Int)

  private data class ImageBounds(val width: Int, val height: Int)

  private data class PreprocessOutput(
    val tensor: FloatArray,
    val sourceWidth: Int,
    val sourceHeight: Int,
    val ratio: Float,
  )

  private val gridStrideCache = HashMap<Int, List<GridStride>>()
  private val bitmapPoolLock = Any()
  private val bitmapPool = HashMap<String, ArrayDeque<Bitmap>>()
  private val scalePaint = Paint(Paint.FILTER_BITMAP_FLAG)

  private val annotationColors = intArrayOf(
    Color.rgb(121, 185, 40),
    Color.rgb(30, 108, 210),
    Color.rgb(220, 106, 12),
    Color.rgb(239, 68, 68),
    Color.rgb(0, 122, 255),
    Color.rgb(168, 85, 247),
    Color.rgb(14, 165, 233),
    Color.rgb(251, 113, 133),
  )

  override fun getName(): String {
    return "YoloxImageProcessor"
  }

  @ReactMethod
  fun processImage(uri: String, configMap: ReadableMap, promise: Promise) {
    Log.d(TAG, "Entering processImage with uri: $uri")

    // IMPORTANT: ReadableMap must be read on the bridge thread before any background work.
    val modelFileName = configMap.getString("modelFileName") ?: DEFAULT_MODEL_FILE_NAME
    val inputSize = if (configMap.hasKey("inputSize")) configMap.getInt("inputSize") else 640
    val confThreshold =
      if (configMap.hasKey("confThreshold")) configMap.getDouble("confThreshold").toFloat() else 0.01f
    val nmsThreshold =
      if (configMap.hasKey("nmsThreshold")) configMap.getDouble("nmsThreshold").toFloat() else 0.45f
    val maxDetections = if (configMap.hasKey("maxDetections")) configMap.getInt("maxDetections") else 200
    val enableNnapi = if (configMap.hasKey("enableNnapi")) configMap.getBoolean("enableNnapi") else true

    val classNames = ArrayList<String>()
    val classNamesArray = if (configMap.hasKey("classNames")) configMap.getArray("classNames") else null
    if (classNamesArray != null) {
      for (i in 0 until classNamesArray.size()) {
        classNames.add(classNamesArray.getString(i) ?: "")
      }
    }

    val classThresholds = HashMap<String, Float>()
    val classThresholdsMap = if (configMap.hasKey("classThresholds")) configMap.getMap("classThresholds") else null
    if (classThresholdsMap != null) {
      val iterator = classThresholdsMap.keySetIterator()
      while (iterator.hasNextKey()) {
        val key = iterator.nextKey()
        classThresholds[key] = classThresholdsMap.getDouble(key).toFloat()
      }
    }

    val thread = Thread {
      Log.d(TAG, "Started processing thread for uri: $uri")

      val totalStartNs = System.nanoTime()
      var preprocessMs = 0.0
      var inferenceMs = 0.0
      var postprocessMs = 0.0

      try {
        val normalizedUri = normalizeUri(uri)
        val file = File(normalizedUri)
        if (!file.exists()) {
          promise.reject("FILE_NOT_FOUND", "Image file not found at path: $normalizedUri", Exception("File not found"))
          return@Thread
        }

        // Overlap session lookup/warm-up wait while pre-processing runs.
        val sessionTask = startSessionLookupTask(modelFileName, enableNnapi)

        val preprocessStartNs = System.nanoTime()
        val preprocessOutput = preprocessImage(normalizedUri, inputSize)
        preprocessMs = elapsedMs(preprocessStartNs)

        val sessionHolder = sessionTask.get()

        val inputShape = longArrayOf(1L, 3L, inputSize.toLong(), inputSize.toLong())
        val detections =
          OnnxTensor.createTensor(
            YoloxFrameProcessorPlugin.ortEnv,
            FloatBuffer.wrap(preprocessOutput.tensor),
            inputShape,
          ).use { inputTensor ->
            val inferenceStartNs = System.nanoTime()
            sessionHolder.session.run(
              Collections.singletonMap(sessionHolder.inputName, inputTensor),
            ).use { outputs ->
              inferenceMs = elapsedMs(inferenceStartNs)
              val outputTensor = outputs[0] as? OnnxTensor
              if (outputTensor == null) {
                emptyList()
              } else {
                outputTensor.use { tensor ->
                  val postprocessStartNs = System.nanoTime()
                  val decoded =
                    decodeDetections(
                      tensor = tensor,
                      frameWidth = preprocessOutput.sourceWidth,
                      frameHeight = preprocessOutput.sourceHeight,
                      ratio = preprocessOutput.ratio,
                      inputSize = inputSize,
                      confThreshold = confThreshold,
                      nmsThreshold = nmsThreshold,
                      maxDetections = maxDetections,
                      classNames = classNames,
                      classThresholds = classThresholds,
                    )
                  postprocessMs = elapsedMs(postprocessStartNs)
                  decoded
                }
              }
            }
          }

        val payloadDetections = WritableNativeArray()
        for (detection in detections) {
          val detMap = WritableNativeMap()
          val bboxArray = WritableNativeArray()
          bboxArray.pushDouble(detection.bbox[0].toDouble())
          bboxArray.pushDouble(detection.bbox[1].toDouble())
          bboxArray.pushDouble(detection.bbox[2].toDouble())
          bboxArray.pushDouble(detection.bbox[3].toDouble())

          detMap.putArray("bbox", bboxArray)
          detMap.putDouble("score", detection.score.toDouble())
          detMap.putInt("classId", detection.classId)
          detMap.putString("className", detection.className)
          payloadDetections.pushMap(detMap)
        }

        val resultPayload = WritableNativeMap()
        resultPayload.putArray("detections", payloadDetections)
        resultPayload.putInt("frameWidth", preprocessOutput.sourceWidth)
        resultPayload.putInt("frameHeight", preprocessOutput.sourceHeight)
        resultPayload.putDouble("preprocessMs", preprocessMs)
        resultPayload.putDouble("inferenceMs", inferenceMs)
        resultPayload.putDouble("postprocessMs", postprocessMs)
        resultPayload.putDouble("totalMs", elapsedMs(totalStartNs))

        promise.resolve(resultPayload)
      } catch (e: Exception) {
        Log.e(TAG, "Native static image processor failed", e)
        promise.reject("INFERENCE_ERROR", e.message ?: "Unknown error", e)
      } catch (e: Throwable) {
        Log.e(TAG, "Fatal error in processImage thread", e)
        try {
          promise.reject("FATAL_ERROR", e.message ?: "Fatal error", Exception(e))
        } catch (_: Exception) {
        }
      }
    }

    thread.uncaughtExceptionHandler = Thread.UncaughtExceptionHandler { _, e ->
      Log.e(TAG, "Uncaught exception in processImage thread!", e)
      try {
        promise.reject("UNCAUGHT_ERROR", e.message ?: "Uncaught error", Exception(e))
      } catch (_: Exception) {
      }
    }
    thread.start()
  }

  @ReactMethod
  fun annotateImage(uri: String, detectionsArray: ReadableArray, promise: Promise) {
    val thread = Thread {
      try {
        val detections = parseAnnotationDetections(detectionsArray)
        if (detections.isEmpty()) {
          promise.resolve(null)
          return@Thread
        }

        val normalizedUri = normalizeUri(uri)
        val file = File(normalizedUri)
        if (!file.exists()) {
          promise.resolve(null)
          return@Thread
        }

        val orientation = readExifOrientation(normalizedUri)
        var bitmap = decodeBitmapForAnnotation(normalizedUri)
        if (bitmap == null) {
          promise.resolve(null)
          return@Thread
        }

        val orientedBitmap = applyOrientation(bitmap, orientation)
        if (orientedBitmap !== bitmap) {
          releaseBitmap(bitmap)
          bitmap = orientedBitmap
        }

        if (!bitmap.isMutable) {
          val mutableBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, true)
          releaseBitmap(bitmap)
          bitmap = mutableBitmap
        }

        drawDetectionsOnBitmap(bitmap, detections)

        val outputFile = File(
          reactApplicationContext.cacheDir,
          "annotated_native_${System.currentTimeMillis()}.jpg",
        )
        FileOutputStream(outputFile).use { output ->
          bitmap.compress(Bitmap.CompressFormat.JPEG, 90, output)
        }
        releaseBitmap(bitmap)

        promise.resolve("file://${outputFile.absolutePath}")
      } catch (e: Exception) {
        Log.e(TAG, "Native annotation failed", e)
        promise.reject("ANNOTATE_ERROR", e.message ?: "Native annotation failed", e)
      } catch (e: Throwable) {
        Log.e(TAG, "Fatal error in annotateImage thread", e)
        try {
          promise.reject("ANNOTATE_FATAL_ERROR", e.message ?: "Fatal error", Exception(e))
        } catch (_: Exception) {
        }
      }
    }

    thread.uncaughtExceptionHandler = Thread.UncaughtExceptionHandler { _, e ->
      Log.e(TAG, "Uncaught exception in annotateImage thread!", e)
      try {
        promise.reject("ANNOTATE_UNCAUGHT_ERROR", e.message ?: "Uncaught error", Exception(e))
      } catch (_: Exception) {
      }
    }
    thread.start()
  }

  private fun normalizeUri(uri: String): String {
    return uri.removePrefix("file://")
  }

  private fun elapsedMs(startNs: Long): Double {
    return (System.nanoTime() - startNs).toDouble() / 1_000_000.0
  }

  private fun startSessionLookupTask(
    modelFileName: String,
    enableNnapi: Boolean,
  ): FutureTask<YoloxFrameProcessorPlugin.SessionHolder> {
    val task = FutureTask {
      getOrCreateSession(modelFileName, enableNnapi)
    }
    Thread(task, "YoloxStaticSessionLookup").start()
    return task
  }

  private fun getOrCreateSession(
    modelFileName: String,
    enableNnapi: Boolean,
  ): YoloxFrameProcessorPlugin.SessionHolder {
    val sessionKey = "$modelFileName|nnapi=$enableNnapi"
    val waitDeadlineMs = System.currentTimeMillis() + SESSION_WAIT_TIMEOUT_MS

    while (
      YoloxFrameProcessorPlugin.sessionCache[sessionKey] == null &&
        System.currentTimeMillis() < waitDeadlineMs
    ) {
      Thread.sleep(120)
    }

    YoloxFrameProcessorPlugin.sessionCache[sessionKey]?.let { return it }

    synchronized(YoloxFrameProcessorPlugin.sessionCache) {
      val cached = YoloxFrameProcessorPlugin.sessionCache[sessionKey]
      if (cached != null) {
        return cached
      }

      Log.i(TAG, "Session not found in cache. Initializing from static image module...")
      val modelPath = ensureModelFile(reactApplicationContext, modelFileName)
      val sessionOptions = ai.onnxruntime.OrtSession.SessionOptions()
      tryEnableGraphOptimizations(sessionOptions)
      tryConfigureThreading(sessionOptions)
      val nnapiEnabled = if (enableNnapi) tryEnableNnapi(sessionOptions) else false
      val session = YoloxFrameProcessorPlugin.ortEnv.createSession(modelPath, sessionOptions)
      val inputName = session.inputNames.firstOrNull()
        ?: throw IllegalStateException("Model input missing")
      val outputName = session.outputNames.firstOrNull()
        ?: throw IllegalStateException("Model output missing")

      val holder = YoloxFrameProcessorPlugin.SessionHolder(session, inputName, outputName)
      YoloxFrameProcessorPlugin.sessionCache[sessionKey] = holder
      Log.i(TAG, "Cold-started ONNX session (nnapiEnabled=$nnapiEnabled)")
      return holder
    }
  }

  private fun preprocessImage(
    imagePath: String,
    inputSize: Int,
  ): PreprocessOutput {
    val orientation = readExifOrientation(imagePath)
    val rawBounds = decodeImageBounds(imagePath)

    val ratio = min(
      inputSize.toFloat() / rawBounds.width.toFloat(),
      inputSize.toFloat() / rawBounds.height.toFloat(),
    )
    val resizedWidth = max(1, (rawBounds.width * ratio).roundToInt())
    val resizedHeight = max(1, (rawBounds.height * ratio).roundToInt())

    var bitmap = decodeScaledBitmap(imagePath, rawBounds, resizedWidth, resizedHeight)
      ?: throw IllegalStateException("Could not decode image at path: $imagePath")

    val orientedBitmap = applyOrientation(bitmap, orientation)
    if (orientedBitmap !== bitmap) {
      releaseBitmap(bitmap)
      bitmap = orientedBitmap
    }
    val rgb565Bitmap = ensureRgb565(bitmap)
    if (rgb565Bitmap !== bitmap) {
      releaseBitmap(bitmap)
      bitmap = rgb565Bitmap
    }

    val channelSize = inputSize * inputSize
    val floatData = FloatArray(3 * channelSize)
    floatData.fill(114f)
    fillTensorFromBitmap(
      bitmap = bitmap,
      floatData = floatData,
      inputSize = inputSize,
      resizedWidth = bitmap.width,
      resizedHeight = bitmap.height,
    )
    releaseBitmap(bitmap)

    val sourceWidth =
      if (
        orientation == ExifInterface.ORIENTATION_ROTATE_90 ||
        orientation == ExifInterface.ORIENTATION_ROTATE_270
      ) {
        rawBounds.height
      } else {
        rawBounds.width
      }
    val sourceHeight =
      if (
        orientation == ExifInterface.ORIENTATION_ROTATE_90 ||
        orientation == ExifInterface.ORIENTATION_ROTATE_270
      ) {
        rawBounds.width
      } else {
        rawBounds.height
      }

    return PreprocessOutput(
      tensor = floatData,
      sourceWidth = sourceWidth,
      sourceHeight = sourceHeight,
      ratio = ratio,
    )
  }

  private fun decodeImageBounds(imagePath: String): ImageBounds {
    val options = BitmapFactory.Options()
    options.inJustDecodeBounds = true
    BitmapFactory.decodeFile(imagePath, options)
    if (options.outWidth <= 0 || options.outHeight <= 0) {
      throw IllegalStateException("Invalid image dimensions for $imagePath")
    }
    return ImageBounds(options.outWidth, options.outHeight)
  }

  private fun decodeScaledBitmap(
    imagePath: String,
    rawBounds: ImageBounds,
    targetWidth: Int,
    targetHeight: Int,
  ): Bitmap? {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
      decodeScaledBitmapWithImageDecoder(imagePath, targetWidth, targetHeight)?.let {
        return it
      }
    }

    val options = BitmapFactory.Options()
    options.inPreferredConfig = Bitmap.Config.RGB_565
    options.inMutable = true
    options.inDither = true
    options.inSampleSize = calculateInSampleSize(
      rawWidth = rawBounds.width,
      rawHeight = rawBounds.height,
      targetWidth = targetWidth,
      targetHeight = targetHeight,
    )

    val decoded = BitmapFactory.decodeFile(imagePath, options) ?: return null
    if (decoded.width == targetWidth && decoded.height == targetHeight) {
      return decoded
    }
    return scaleBitmap(decoded, targetWidth, targetHeight, Bitmap.Config.RGB_565)
  }

  private fun calculateInSampleSize(
    rawWidth: Int,
    rawHeight: Int,
    targetWidth: Int,
    targetHeight: Int,
  ): Int {
    var sampleSize = 1
    var halfWidth = rawWidth / 2
    var halfHeight = rawHeight / 2
    while (
      halfWidth / sampleSize >= targetWidth &&
        halfHeight / sampleSize >= targetHeight
    ) {
      sampleSize *= 2
    }
    return sampleSize.coerceAtLeast(1)
  }

  private fun decodeScaledBitmapWithImageDecoder(
    imagePath: String,
    targetWidth: Int,
    targetHeight: Int,
  ): Bitmap? {
    return try {
      val source = ImageDecoder.createSource(File(imagePath))
      ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        decoder.isMutableRequired = true
        decoder.setMemorySizePolicy(ImageDecoder.MEMORY_POLICY_LOW_RAM)
        decoder.setTargetSize(targetWidth, targetHeight)
      }
    } catch (error: Throwable) {
      Log.w(TAG, "ImageDecoder decode failed, falling back to BitmapFactory.", error)
      null
    }
  }

  private fun applyOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
    val matrix = Matrix()
    when (orientation) {
      ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
      ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
      ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
    }

    if (matrix.isIdentity) {
      return bitmap
    }

    return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
  }

  private fun readExifOrientation(imagePath: String): Int {
    return try {
      ExifInterface(imagePath).getAttributeInt(
        ExifInterface.TAG_ORIENTATION,
        ExifInterface.ORIENTATION_NORMAL,
      )
    } catch (error: Throwable) {
      Log.w(TAG, "Failed to read EXIF orientation for $imagePath", error)
      ExifInterface.ORIENTATION_NORMAL
    }
  }

  private fun fillTensorFromBitmap(
    bitmap: Bitmap,
    floatData: FloatArray,
    inputSize: Int,
    resizedWidth: Int,
    resizedHeight: Int,
  ) {
    val channelSize = inputSize * inputSize

    if (bitmap.config == Bitmap.Config.RGB_565) {
      val rowStrideBytes = bitmap.rowBytes
      val pixelBuffer = ByteBuffer.allocate(rowStrideBytes * resizedHeight)
        .order(ByteOrder.nativeOrder())
      bitmap.copyPixelsToBuffer(pixelBuffer)
      pixelBuffer.rewind()
      val shortBuffer = pixelBuffer.asShortBuffer()
      val rowStrideShorts = rowStrideBytes / 2

      for (y in 0 until resizedHeight) {
        val dstRowBase = y * inputSize
        val srcRowBase = y * rowStrideShorts
        for (x in 0 until resizedWidth) {
          val rgb565 = shortBuffer.get(srcRowBase + x).toInt() and 0xFFFF
          val r5 = (rgb565 shr 11) and 0x1F
          val g6 = (rgb565 shr 5) and 0x3F
          val b5 = rgb565 and 0x1F

          val r = (r5 * 527 + 23) shr 6
          val g = (g6 * 259 + 33) shr 6
          val b = (b5 * 527 + 23) shr 6

          val dstIdx = dstRowBase + x
          floatData[dstIdx] = b.toFloat()
          floatData[channelSize + dstIdx] = g.toFloat()
          floatData[channelSize * 2 + dstIdx] = r.toFloat()
        }
      }
      return
    }

    val pixels = IntArray(resizedWidth * resizedHeight)
    bitmap.getPixels(pixels, 0, resizedWidth, 0, 0, resizedWidth, resizedHeight)
    for (y in 0 until resizedHeight) {
      val dstRowBase = y * inputSize
      val srcRowBase = y * resizedWidth
      for (x in 0 until resizedWidth) {
        val pixel = pixels[srcRowBase + x]
        val r = (pixel shr 16) and 0xFF
        val g = (pixel shr 8) and 0xFF
        val b = pixel and 0xFF

        val dstIdx = dstRowBase + x
        floatData[dstIdx] = b.toFloat()
        floatData[channelSize + dstIdx] = g.toFloat()
        floatData[channelSize * 2 + dstIdx] = r.toFloat()
      }
    }
  }

  private fun ensureRgb565(bitmap: Bitmap): Bitmap {
    if (bitmap.config == Bitmap.Config.RGB_565) {
      return bitmap
    }

    val converted = obtainPooledBitmap(bitmap.width, bitmap.height, Bitmap.Config.RGB_565)
    val canvas = Canvas(converted)
    canvas.drawColor(Color.BLACK)
    canvas.drawBitmap(bitmap, 0f, 0f, null)
    return converted
  }

  private fun scaleBitmap(
    source: Bitmap,
    targetWidth: Int,
    targetHeight: Int,
    targetConfig: Bitmap.Config,
  ): Bitmap {
    if (source.width == targetWidth && source.height == targetHeight) {
      return source
    }

    val scaled = obtainPooledBitmap(targetWidth, targetHeight, targetConfig)
    val canvas = Canvas(scaled)
    canvas.drawColor(Color.BLACK)
    canvas.drawBitmap(
      source,
      Rect(0, 0, source.width, source.height),
      Rect(0, 0, targetWidth, targetHeight),
      scalePaint,
    )
    releaseBitmap(source)
    return scaled
  }

  private fun bitmapPoolKey(width: Int, height: Int, config: Bitmap.Config): String {
    return "$width:$height:${config.name}"
  }

  private fun obtainPooledBitmap(
    width: Int,
    height: Int,
    config: Bitmap.Config,
  ): Bitmap {
    val key = bitmapPoolKey(width, height, config)
    synchronized(bitmapPoolLock) {
      val queue = bitmapPool[key]
      while (queue != null && queue.isNotEmpty()) {
        val candidate = queue.removeFirst()
        if (!candidate.isRecycled && candidate.width == width && candidate.height == height) {
          return candidate
        }
      }
    }
    return Bitmap.createBitmap(width, height, config)
  }

  private fun releaseBitmap(bitmap: Bitmap) {
    if (bitmap.isRecycled) {
      return
    }

    if (!bitmap.isMutable || bitmap.width * bitmap.height > MAX_POOLED_PIXEL_COUNT) {
      bitmap.recycle()
      return
    }

    val config = bitmap.config ?: Bitmap.Config.ARGB_8888
    val key = bitmapPoolKey(bitmap.width, bitmap.height, config)

    synchronized(bitmapPoolLock) {
      val queue = bitmapPool.getOrPut(key) { ArrayDeque() }
      if (queue.size < MAX_POOLED_BITMAPS_PER_KEY) {
        queue.addLast(bitmap)
        return
      }
    }

    bitmap.recycle()
  }

  private fun parseAnnotationDetections(detectionsArray: ReadableArray): List<AnnotationDetection> {
    val parsed = ArrayList<AnnotationDetection>(detectionsArray.size())
    for (i in 0 until detectionsArray.size()) {
      val detMap = detectionsArray.getMap(i) ?: continue
      val bboxArray = detMap.getArray("bbox") ?: continue
      if (bboxArray.size() < 4) {
        continue
      }

      val bbox = floatArrayOf(
        bboxArray.getDouble(0).toFloat(),
        bboxArray.getDouble(1).toFloat(),
        bboxArray.getDouble(2).toFloat(),
        bboxArray.getDouble(3).toFloat(),
      )
      val classId = if (detMap.hasKey("classId")) detMap.getInt("classId") else 0
      val className =
        if (detMap.hasKey("className")) {
          detMap.getString("className") ?: ""
        } else {
          ""
        }

      parsed.add(
        AnnotationDetection(
          bbox = bbox,
          classId = classId,
          className = className,
        )
      )
    }
    return parsed
  }

  private fun decodeBitmapForAnnotation(imagePath: String): Bitmap? {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
      try {
        val source = ImageDecoder.createSource(File(imagePath))
        return ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
          decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
          decoder.isMutableRequired = true
        }
      } catch (error: Throwable) {
        Log.w(TAG, "ImageDecoder annotation decode failed; using BitmapFactory fallback.", error)
      }
    }

    val options = BitmapFactory.Options()
    options.inPreferredConfig = Bitmap.Config.ARGB_8888
    options.inMutable = true
    return BitmapFactory.decodeFile(imagePath, options)
  }

  private fun drawDetectionsOnBitmap(bitmap: Bitmap, detections: List<AnnotationDetection>) {
    val canvas = Canvas(bitmap)

    val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
      style = Paint.Style.STROKE
      strokeWidth = ANNOTATION_STROKE_WIDTH
    }

    val labelBackgroundPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
      style = Paint.Style.FILL
    }

    val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
      color = Color.WHITE
      textSize = ANNOTATION_TEXT_SIZE
      style = Paint.Style.FILL
    }

    val maxX = max(0f, bitmap.width - 1f)
    val maxY = max(0f, bitmap.height - 1f)

    for (detection in detections) {
      val x1 = detection.bbox[0].coerceIn(0f, maxX)
      val y1 = detection.bbox[1].coerceIn(0f, maxY)
      val x2 = detection.bbox[2].coerceIn(0f, maxX)
      val y2 = detection.bbox[3].coerceIn(0f, maxY)

      if (x2 <= x1 || y2 <= y1) {
        continue
      }

      val color = annotationColors[kotlin.math.abs(detection.classId) % annotationColors.size]
      strokePaint.color = color
      canvas.drawRect(x1, y1, x2, y2, strokePaint)

      val label = sanitizeAnnotationLabel(detection.className)
      if (label.isEmpty()) {
        continue
      }

      val textWidth = textPaint.measureText(label)
      val textHeight = textPaint.descent() - textPaint.ascent()

      val labelWidth = textWidth + ANNOTATION_LABEL_PADDING_X * 2f
      val labelHeight = textHeight + ANNOTATION_LABEL_PADDING_Y * 2f

      var labelLeft = x1
      if (labelLeft + labelWidth > bitmap.width) {
        labelLeft = max(0f, bitmap.width - labelWidth)
      }

      var labelTop = y1 - labelHeight - 2f
      if (labelTop < 0f) {
        labelTop = y1 + 2f
      }
      if (labelTop + labelHeight > bitmap.height) {
        labelTop = max(0f, bitmap.height - labelHeight)
      }

      val labelRect = RectF(labelLeft, labelTop, labelLeft + labelWidth, labelTop + labelHeight)
      labelBackgroundPaint.color = color
      canvas.drawRoundRect(labelRect, 4f, 4f, labelBackgroundPaint)

      val baseline = labelRect.top + ANNOTATION_LABEL_PADDING_Y - textPaint.ascent()
      canvas.drawText(label, labelRect.left + ANNOTATION_LABEL_PADDING_X, baseline, textPaint)
    }
  }

  private fun sanitizeAnnotationLabel(rawLabel: String): String {
    if (rawLabel.isBlank()) {
      return ""
    }

    val sanitized = rawLabel.uppercase()
      .replace(Regex("[^A-Z0-9_ -]"), " ")
      .trim()
    if (sanitized.isEmpty()) {
      return ""
    }

    return sanitized.take(MAX_ANNOTATION_LABEL_CHARS)
  }

  // --- COPIED INITIALIZATION UTILS ---

  private fun ensureModelFile(context: android.content.Context, modelFileName: String): String {
    val normalizedModelPath =
      if (modelFileName.startsWith("file://")) modelFileName.removePrefix("file://") else modelFileName
    val directFile = File(normalizedModelPath)
    if (directFile.isAbsolute) {
      if (!directFile.exists()) throw IllegalStateException("Model file does not exist: $normalizedModelPath")
      return directFile.absolutePath
    }

    val targetDir = File(context.filesDir, "onnx_models")
    if (!targetDir.exists()) targetDir.mkdirs()

    val targetFile = File(targetDir, modelFileName)
    if (!targetFile.exists()) {
      context.assets.open(modelFileName).use { input ->
        FileOutputStream(targetFile).use { output -> input.copyTo(output) }
      }
    }
    return targetFile.absolutePath
  }

  private fun tryEnableGraphOptimizations(options: ai.onnxruntime.OrtSession.SessionOptions) {
    try {
      val method =
        options.javaClass.methods.firstOrNull {
          it.name == "setOptimizationLevel" && it.parameterCount == 1
        }
      if (method == null) return
      val enumClass = method.parameterTypes[0]
      val allLevel =
        (enumClass.enumConstants as? Array<*>)?.firstOrNull { constant ->
          val name = constant?.toString()?.lowercase() ?: return@firstOrNull false
          name == "all_opt" || name == "all" || name == "ort_enable_all"
        } ?: (enumClass.enumConstants as? Array<*>)?.lastOrNull()
      if (allLevel != null) method.invoke(options, allLevel)
    } catch (e: Throwable) {
      Log.w(TAG, "Failed to configure ORT graph optimization.", e)
    }
  }

  private fun tryConfigureThreading(options: ai.onnxruntime.OrtSession.SessionOptions) {
    try {
      val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(2)
      val setIntraOp =
        options.javaClass.methods.firstOrNull {
          it.name == "setIntraOpNumThreads" && it.parameterCount == 1
        }
      val setInterOp =
        options.javaClass.methods.firstOrNull {
          it.name == "setInterOpNumThreads" && it.parameterCount == 1
        }
      setIntraOp?.invoke(options, cores.coerceAtMost(4))
      setInterOp?.invoke(options, 1)
    } catch (e: Throwable) {
      Log.w(TAG, "Failed to configure threading.", e)
    }
  }

  private fun tryEnableNnapi(options: ai.onnxruntime.OrtSession.SessionOptions): Boolean {
    val addNnapiMethods = options.javaClass.methods.filter { it.name == "addNnapi" }
    val flagsBitmask: Int = 0x001 or 0x004 // USE_FP16 or CPU_DISABLED
    try {
      val intMethod =
        addNnapiMethods.firstOrNull {
          it.parameterCount == 1 && it.parameterTypes[0] == Int::class.javaPrimitiveType
        }
      if (intMethod != null) {
        intMethod.invoke(options, flagsBitmask)
        return true
      }
    } catch (_: Throwable) {
    }

    try {
      val enumSetMethod =
        addNnapiMethods.firstOrNull {
          it.parameterCount == 1 && java.util.EnumSet::class.java.isAssignableFrom(it.parameterTypes[0])
        }
      if (enumSetMethod != null) {
        val genericParamType = enumSetMethod.genericParameterTypes[0]
        val actualEnumClass: Class<*>? =
          if (genericParamType is java.lang.reflect.ParameterizedType) {
            val typeArg = genericParamType.actualTypeArguments.firstOrNull()
            if (typeArg is Class<*> && typeArg.isEnum) typeArg else null
          } else {
            null
          }

        if (actualEnumClass != null) {
          val enumConstants = actualEnumClass.enumConstants as? Array<*>
          val useFp16 =
            enumConstants?.firstOrNull {
              it.toString().contains("FP16", ignoreCase = true)
            }
          val cpuDisabled =
            enumConstants?.firstOrNull {
              it.toString().contains("CPU_DISABLED", ignoreCase = true)
            }
          val noneOfMethod = java.util.EnumSet::class.java.getMethod("noneOf", Class::class.java)
          val flags = noneOfMethod.invoke(null, actualEnumClass)
          val addMethod = flags.javaClass.getMethod("add", Object::class.java)
          if (useFp16 != null) addMethod.invoke(flags, useFp16)
          if (cpuDisabled != null) addMethod.invoke(flags, cpuDisabled)
          enumSetMethod.invoke(options, flags)
          return true
        }
      }
    } catch (_: Throwable) {
    }

    try {
      val zeroArgMethod = addNnapiMethods.firstOrNull { it.parameterCount == 0 }
      if (zeroArgMethod != null) {
        zeroArgMethod.invoke(options)
        return true
      }
    } catch (_: Throwable) {
    }

    return false
  }

  // --- COPIED POSTPROCESSING UTILS ---

  private fun decodeDetections(
    tensor: OnnxTensor,
    frameWidth: Int,
    frameHeight: Int,
    ratio: Float,
    inputSize: Int,
    confThreshold: Float,
    nmsThreshold: Float,
    maxDetections: Int,
    classNames: List<String>,
    classThresholds: Map<String, Float>,
  ): List<Detection> {
    val rows = extractRows(tensor) ?: return emptyList()
    if (rows.isEmpty()) return emptyList()

    val featuresPerPrediction = rows[0].size
    if (featuresPerPrediction < MIN_FEATURES) return emptyList()

    val decoded = looksDecoded(rows)
    val gridStrides = if (decoded) emptyList() else getGridStrides(inputSize)
    if (!decoded && gridStrides.size != rows.size) return emptyList()

    val detections = ArrayList<Detection>(rows.size)
    val numClasses = featuresPerPrediction - 5

    for (index in rows.indices) {
      val row = rows[index]
      var cx = row[0]
      var cy = row[1]
      var w = row[2]
      var h = row[3]
      val objConf = normalizeConfidence(row[4])
      if (objConf < confThreshold) continue

      if (!decoded) {
        val grid = gridStrides[index]
        cx = (cx + grid.gridX) * grid.stride.toFloat()
        cy = (cy + grid.gridY) * grid.stride.toFloat()
        w = exp(min(16f, w)) * grid.stride.toFloat()
        h = exp(min(16f, h)) * grid.stride.toFloat()
      }

      var bestClassId = 0
      var bestClassConf = Float.NEGATIVE_INFINITY
      for (classIndex in 0 until numClasses) {
        val classConf = normalizeConfidence(row[5 + classIndex])
        if (classConf > bestClassConf) {
          bestClassConf = classConf
          bestClassId = classIndex
        }
      }
      if (!bestClassConf.isFinite()) continue

      val score = objConf * bestClassConf
      val className = classNames.getOrElse(bestClassId) { "class_$bestClassId" }
      val classThreshold = classThresholds[className] ?: confThreshold
      if (!score.isFinite() || score < classThreshold) continue

      val rawX1 = (cx - w / 2f) / ratio
      val rawY1 = (cy - h / 2f) / ratio
      val rawX2 = (cx + w / 2f) / ratio
      val rawY2 = (cy + h / 2f) / ratio

      val bbox = sanitizeBoundingBox(rawX1, rawY1, rawX2, rawY2, frameWidth, frameHeight)
      if (bbox != null) {
        detections.add(
          Detection(
            bbox = bbox,
            score = score,
            classId = bestClassId,
            className = className,
          )
        )
      }
    }

    return nonMaxSuppression(detections, nmsThreshold).take(maxDetections)
  }

  private fun extractRows(tensor: OnnxTensor): List<FloatArray>? {
    return try {
      val info = tensor.info as? TensorInfo
      val shape = info?.shape ?: longArrayOf()
      val value = tensor.value

      if (value is Array<*> && value.isNotEmpty()) {
        val first = value[0]
        if (first is Array<*>) return first.mapNotNull { it as? FloatArray }
        return value.mapNotNull { it as? FloatArray }
      }

      if (value is FloatArray && shape.size >= 2) {
        val features = shape.last().toInt()
        if (features <= 0) return null
        val rowsCount = value.size / features
        val rows = ArrayList<FloatArray>(rowsCount)
        for (rowIndex in 0 until rowsCount) {
          val row = FloatArray(features)
          System.arraycopy(value, rowIndex * features, row, 0, features)
          rows.add(row)
        }
        return rows
      }
      null
    } catch (_: Throwable) {
      null
    }
  }

  private fun nonMaxSuppression(detections: List<Detection>, iouThreshold: Float): List<Detection> {
    val sorted = detections.sortedByDescending { it.score }.toMutableList()
    val selected = ArrayList<Detection>(sorted.size)

    while (sorted.isNotEmpty()) {
      val current = sorted.removeAt(0)
      selected.add(current)
      var i = sorted.size - 1
      while (i >= 0) {
        val candidate = sorted[i]
        if (current.classId != candidate.classId) {
          i--
          continue
        }
        val iou = calculateIou(current.bbox, candidate.bbox)
        if (iou > iouThreshold) {
          sorted.removeAt(i)
        }
        i--
      }
    }
    return selected
  }

  private fun calculateIou(first: FloatArray, second: FloatArray): Float {
    val x1 = max(first[0], second[0])
    val y1 = max(first[1], second[1])
    val x2 = min(first[2], second[2])
    val y2 = min(first[3], second[3])

    val intersection = max(0f, x2 - x1) * max(0f, y2 - y1)
    if (intersection <= 0f) return 0f

    val areaFirst = max(0f, first[2] - first[0]) * max(0f, first[3] - first[1])
    val areaSecond = max(0f, second[2] - second[0]) * max(0f, second[3] - second[1])
    val union = areaFirst + areaSecond - intersection
    return if (union > 0f) intersection / union else 0f
  }

  private fun sanitizeBoundingBox(
    x1: Float,
    y1: Float,
    x2: Float,
    y2: Float,
    frameWidth: Int,
    frameHeight: Int,
  ): FloatArray? {
    val clampedX1 = x1.coerceIn(0f, frameWidth.toFloat())
    val clampedY1 = y1.coerceIn(0f, frameHeight.toFloat())
    val clampedX2 = x2.coerceIn(0f, frameWidth.toFloat())
    val clampedY2 = y2.coerceIn(0f, frameHeight.toFloat())

    if (clampedX2 - clampedX1 < 2f || clampedY2 - clampedY1 < 2f) return null
    return floatArrayOf(clampedX1, clampedY1, clampedX2, clampedY2)
  }

  private fun getGridStrides(inputSize: Int): List<GridStride> {
    val cached = gridStrideCache[inputSize]
    if (cached != null) return cached

    val strides = intArrayOf(8, 16, 32)
    val values = ArrayList<GridStride>()
    for (stride in strides) {
      val gridSize = inputSize / stride
      for (y in 0 until gridSize) {
        for (x in 0 until gridSize) {
          values.add(GridStride(x, y, stride))
        }
      }
    }
    gridStrideCache[inputSize] = values
    return values
  }

  private fun looksDecoded(rows: List<FloatArray>): Boolean {
    val sampleCount = min(200, rows.size)
    var biggerThanCellCount = 0
    val threshold = 32f
    for (index in 0 until sampleCount) {
      val row = rows[index]
      if (row.size < 4) continue
      val x = kotlin.math.abs(row[0])
      val y = kotlin.math.abs(row[1])
      val w = kotlin.math.abs(row[2])
      val h = kotlin.math.abs(row[3])
      if (x > threshold || y > threshold || w > threshold || h > threshold) biggerThanCellCount += 1
    }
    return biggerThanCellCount > sampleCount * 0.2f
  }

  private fun normalizeConfidence(value: Float): Float {
    if (!value.isFinite()) return 0f
    if (value in 0f..1f) return value
    return (1f / (1f + exp(-value)))
  }
}
