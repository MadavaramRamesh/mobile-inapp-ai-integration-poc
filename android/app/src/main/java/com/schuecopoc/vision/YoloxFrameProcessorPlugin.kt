package com.schuecopoc.vision

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.media.Image
import android.util.Log
import com.mrousavy.camera.frameprocessors.Frame
import com.mrousavy.camera.frameprocessors.FrameProcessorPlugin
import com.mrousavy.camera.frameprocessors.FrameProcessorPluginRegistry
import com.mrousavy.camera.frameprocessors.VisionCameraProxy
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.util.Collections
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class YoloxFrameProcessorPlugin(proxy: VisionCameraProxy, options: Map<String, Any>?) :
  FrameProcessorPlugin() {
  companion object {
    private const val TAG = "YoloxFrameProcessor"
    private const val DEFAULT_MODEL_FILE_NAME = "new_combined.onnx"
    private const val DEFAULT_INPUT_SIZE = 640
    private const val DEFAULT_CONF_THRESHOLD = 0.01f
    private const val DEFAULT_NMS_THRESHOLD = 0.45f
    private const val DEFAULT_MAX_DETECTIONS = 200
    private const val MIN_FEATURES = 6

    const val PLUGIN_NAME = "yoloxDetect"

    internal val ortEnv: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    internal val sessionCache = ConcurrentHashMap<String, SessionHolder>()
    private val gridStrideCache = ConcurrentHashMap<Int, List<GridStride>>()
    private val sessionWarmupStarted = ConcurrentHashMap<String, Boolean>()
    private val resizeMapCache = ConcurrentHashMap<String, ResizeMap>()

    // Lookup tables reduce per-pixel math in the preprocess inner loop.
    private val yToC = IntArray(256) { (it - 16) * 298 }
    private val uToB = IntArray(256) { 516 * (it - 128) }
    private val uToG = IntArray(256) { -100 * (it - 128) }
    private val vToR = IntArray(256) { 409 * (it - 128) }
    private val vToG = IntArray(256) { -208 * (it - 128) }

    fun register() {
      FrameProcessorPluginRegistry.addFrameProcessorPlugin(PLUGIN_NAME) { proxy, options ->
        YoloxFrameProcessorPlugin(proxy, options)
      }
      Log.i(TAG, "Registered native frame processor plugin: $PLUGIN_NAME")
    }
  }

  private data class GridStride(val gridX: Int, val gridY: Int, val stride: Int)

  private data class ResizeMap(
    val ratio: Float,
    val resizedWidth: Int,
    val resizedHeight: Int,
    val xMap: IntArray,
    val uvXMap: IntArray,
    val yMap: IntArray,
    val uvYMap: IntArray,
  )

  internal data class SessionHolder(
    val session: OrtSession,
    val inputName: String,
    val outputName: String,
  )

  private data class Detection(
    val bbox: FloatArray,
    val score: Float,
    val classId: Int,
    val className: String,
  )

  private data class PluginConfig(
    val modelFileName: String,
    val classNames: List<String>,
    val classThresholds: Map<String, Float>,
    val inputSize: Int,
    val confThreshold: Float,
    val nmsThreshold: Float,
    val maxDetections: Int,
    val outputEncoding: String,
    val enableNnapi: Boolean,
  )

  private data class PreprocessData(
    val tensor: FloatArray,
    val ratio: Float,
  )

  private val appContext = proxy.context
  private val config = parseConfig(options)

  init {
    warmUpSessionInBackground()
  }

  private fun warmUpSessionInBackground() {
    val modelFileName = config.modelFileName
    val sessionKey = buildSessionCacheKey(modelFileName, config.enableNnapi)
    if (sessionCache.containsKey(sessionKey)) {
      return
    }
    val alreadyStarted = sessionWarmupStarted.putIfAbsent(sessionKey, true) != null
    if (alreadyStarted) {
      return
    }

    Thread {
      try {
        Log.i(TAG, "Starting background session warm-up for $modelFileName")
        getOrCreateSession(appContext, modelFileName, config.enableNnapi)
        Log.i(TAG, "Background session warm-up finished for $modelFileName")
      } catch (error: Throwable) {
        Log.w(TAG, "Background session warm-up failed for $modelFileName", error)
      }
    }.start()
  }

  override fun callback(frame: Frame, params: Map<String, Any>?): Any {
    val totalStartNs = System.nanoTime()
    var preprocessMs = 0.0
    var inferenceMs = 0.0
    var postprocessMs = 0.0

    return try {
      val frameWidth = frame.width
      val frameHeight = frame.height
      val image = frame.image

      val preprocessStartNs = System.nanoTime()
      val preprocessData = preprocessImage(
        image = image,
        sourceWidth = frameWidth,
        sourceHeight = frameHeight,
        inputSize = config.inputSize,
      )
      preprocessMs = elapsedMs(preprocessStartNs)

      val sessionHolder = getOrCreateSession(
        appContext,
        config.modelFileName,
        config.enableNnapi
      )

      val inputShape = longArrayOf(
        1L,
        3L,
        config.inputSize.toLong(),
        config.inputSize.toLong(),
      )

      val detections =
        OnnxTensor.createTensor(
          ortEnv,
          FloatBuffer.wrap(preprocessData.tensor),
          inputShape
        ).use { inputTensor ->
          val inferenceStartNs = System.nanoTime()
          val result = sessionHolder.session.run(
            Collections.singletonMap(sessionHolder.inputName, inputTensor)
          )
          inferenceMs = elapsedMs(inferenceStartNs)
          result.use { outputs ->
            val outputTensor = outputs[0] as? OnnxTensor
            outputTensor?.use {
              val postStartNs = System.nanoTime()
              val parsedDetections = decodeDetections(
                tensor = outputTensor,
                frameWidth = frameWidth,
                frameHeight = frameHeight,
                ratio = preprocessData.ratio,
                config = config,
              )
              postprocessMs = elapsedMs(postStartNs)
              parsedDetections
            } ?: emptyList()
          }
        }

      val payloadDetections = ArrayList<Map<String, Any>>(detections.size)
      for (detection in detections) {
        payloadDetections.add(
          hashMapOf(
            "bbox" to
              arrayListOf(
                detection.bbox[0].toDouble(),
                detection.bbox[1].toDouble(),
                detection.bbox[2].toDouble(),
                detection.bbox[3].toDouble(),
              ),
            "score" to detection.score.toDouble(),
            "classId" to detection.classId,
            "className" to detection.className,
          )
        )
      }

      hashMapOf(
        "detections" to payloadDetections,
        "frameWidth" to frameWidth,
        "frameHeight" to frameHeight,
        "preprocessMs" to preprocessMs,
        "inferenceMs" to inferenceMs,
        "postprocessMs" to postprocessMs,
        "totalMs" to elapsedMs(totalStartNs),
      )
    } catch (error: Throwable) {
      Log.e(TAG, "Native frame processor failed", error)
      hashMapOf(
        "detections" to emptyList<Map<String, Any>>(),
        "error" to (error.message ?: "Native detection failed."),
        "totalMs" to elapsedMs(totalStartNs),
      )
    }
  }

  private fun parseConfig(options: Map<String, Any>?): PluginConfig {
    val modelFileName = (options?.get("modelFileName") as? String) ?: DEFAULT_MODEL_FILE_NAME
    val classNames =
      (options?.get("classNames") as? List<*>)?.mapNotNull { it?.toString() } ?: emptyList()
    val classThresholdsRaw = options?.get("classThresholds") as? Map<*, *>
    val classThresholds = HashMap<String, Float>()
    classThresholdsRaw?.forEach { (key, value) ->
      val threshold = (value as? Number)?.toFloat()
      if (key != null && threshold != null) {
        classThresholds[key.toString()] = threshold
      }
    }
    val inputSize = ((options?.get("inputSize") as? Number)?.toInt() ?: DEFAULT_INPUT_SIZE)
      .coerceAtLeast(64)
    val confThreshold =
      ((options?.get("confThreshold") as? Number)?.toFloat() ?: DEFAULT_CONF_THRESHOLD)
        .coerceAtLeast(0f)
    val nmsThreshold =
      ((options?.get("nmsThreshold") as? Number)?.toFloat() ?: DEFAULT_NMS_THRESHOLD)
        .coerceIn(0f, 1f)
    val maxDetections =
      ((options?.get("maxDetections") as? Number)?.toInt() ?: DEFAULT_MAX_DETECTIONS)
        .coerceAtLeast(1)
    val outputEncoding =
      (options?.get("outputEncoding") as? String)
        ?.trim()
        ?.lowercase()
        ?.let { encoding ->
          when (encoding) {
            "raw", "decoded", "auto" -> encoding
            else -> "auto"
          }
        } ?: "auto"
    val enableNnapi = (options?.get("enableNnapi") as? Boolean) ?: true

    return PluginConfig(
      modelFileName = modelFileName,
      classNames = classNames,
      classThresholds = classThresholds,
      inputSize = inputSize,
      confThreshold = confThreshold,
      nmsThreshold = nmsThreshold,
      maxDetections = maxDetections,
      outputEncoding = outputEncoding,
      enableNnapi = enableNnapi,
    )
  }

  private fun preprocessImage(
    image: Image,
    sourceWidth: Int,
    sourceHeight: Int,
    inputSize: Int,
  ): PreprocessData {
    val resizeMap = getOrCreateResizeMap(sourceWidth, sourceHeight, inputSize)

    val channelSize = inputSize * inputSize
    val output = FloatArray(3 * channelSize)
    output.fill(114f)

    val yPlane = image.planes[0]
    val uPlane = image.planes[1]
    val vPlane = image.planes[2]

    val yBuffer = yPlane.buffer
    val uBuffer = uPlane.buffer
    val vBuffer = vPlane.buffer
    val yBytes = toByteArray(yBuffer)
    val uBytes = toByteArray(uBuffer)
    val vBytes = toByteArray(vBuffer)

    val yRowStride = yPlane.rowStride
    val yPixelStride = yPlane.pixelStride
    val uRowStride = uPlane.rowStride
    val uPixelStride = uPlane.pixelStride
    val vRowStride = vPlane.rowStride
    val vPixelStride = vPlane.pixelStride

    val xMap = resizeMap.xMap
    val uvXMap = resizeMap.uvXMap
    val yMap = resizeMap.yMap
    val uvYMap = resizeMap.uvYMap
    val resizedWidth = resizeMap.resizedWidth
    val resizedHeight = resizeMap.resizedHeight

    val tightY = yPixelStride == 1
    val tightU = uPixelStride == 1
    val tightV = vPixelStride == 1

    for (y in 0 until resizedHeight) {
      val srcY = yMap[y]
      val uvY = uvYMap[y]
      val yRowBase = srcY * yRowStride
      val uRowBase = uvY * uRowStride
      val vRowBase = uvY * vRowStride
      val dstRowBase = y * inputSize

      for (x in 0 until resizedWidth) {
        val srcX = xMap[x]
        val uvX = uvXMap[x]

        val yIdx = if (tightY) yRowBase + srcX else yRowBase + srcX * yPixelStride
        val uIdx = if (tightU) uRowBase + uvX else uRowBase + uvX * uPixelStride
        val vIdx = if (tightV) vRowBase + uvX else vRowBase + uvX * vPixelStride

        val yValue = yBytes[yIdx].toInt() and 0xFF
        val uValue = uBytes[uIdx].toInt() and 0xFF
        val vValue = vBytes[vIdx].toInt() and 0xFF

        val yTerm = yToC[yValue]
        val r = clampToByte((yTerm + vToR[vValue] + 128) shr 8)
        val g = clampToByte((yTerm + uToG[uValue] + vToG[vValue] + 128) shr 8)
        val b = clampToByte((yTerm + uToB[uValue] + 128) shr 8)

        val dstIdx = dstRowBase + x
        output[dstIdx] = b.toFloat()
        output[channelSize + dstIdx] = g.toFloat()
        output[channelSize * 2 + dstIdx] = r.toFloat()
      }
    }

    return PreprocessData(
      tensor = output,
      ratio = resizeMap.ratio,
    )
  }

  private fun getOrCreateResizeMap(
    sourceWidth: Int,
    sourceHeight: Int,
    inputSize: Int,
  ): ResizeMap {
    val key = "$sourceWidth:$sourceHeight:$inputSize"
    val cached = resizeMapCache[key]
    if (cached != null) {
      return cached
    }
    synchronized(resizeMapCache) {
      val secondCheck = resizeMapCache[key]
      if (secondCheck != null) {
        return secondCheck
      }
      val ratio = min(
        inputSize.toFloat() / sourceWidth.toFloat(),
        inputSize.toFloat() / sourceHeight.toFloat(),
      )
      val resizedWidth = max(1, (sourceWidth * ratio).roundToInt())
      val resizedHeight = max(1, (sourceHeight * ratio).roundToInt())
      val xMap = IntArray(resizedWidth)
      val uvXMap = IntArray(resizedWidth)
      for (x in 0 until resizedWidth) {
        val srcX = min(sourceWidth - 1, floor(x.toFloat() / ratio).toInt())
        xMap[x] = srcX
        uvXMap[x] = srcX / 2
      }
      val yMap = IntArray(resizedHeight)
      val uvYMap = IntArray(resizedHeight)
      for (y in 0 until resizedHeight) {
        val srcY = min(sourceHeight - 1, floor(y.toFloat() / ratio).toInt())
        yMap[y] = srcY
        uvYMap[y] = srcY / 2
      }
      val created = ResizeMap(ratio, resizedWidth, resizedHeight, xMap, uvXMap, yMap, uvYMap)
      resizeMapCache[key] = created
      return created
    }
  }

  private fun toByteArray(buffer: ByteBuffer): ByteArray {
    val duplicate = buffer.duplicate()
    duplicate.rewind()
    val bytes = ByteArray(duplicate.remaining())
    duplicate.get(bytes)
    return bytes
  }

  private fun getOrCreateSession(
    context: Context,
    modelFileName: String,
    enableNnapi: Boolean,
  ): SessionHolder {
    val sessionKey = buildSessionCacheKey(modelFileName, enableNnapi)
    val cached = sessionCache[sessionKey]
    if (cached != null) {
      return cached
    }

    synchronized(sessionCache) {
      val secondCheck = sessionCache[sessionKey]
      if (secondCheck != null) {
        return secondCheck
      }

      val modelPath = ensureModelFile(context, modelFileName)
      val sessionOptions = OrtSession.SessionOptions()
      tryConfigureSessionOptions(sessionOptions)
      val nnapiEnabled = if (enableNnapi) {
        tryEnableNnapi(sessionOptions)
      } else {
        Log.i(TAG, "NNAPI disabled by plugin config for $modelFileName")
        false
      }
      val session = ortEnv.createSession(modelPath, sessionOptions)
      val inputName = session.inputNames.firstOrNull()
        ?: throw IllegalStateException("Model input name is missing.")
      val outputName = session.outputNames.firstOrNull()
        ?: throw IllegalStateException("Model output name is missing.")
      val holder = SessionHolder(session, inputName, outputName)
      sessionCache[sessionKey] = holder
      Log.i(
        TAG,
        "Loaded ONNX model session for $modelFileName (nnapiEnabled=$nnapiEnabled)"
      )
      return holder
    }
  }

  private fun tryConfigureSessionOptions(options: OrtSession.SessionOptions) {
    tryEnableGraphOptimizations(options)
    tryConfigureThreading(options)
  }

  private fun tryEnableGraphOptimizations(options: OrtSession.SessionOptions) {
    try {
      val method =
        options.javaClass.methods.firstOrNull {
          it.name == "setOptimizationLevel" && it.parameterCount == 1
        }
      if (method == null) {
        Log.w(TAG, "Graph optimization API not found in this ORT build.")
        return
      }
      val enumClass = method.parameterTypes[0]
      val allLevel =
        (enumClass.enumConstants as? Array<*>)?.firstOrNull { constant ->
          val name = constant?.toString()?.lowercase() ?: return@firstOrNull false
          name == "all_opt" || name == "all" || name == "ort_enable_all"
        } ?: (enumClass.enumConstants as? Array<*>)?.lastOrNull()
      if (allLevel != null) {
        method.invoke(options, allLevel)
        Log.i(TAG, "Enabled ORT graph optimization level: ${allLevel}")
      }
    } catch (error: Throwable) {
      Log.w(TAG, "Failed to configure ORT graph optimization level.", error)
    }
  }

  private fun tryConfigureThreading(options: OrtSession.SessionOptions) {
    try {
      val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(2)
      val intraThreads = cores.coerceAtMost(4)

      val setIntraOp =
        options.javaClass.methods.firstOrNull {
          it.name == "setIntraOpNumThreads" && it.parameterCount == 1
        }
      val setInterOp =
        options.javaClass.methods.firstOrNull {
          it.name == "setInterOpNumThreads" && it.parameterCount == 1
        }

      setIntraOp?.invoke(options, intraThreads)
      setInterOp?.invoke(options, 1)
      Log.i(TAG, "Configured ORT threads (intra=$intraThreads, inter=1)")
    } catch (error: Throwable) {
      Log.w(TAG, "Failed to configure ORT threading options.", error)
    }
  }

  private fun buildSessionCacheKey(modelFileName: String, enableNnapi: Boolean): String {
    return "$modelFileName|nnapi=$enableNnapi"
  }

  private fun ensureModelFile(context: Context, modelFileName: String): String {
    val normalizedModelPath = if (modelFileName.startsWith("file://")) {
      modelFileName.removePrefix("file://")
    } else {
      modelFileName
    }
    val directFile = File(normalizedModelPath)
    if (directFile.isAbsolute) {
      if (!directFile.exists()) {
        throw IllegalStateException("Model file does not exist: $normalizedModelPath")
      }
      return directFile.absolutePath
    }

    val targetDir = File(context.filesDir, "onnx_models")
    if (!targetDir.exists()) {
      targetDir.mkdirs()
    }
    val targetFile = File(targetDir, modelFileName)
    if (!targetFile.exists()) {
      context.assets.open(modelFileName).use { input ->
        FileOutputStream(targetFile).use { output ->
          input.copyTo(output)
        }
      }
    }
    return targetFile.absolutePath
  }

  private fun tryEnableNnapi(options: OrtSession.SessionOptions): Boolean {
    // Log all available addNnapi overloads for diagnostics.
    val addNnapiMethods = options.javaClass.methods.filter { it.name == "addNnapi" }
    for (method in addNnapiMethods) {
      val params = method.parameterTypes.joinToString(", ") { it.name }
      Log.i(TAG, "Found addNnapi method: addNnapi($params)")
    }

    // NNAPI flag bitmask values (from ORT C API onnxruntime_c_api.h):
    val USE_FP16: Int = 0x001
    val CPU_DISABLED: Int = 0x004
    val flagsBitmask: Int = USE_FP16 or CPU_DISABLED

    // Strategy 1: addNnapi(int) — integer bitmask.
    try {
      val intMethod = addNnapiMethods.firstOrNull {
        it.parameterCount == 1 && it.parameterTypes[0] == Int::class.javaPrimitiveType
      }
      if (intMethod != null) {
        intMethod.invoke(options, flagsBitmask)
        Log.i(TAG, "NNAPI enabled via addNnapi(int) flags=0x${Integer.toHexString(flagsBitmask)}")
        return true
      }
    } catch (error: Throwable) {
      Log.w(TAG, "addNnapi(int) failed.", error)
    }

    // Strategy 2: addNnapi(EnumSet) — discover the enum class from the method signature.
    try {
      val enumSetMethod = addNnapiMethods.firstOrNull {
        it.parameterCount == 1 &&
          java.util.EnumSet::class.java.isAssignableFrom(it.parameterTypes[0])
      }
      if (enumSetMethod != null) {
        val genericParamType = enumSetMethod.genericParameterTypes[0]
        val actualEnumClass: Class<*>? = if (genericParamType is java.lang.reflect.ParameterizedType) {
          val typeArg = genericParamType.actualTypeArguments.firstOrNull()
          if (typeArg is Class<*> && typeArg.isEnum) typeArg else null
        } else {
          null
        }

        if (actualEnumClass != null) {
          Log.i(TAG, "Discovered NNAPI flags enum class: ${actualEnumClass.name}")
          val enumConstants = actualEnumClass.enumConstants as? Array<*>
          Log.i(TAG, "Available NNAPI enum values: ${enumConstants?.map { it.toString() }}")

          val useFp16 = enumConstants?.firstOrNull { it.toString().contains("FP16", ignoreCase = true) }
          val cpuDisabled = enumConstants?.firstOrNull { it.toString().contains("CPU_DISABLED", ignoreCase = true) }

          // Use pure reflection to create EnumSet — Kotlin's Class<Nothing> maps to
          // java.lang.Void at runtime, causing ClassCastException.
          val noneOfMethod = java.util.EnumSet::class.java.getMethod("noneOf", Class::class.java)
          val flags = noneOfMethod.invoke(null, actualEnumClass)
          val addMethod = flags.javaClass.getMethod("add", Object::class.java)
          if (useFp16 != null) addMethod.invoke(flags, useFp16)
          if (cpuDisabled != null) addMethod.invoke(flags, cpuDisabled)

          enumSetMethod.invoke(options, flags)
          Log.i(TAG, "NNAPI enabled via addNnapi(EnumSet) with flags: $flags")
          return true
        } else {
          Log.w(TAG, "Could not extract enum class from addNnapi(EnumSet) signature.")
        }
      }
    } catch (error: Throwable) {
      Log.w(TAG, "addNnapi(EnumSet) discovery failed.", error)
    }

    // Strategy 3: addNnapi() — zero-arg fallback (no FP16).
    try {
      val zeroArgMethod = addNnapiMethods.firstOrNull { it.parameterCount == 0 }
      if (zeroArgMethod == null) {
        Log.w(TAG, "No addNnapi() method found in this ORT build.")
        return false
      }
      zeroArgMethod.invoke(options)
      Log.i(TAG, "NNAPI enabled (zero-arg fallback, no FP16).")
      return true
    } catch (error: Throwable) {
      Log.w(TAG, "NNAPI enable failed entirely.", error)
      return false
    }
  }

  private fun decodeDetections(
    tensor: OnnxTensor,
    frameWidth: Int,
    frameHeight: Int,
    ratio: Float,
    config: PluginConfig,
  ): List<Detection> {
    val rows = extractRows(tensor) ?: return emptyList()
    if (rows.isEmpty()) {
      return emptyList()
    }
    val featuresPerPrediction = rows[0].size
    if (featuresPerPrediction < MIN_FEATURES) {
      return emptyList()
    }

    val decoded = when (config.outputEncoding) {
      "decoded" -> true
      "raw" -> false
      else -> looksDecoded(rows)
    }
    val gridStrides = if (decoded) emptyList() else getGridStrides(config.inputSize)
    if (!decoded && gridStrides.size != rows.size) {
      return emptyList()
    }

    val detections = ArrayList<Detection>(rows.size)
    val numClasses = featuresPerPrediction - 5

    for (index in rows.indices) {
      val row = rows[index]
      var cx = row[0]
      var cy = row[1]
      var w = row[2]
      var h = row[3]
      val objConf = normalizeConfidence(row[4])
      if (objConf < config.confThreshold) {
        continue
      }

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
      if (!bestClassConf.isFinite()) {
        continue
      }

      val score = objConf * bestClassConf
      val className = config.classNames.getOrElse(bestClassId) { "class_$bestClassId" }
      val classThreshold = config.classThresholds[className] ?: config.confThreshold
      if (!score.isFinite() || score < classThreshold) {
        continue
      }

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

    return nonMaxSuppression(detections, config.nmsThreshold).take(config.maxDetections)
  }

  private fun extractRows(tensor: OnnxTensor): List<FloatArray>? {
    return try {
      val info = tensor.info as? TensorInfo
      val shape = info?.shape ?: longArrayOf()
      val value = tensor.value

      if (value is Array<*> && value.isNotEmpty()) {
        val first = value[0]
        if (first is Array<*>) {
          return first.mapNotNull { it as? FloatArray }
        }
        return value.mapNotNull { it as? FloatArray }
      }

      if (value is FloatArray && shape.size >= 2) {
        val features = shape.last().toInt()
        if (features <= 0) {
          return null
        }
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
    } catch (error: Throwable) {
      Log.e(TAG, "Failed to extract tensor rows", error)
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
        if (candidate.classId == current.classId) {
          val iou = calculateIou(current.bbox, candidate.bbox)
          if (iou > iouThreshold) {
            sorted.removeAt(i)
          }
        }
        i -= 1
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
    if (intersection <= 0f) {
      return 0f
    }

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

    if (clampedX2 - clampedX1 < 2f || clampedY2 - clampedY1 < 2f) {
      return null
    }

    return floatArrayOf(clampedX1, clampedY1, clampedX2, clampedY2)
  }

  private fun getGridStrides(inputSize: Int): List<GridStride> {
    val cached = gridStrideCache[inputSize]
    if (cached != null) {
      return cached
    }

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
      if (row.size < 4) {
        continue
      }
      val x = kotlin.math.abs(row[0])
      val y = kotlin.math.abs(row[1])
      val w = kotlin.math.abs(row[2])
      val h = kotlin.math.abs(row[3])
      if (x > threshold || y > threshold || w > threshold || h > threshold) {
        biggerThanCellCount += 1
      }
    }
    return biggerThanCellCount > sampleCount * 0.2f
  }

  private fun normalizeConfidence(value: Float): Float {
    if (!value.isFinite()) {
      return 0f
    }
    if (value in 0f..1f) {
      return value
    }
    return (1f / (1f + exp(-value)))
  }

  private fun clampToByte(value: Int): Int {
    return when {
      value < 0 -> 0
      value > 255 -> 255
      else -> value
    }
  }

  private fun elapsedMs(startNs: Long): Double {
    return (System.nanoTime() - startNs).toDouble() / 1_000_000.0
  }
}
