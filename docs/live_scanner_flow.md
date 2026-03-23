# Live Video Scan Flow Architecture

This document explains the end-to-end flow of the live video scanning capability in the Schüco POC application. The system uses a hybrid architecture, combining React Native UI components with a high-performance native (Kotlin/C++) frame processor to achieve real-time object detection using the YOLOX model.

---

## 1. High-Level Architecture

The live scan feature relies on [Vision Camera](https://react-native-vision-camera.com/) to capture camera frames. Instead of passing these heavy frames over the React Native bridge to JavaScript, they are intercepted by a **Native Frame Processor Plugin** (`YoloxFrameProcessorPlugin.kt`).

The native plugin performs the heavy lifting (preprocessing, ONNX inference via NNAPI, and post-processing). It only sends a lightweight array of bounding boxes back to the JavaScript thread, which handles UI rendering, tracking animations, and business logic.

### Flow Diagram

```text
Camera (Vision Camera)
       |
       v (Frame: 1280x720 YUV, 30 FPS)
+-------------------------------------------------------------+
| Native Frame Processor (YoloxFrameProcessorPlugin.kt)       |
|                                                             |
|  1. Preprocessing: Resize, Pad, YUV to BGR (FloatArray)     |
|  2. Inference: ONNX Runtime (NNAPI, FP16 Accelerated)       |
|  3. Post-processing: Decode YOLOX output & NMS              |
+-------------------------------------------------------------+
       |
       v (Lightweight Payload: [{bbox, score, classId, className}, ...])
+-------------------------------------------------------------+
| JavaScript Thread (LiveScannerModal.tsx)                    |
|                                                             |
|  1. Coordinate Normalization (Match Screen Viewport)        |
|  2. Object Tracking (IOU matching across frames)            |
|  3. Checklist State Updates (Consecutive frame logic)       |
+-------------------------------------------------------------+
       |
       v (Tracked Overlay Boxes)
+-------------------------------------------------------------+
| UI Thread (BoundingBoxOverlay.tsx)                          |
|                                                             |
|  1. Reanimated smoothly interpolates box positions          |
|  2. Renders labels and confidence scores                    |
+-------------------------------------------------------------+
```

---

## 2. JavaScript Layer: Orchestration & UI

### Component: `LiveScannerModal.tsx`

This component is the entry point for the live scanner. It manages camera permissions, model configuration, and the Vision Camera instance.

#### Frame Processor Setup

It initializes the native detector using a bridge function (`createNativeYoloxDetector`) and attaches it to the `<Camera>` component:

```typescript
// LiveScannerModal.tsx

// 1. Initialize the native detector interface
const nativeDetector = useMemo(() => {
  if (!isAndroidNativePath) return null;
  return createNativeYoloxDetector({
    modelFileName,
    classNames: modelClassKeys,
    classThresholds: modelClassThresholds,
    inputSize: 640,
    confThreshold: 0.05,
    nmsThreshold: 0.45,
    maxDetections: 80,
    outputEncoding: 'auto',
    enableNnapi: true,
  });
}, [/* dependencies */]);

// 2. Attach it to the Vision Camera frame processor
const nativeFrameProcessor = useFrameProcessor(
  frame => {
    'worklet';
    if (!nativeDetector) return;

    // Process maximum 12 frames per second to prevent thermal throttling
    runAtTargetFps(NATIVE_TARGET_FPS, () => {
      'worklet';
      const frameTimestamp = Number(frame.timestamp) || Date.now();
      
      // runAsync prevents the camera queue from blocking if inference is slow
      runAsync(frame, () => {
        'worklet';
        // Execute the Kotlin plugin
        const result = nativeDetector(frame); 
        
        if (!result || result.error) {
           // Handle error
           return;
        }

        // Filter and pass results back to the main JS thread
        const parsedDetections = parseNativeDetectionsWorklet(result).filter(
          detection => detection.score >= 0.05
        );

        // runNativeResultOnJS is a Worklets.createRunOnJS wrapper
        runNativeResultOnJS(
          /* timings */,
          parsedDetections,
          frame.width,
          frame.height,
          frameTimestamp
        );
      });
    });
  },
  [nativeDetector, runNativeResultOnJS]
);
```

### Tracking & Stabilization (`handleNativeResultStatus`)

Once the native plugin returns bounding boxes, the JS thread must map these new boxes to previous boxes (Object Tracking) so the UI doesn't flicker, and the animations are smooth.

1. **IOU Matching**: Calculates the *Intersection Over Union* between old boxes and new boxes. If the overlap is > `TRACK_MATCH_IOU_THRESHOLD` (0.15), it assumes it's the same object moving.
2. **Time-To-Live (TTL)**: If an object isn't detected in the current frame, its box stays on screen for `TRACK_TTL_MS` (250ms) before disappearing. This prevents flickering if the model misses a single frame.
3. **Checklist Stabilization**: An item is only marked "Passed" if it is detected in `DETECTION_CONSECUTIVE_FRAMES` (3) frames in a row.

---

## 3. Native Layer: Heavy Computation

### Component: `YoloxFrameProcessorPlugin.kt`

This is where the actual machine learning happens. It receives the raw `Image` from the camera (typically in YUV_420_888 format).

#### 1. Background Warm-up
Loading an ONNX model takes time. The plugin asynchronously pre-loads the model into memory and configures the NNAPI (Neural Networks API) backend when it is registered.

```kotlin
// YoloxFrameProcessorPlugin.kt

private fun warmUpSessionInBackground() {
  Thread {
    try {
      // Loads model into memory, configures threading, and enables NNAPI
      getOrCreateSession(appContext, config.modelFileName, config.enableNnapi)
    } // ... catch
  }.start()
}
```

#### 2. Preprocessing (CPU)
The model expects a `1 x 3 x 640 x 640` Float32 array in BGR format. The camera provides a 1280x720 YUV image.
Converting and resizing this in Java/Kotlin is extremely CPU intensive.

Optimization techniques used here:
- **Pre-computed Lookup Tables (LUTs)**: Fast integer arrays (`yToC`, `vToR`) replace floating-point math for YUV -> RGB conversion.
- **Cached Resize Maps**: The coordinates for resizing the original image to 640x640 are calculated *once* and cached.
- **Direct ByteBuffer Access**: Avoids copying memory arrays unnecessarily.

```kotlin
private fun preprocessImage(image: Image, /*...*/): PreprocessData {
  // Uses cached coordinate maps
  val resizeMap = getOrCreateResizeMap(sourceWidth, sourceHeight, inputSize)
  val output = FloatArray(3 * channelSize)
  output.fill(114f) // Fill with grey padding (letterboxing)

  // Inner loop processing pixels using LUTs
  for (y in 0 until resizedHeight) {
    for (x in 0 until resizedWidth) {
      // Look up cached source X/Y
      val srcX = xMap[x]
      val uvX = uvXMap[x]
      
      // ... Extract Y, U, V bytes ...

      // Math-free YUV to RGB using Lookup Tables
      val yTerm = yToC[yValue]
      val r = clampToByte((yTerm + vToR[vValue] + 128) shr 8)
      val g = clampToByte((yTerm + uToG[uValue] + vToG[vValue] + 128) shr 8)
      val b = clampToByte((yTerm + uToB[uValue] + 128) shr 8)

      // Write BGR to FloatArray
      output[dstIdx] = b.toFloat()
      output[channelSize + dstIdx] = g.toFloat()
      output[channelSize * 2 + dstIdx] = r.toFloat()
    }
  }
}
```

#### 3. Inference (NNAPI / NPU)
The FloatArray is wrapped in an `OnnxTensor` and passed to the ONNX Runtime session. Because NNAPI is configured with `USE_FP16`, the device's hardware neural accelerator automatically converts the FP32 operations to FP16, executing them significantly faster than the CPU.

```kotlin
val detections = OnnxTensor.createTensor(
    ortEnv,
    FloatBuffer.wrap(preprocessData.tensor),
    inputShape
).use { inputTensor ->
    // This blocks the background thread while the NPU processes the frame (~60-90ms)
    val result = sessionHolder.session.run(
        Collections.singletonMap(sessionHolder.inputName, inputTensor)
    )
    // ...
}
```

#### 4. Post-processing (CPU)
The model outputs a highly complex tensor containing predictions for thousands of predefined "grid" boxes.
The `decodeDetections` function:
1. Applies the Sigmoid function to confidence scores.
2. Filters out boxes below `confThreshold` (0.01 initial filter).
3. Translates the network's grid coordinates back into actual pixel coordinates on the 1280x720 camera frame.
4. Runs **Non-Maximum Suppression (NMS)** to remove duplicate overlapping boxes predicting the same object.

The surviving boxes are mapped to a `List<Map<String, Any>>` and returned across the JSI bridge to React Native.

---

## 4. UI Layer: Reanimated

Bounding boxes are rendered by `BoundingBoxOverlay.tsx`. Because React state updates are too slow for 30fps animation, this component uses **React Native Reanimated**.

When the JS thread resolves tracking (e.g., box A moved from X:10 to X:20), it passes the new coordinates to the overlay. Reanimated runs on the UI thread and automatically interpolates the transition interpolating between X:10 and X:20 over the calculated `interpolationMs` (usually ~100-200ms), making the bounding box appear to glide smoothly over the object even if the JS thread or native inference lags.
