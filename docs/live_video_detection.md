# Live Video Detection (Android) - Implementation Notes

This document explains the current Live Scan video detection pipeline in detail:
- what runs on JS vs native,
- how frames move through the system,
- why latency/box lag happens,
- what we already optimized,
- and what to optimize next.


## 1) Scope and Current Status

- Platform focus: **Android first**
- Entry point: `Live Scan` button in `ImageSourceCard`
- Behavior:
  - Opens fullscreen camera modal
  - Runs object detection repeatedly on camera frames
  - Draws bounding boxes on top of preview
  - Updates checklist in real-time (with stabilization)
- Current architecture:
  - Native detection plugin in Kotlin (Phase 2 core)
  - JS UI + overlay drawing + checklist logic
  - No video recording/saving; this is live preview only

## 2) File Map (Live Video Path)

Core integration:
- `App.tsx`
- `src/components/ImageSourceCard.tsx`
- `src/components/LiveScannerModal.tsx`
- `src/components/BoundingBoxOverlay.tsx`

Native detection:
- `src/utils/nativeYoloxFrameProcessor.ts`
- `android/app/src/main/java/com/schuecopoc/vision/YoloxFrameProcessorPlugin.kt`
- `android/app/src/main/java/com/schuecopoc/MainApplication.kt`
- `android/app/build.gradle`

Fallback/non-Android path:
- `src/utils/liveScanProcessor.ts` (snapshot-based inference loop)

## 3) End-to-End Flow (Step by Step)

### 3.1 User taps Live Scan

In `App.tsx`:
1. Camera permission is requested (Android permission flow).
2. Previous global results are cleared (`resetInferenceResults()`), so Live Scan behaves like a fresh global camera/gallery upload.
3. `LiveScannerModal` is opened.

### 3.2 LiveScannerModal setup

In `LiveScannerModal.tsx`:
1. Camera device is selected (`useCameraDevice('back')`).
2. Camera format is requested near `1280x720 @ 30 FPS` using `useCameraFormat(...)`.
3. Native detector function is created with:
   - `modelFileName`
   - class names + per-class thresholds
   - `inputSize=640`
   - runtime thresholds (`confThreshold`, `nmsThreshold`, `maxDetections`)
4. Runtime state is reset when modal opens:
   - checklist counters
   - overlay detections
   - latest timestamp tracker
   - last inference metric

### 3.3 Frame processor scheduling

In `LiveScannerModal.tsx` frame processor:
1. `useFrameProcessor(...)` receives every camera frame.
2. `runAtTargetFps(NATIVE_TARGET_FPS, ...)` throttles detection calls.
   - Current target: `12`
3. `runAsync(frame, ...)` executes heavy native detection asynchronously.
   - Camera preview stays smooth
   - Detection runs on async worklet context

### 3.4 Native plugin execution (Kotlin)

In `YoloxFrameProcessorPlugin.kt` (`callback(frame, params)`):
1. Read frame metadata and YUV image planes.
2. Preprocess in native:
   - Resize with letterbox style to model input (`640x640`)
   - YUV -> BGR float tensor
3. Run ONNX Runtime native inference:
   - NNAPI attempted via session options
   - Session/model cached
4. Postprocess in native:
   - Decode YOLOX outputs
   - Class scoring and thresholding
   - NMS
   - Clamp/sanitize boxes
5. Return compact payload to JS:
   - detections `[bbox, score, classId, className]`
   - frame width/height
   - preprocess/inference/postprocess/total timings

### 3.5 JS receives detection result

Back in `LiveScannerModal.tsx`:
1. `runOnJS` callback receives native result.
2. Result is **timestamp-gated**:
   - older frame results are dropped
   - avoids overlay "jumping backward" with stale detections
3. Detections are rotated/mapped to viewport coordinates if needed.
4. Overlay state is updated.
5. A stale timer clears boxes after `DETECTION_STALE_MS` if no fresh result arrives.

### 3.6 Overlay drawing and checklist

1. `BoundingBoxOverlay` renders boxes/labels in React Native view layer (absolute overlay).
2. Checklist update logic uses a consecutive-frame requirement:
   - class must appear in `DETECTION_CONSECUTIVE_FRAMES` before stabilizing as detected
   - reduces flicker from single-frame false positives
3. Stable classes are passed back to `App.tsx`, merged into app-level detected class set.

## 4) Why Boxes Can Lag Behind Camera Motion

Even with native inference, displayed boxes can trail camera motion because:
1. Detection is not run on every frame (intentionally throttled).
2. Each detection still takes real time (preprocess + inference + postprocess).
3. UI update happens after native completion + bridge callback.
4. Overlay shows last valid result until new one arrives.

So if one detection takes ~250-400ms end-to-end, box position can be behind current camera content by roughly that delay.

## 5) Current Optimizations Already Applied

1. Native Kotlin frame processor plugin (moved heavy work out of JS).
2. Async frame processor execution (`runAsync`) for smoother preview.
3. Detection throttling (`runAtTargetFps`) to avoid overloading.
4. Lower camera format target (`720p`) for throughput.
5. Earlier filtering:
   - raised live `confThreshold` for fewer candidates
   - reduced `maxDetections`
   - native early reject on low objectness before class loop
6. Stale result handling:
   - timestamp gating (drop out-of-order/old results)
   - stale overlay timeout to clear old boxes sooner

## 6) Static Image vs Live Video (Important Difference)

Static image flow:
- One image, one pipeline run
- Can spend more time for best quality
- Preprocess and annotation can use Skia/jpg pipeline once

Live video flow:
- Repeated pipeline, continuously
- Must minimize per-frame cost aggressively
- Small latency per stage accumulates into visible lag

This is why behavior that is fine for static images can feel slow for live video.

## 7) Are We Using Skia for Live Video?

Current answer: **No, not for live frame processing**.

Why:
- We previously used Skia frame-processor drawing path, but it required hardware buffer path and caused compatibility/runtime issues on lower API combinations.
- Current live implementation uses:
  - native plugin for detection,
  - React overlay (`BoundingBoxOverlay`) for drawing boxes.

Skia is still used elsewhere in the project (e.g. static image preprocessing/annotation paths), but not in the current live frame-processing loop.

## 8) What "Quantized Live Model" Means

"Quantized model" means converting model weights/activations to lower precision (commonly INT8).

Expected effects:
- Lower inference latency (often significantly)
- Lower memory/bandwidth use
- Potential small accuracy drop (depends on model/data/calibration quality)

Typical live strategy:
1. Keep current model for offline/static quality checks.
2. Add a second **live model variant** (smaller and/or INT8).
3. Use live variant in `LiveScannerModal`, keep existing model for still images if needed.

So yes: quantization is one of the main ways to reduce your current 200-300ms inference time.

## 9) What "Box Tracking / Interpolation" Means

This does not make model inference faster. It improves perceived smoothness.

Concept:
1. Detector runs at lower FPS (e.g. 3-8 updates/sec).
2. Between detections, a lightweight tracker predicts box motion frame-to-frame.
3. UI renders predicted/interpolated boxes every frame.

Result:
- Less "jumping"
- Less frozen old-box feeling
- Better visual continuity when moving camera

Common approaches:
- IoU + velocity smoothing (simple)
- Kalman filter per tracked object
- Optical flow based updates (more complex)

## 10) Remaining Bottlenecks (What Still Matters)

For live video, all these matter:
1. Native preprocess cost (YUV conversion + resize + tensor write)
2. Inference cost (currently dominant in your numbers)
3. Native postprocess cost (decode + NMS)
4. Scheduling/cadence (how often detection is attempted)
5. UI overlay update timing and stale policy

So yes: not only inference, preprocess/postprocess are also part of total live latency.

## 11) Recommended Next Steps (Priority Order)

1. Add a dedicated live model variant:
   - smaller backbone and/or INT8 quantized
   - switch to it only in live scan mode
2. Add lightweight tracking/interpolation in JS:
   - smooth boxes between detector updates
3. Profile native stage timings from plugin payload:
   - track preprocess/inference/postprocess distributions (p50/p90)
4. Tune thresholds and max detections with real device data:
   - lower postprocess overhead while preserving relevant recall

## 12) Quick Reality Check for Target UX

For "smooth enough" live feel, practical detection update targets are roughly:
- Excellent: <= 80ms per detection update
- Usable: 100-150ms
- Choppy: > 200ms (visible lag/box trailing)

Given your observed latency, quantized/smaller live model is the highest-impact next step.

