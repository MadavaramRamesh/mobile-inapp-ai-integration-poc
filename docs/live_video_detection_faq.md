# Live Video Detection FAQ (Android)

This FAQ answers practical questions about the current Live Scan implementation.

Related doc:
- `docs/live_video_detection.md`

## Q1) `runAtTargetFps(NATIVE_TARGET_FPS)` with `12` means what exactly?

Yes, it means we *try* to run detection at most 12 times per second.

Important detail: this is a **cap**, not a guarantee.

Actual detection rate is:
- `min(target_fps, detector_throughput_fps)`

So if detector throughput is slower, actual FPS is lower.

## Q2) Why not set it to 30?

Because our detector pipeline currently cannot complete in ~33ms/frame.

If detection takes ~200-300ms:
- max real detection throughput is roughly 3-5 FPS
- setting target to 30 does not make it faster
- it only increases scheduling pressure, dropped frames, and heat

So `12` is currently a practical cap to avoid extra overload while keeping updates frequent.

## Q3) `runAsync(frame, ...)` and "worklet context" means what?

`runAsync` means: do heavy frame work off the camera callback path so preview remains smooth.

Terminology:
- JS thread: normal React Native UI/business logic thread.
- Worklet context: special runtime used by VisionCamera/worklets for frame processing (separate from JS thread).
- Native plugin: our Kotlin code (`YoloxFrameProcessorPlugin.kt`) called from that worklet.

So flow is:
1. frame arrives,
2. worklet schedules `runAsync`,
3. async worklet invokes native plugin call,
4. native Kotlin does preprocess/inference/postprocess,
5. result comes back to JS via `runOnJS`.

## Q4) Image flow uses no native plugin for detection. Why do we need native code for video?

Because workload shape is different.

Static image:
- one-time pipeline
- a few hundred milliseconds is acceptable

Live video:
- repeated pipeline on many frames per second
- even "small" overhead per frame accumulates quickly
- JS per-frame preprocessing/postprocessing is too expensive and jitter-prone for stable live UX

Native plugin helps by:
- staying close to camera frame buffers,
- reducing JS-side heavy loops,
- avoiding repeated large JS memory churn each frame.

## Q5) Why not use Skia for live preprocess/postprocess like image flow?

Good question. Key point: Skia helps in some image operations, but it does not automatically solve live video detection latency.

For live detection:
- model preprocess/postprocess are not only drawing tasks
- we still need YOLO decode + class scoring + NMS efficiently per frame
- per-frame Skia read/convert paths can still be expensive for continuous video

Also, we previously used Skia frame-processor rendering path and hit compatibility/runtime issues on your setup. Current path is:
- native Kotlin detection
- React overlay drawing

Skia is still useful in this project (especially static image pipeline), but current live path avoids depending on Skia frame rendering to keep compatibility and control.

## Q6) In native plugin steps, can preprocess/postprocess/annotation be done with Skia?

Breakdown:
- Preprocess: technically possible with multiple approaches, but current fastest reliable path here is native YUV -> tensor directly in Kotlin.
- Postprocess (YOLO decode + NMS): this is algorithmic math, not a drawing problem; Skia is not the primary tool for it.
- Annotation:
  - static image annotation can use Skia/JPEG pipeline (already done),
  - live overlay currently uses `BoundingBoxOverlay` (React layer) over camera preview.

So "can" is sometimes yes for parts, but "best fit for current live pipeline" is native plugin + lightweight overlay.

## Q7) `DETECTION_CONSECUTIVE_FRAMES` means what exactly?

This affects **checklist stabilization**, not box drawing.

Current behavior:
- Bounding boxes: shown whenever latest detection result is available.
- Checklist green state: class must be seen across consecutive detection updates before being marked stable.

So no, we are **not waiting 3 frames to draw the box**.  
We are waiting to stabilize checklist state.

## Q8) "Detection is not run on every frame" -> then how many frames are processed?

Current camera stream may be ~30 FPS, but detection attempts are capped by:
- `runAtTargetFps(12)`, and
- `runAsync` single-flight behavior (if previous async detection is still running, next attempt is dropped).

So actual processed detections per second are usually far below raw camera FPS.

## Q9) Timestamp example (important)

Assume camera = 30 FPS, target = 12 FPS.

### Case A: detector takes 250ms

Timeline:
- `t=0ms`: detection starts
- `t=83ms`, `166ms`: new attempts arrive but async detector is busy, so dropped
- `t=250ms`: first result returns; next allowed detection starts

Effective detection rate: ~4 FPS (about every 250ms), not 12 FPS.

### Case B: detector takes 1000ms

Timeline:
- `t=0ms`: detection starts
- `t=83..916ms`: attempts keep arriving, but detector busy, dropped
- `t=1000ms`: result returns

Effective detection rate: ~1 FPS.

This exactly causes "old box appears for a while after camera moved."

## Q10) If one round-trip takes ~1s, what does `12 FPS` target do then?

It only caps scheduling attempts.  
It does **not** force model to finish faster.

With 1s processing time:
- actual useful detection output is ~1 result per second
- stale effect remains visible

## Q11) "Won't Skia help here?" (again, practical answer)

Skia can help some pixel operations and rendering, but your primary bottleneck right now is live end-to-end detection latency.

The biggest levers are:
1. reduce model compute,
2. reduce per-frame preprocessing/postprocessing cost,
3. smooth output with tracking between detections.

Skia alone is not the full fix for this particular lag pattern.

## Q12) Should we optimize code-level first before quantization?

That is a reasonable strategy. Current recommended sequence:

1. Keep optimizing runtime path:
- reduce input size for live (`640 -> 512` or `416`),
- tune thresholds/max detections further,
- tighten native preprocess loops,
- optional ROI strategy for classes of interest.

2. Add box tracking/interpolation:
- improves perceived smoothness immediately even when detection FPS is low.

3. Then quantized live model:
- often the biggest single speed gain on inference stage.

## Q13) What is box tracking/interpolation in one line?

Detector updates boxes at low FPS; tracker predicts box movement between detections so boxes move smoothly instead of freezing then jumping.

## Q14) Can we see exact native stage timings in live mode now?

Yes.

Live Scan now surfaces native stage timings in the overlay:
- `P` = preprocess ms
- `I` = inference ms
- `Po` = postprocess ms
- `T` = total ms

These values are reported by the native Kotlin plugin per processed frame result.
