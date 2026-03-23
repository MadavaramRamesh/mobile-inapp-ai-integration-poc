# Static Image Inference Pipeline – Performance Analysis

## Observed Timings (baseline, single run)

| Phase                 | Time       |
| --------------------- | ---------- |
| Pre-processing        | 86 ms      |
| Inference             | 61 ms      |
| YOLOX Post-processing | 3 ms       |
| Annotation render     | 136 ms     |
| Overhead              | 76 ms      |
| **Total**             | **362 ms** |

---

## Phase Breakdown & Verification

### 1. Pre-processing (`preprocessMs`) — 86 ms
**Where measured:** `System.nanoTime()` in `YoloxImageProcessorModule.kt`, starts at the top of the try block, stops just before session lookup.

**What happens:**
1. `BitmapFactory.decodeFile()` — JPEG decode from disk to an ARGB Bitmap
2. `ExifInterface` read + optional `Bitmap.createBitmap()` rotation
3. `Bitmap.createScaledBitmap()` — resize to fit inside 640×640 preserving aspect ratio
4. Pixel extraction (`Bitmap.getPixels`) + conversion to a `FloatArray` in **BGR planar** format (channels split: B[0..N], G[N..2N], R[2N..3N])
5. Gray-value (114.0) padding for the empty regions

**Verdict:** ✅ Correctly measured. The 86 ms is dominated by JPEG decode and the pixel-loop copy.

---

### 2. Inference (`inferenceMs`) — 61 ms
**Where measured:** `System.nanoTime()` wraps only `session.run(...)` and `OnnxTensor.createTensor(...)`.

**What happens:**
- A `FloatBuffer`-backed `OnnxTensor` is created (zero-copy wrap of the float array)
- ONNX Runtime runs the YOLOX model (1×3×640×640 → 1×8400×(5+numClasses)) via NNAPI (USE_FP16 + CPU_DISABLED)

**Verdict:** ✅ Correctly measured. 61 ms with NNAPI + FP16 is excellent for a full YOLOX-S/M net on a mid-range phone.

---

### 3. YOLOX Post-processing (`postprocessMs`) — 3 ms
**Where measured:** wraps `decodeDetections()` call only.

**What happens:**
- Grid/stride expansion over 8400 anchor-free candidates
- Sigmoid decode of objectness + class scores
- Confidence threshold filtering
- Non-Maximum Suppression (NMS) by class

**Verdict:** ✅ Correctly measured. 3 ms is expected for a small number of surviving detections.

---

### 4. Annotation render (`annotateMs`) — 136 ms
**Where measured:** `Date.now()` in `App.tsx` wraps `buildAnnotatedImageFromDetections()`.

**What happens (JavaScript, on JS thread):**
- Loads the original image with Skia's `useImage` or JPEG-js fallback
- Draws bounding boxes + class labels on a Skia canvas
- Encodes the result back to JPEG and saves to a temp file via `react-native-fs`

**Verdict:** ✅ Correctly measured. This is the JS/Skia layer, inherently slower than native. 136 ms is expected.

---

### 5. Overhead — 76 ms
**Where measured:** `totalMs - (preprocessMs + inferenceMs + postprocessMs + annotateMs)`.

**What it includes:**
- React Native bridge serialization (results map → JS)
- React state updates (`setProcessedImages`, `setChecklistDetectedClasses`)
- JS scheduler / event loop flush (`setTimeout(0)`)
- `react-native-image-picker` copy from media store to app cache (happens *before* pipeline starts, not included here)

**Verdict:** ✅ Correctly measured as a residual. 76 ms is reasonable for bridge + React re-render.

---

## Optimization Opportunities

### 🟢 Low Effort / High Impact

#### 1. Skip annotation when no detections pass thresholds
Currently the annotated image is built only when `passedDetections.length > 0`, which is already correct. No change needed.

#### 2. Resize before EXIF rotation
Currently: decode → rotate → resize. Rotating a full-res bitmap before shrinking it wastes CPU.
**Fix:** decode → resize → rotate (rotate the smaller bitmap).

#### 3. Use `Bitmap.Config.RGB_565` for decode
`BitmapFactory.decodeFile` defaults to ARGB_8888 (4 bytes/pixel). For pre-processing we discard the alpha channel entirely.
**Fix:** set `BitmapFactory.Options.inPreferredConfig = Bitmap.Config.RGB_565` — halves memory allocation and speeds up `getPixels`.

#### 4. Direct `PixelBuffer` path (avoid the int-pixel loop)
The loop `for y … for x … floatData[dstIdx] = b.toFloat()` allocates a full `IntArray` and iterates every pixel in Kotlin. Consider a `ByteBuffer` backed approach via `copyPixelsToBuffer` + manual byte extraction — avoids the intermediate IntArray allocation.

---

### 🟡 Medium Effort / Medium Impact

#### 5. Move annotation to native (Kotlin + Skia or Canvas)
The 136 ms annotation step runs in JS. Moving it to a native Android `Canvas` draw call and returning a file URI would cut this to ~10–20 ms.

#### 6. Re-use the scaled Bitmap allocation
Every call allocates a new `640×640` bitmap. A pre-allocated pooled bitmap (`BitmapFactory.Options.inBitmap`) can be reused across calls.

#### 7. Parallel pre-processing and session-init check
Currently the pipeline is sequential. If the ONNX session isn't ready yet (cold start), we wait then preprocess. We could preprocess the image first (it doesn't need the session), reducing effective wait time.

---

### 🔴 High Effort / High Impact

#### 8. Replace Skia JS annotation with native `react-native-vision-camera` frame processor
For real-time-feel results, the annotated view could be served entirely from native using Vision Camera's frame processor drawing APIs, bypassing React.

#### 9. Use INT8 quantized model with NNAPI CPU_DISABLED
The current FP16+NNAPI path gives 61 ms. A well-quantized INT8 model on the same device can push inference to 20–40 ms.

#### 10. JPEG decode via `ImageDecoder` (API 28+)
Android's `ImageDecoder` API supports hardware-accelerated JPEG decoding (backed by the ISP). For large images this can be significantly faster than `BitmapFactory`.

---

## Summary Table

| #   | Change                       | Effort  | Phase affected | Est. saving |
| --- | ---------------------------- | ------- | -------------- | ----------- |
| 2   | Resize before rotate         | Low     | Pre-process    | ~5–15 ms    |
| 3   | RGB_565 decode               | Low     | Pre-process    | ~10–20 ms   |
| 4   | Direct ByteBuffer pixel copy | Low–Med | Pre-process    | ~5–10 ms    |
| 5   | Native annotation            | High    | Annotation     | ~100–120 ms |
| 6   | Bitmap pooling               | Med     | Pre-process    | ~5 ms       |
| 9   | INT8 ONNX model              | High    | Inference      | ~20–40 ms   |
| 10  | ImageDecoder API             | Med     | Pre-process    | ~10–30 ms   |

**Realistic best-case** with items 2+3+4: **~300 ms total**  
**With native annotation (item 5)**: **~150–200 ms total**
