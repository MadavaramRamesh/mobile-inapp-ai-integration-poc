# Live Scan Inference Optimization

This document covers the step-by-step optimization of YOLOX object detection inference in the live video scan feature on Android (React Native + native Kotlin frame processor).

**Device tested:** MediaTek Dimensity 7200 (ARM Cortex-A715/A510, Mali-G610 MC4 GPU, MediaTek APU/NPU)

---

## Timeline Summary

| Stage          | Model                                                 | Inference Time | Total Round-Trip | Effective FPS |
| -------------- | ----------------------------------------------------- | -------------- | ---------------- | ------------- |
| Original       | FP32 (`new_combined.onnx`, 35MB)                      | 300–400ms      | ~500ms           | ~2 FPS        |
| Quantized INT8 | INT8 QDQ (`new_combined_no_optimizer_int8.onnx`, 9MB) | **>1000ms** ❌  | >1200ms          | <1 FPS        |
| NNAPI + FP16   | FP32 + NNAPI hardware acceleration                    | **<100ms** ✅   | <150ms           | ~6–7 FPS      |

---

## Stage 1: Original FP32 Model (Baseline)

### Setup
- Model: `new_combined.onnx` (35MB, FP32, YOLOX architecture, 13 classes)
- Runtime: ONNX Runtime Android 1.24.2 via `onnxruntime-react-native`
- Execution Provider: CPU only (NNAPI was called via zero-arg `addNnapi()` but without optimization flags, providing negligible benefit)
- Input: 640×640 preprocessed frames from YUV camera feed

### Performance
- **Preprocessing** (YUV→BGR, letterbox resize): ~50–80ms
- **Inference**: 300–400ms
- **Post-processing** (decode + NMS): ~20–40ms
- **Total round-trip**: ~500ms
- **Effective FPS**: ~2 frames/second

### Bottleneck
The CPU was running all FP32 convolutions without hardware acceleration. The `addNnapi()` zero-arg call technically enabled the NNAPI execution provider, but without the `USE_FP16` flag, NNAPI ran operations in FP32 on its own CPU path — providing no speedup over ORT's own CPU execution provider.

---

## Stage 2: INT8 Quantized Model (Failed Attempt)

### Goal
Reduce inference time by quantizing the FP32 model to INT8, expecting faster computation and smaller model size.

### Quantization Process
Used `onnxruntime.quantization.quantize_static()` with the following configuration:

```python
from onnxruntime.quantization import quantize_static, QuantType, QuantFormat

quantize_static(
    model_input='new_combined.onnx',
    model_output='new_combined_no_optimizer_int8.onnx',
    calibration_data_reader=calibration_data_reader,  # 416×416 calibration images
    quant_format=QuantFormat.QDQ,       # Quantize-Dequantize node format
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    per_channel=False,
)
```

### Result
- Model size reduced from 35MB → 9MB ✅
- **Inference time increased from 300ms → >1000ms** ❌ (3x slower!)

### Why Quantization Made It Slower

#### 1. QDQ Format Overhead on Mobile ARM CPU

The QDQ (Quantize-Dequantize) quantization format inserts explicit `QuantizeLinear` and `DequantizeLinear` nodes throughout the model graph:

```
Input (FP32)
  → QuantizeLinear (FP32 → INT8)     ← extra operation
    → Conv (INT8)
  → DequantizeLinear (INT8 → FP32)   ← extra operation
  → QuantizeLinear (FP32 → INT8)     ← extra operation
    → Conv (INT8)
  → DequantizeLinear (INT8 → FP32)   ← extra operation
  ... (repeated for every layer, 20–30 times)
```

On desktop x86 CPUs (Intel AVX-512 VNNI, AMD ZEN4), these Q/DQ operations are **fused into the kernels** and INT8 SIMD instructions execute 4x faster than FP32. However, the `onnxruntime-android` mobile build does **not** include optimized ARM INT8 GEMM kernels that fuse Q/DQ operations. Each Q/DQ node runs as a separate, unfused operation.

#### 2. NNAPI + QDQ Graph Partitioning

Even though NNAPI was enabled, the QDQ INT8 model caused severe **graph partitioning**:

```
Partition 1: NNAPI (Conv block)       ← runs on NPU
  ↓ copy data NPU → CPU              ← ~5–20ms transfer
Partition 2: CPU (unsupported Q/DQ op)
  ↓ copy data CPU → NPU              ← ~5–20ms transfer
Partition 3: NNAPI (Conv block)       ← runs on NPU
  ... repeated 20–30 times
```

NNAPI couldn't handle all QDQ patterns + YOLOX-specific ops (reshapes, concat, decode), causing the model to be split across 20–30 partitions. Each NPU↔CPU data transfer added ~5–20ms, totaling **200–500ms in transfer overhead alone**.

#### 3. Desktop vs Mobile Comparison

The same quantized model ran at <100ms on a desktop CPU because:
- Desktop x86 CPUs have **AVX-512 VNNI** instructions for native INT8 dot-product operations
- ONNX Runtime's desktop build includes highly optimized INT8 GEMM kernels that fuse Q/DQ operations
- 4x more data fits in SIMD registers (INT8 vs FP32)

The mobile ARM CPU, despite having `SDOT`/`UDOT` instructions (ARMv9), could not leverage them because the ORT mobile build lacks ARM INT8-optimized kernel implementations.

### Conclusion
**INT8 quantization with QDQ format is a server/desktop optimization, not suitable for mobile deployment via ONNX Runtime.** For mobile, NNAPI with FP16 hardware acceleration is the correct approach.

---

## Stage 3: NNAPI with FP16 Hardware Acceleration (Success)

### Strategy
Keep the original FP32 model and let the device's hardware accelerator (MediaTek APU/NPU) convert FP32→FP16 automatically at runtime. No model conversion needed.

### Key Changes

#### 1. Switched Live Scan Back to FP32 Model


Removed the INT8 model override for Android live scan:



#### 2. Enhanced NNAPI Configuration with FP16 Flags


The previous `addNnapi()` zero-arg call enabled NNAPI but without optimization flags. Enhanced `tryEnableNnapi()` to use `NNAPI_FLAG_USE_FP16` and `NNAPI_FLAG_CPU_DISABLED`:

- **`USE_FP16`**: Tells the hardware accelerator (NPU/DSP/GPU) to convert FP32 operations to FP16 internally. FP16 computation is ~2x faster on neural accelerators with negligible accuracy loss for object detection.
- **`CPU_DISABLED`**: Prevents NNAPI from falling back to its own CPU implementation for unsupported ops. Instead, ORT's CPU EP handles them directly, avoiding slow NNAPI↔CPU data transfers.



### Result
- **Inference**: <100ms (down from 300–400ms) — **3–4x improvement**
- **Total round-trip**: <150ms (down from ~500ms)
- **Effective FPS**: ~6–7 frames/second
- **Model**: Same FP32 model, no retraining or conversion needed

### How NNAPI FP16 Works

```
Without NNAPI FP16 (old):
  FP32 model → ORT CPU EP → ARM CPU FP32 math → 300–400ms

With NNAPI FP16 (new):
  FP32 model → NNAPI EP → MediaTek APU (NPU)
                         → auto FP32→FP16 conversion
                         → FP16 hardware acceleration → <100ms
```

The device's NNAPI driver automatically routes operations to the best available accelerator:
1. **MediaTek APU (NPU)** — dedicated neural network accelerator (fastest)
2. **Mali-G610 GPU** — GPU compute (fast)
3. **ARM CPU** — fallback (slowest)

---

## Stage 4: Tracking & UI Smoothness Optimization

With inference down to <100ms and total round trip <150ms , the remaining UX issue was **stale bounding boxes** — old detection boxes lingered at previous positions when the camera moved.


#### Parameter Tuning

| Parameter                     | Value     | Purpose                                 |
| ----------------------------- | --------- | --------------------------------------- |
| `TRACK_TTL_MS`                | 250ms     | Stale boxes expire faster               |
| `TRACK_CLEANUP_INTERVAL_MS`   | 80ms      | More frequent stale track cleanup       |
| `TRACK_MATCH_IOU_THRESHOLD`   | 0.15      | Better track continuity during movement |
| `TRACK_INTERPOLATION_MIN/MAX` | 100–200ms | Animation matches detection cycle       |
| `TRACK_INTERPOLATION_DEFAULT` | 150ms     | Matches actual round-trip time          |
| Overlay animation clamp       | 80–250ms  | Snappier box transitions                |

#### Parameter Explanations

1. **`TRACK_TTL_MS` (Time-To-Live)**
   - **What it does:** Defines the "grace period" for how long a tracked object remains alive on the screen after the object detector stops seeing it. 
   - **Example:** If `TRACK_TTL_MS = 350`, and a person's hand briefly covers a detected object for a split second, the bounding box won't instantly disappear. It will stay in its last known position for up to 350 milliseconds awaiting a new detection.

2. **`TRACK_CLEANUP_INTERVAL_MS`**
   - **What it does:** Dictates how frequently the system checks for "expired" tracks that need to be removed. 
   - **Example:** If `TRACK_CLEANUP_INTERVAL_MS = 80`, a background timer runs every 80 milliseconds. During this check, it permanently deletes any bounding box that hasn't been updated in more than `TRACK_TTL_MS`.

3. **`TRACK_MATCH_IOU_THRESHOLD` (Intersection Over Union)**
   - **What it does:** Measures the percentage of area overlapping between an old box and a new box to confidently know if it is the same object.
   - **Example:** If `TRACK_MATCH_IOU_THRESHOLD = 0.15`, the new detection's rectangle must overlap with the old detection's rectangle by at least 15% to be linked together and smoothly animated. Otherwise, it assumes the old object disappeared and a new one appeared.

4. **`TRACK_INTERPOLATION_MIN` & `MAX_MS`**
   - **What it does:** Sets strict outer boundaries (floor and ceiling) for how fast or slow the bounding box smoothly glides from its old position to its new position.
   - **Example:** If `MIN = 100` and `MAX = 200`: if the camera is extremely fast (50ms detection cycle), the animation is pushed to the minimum limit (100ms) to ensure it looks smooth. If the phone lags (500ms), the animation caps at the maximum (200ms) so the box quickly catches up.

5. **`TRACK_INTERPOLATION_DEFAULT_MS`**
   - **What it does:** The placeholder/baseline animation duration used when the scanner first starts tracking an object, before it calculates the actual average speed between incoming frames.
   - **Example:** If `TRACK_INTERPOLATION_DEFAULT_MS = 150`, the very first time an object is detected and moves, the box takes exactly 150 milliseconds to animate. Shortly after, the dynamic calculator takes over. 

6. **Overlay animation clamp**
   - **What it does:** A mathematical enforcement (`clamp`) that restricts the calculated interpolation time to stay within a specific range (`MIN` and `MAX`), ensuring smooth UI transitions.
   - **Example:** If the dynamic calculator decides the bounding box should take 400ms to interpolate, the clamp function forces it down to 200ms (the `MAX` limit), making the animation snappier rather than lazily sliding across the screen.




---

## Current Architecture Summary

```
Camera Frame (YUV, 1280×720, 30 FPS)
  │
  ├── runAtTargetFps(12)  ← process up to 12 frames/sec
  │     │
  │     └── runAsync(frame)  ← non-blocking, skips if busy
  │           │
  │           ├── Preprocessing (~20–30ms)
  │           │   └── YUV→BGR, letterbox resize to 640×640
  │           │   └── Cached resize maps for zero-allocation
  │           │
  │           ├── ONNX Inference (~60–90ms)
  │           │   └── NNAPI EP with USE_FP16 + CPU_DISABLED
  │           │   └── FP32 model auto-converted to FP16 on NPU
  │           │
  │           └── Post-processing (~10–20ms)
  │               └── YOLOX decode + per-class NMS
  │
  └── JS Thread
        └── Track matching (IOU-based)
        └── Same-class eviction for stale boxes
        └── BoundingBoxOverlay (Reanimated, animated transitions)
```

### Key Files

| File                           | Role                                                                                 |
| ------------------------------ | ------------------------------------------------------------------------------------ |
| `YoloxFrameProcessorPlugin.kt` | Native frame processor: preprocessing, ONNX inference, NNAPI config, post-processing |
| `LiveScannerModal.tsx`         | Frame processor orchestration, track management, detection stability                 |
| `BoundingBoxOverlay.tsx`       | Animated overlay rendering with Reanimated                                           |
| `nativeYoloxFrameProcessor.ts` | JS↔Native bridge for frame processor plugin                                          |

---

## Future Optimization Options

If further speed improvement is needed:

| Option                    | Expected Inference | Effort              | Notes                                          |
| ------------------------- | ------------------ | ------------------- | ---------------------------------------------- |
| **YOLOX-Tiny**            | ~30–50ms           | High (retrain)      | Good accuracy/speed balance, ~15–20 FPS        |
| **YOLOX-Nano**            | ~15–25ms           | High (retrain)      | Fastest, some accuracy loss, ~25–30 FPS        |
| **Input size 416×416**    | ~40–60ms           | Low (config change) | Reduces compute 2.4x, some accuracy loss       |
| **TFLite + GPU delegate** | ~30–70ms           | Medium (convert)    | Alternative to ONNX, better mobile GPU support |

---

*Last updated: March 3, 2026*
