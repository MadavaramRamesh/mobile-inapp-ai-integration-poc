# Live Scanner: Future Optimization Opportunities

This document outlines architectural and code-level optimizations that can be applied to the `LiveScannerModal` and the `YoloxFrameProcessorPlugin` to further improve performance, reduce memory overhead, and increase stability.

## 1. Native Memory Allocation (Garbage Collection Overhead)
The current Kotlin frame processor performs heavy memory allocations on every frame (up to 12 times a second). This triggers frequent JVM Garbage Collection (GC) pauses, which can cause micro-stutters in the live camera preview.

### Over-allocation Source 1: Input Tensor Array
In `preprocessImage`, a new `FloatArray` is allocated for every frame:
```kotlin
val channelSize = inputSize * inputSize
val output = FloatArray(3 * channelSize) // Allocates 1.22M floats (~4.9 MB)
```
**Fix:** Pre-allocate a single `FloatArray` of the required size when the session is initialized, and reuse it across frames. Use `Arrays.fill(output, 114f)` instead of creating a new array.

### Over-allocation Source 2: ByteBuffer Extraction
Extracting YUV planes currently copies bytes into new arrays:
```kotlin
val yBytes = toByteArray(yBuffer) // Allocates new ByteArray
```
**Fix:** Avoid `toByteArray`. Either loop directly over the `ByteBuffer.get(index)` (which can be slightly slower if not careful) or pre-allocate a `ByteArray` matching the frame resolution and use `buffer.get(preAllocatedArray)`.

## 2. JSI / React Native Bridge Serialization
Currently, the native plugin returns a complex nested structure (List of Maps) back to JavaScript:
```kotlin
// Native code
val payloadDetections = ArrayList<Map<String, Any>>(detections.size)
// ... creates a HashMap for every detection, containing ArrayLists for bounding boxes
hashMapOf("detections" to payloadDetections, ...)
```
Constructing HashMaps and ArrayLists in Java to pass over the React Native bridge is highly inefficient. The JSI (JavaScript Interface) has to serialize and deserialize every individual object and primitive, which blocks the JS thread.

**Fix (Flat Buffers / Typed Arrays):**
Flatten the detections into a single primitive `DoubleArray` or `FloatArray`:
```kotlin
// Format: [x1, y1, x2, y2, score, classId, x1, y1...]
val flatDetections = DoubleArray(detections.size * 6)
```
Return `hashMapOf("detections" to flatDetections)`. In `nativeYoloxFrameProcessor.ts`, use a JS `for` loop stepping by 6 to reconstruct exactly the objects needed. This drastically reduces bridge serialization overhead.

## 3. Algorithm Improvement: Non-Maximum Suppression (NMS)
The current CPU-based NMS algorithm in `YoloxFrameProcessorPlugin.kt` uses an `ArrayList` and `removeAt(0)`:
```kotlin
while (sorted.isNotEmpty()) {
  val current = sorted.removeAt(0) // O(N) operation
  // ... loop and sorted.removeAt(i) -> O(N) inside a loop!
}
```
`ArrayList.removeAt` shifts all subsequent elements in memory. Doing this inside a nested loop for 80+ boxes creates unnecessary CPU spikes.

**Fix:** Keep the array intact. Use a `BooleanArray(sorted.size)` called `suppressed`. When checking IOU, set `suppressed[i] = true` instead of calling `removeAt`. Finally, loop through and collect all items where `suppressed[i] == false`.

## 4. UI Thread Tracking Optimization
In `LiveScannerModal.tsx`, the Intersection Over Union (IOU) tracking runs on the JavaScript thread inside `handleNativeResultStatus`. 
While efficient enough for 12 FPS, if the JS thread is busy with business logic or checklist updates, tracking can lag.

**Fix:** Move the IOU tracking logic entirely into the C++ / Kotlin Frame Processor. The native code can assign unique ID strings (`trk_1`, `trk_2`) securely via native algorithms (like SORT/DeepSORT) and only pass the *stable* IDs to JS.

## 5. Model Graph Optimizations
The current ONNX model requires the native CPU to execute the NMS logic and tensor decoding.
**Fix:** Re-export the ONNX model from Python with **End2End YOLOX**. This embeds the NMS node directly into the ONNX computational graph.
- **Benefit:** The NMS step will run automatically on the NNAPI hardware accelerator (APU/GPU) rather than the Android CPU, wiping out the entire `decodeDetections` and `nonMaxSuppression` execution time (saving ~10-20ms).
