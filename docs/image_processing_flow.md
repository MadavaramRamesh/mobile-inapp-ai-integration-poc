# Static Image Processing Flow Architecture

This document explains the end-to-end flow of the **Static Image Processing** capability (e.g., when a user selects an image from their gallery or takes a still photo) in the Schüco application.

Unlike the [Live Scanner Flow](live_scanner_flow.md), which relies heavily on a custom native Kotlin plugin attached directly to the camera hardware, the static image processing flow is orchestrated entirely from the **JavaScript (React Native) thread** using the official `onnxruntime-react-native` package.

---

## 1. High-Level Architecture Comparison

| Feature                | Live Video Scanner                             | Static Image Processing                        |
| ---------------------- | ---------------------------------------------- | ---------------------------------------------- |
| **Primary Engine**     | Native Kotlin (`YoloxFrameProcessorPlugin.kt`) | JavaScript (`onnxruntime-react-native`)        |
| **Input Source**       | Vision Camera YUV 420 Direct Stream            | React Native Image Crop Picker (`file://` URI) |
| **Preprocessing**      | Kotlin (`FloatArray`, Precomputed LUTs)        | JS/Skia (`Float32Array`, Base64 decoding)      |
| **Inference Location** | Native Background Thread                       | Bridged JS -> Native ONNX Runtime              |
| **Postprocessing**     | Native Kotlin CPU NMS                          | Pure JavaScript NMS (`yoloxPostProcessing.ts`) |

### Flow Diagram

```text
User Selects Image (ImagePicker)
       |
       v (File URI)
+-------------------------------------------------------------+
| JavaScript Thread (App.tsx & imagePreprocessing.ts)         |
|                                                             |
|  1. Read File via RNFS as Base64                            |
|  2. Decode & Resize: React Native Skia (or Jpeg-JS fallback)|
|  3. Convert to Float32Array (CHW & BGR layout)              |
+-------------------------------------------------------------+
       |
       v (Float32Array wrapped in a Tensor)
+-------------------------------------------------------------+
| ONNX Runtime React Native (Bridge to Native)                |
|                                                             |
|  1. session.run(feeds)                                      |
|  2. Native Android ONNX executes inference (NNAPI CPU/NPU)  |
|  3. Returns Output Tensor back to JS                        |
+-------------------------------------------------------------+
       |
       v (Float32Array of Raw Logits)
+-------------------------------------------------------------+
| JavaScript Thread (yoloxPostProcessing.ts & App.tsx)        |
|                                                             |
|  1. Apply Sigmoid to confidence scores                      |
|  2. Decode Tensor Grid Coordinates to Image Pixels          |
|  3. JS-based Non-Maximum Suppression (NMS)                  |
|  4. Update React UI State                                   |
+-------------------------------------------------------------+
```

---

## 2. Step-by-Step Breakdown

### Step 1: Image Selection
When the user taps "Upload from Gallery" or "Take Photo", the app uses `react-native-image-crop-picker` to get the image. This returns a temporary local `file://` URI on the device.

`App.tsx` then calls `processImage(params)`, passing in this URI.

### Step 2: Preprocessing (JS & Skia)
Because ONNX models require a highly specific format (`1 x 3 x 640 x 640` Float32 Array in BGR color space), the `file://` image must be heavily modified.

Unlike the Live Scanner where Kotlin handles this natively, here it happens in JavaScript via `src/utils/imagePreprocessing.ts`:
1. **Read File:** Uses `react-native-fs` to load the image into memory as a Base64 string.
2. **Decode and Resize:**
   - **Fast Path:** It uses `@shopify/react-native-skia`, a high-performance 2D graphics engine. Skia instantly decodes the Base64, creates a 640x640 offscreen canvas, draws the image onto it while maintaining the aspect ratio (letterboxing), and paints the empty space with a gray `rgb(114, 114, 114)` padding.
   - **Fallback Path:** If Skia fails, it uses pure JavaScript (`jpeg-js`) to decode the image and bilinearly resizes the pixels.
3. **Array Conversion:** The resulting RGBA pixels are rearranged into the BGR (Blue-Green-Red) and CHW (Channel-Height-Width) format required by YOLOX, outputting a massive `Float32Array`.

### Step 3: Inference (`onnxruntime-react-native`)
The `Float32Array` is wrapped inside an `Ort.Tensor` object.

```typescript
const inputTensor = new Tensor('float32', preprocessed.data, [1, 3, 640, 640]);
const feeds = { [inputName]: inputTensor };

const results = await session.run(feeds);
```

When `session.run()` is called, React Native serializes this tensor and pushes it over the Bridge to the native C++ ONNX Runtime. The native runtime (accelerated by NNAPI, if supported by the device) processes the image and returns a raw Output Tensor array.

### Step 4: Postprocessing (Pure JS)
The output from `session.run()` is a flat `Float32Array` representing thousands of bounding box predictions. This array is passed into `postprocessYOLOX` (inside `src/utils/yoloxPostProcessing.ts`).

Because this executes entirely in JS, doing heavy array loops isn't ideal, but for a single static image, it takes ~50ms (perfectly acceptable, unlike 60fps video where 50ms is too slow).

1. **Confidence Sigmoid:** Squashes raw numbers (logits) into a 0.0-1.0 probability.
2. **Decoding Grids:** YOLOX outputs predictions based on an 8x8, 16x16, or 32x32 grid. This step calculates where those grid indices physically sit on the original high-resolution photo.
3. **JS NMS (Non-Maximum Suppression):** A custom javascript loop goes through all the boxes. If two boxes overlap significantly (IOU > 0.45) and map to the same class (e.g., Handle), it permanently deletes the one with the lower confidence score.

### Step 5: Rendering
The surviving JSON-like array of `Detection` objects is returned to `App.tsx`.
The array is passed to `buildAnnotatedImageFromDetections`, which uses Skia or native tools to permanently draw the bounding box rectangles and text labels onto the image, resulting in the final annotated output displayed on the screen.
