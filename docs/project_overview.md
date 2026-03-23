# Schueco POC: Project Overview & Architecture

## 1. Project Overview and Use Cases
**SchuecoPOC** is a React Native mobile application designed for on-device component detection and workmanship analysis. It utilizes a machine learning object detection model (specifically YOLOX) to identify and localize various physical components in real-time or from static images.

### Key Use Cases
- **Quality Assurance & Verification**: Inspecting physical assemblies (e.g., window or door frames) to ensure all required components are present and correctly installed.
- **Component Identification**: Detecting specific parts such as:
  - Handles
  - Anti-lift out devices
  - Anchor hole caps
  - Centering pieces
  - Mitre Joints
  - Center and Cover seals
  - Drainage & End caps
  - Espags and Locking keeps
- **Offline Inference**: Performing object detection completely on the edge (the mobile device itself) without relying on a cloud backend or internet connection. This ensures data privacy and low-latency operation in environments with poor connectivity.

---

## 2. Why ONNX?
The object detection model is originally trained using **PyTorch** (specifically the YOLOX architecture). However, PyTorch models (`.pth` / `.pt`) are not designed to run natively or efficiently on mobile devices (Android/iOS) out of the box.

We convert the PyTorch model to **ONNX (Open Neural Network Exchange)** format for several critical reasons:
1. **Cross-Platform Compatibility**: ONNX is an open standard that is widely supported across different platforms. The `onnxruntime-react-native` library allows us to load and run this single `.onnx` file natively on both Android and iOS.
2. **Hardware Acceleration**: ONNX Runtime can delegate computation to optimized edge hardware APIs (like Android's NNAPI or iOS's CoreML), ensuring the model runs as fast as possible on the mobile processor/NPU.
3. **Reduced Overhead**: Using the ONNX format combined with tools like `onnx-simplifier` reduces the footprint and computational overhead of the graph compared to a full PyTorch runtime.

---

## 3. How the ONNX Conversion Happens
The conversion is handled by the Python script `export_onnx_fixed.py`. The step-by-step process is as follows:

1. **Load Checkpoint**: The script loads the trained YOLOX PyTorch checkpoint (`best_ckpt.pth`).
2. **Setup Model for Inference**: It toggles the model into evaluation mode (`model.eval()`). It also replaces specific network blocks (like replacing custom `nn.SiLU` with standard `SiLU`) to ensure the ONNX exporter can trace the graph successfully.
3. **Export via `torch.onnx.export`**:
   - A dummy input tensor (e.g., shape `[1, 3, 640, 640]`) is passed to trace the model's execution path.
   - Dynamic axes are configured so the model can handle varying batch sizes flexibly (`dynamic_axes` for inputs and outputs).
   - The model graph is serialized into an `.onnx` file (e.g., `yolox.onnx`).
4. **Graph Simplification**: Using the `onnx-simplifier` package (`onnxsim`), the script aggressively optimizes the exported ONNX model. It performs constant folding, eliminates redundant operations, and simplifies the graph, resulting in faster inference times and a smaller model size.

---

## 4. Application Flow
The React Native application follows a straightforward pipeline for capturing and analyzing images:

1. **Image Capture/Selection**: 
   - The user selects an image from the gallery or takes a photo using the device camera (`react-native-image-picker`).
2. **Preprocessing**: 
   - The image is loaded and resized/padded to match the input dimensions expected by the ONNX model (typically a square like 640x640).
3. **Inference (ONNX Runtime)**: 
   - The preprocessed image tensor is fed into the ONNX Runtime engine.
   - The ONNX model processes the image and outputs raw prediction tensors (bounding boxes, objectness scores, and class probabilities).
4. **Post-Processing (Non-Max Suppression)**: 
   - The raw output from the model is processed by `src/utils/yoloxPostProcessing.ts`.
   - It filters out low-confidence predictions based on predefined thresholds (`CLASS_CONFIDENCE_THRESHOLDS` in `modelConfig.ts`).
   - It applies **Non-Max Suppression (NMS)** to remove overlapping bounding boxes that predict the same object.
5. **Annotation & Display**: 
   - The filtered bounding boxes are mapped back to the original image dimensions.
   - Using drawing libraries (like `@shopify/react-native-skia`), the app draws bounding boxes and labels over the original image.
   - The final annotated preview and the list of detected components are displayed to the user.

---

## 5. Key Libraries
The project leverages several important libraries to achieve on-device ML:

- **`react-native` (0.84.0)**: The core framework for building the cross-platform mobile app.
- **`onnxruntime-react-native`**: The bridge that allows the React Native app to load `.onnx` models and run high-performance inference natively using the ONNX Runtime.
- **`@shopify/react-native-skia`**: A high-performance 2D graphics library used for rendering the image and precisely drawing the bounding box overlays and detection labels.
- **`react-native-image-picker`**: Used to access the native camera and photo gallery.
- **`react-native-fs`**: Handled native file system operations, essential for loading model files or saving processed images.

---

## Appendix: Key Concepts & Terminology Deep Dive

### 1. What are NPU, GPU, NNAPI, and CoreML?
When running Machine Learning models, doing all the math on the main processor (CPU) is slow and drains the battery. Modern smartphones have specialized chips for ML.
*   **GPU (Graphics Processing Unit)**: Originally designed for rendering graphics and games, GPUs are very good at doing many simple math operations at the exact same time (parallel processing). This makes them much faster than CPUs for running ML models. Almost all smartphones have a GPU.
*   **NPU (Neural Processing Unit)**: Also called AI Engine, Tensor Processing Unit (TPU), or Apple Neural Engine (ANE). This is a specialized chip built *specifically* and *only* for running Machine Learning operations (like matrix multiplication). NPUs are incredibly fast and very power-efficient compared to GPUs.
*   **NNAPI (Android Neural Networks API)**: This is Android's built-in system to route Machine Learning tasks to the most efficient hardware available on the Android phone. If the phone has a dedicated NPU, NNAPI sends the work there; if not, it might use the GPU or highly optimized CPU threads.
*   **CoreML**: This is Apple's equivalent framework for iOS. It highly optimizes ML models to run on Apple's specialized hardware, specifically the Apple Neural Engine (ANE) and the iPhone GPU. 
    * *Note: Test across multiple devices — cheap low-end phones. NNAPI behavior is vendor-driver dependent. What works cleanly on Dimensity 7200 may partially fall back to CPU on older/weaker SoCs, so always keep 'cpu' as the last fallback in that array (which you already did correctly).*

#### How do I know if my mobile has a GPU or NPU?
1. **GPU**: Yes, your mobile has a GPU. **Every single modern smartphone** (Android and iOS) has a GPU. It is required to render the operating system's visuals and animations. Common mobile GPUs include Qualcomm Adreno, ARM Mali, and Apple's custom GPUs.
2. **NPU**: This depends on the age and tier of your phone.
   - **iPhones**: Every iPhone from the iPhone 8 / iPhone X onwards (featuring the A11 Bionic chip or newer) has a dedicated NPU (Apple Neural Engine).
   - **Androids**: Most mid-range to flagship Android phones from roughly 2018 onwards have an NPU. 
     - If you have a Google Pixel (Tensor chip), it has an NPU (TPU).
     - If you have a Samsung Galaxy S-series or modern A-series (Exynos or Snapdragon), it has an NPU.
     - You can check your specific phone's specs online (search for your phone model + "processor specs"). Look for terms like "AI Engine," "Hexagon Tensor Accelerator" (Qualcomm Snapdragon), or "NPU."
     - *Note: Even if an Android device lacks an NPU, NNAPI will automatically fall back to using the GPU or CPU, so the app will still work, just potentially slower.*

### 2. If iOS recommends CoreML, why use ONNX?
It is true that Apple's native, recommended format for ML on iOS is the `.mlmodel` (CoreML). Conversely, Android's native format is historically `.tflite` (TensorFlow Lite). 
If we used native formats, we would have to convert our PyTorch model twice (once to CoreML, once to TFLite) and write entirely different code for the Android and iOS apps to load and run them.

**ONNX solves this by acting as a universal translator.**
Instead of using Apple's CoreML engine directly, we use **ONNX Runtime**. The magic of ONNX Runtime is that it has platform-specific "Execution Providers". 
*   On iOS, ONNX Runtime looks at the `.onnx` file and automatically translates the math into **CoreML** instructions under the hood. 
*   On Android, it translates them into **NNAPI** instructions.
This gives us the best of both worlds: We only have to manage a single `.onnx` model file, but we still get the native, hardware-accelerated performance of CoreML on iOS and NNAPI on Android!

#### Why isn't `gpu` listed in the Execution Providers array?
Notice how our code says `executionProviders: ['nnapi', 'coreml', 'cpu']`. It does not explicitly mention the GPU.
This is because `nnapi` and `coreml` act as **smart managers** for all the hardware on your phone.
When ONNX Runtime hands the model to NNAPI, NNAPI checks the device context:
1. Does it have a dedicated NPU? If yes, route math to the NPU.
2. If no NPU, does it have a strong GPU? If yes, **route math to the GPU.**
So by simply passing `nnapi` or `coreml`, you are automatically getting the GPU fallback if the NPU doesn't exist!

#### If NNAPI automatically falls back to CPU when the GPU/NPU fails, why do we explicitly add `'cpu'` to the array?
You are correct that NNAPI *itself* has a CPU fallback. However, the reason we explicitly include `'cpu'` in the ONNX Runtime array is for **Initialization Failures**.

1. **NNAPI Fallback**: If ONNX Runtime successfully connects to Android's NNAPI system, but NNAPI realizes the phone's NPU or GPU cannot run a specific math operation (like a weird activation function), NNAPI will run that specific operation on the CPU.
2. **ONNX Fallback (Why we add `'cpu'`)**: Imagine you install the app on an ancient Android 7 phone. The phone OS is so old that the entire Android NNAPI system **literally does not exist** or crashes immediately when ONNX Runtime tries to talk to it. If we *only* passed `['nnapi']`, ONNX Runtime would throw a fatal error and crash the app because it couldn't attach the provider. 
By providing the array `['nnapi', 'coreml', 'cpu']`, we tell ONNX Runtime: "Try to attach NNAPI. If the Android system rejects the connection entirely, or if we are on an unsupported device, abandon NNAPI and just use your safe internal `cpu` engine." 

#### How can I check if my model is actually using NPU/GPU or just the CPU?
In `App.tsx`, we have explicitly requested hardware acceleration by passing an options object when creating the session:
```javascript
const inferenceSession = await InferenceSession.create(destinationPath, {
  executionProviders: ['nnapi', 'coreml', 'cpu'],
});
```
ONNX Runtime will attempt to load these in order. If `nnapi` (Android) or `coreml` (iOS) fails or is unavailable on the device, it silently falls back to the `cpu`.

To truly verify what hardware is being used under the hood during runtime on a physical device, you can:
1. **Check Inference Times**: If your `inferenceMs` drops significantly (e.g., from 800ms to 250ms) when testing on a flagship device compared to an emulator, hardware acceleration is working.
2. **Android Logcat Filtering**: Plug your phone via USB, open Android Studio Logcat, and filter for `nnapi` or `onnxruntime`. When the model loads, ONNX Runtime will log a warning or info line stating whether the NNAPI Execution Provider was successfully attached or if it fell back to CPU.

#### Why does explicitly adding `['nnapi', 'coreml', 'cpu']` reduce inference time so drastically?
By default, if you don't aggressively specify an Execution Provider, ONNX Runtime defaults to the **CPU provider** to ensure the model runs successfully on 100% of devices out-of-the-box without crashing.

**The Flow Earlier (Default = CPU):**
1. The app loads the image and converts it to a tensor.
2. The app hands the tensor to ONNX Runtime.
3. ONNX Runtime says, "I wasn't told to use any special hardware."
4. It sends all the millions of heavy matrix multiplications directly to the phone's **CPU**.
5. CPUs are designed to do a few complex tasks very quickly in sequence. They are terrible at doing millions of simple math problems simultaneously. The CPU chokes, takes **~500ms** to grind through the math, and the phone gets hot and drains battery.

**The Flow Now (With `executionProviders: ['nnapi', 'coreml', 'cpu']`):**
1. The app loads the image and converts it to a tensor.
2. The app hands the tensor to ONNX Runtime and says, "Please use NNAPI or CoreML."
3. ONNX Runtime uses the **NNAPI Execution Provider** to ask the Android phone: "What is your best ML hardware?"
4. The phone OS replies: "I have a dedicated NPU (Neural Processing Unit) built specifically for this exact type of matrix math."
5. ONNX translates the model into instructions specifically for that NPU.
6. The NPU executes all those millions of simple math operations completely in parallel. It breezes through them in **~250ms** (or even faster on flagship phones), while using a fraction of the power the CPU would have used.

### 3. What is Non-Max Suppression (NMS)? (Detailed Example)
**Non-Max Suppression (NMS)** is a filtering technique used to clean up the messy outputs of object detection models.

Object detection models like YOLOX do not just look at an image and neatly output one box per object. Instead, they evaluate thousands of "grid cells" across the image. If there is a "Handle" in the image, the model might output 10 slightly different bounding boxes around it, all with high confidence. Without NMS, the user would see a messy cluster of overlapping boxes around a single handle.

**How NMS cleans this up:**
1.  **Sort by Confidence**: It takes all the predicted boxes for a specific class (e.g., "Handle") and sorts them from highest confidence to lowest.
2.  **Select the Best**: It selects the box with the absolutely highest confidence (e.g., 95%) and assumes this is the "true" bounding box. It adds this to the final output list.
3.  **Check for Overlap (IoU)**: It looks at the remaining boxes. It calculates how much they overlap with our "true" box. This overlap measurement is called **Intersection over Union (IoU)**.
4.  **Suppress (Delete)**: If a remaining box overlaps with our "true" box by more than a certain threshold (e.g., 45% overlap), NMS assumes this is just a duplicate prediction of the exact same handle, and deletes it. 
5.  **Repeat**: It moves to the next highest-confidence box that wasn't deleted, marks it as a "true" box, and repeats the overlap-and-delete process until all boxes are checked.

**Example Scenario:**
Imagine the model looks at a window and finds a Handle. It makes 3 predictions:
*   **Box A**: 95% confidence (A perfect, tight box around the handle).
*   **Box B**: 88% confidence (A slightly wider box around the handle, shifted to the left).
*   **Box C**: 82% confidence (A box covering the top half of the handle).

Here is how NMS processes them:
*   *Step 1*: We sort them: A (95%), B (88%), C (82%).
*   *Step 2*: We pick **Box A** as the winner and keep it.
*   *Step 3*: We compare Box A with Box B. They overlap by 80%. Because 80% is higher than our strict NMS threshold (e.g., 45%), we realize B is just a redundant duplicate of A. We delete Box B.
*   *Step 4*: We compare Box A with Box C. They overlap by 75%. We delete Box C.
*   *Result*: Instead of drawing 3 messy boxes on the screen, NMS ensures we only draw the single best one: **Box A**.
