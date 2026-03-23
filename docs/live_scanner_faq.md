# Live Video Scanner FAQ & Deep Dive

This document answers common questions regarding the architectural choices, optimizations, and data flow of the real-time Live Video Scanner in the Schüco application.

---

### 1. Why are we using Vision Camera, and what happens if we do not use it?

**Why we use it:**
React Native [Vision Camera](https://react-native-vision-camera.com/) provides extremely low-level access to the device's native camera stream. Crucially, it provides **Frame Processors**, which allow us to inject our own custom C++ or Kotlin code directly into the camera pipeline, catching every single video frame (up to 60 FPS) *before* it gets sent anywhere else.

**What happens if we don't use it:**
Standard camera libraries like `react-native-camera` are meant to take a photo on a button press, not analyze video. 
If we didn't use Vision Camera, we would have to:
1. Run a javascript timer (`setInterval`) that runs 10 times a second.
2. In that timer, tell the camera to `takeSnapshot()`.
3. Save that snapshot image to the phone's physical hard drive.
4. Read that image file back into memory.
5. Send that giant image over the bridge to be analyzed.

This approach is incredibly slow (taking >500ms per frame), destroys the device's battery, overheats the phone, and results in a stuttering 1-2 FPS experience. 

Vision Camera removes all of this overhead. It doesn't take snapshots and it doesn't use `setInterval`. It intercepts the live camera feed straight from the Android camera hardware directly in RAM. Every single time the Android camera lens captures a new frame, Vision Camera's core C++ engine is triggered instantly, up to 30-60 times a second.

**Wait, C++ or Kotlin? And didn't we set a limit of 12 FPS?**
Yes, good catch! 
The physical camera hardware and Vision Camera's core C++ engine *generate* 30 to 60 frames per second. But analyzing every single one of those frames with our ML model would drain the battery and overheat the phone. 

So in our JavaScript (`LiveScannerModal.tsx`), we wrap the frame processor in `runAtTargetFps(12)`. The camera is still providing 30 frames a second, but our JavaScript deliberately ignores 18 of them, and only passes exactly 12 frames a second into our Native Kotlin processor (`YoloxFrameProcessorPlugin.kt`) to scan.

---

### 2. "Instead of passing these heavy frames over the React Native bridge to JavaScript..." Does this mean we process in native code because JS is slow?

**Yes, exactly.**

Let's clear up how standard React Native works vs. Vision Camera.

**The standard React Native way (Bad for video):**
React Native has two completely separate "worlds".
1. **The Native World** (Java/Kotlin, where the physical Android camera hardware lives).
2. **The JS World** (React components, hooks).

To get data from the camera (Native) into your app (JS), it has to cross the "Bridge". You can think of the Bridge like sending a massive email attachment. If you send a giant 720p image from Kotlin to JS 30 times a second, the bridge totally jams up. It's like trying to download a 5MB file 30 times a second on a slow internet connection.

**Our Vision Camera way (The Solution):**
We *never* send the image to JavaScript. We bypass JS completely for the heavy lifting.

1. **You open the camera:** The Android camera hardware starts generating video frames in Native memory (Kotlin/C++).
2. **Vision Camera intercepts it:** *Before* the frame ever gets close to the JS bridge, Vision Camera grabs it in `YoloxFrameProcessorPlugin.kt`.
3. **Kotlin does the math:** All the heavy work—resizing the image, running the ONNX neural network, finding the bounding boxes—happens right there in Kotlin. The image itself *never leaves Kotlin*.
4. **Kotlin texts JS:** The only thing Kotlin sends over the bridge to JS is the final *answer*. It doesn't send the picture; it sends a tiny text list: `[{ "class": "handle", x: 10, y: 20 }]`.

Sending this tiny text list over the bridge takes `< 0.1ms`. JS is perfectly fast enough to receive this text and draw a square on the screen.

**So what about `const result = nativeDetector(frame);`?**
This looks like JS code sending an image to Kotlin, but it's a "magic" function called a **JSI Host Object**. 
`frame` is not an image! `frame` is just a pointer (a memory address, like `0x1A2B3C`) that tells Kotlin: *"Hey, the image you already have in memory over there? Go process it now."* No actual image data crosses the bridge when you call `nativeDetector(frame)`. 

**To summarize your understanding: YES, you are exactly correct!** 
When the video runs, Vision Camera generates frames entirely in native hardware memory. Processing (resizing, ML inference) happens entirely in Native Kotlin code. JS is never involved with the image data. Once Kotlin finishes finding the boxes, *only the final results* (the tiny box coordinates) are sent back to JS/React-Native to draw the squares on the UI.

---

### 3. Why are we filtering (`score >= 0.05`) in JS code instead of Native code?
```typescript
const parsedDetections = parseNativeDetectionsWorklet(result).filter(
  detection => detection.score >= 0.05
);
```

**We actually do both!** 

Inside `LiveScannerModal.tsx`, we pass a native `confThreshold: 0.05` to the `createNativeYoloxDetector` function. The Native Kotlin code *does* filter out all the absolute garbage predictions (like 0.001% confidence) so it doesn't waste CPU cycles converting them.

So why do we filter *again* inside the JS Worklet?
1. **Separation of Concerns:** The Native plugin is designed to be a "dumb" inference engine. It returns what it finds. The JS layer handles the "Business Logic".
2. **Speed:** This filter is running inside a **Worklet**. A Worklet is a special JS function that runs synchronously on a background C++ thread, completely bypassing the main React JS thread. It executes instantly.
3. **Flexibility:** Having this filter exposed at the JS Worklet layer allows us to dynamically change thresholds per-class later on without having to write complex conditions in Kotlin or restart the camera stream.

---

### 4. What does `runNativeResultOnJS` do? Do we have detection results at this moment?

```typescript
runNativeResultOnJS(
  result.preprocessMs ?? null, /* ... */
  parsedDetections, // <--- YES, this contains the bounding boxes!
  width, height, frameTimestamp
);
```

**Do we have results at this moment?** 
Yes! `parsedDetections` is an array of the final, confirmed bounding boxes returned by the ML model.

**What does this method do?**
Because the Frame Processor runs on an isolated background C++ thread (to avoid freezing the UI), you **cannot** call React `useState()` or `setState()` directly from inside it. 

`runNativeResultOnJS` is a special thread-crossing function (created via `Worklets.createRunOnJS`). 

**Does this method just handle the result returned by Kotlin to the React-Native main thread?**
Yes, exactly! 

Because our Kotlin inference and JS Worklet code runs on an isolated background thread (so that your app doesn't freeze or lag while the heavy ML model runs), the final results end up on that background thread. However, React absolutely requires you to be on the "Main Thread" to call `setState()` and update the UI. 

`runNativeResultOnJS` acts as a secure messenger. It takes the lightweight results returned by Kotlin from the background thread and securely hands them over to the React Main Thread. Once there, your `handleNativeResultStatus()` function takes over, calling `setOverlayTracks()` to finally draw the UI boxes on the screen safely.

---

### 5. `const result = nativeDetector(frame);` – Which native method is this calling?

When you call `nativeDetector(frame)` in JS, React Native uses JSI (JavaScript Interface) to directly invoke a C++ bridge, which in turn calls the `callback` function inside our Kotlin plugin:

```kotlin
// Inside YoloxFrameProcessorPlugin.kt
override fun callback(frame: Frame, params: Map<String, Any>?): Any {
    // This is the method triggered by nativeDetector(frame)!
    val image = frame.image 
    // run ML model...
}
```

This bypasses the traditional, slow React Native Bridge serialization.

---

### 6. "The plugin asynchronously pre-loads the model..." Does this happen every time we open the app?

Yes, but only **once per app session**.

When you completely close (kill) the app and open it again, Android loads the app into RAM. When it registers our Frame Processor plugin, the plugin secretly starts a background thread:

```kotlin
Thread {
  getOrCreateSession(appContext, "new_combined.onnx", true)
}.start()
```

Loading a 35MB neural network into the device's NPU (Neural Processing Unit) takes about 1 to 2 seconds. By doing this in the background when the app starts, by the time the user clicks "Live Scanner", the model is already fully loaded globally in RAM, allowing the camera to start instantly. 

If the user closes the Live Scanner modal and opens it again 10 minutes later, it **does not** reload the model. It uses the cached `sessionHolder` kept statically in `YoloxFrameProcessorPlugin.kt`.

---

### 7. What is YUV format? Why is it CPU intensive to handle, and how was it solved?

**What is YUV?**
Cameras do not naturally capture Red-Green-Blue (RGB) pixels. They capture YUV (`YUV_420_888` on Android). 
- **Y (Luma)**: The brightness (a black-and-white picture).
- **U & V (Chroma)**: The color data.
This mimics human eyes (we see contrast better than color) and saves massive amounts of data bandwidth.

**Why is converting it CPU intensive?**
Machine learning models *do* require RGB (or BGR) format. To convert from YUV to RGB, the CPU has to run a complex float-math formula on *every single pixel*:
```
R = Y + 1.140 * V
G = Y - 0.395 * U - 0.581 * V
B = Y + 2.032 * U
```
Doing this floating-point math for 900,000 pixels, 12 times a second, overheats the CPU and takes ~100ms per frame.

**How we solved it: Lookup Tables (LUTs)**

**Yes, your understanding is exactly correct!**
Instead of doing math on the fly, we pre-calculate every possible outcome before the camera even starts.

Imagine you had to answer `139 * 5` over and over, thousands of times a second. Doing the math in your head takes time. But if you just create a cheat sheet (a Lookup Table) where row `139` says `695`, you don't calculate anything; you just look at the cheat sheet.

Since camera color bytes only go from 0 to 255, there are only 256 possible inputs. So Kotlin creates a cheat sheet (`Array(256)`) when the app opens.

```kotlin
// Pre-calculated cheat sheet (done once on app open)
private val uToB = IntArray(256) { 516 * (it - 128) }
```

When the live video is running, the CPU does zero math. It just reads the cheat sheet: `val blue = uToB[uValue]`. This drops processing time from ~100ms to just ~15ms.

---

### 8. Post-Processing Explained: Step-by-Step

The ML model does not output a nice list of `[x, y, w, h]` arrays. It outputs a giant, raw grid of "logits".

**Example Output from Model:**
An array of 8,400 rows. Each row represents a "guess" at a specific grid location on the screen.
Row 0: `[0.1, -0.5, 2.3, 1.1, -2.4, 3.1, -5.0, ...]`

Here is what post-processing does:

#### Step 1: Apply Sigmoid
A Neural Network outputs raw numbers (logits) from $-\infty$ to $+\infty$. 
A confidence score of `-2.4` or `3.1` means nothing to us. The **Sigmoid Math Function** squashes any number into a nice probability curve between `0.0` and `1.0`.
- Sigmoid applying to `3.1` = `0.95` (95% confidence this is a Handle).
- Sigmoid applying to `-2.4` = `0.08` (8% confidence this is an object).

#### Step 2: `confThreshold` Filter
Now we know the object has an `0.08` (8%) confidence. Our absolute minimum threshold is `0.01` (1%).

**Wait, didn't the question say "Because 8% is less than our threshold 1%"?**
*Ah! That was a typo in the original explanation, apologies!* 
8% is GREATER than 1%. So an 8% box WOULD be kept at this native plugin stage. 

What the example *meant* to say was: If the model predicts a completely empty background wall grid cell, its confidence will be something like `0.005` (0.5%). Because `0.5%` is less than `1%`, we immediately discard it. Out of 8,400 grid cells, 8,300 of them are usually just blank walls (less than 1% confidence). Discarding them instantly saves the CPU from doing heavy math on empty space.

#### Step 3: Translate Grid Coordinates
The model doesn't output screen pixels. Its coordinates (`cx: 0.1`, `cy: -0.5`) are relative to its internal 8x8 grid cells. We multiply these raw numbers by the grid padding to derive actual real-world pixel coordinates on the 1280x720 frame (e.g., `X: 300, Y: 450`).

#### Step 4: Non-Maximum Suppression (NMS)
Because neural networks are noisy, moving an object usually triggers 5 surrounding grid cells simultaneously.
**Result:** The model returns 5 overlapping bounding boxes for a single Handle.

NMS is an algorithm that fixes this:
1. It groups overlapping boxes together.
2. It looks at the group and finds the one box with the highest confidence (e.g., 96%).
3. It permanently deletes the other 4 overlapping "duplicate" boxes (Suppression).

#### End Result
After NMS, the chaotic tensor of 8,400 grids is collapsed into a clean list of final predictions, which is mapped into Java native objects and returned across the bridge:

```javascript
[
  { "classId": 5, "className": "Handle", "score": 0.96, "bbox": [10.5, 20.2, 55.0, 80.5] }
]
```
