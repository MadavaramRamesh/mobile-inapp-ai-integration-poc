# Migration of Static Image Processing to Native Android

## Overview
Historically, our Proof of Concept (POC) utilized a dual-layer strategy for ONNX model inference:
1. **Live Scanning (Video Pass):** Handled by a high-performance native Kotlin `FrameProcessorPlugin` bridging `react-native-vision-camera` to the C++ ONNX Runtime. This allowed for real-time bounding boxes without crossing the JS bridge for every frame.
2. **Static Image Processing (Gallery/Camera Shots):** Handled entirely in JavaScript using the `onnxruntime-react-native` package. This evaluated an image dynamically after resizing it with Skia and running inference in the JS thread.

This document outlines the decision to migrate static image processing to the native layer as well, removing `onnxruntime-react-native` and unifying the inference architecture.

## Why Migrate to Native?

### 1. The RAM/Memory Penalty of Double Loading
The ONNX model being used (`new_combined.onnx`) is a ~35MB INT8 quantized model.
Previously, when the application loaded:
- The JS engine allocated the model in memory via `onnxruntime-react-native` to be ready for static images.
- The Native engine separately allocated the model in a background thread for the `LiveScannerModal` to ensure zero startup latency for video processing.

This meant the model was being loaded twice, consuming nearly 70-80MB of memory just for the model weights, before any intermediate tensors were even allocated.

### 2. The JIT Compilation Initial Delay (Cold-Start)
During the initialization of `onnxruntime-react-native` (especially when falling back to the CPU execution provider, or starting NNAPI for the first time), the ONNX framework performs structural graph optimizations, memory arena allocations, and potentially Just-In-Time compiling of execution layers.

This resulted in a frustrating ~1.5 to 2.0-second UI freeze the first time a user tapped an image, which led to a workaround involving a "Warm-up" inference run on a dummy tensor during `App.tsx` startup.

### 3. Duplicated Post-Processing Logic
We had two complex, separate implementations of Non-Maximum Suppression (NMS), bounding box decoding, grid-stride accumulation, and Confidence interpolation:
- A Kotlin implementation in `YoloxFrameProcessorPlugin.kt`.
- A TypeScript implementation in `src/utils/yoloxPostProcessing.ts`.

Any enhancements or bug fixes in the post-processing layer had to be manually ported and tested in both languages.

## The Solution: A Unified Kotlin Image Processor

The new `YoloxImageProcessorModule` natively implements the React Native module bridge to process static image URIs.

### Advantages
1. **Shared Stateful Model Memory:** 
   The React Native Kotlin module reads from a statically isolated `ConcurrentHashMap` inside `YoloxFrameProcessorPlugin`. The heavy ONNX model is loaded once and shared.
2. **Zero Start-up Cost in JS:**
   We completely eliminated the `useEffect` from `App.tsx` that dealt with parsing, copying bytes to `DocumentDirectoryPath`, and initializing `InferenceSession`. The app mounts faster.
3. **No Skia Dependency for Preprocessing:**
   The Kotlin `YoloxImageProcessorModule` handles EXIF rotation and scaling directly via `BitmapFactory` and `Matrix` math without drawing to canvas. Extracting the RGB bytes directly into a `FloatArray` is incredibly performant and removes the need to execute Javascript code over the UI/JS threading bridge.
4. **Clean Types:**
   The removal of the JS logic reduced TS file clutter.

## Considerations & the iOS Trade-off
Since `onnxruntime-react-native` provides a cross-platform shim, uninstalling it means this architecture is strictly decoupled from iOS for the time being. If iOS capability is required in the future for this POC, a parallel Swift module will need to be written mapping to the `onnxruntime-c-api` for iOS/CoreML. Given the current scope is strictly focused on ensuring pristine Android field testing, this trade-off was overwhelmingly beneficial for stability, thermal performance, and battery life.
