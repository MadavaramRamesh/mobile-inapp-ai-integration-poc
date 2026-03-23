# VisionCamera Flow and Build-Time Notes

This note explains:
- what those `react-native-vision-camera` Gradle logs mean,
- where live video detection flow is implemented,
- where image upload postprocessing/annotation lives (including Skia),
- and why Android builds can take ~16 minutes.

## 1) Meaning of VisionCamera Gradle Logs

You saw:
```text
Configure project :react-native-vision-camera
[VisionCamera] ... node_modules found at ...
[VisionCamera] VisionCamera_enableFrameProcessors is set to true!
[VisionCamera] react-native-worklets-core found, Frame Processors are enabled!
[VisionCamera] VisionCamera_enableCodeScanner is set to false!
```

These are printed by VisionCamera's own Android Gradle file:
- [node_modules/react-native-vision-camera/android/build.gradle]( /home/zadmin/Desktop/schueco-poc/node_modules/react-native-vision-camera/android/build.gradle ):73
- Frame processor flag read at line 79
- worklets check at line 82
- code scanner flag read at line 90

What each means:
1. `node_modules found at ...`
- VisionCamera located project `node_modules` for CMake/native build inputs.

2. `VisionCamera_enableFrameProcessors is set to true`
- Frame processor native pipeline is enabled (needed for live detection plugins).
- If not explicitly set in `gradle.properties`, default is `true` in VisionCamera.

3. `react-native-worklets-core found, Frame Processors are enabled`
- VisionCamera detected `react-native-worklets-core`.
- Without this package, frame processors are force-disabled.

4. `VisionCamera_enableCodeScanner is set to false`
- MLKit barcode/QR scanner feature of VisionCamera is disabled.
- Not required for your current object-detection flow.

## 2) Are We Actually Using VisionCamera?

Yes, directly in live scan:
- [LiveScannerModal.tsx]( /home/zadmin/Desktop/schueco-poc/src/components/LiveScannerModal.tsx ):15-24
- Camera component and frame processor hookup:
  - [LiveScannerModal.tsx]( /home/zadmin/Desktop/schueco-poc/src/components/LiveScannerModal.tsx ):593-644
  - [LiveScannerModal.tsx]( /home/zadmin/Desktop/schueco-poc/src/components/LiveScannerModal.tsx ):775-785

## 3) Live Video Detection Flow (Current Android Path)

1. Camera frame arrives in VisionCamera frame processor.
2. `runAtTargetFps(...)` throttles processing attempts.
3. `runAsync(frame, ...)` runs heavy work off the immediate frame callback.
4. `nativeDetector(frame)` calls native plugin through:
   - [nativeYoloxFrameProcessor.ts]( /home/zadmin/Desktop/schueco-poc/src/utils/nativeYoloxFrameProcessor.ts ):31-49
5. Native plugin runs preprocess/inference/postprocess:
   - [YoloxFrameProcessorPlugin.kt]( /home/zadmin/Desktop/schueco-poc/android/app/src/main/java/com/schuecopoc/vision/YoloxFrameProcessorPlugin.kt ):83-175
6. JS receives detections + stage timings and updates overlay/checklist:
   - [LiveScannerModal.tsx]( /home/zadmin/Desktop/schueco-poc/src/components/LiveScannerModal.tsx ):467-590

## 4) Where Image Upload Postprocessing/Annotation Actually Happens

This is a common confusion: there are different "post" steps.

## 4.1 Model postprocess (YOLO decode + NMS)
- Called in image flow from:
  - [App.tsx]( /home/zadmin/Desktop/schueco-poc/App.tsx ):635-654
- Implementation:
  - [yoloxPostProcessing.ts]( /home/zadmin/Desktop/schueco-poc/src/utils/yoloxPostProcessing.ts ):190 onward

## 4.2 Annotation render (draw boxes on final image)
- Called from:
  - [App.tsx]( /home/zadmin/Desktop/schueco-poc/App.tsx ):716-719
- Entry function:
  - [previewAndAnnotation.ts]( /home/zadmin/Desktop/schueco-poc/src/utils/previewAndAnnotation.ts ):463
- Skia annotation implementation:
  - [previewAndAnnotation.ts]( /home/zadmin/Desktop/schueco-poc/src/utils/previewAndAnnotation.ts ):482-652

## 4.3 Image preprocess with Skia
- Entry:
  - [imagePreprocessing.ts]( /home/zadmin/Desktop/schueco-poc/src/utils/imagePreprocessing.ts ):281-286
- Skia preprocess path:
  - [imagePreprocessing.ts]( /home/zadmin/Desktop/schueco-poc/src/utils/imagePreprocessing.ts ):83-197

So yes, Skia is used in static-image flow for preprocess and annotation.

## 5) Why Android Build Can Take ~16 Minutes

In your current setup, these are the main contributors:

1. Clean builds are expensive
- `./gradlew clean` invalidates incremental caches; native modules rebuild.

2. New Architecture is enabled
- [android/gradle.properties]( /home/zadmin/Desktop/schueco-poc/android/gradle.properties ):35 has `newArchEnabled=true`.
- This adds codegen + more native/C++ build work.

3. Multiple ABI architectures requested globally
- [android/gradle.properties]( /home/zadmin/Desktop/schueco-poc/android/gradle.properties ):30 has:
  - `reactNativeArchitectures=armeabi-v7a,arm64-v8a,x86,x86_64`
- VisionCamera CMake uses that list for `abiFilters`:
  - [node_modules/react-native-vision-camera/android/build.gradle]( /home/zadmin/Desktop/schueco-poc/node_modules/react-native-vision-camera/android/build.gradle ):138
- Even though app `defaultConfig.ndk.abiFilters` is `arm64-v8a`, many native tasks can still spend time on broader architecture setup/compilation paths.

4. Native-heavy dependencies
- VisionCamera + Reanimated + Worklets + Skia + ONNX native pieces all increase native compile/link work.

5. Hermes + high SDK toolchain
- [android/gradle.properties]( /home/zadmin/Desktop/schueco-poc/android/gradle.properties ):39 (`hermesEnabled=true`)
- modern SDK/NDK versions also increase task graph complexity.

## 6) Practical Build-Time Improvements (Local Dev)

1. Avoid `clean` unless needed.
2. For local device-only testing, set:
- `reactNativeArchitectures=arm64-v8a`
3. Optionally enable Gradle parallelism:
- uncomment `org.gradle.parallel=true` in `android/gradle.properties`
4. Keep Gradle daemon warm (don’t kill between runs).
5. Use incremental `npx react-native run-android` without uninstall/clean on every change.

## 7) Quick Summary

- VisionCamera logs are expected and indicate frame processors are correctly enabled.
- Live detection uses VisionCamera frame processors + native Kotlin plugin, not static image pipeline.
- Static image Skia annotation code is in `previewAndAnnotation.ts` (`buildAnnotatedImageFromDetectionsWithSkia`).
- 16-minute builds are mainly from clean + new architecture + native module compilation + broad architecture config.

