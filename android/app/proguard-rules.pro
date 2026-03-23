# Add project specific ProGuard rules here.

# ─── ONNX Runtime ───────────────────────────────────────────────────────────
# These classes are accessed via JNI from native C++ code so R8 cannot detect
# the usages and will strip them without an explicit keep rule.
-keep class ai.onnxruntime.** { *; }
-keep interface ai.onnxruntime.** { *; }
-keep enum ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# ─── Our native vision module ───────────────────────────────────────────────
-keep class com.schuecopoc.vision.** { *; }
-keepclassmembers class com.schuecopoc.vision.** { *; }

# ─── VisionCamera ───────────────────────────────────────────────────────────
-keep class com.mrousavy.camera.** { *; }
-keep interface com.mrousavy.camera.** { *; }
-keepclassmembers class com.mrousavy.camera.** { *; }
-dontwarn com.mrousavy.camera.**

# ─── react-native-worklets-core ─────────────────────────────────────────────
# The worklet C++ runtime accesses Java classes via JNI; keeping just the
# package is not enough — we need to preserve all members too.
-keep class com.mrousavy.worklets.** { *; }
-keepclassmembers class com.mrousavy.worklets.** { *; }
-dontwarn com.mrousavy.worklets.**

# ─── React Native JSI / Hermes bridge ───────────────────────────────────────
# JSI calls into Java via reflection-like JNI lookups; preserve the bridge.
-keep class com.facebook.jni.** { *; }
-keep class com.facebook.react.bridge.** { *; }
-keepclassmembers class com.facebook.react.bridge.** { *; }
-keep class com.facebook.react.turbomodule.** { *; }
-keep class com.facebook.hermes.** { *; }
-dontwarn com.facebook.**

# ─── General JNI safety ─────────────────────────────────────────────────────
# Keep any class that has native methods – R8 must not rename or remove them.
-keepclasseswithmembernames class * {
    native <methods>;
}

