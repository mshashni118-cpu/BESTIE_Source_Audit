# ==========================================
# BESTIE - ProGuard / R8 Rules
# ==========================================

# Preserve BESTIE AI Chat classes
-keep class com.arm.aichat.** { *; }
-keep class com.arm.aichat.gguf.** { *; }

# Preserve ONNX Runtime classes and JNI methods
-keep class ai.onnxruntime.** { *; }

# Preserve Sherpa-ONNX classes and JNI methods
-keep class com.k2fsa.sherpa.onnx.** { *; }

# Preserve Piper phonemizer classes and JNI methods
-keep class com.csukuangfj.piperphonemize.** { *; }
-keep class com.github.csukuangfj.piper.phonemize.** { *; }

# Preserve native method names
-keepclasseswithmembernames,includedescriptorclasses class * {
    native <methods>;
}

# Preserve line information for debugging
-keepattributes SourceFile,LineNumberTable

# Ignore optional JPEG2000 decoder warning
-dontwarn com.gemalto.jp2.JP2Decoder

# Remove verbose and debug Android logging in optimized builds
-assumenosideeffects class android.util.Log {
    public static int v(...);
    public static int d(...);
}
