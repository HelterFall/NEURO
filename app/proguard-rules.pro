# JNI entry points are called by Kotlin declarations; keep their generated names.
-keep class com.neuro.local.NativeBridge { *; }
-keep interface com.neuro.local.NativeTokenListener { *; }
