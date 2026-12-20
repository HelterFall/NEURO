package com.neuro.local

/** Receives incremental UTF-8 token pieces from the native inference thread. */
interface NativeTokenListener {
    fun onToken(token: String, contextUsed: Int, tokensPerSecond: Float)
    fun onContextShift(contextUsed: Int, droppedTurns: Int)
}

/** Thin JNI surface. All model and KV-cache ownership stays in llama.cpp. */
object NativeBridge {
    init {
        System.loadLibrary("neuro_jni")
    }

    /** Takes ownership of [fd] and closes it after llama.cpp has opened the mmap source. */
    external fun loadModelFd(fd: Int, contextSize: Int, threads: Int): String

    external fun generate(
        roles: Array<String>,
        contents: Array<String>,
        systemPrompt: String,
        temperature: Float,
        topP: Float,
        maxTokens: Int,
        callback: NativeTokenListener
    ): String

    external fun stop()
    external fun reset()
    external fun release()
}
