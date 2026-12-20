package com.neuro.local

import android.app.Application
import android.content.ContentResolver
import android.content.SharedPreferences
import android.database.Cursor
import android.net.Uri
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

internal data class ChatMessage(
    val id: Long,
    val role: String,
    val content: String
)

internal data class AppSettings(
    val systemPrompt: String = "Ты — полезный локальный ИИ-ассистент. Отвечай понятно, точно и по делу.",
    val contextSize: Int = 16_384,
    val temperature: Float = 0.7f,
    val topP: Float = 0.9f,
    val threads: Int = 4
)

internal data class ChatUiState(
    val messages: List<ChatMessage> = emptyList(),
    val input: String = "",
    val settings: AppSettings = AppSettings(),
    val modelName: String? = null,
    val modelLoaded: Boolean = false,
    val modelLoading: Boolean = false,
    val generating: Boolean = false,
    val showSettings: Boolean = false,
    val contextUsed: Int = 0,
    val tokensPerSecond: Float = 0f,
    val status: String = "Выберите GGUF-модель, чтобы начать",
    val error: String? = null,
    // Not persisted: these describe the context currently allocated in native memory.
    val loadedContextSize: Int = 0,
    val loadedThreads: Int = 0
) {
    val settingsRequireReload: Boolean
        get() = modelLoaded && (
            settings.contextSize != loadedContextSize || settings.threads != loadedThreads
        )
}

internal class ChatViewModel(application: Application) : AndroidViewModel(application) {
    private val preferences: SharedPreferences =
        application.getSharedPreferences("neuro_settings", Application.MODE_PRIVATE)
    private val _uiState = MutableStateFlow(ChatUiState(settings = readSettings()))
    val uiState: StateFlow<ChatUiState> = _uiState.asStateFlow()

    private var selectedModelUri: Uri? = preferences.getString(KEY_MODEL_URI, null)?.let(Uri::parse)
    private var generationJob: Job? = null
    private var loadJob: Job? = null
    @Volatile private var requestCounter = 0L

    // Older turns may remain visible in the transcript, but once llama.cpp has
    // shifted them out of the KV cache they must not be reinserted on the next turn.
    @Volatile private var historyStartIndex = 0

    private fun readSettings() = AppSettings(
        systemPrompt = preferences.getString(KEY_SYSTEM_PROMPT, AppSettings().systemPrompt)
            ?: AppSettings().systemPrompt,
        contextSize = preferences.getInt(KEY_CONTEXT, 16_384).coerceIn(4096, 32768),
        temperature = preferences.getFloat(KEY_TEMPERATURE, 0.7f).coerceIn(0f, 2f),
        topP = preferences.getFloat(KEY_TOP_P, 0.9f).coerceIn(0.05f, 1f),
        threads = preferences.getInt(KEY_THREADS, 4).coerceIn(1, 8)
    )

    fun setInput(value: String) = _uiState.update { it.copy(input = value) }

    fun showSettings(show: Boolean) = _uiState.update { it.copy(showSettings = show) }

    fun updateSettings(settings: AppSettings) {
        val safe = settings.copy(
            contextSize = settings.contextSize.coerceIn(4096, 32768),
            temperature = settings.temperature.coerceIn(0f, 2f),
            topP = settings.topP.coerceIn(0.05f, 1f),
            threads = settings.threads.coerceIn(1, 8)
        )
        _uiState.update { it.copy(settings = safe) }
        preferences.edit()
            .putString(KEY_SYSTEM_PROMPT, safe.systemPrompt)
            .putInt(KEY_CONTEXT, safe.contextSize)
            .putFloat(KEY_TEMPERATURE, safe.temperature)
            .putFloat(KEY_TOP_P, safe.topP)
            .putInt(KEY_THREADS, safe.threads)
            .apply()
    }

    fun loadModel(uri: Uri, displayName: String) {
        if (!displayName.endsWith(".gguf", ignoreCase = true)) {
            _uiState.update { it.copy(error = "Выберите файл с расширением .gguf") }
            return
        }
        loadJob?.cancel()
        loadJob = viewModelScope.launch {
            NativeBridge.stop()
            generationJob?.join()
            _uiState.update {
                it.copy(modelLoading = true, error = null, status = "Загрузка модели…")
            }
            try {
                val settings = _uiState.value.settings
                val info = withContext(Dispatchers.IO) {
                    val resolver = getApplication<Application>().contentResolver
                    val descriptor = resolver.openFileDescriptor(uri, "r")
                        ?: error("Не удалось открыть выбранный файл")
                    val fd = descriptor.detachFd()
                    // NativeBridge owns and closes the detached descriptor, including on failure.
                    NativeBridge.loadModelFd(fd, settings.contextSize, settings.threads)
                }
                selectedModelUri = uri
                historyStartIndex = 0
                preferences.edit().putString(KEY_MODEL_URI, uri.toString()).apply()
                _uiState.update {
                    it.copy(
                        modelName = displayName,
                        modelLoaded = true,
                        modelLoading = false,
                        contextUsed = 0,
                        tokensPerSecond = 0f,
                        status = info,
                        error = null,
                        loadedContextSize = settings.contextSize,
                        loadedThreads = settings.threads
                    )
                }
            } catch (cancelled: CancellationException) {
                _uiState.update { it.copy(modelLoading = false) }
                throw cancelled
            } catch (failure: Throwable) {
                _uiState.update {
                    it.copy(modelLoading = false, modelLoaded = false, error = failure.message ?: "Ошибка загрузки модели")
                }
            }
        }
    }

    fun reloadModel() {
        val uri = selectedModelUri ?: return
        val name = _uiState.value.modelName ?: queryDisplayName(getApplication<Application>().contentResolver, uri)
        loadModel(uri, name)
    }

    fun tryRestoreLastModel() {
        val uri = selectedModelUri ?: return
        val name = queryDisplayName(getApplication<Application>().contentResolver, uri)
        // Persistable URI permission can be revoked externally; surface that as a normal load error.
        loadModel(uri, name)
    }

    fun sendMessage() {
        val current = _uiState.value
        val text = current.input.trim()
        if (text.isEmpty() || !current.modelLoaded || current.generating || current.modelLoading) return

        val userMessage = ChatMessage(System.nanoTime(), "user", text)
        val assistantMessage = ChatMessage(System.nanoTime() + 1, "assistant", "")
        val displayedMessages = current.messages + userMessage + assistantMessage
        _uiState.update {
            it.copy(
                messages = displayedMessages,
                input = "",
                generating = true,
                error = null,
                status = "Генерация…",
                tokensPerSecond = 0f
            )
        }

        val requestId = ++requestCounter
        val promptMessages = displayedMessages.drop(historyStartIndex)
            .filter { it.content.isNotEmpty() || it.role == "user" }
            .filter { it.id != assistantMessage.id }
        val roles = promptMessages.map { it.role }.toTypedArray()
        val contents = promptMessages.map { it.content }.toTypedArray()
        val settings = current.settings

        generationJob = viewModelScope.launch {
            try {
                val finalText = withContext(Dispatchers.IO) {
                    NativeBridge.generate(
                        roles = roles,
                        contents = contents,
                        systemPrompt = settings.systemPrompt,
                        temperature = settings.temperature,
                        topP = settings.topP,
                        maxTokens = 1024,
                        callback = object : NativeTokenListener {
                            override fun onToken(token: String, contextUsed: Int, tokensPerSecond: Float) {
                                if (requestId != requestCounter) return
                                _uiState.update { state ->
                                    state.copy(
                                        messages = state.messages.map { message ->
                                            if (message.id == assistantMessage.id) {
                                                message.copy(content = message.content + token)
                                            } else message
                                        },
                                        contextUsed = contextUsed,
                                        tokensPerSecond = tokensPerSecond
                                    )
                                }
                            }

                            override fun onContextShift(contextUsed: Int, droppedTurns: Int) {
                                if (requestId != requestCounter) return
                                historyStartIndex = (historyStartIndex + droppedTurns * 2)
                                    .coerceAtMost(_uiState.value.messages.size)
                                _uiState.update {
                                    it.copy(
                                        contextUsed = contextUsed,
                                        status = "Контекст сдвинут — старые реплики исключены из памяти модели"
                                    )
                                }
                            }
                        }
                    )
                }
                if (requestId == requestCounter) {
                    _uiState.update { state ->
                        state.copy(
                            messages = state.messages.map { message ->
                                if (message.id == assistantMessage.id) message.copy(content = finalText) else message
                            },
                            generating = false,
                            status = if (finalText.isBlank()) "Генерация остановлена" else "Готово",
                            error = null
                        )
                    }
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Throwable) {
                if (requestId == requestCounter) {
                    _uiState.update {
                        it.copy(
                            generating = false,
                            error = failure.message ?: "Ошибка генерации",
                            status = "Ошибка"
                        )
                    }
                }
            } finally {
                if (requestId == requestCounter && _uiState.value.generating) {
                    _uiState.update { it.copy(generating = false) }
                }
            }
        }
    }

    fun stopGeneration() {
        NativeBridge.stop()
        _uiState.update { it.copy(status = "Остановка…") }
    }

    fun newChat() {
        ++requestCounter
        NativeBridge.stop()
        historyStartIndex = 0
        _uiState.update {
            it.copy(
                messages = emptyList(),
                input = "",
                generating = false,
                contextUsed = 0,
                tokensPerSecond = 0f,
                error = null,
                status = if (it.modelLoaded) "Новый чат" else "Выберите GGUF-модель, чтобы начать"
            )
        }
        viewModelScope.launch(Dispatchers.IO) {
            generationJob?.join()
            NativeBridge.reset()
        }
    }

    override fun onCleared() {
        NativeBridge.stop()
        NativeBridge.release()
        super.onCleared()
    }

    companion object {
        private const val KEY_SYSTEM_PROMPT = "system_prompt"
        private const val KEY_CONTEXT = "context_size"
        private const val KEY_TEMPERATURE = "temperature"
        private const val KEY_TOP_P = "top_p"
        private const val KEY_THREADS = "threads"
        private const val KEY_MODEL_URI = "model_uri"
    }
}

internal fun queryDisplayName(resolver: ContentResolver, uri: Uri): String {
    var displayName: String? = null
    var cursor: Cursor? = null
    try {
        cursor = resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
        if (cursor != null && cursor.moveToFirst()) {
            val column = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (column >= 0) displayName = cursor.getString(column)
        }
    } catch (_: Exception) {
        // Some document providers do not expose DISPLAY_NAME; use the URI path below.
    } finally {
        cursor?.close()
    }
    return displayName ?: (uri.lastPathSegment?.substringAfterLast('/') ?: "model.gguf")
}
