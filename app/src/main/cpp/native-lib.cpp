#include <jni.h>
#include <android/log.h>
#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "llama.h"

#define LOG_TAG "NEURO-llama"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace {
std::mutex g_mutex;
std::atomic<bool> g_stop{false};
llama_model * g_model = nullptr;
llama_context * g_context = nullptr;
llama_batch_ext * g_batch = nullptr;
const llama_vocab * g_vocab = nullptr;
int32_t g_context_size = 0;
int32_t g_threads = 4;
bool g_backend_initialized = false;

struct OwnedFd {
    explicit OwnedFd(int value) : fd(value) {}
    ~OwnedFd() { if (fd >= 0) close(fd); }
    OwnedFd(const OwnedFd &) = delete;
    OwnedFd & operator=(const OwnedFd &) = delete;
    int fd;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

void throwJava(JNIEnv * env, const std::string & message) {
    jclass exceptionClass = env->FindClass("java/lang/IllegalStateException");
    if (exceptionClass != nullptr) {
        env->ThrowNew(exceptionClass, message.c_str());
        env->DeleteLocalRef(exceptionClass);
    }
}

// JNI's GetStringUTFChars uses Modified UTF-8. Convert UTF-16 explicitly so
// emoji and other supplementary characters reach the tokenizer as real UTF-8.
std::string toUtf8(JNIEnv * env, jstring value) {
    if (value == nullptr) return {};
    const jsize length = env->GetStringLength(value);
    const jchar * chars = env->GetStringChars(value, nullptr);
    if (chars == nullptr) throw std::runtime_error("Unable to read Java string");

    std::string result;
    result.reserve(static_cast<size_t>(length) * 3);
    for (jsize i = 0; i < length; ++i) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < length) {
            const uint32_t low = chars[i + 1];
            if (low >= 0xDC00 && low <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                ++i;
            } else {
                cp = 0xFFFD;
            }
        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            cp = 0xFFFD;
        }

        if (cp <= 0x7F) {
            result.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            result.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            result.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            result.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            result.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            result.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            result.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            result.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            result.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            result.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    env->ReleaseStringChars(value, chars);
    return result;
}

jstring fromUtf8(JNIEnv * env, const std::string & value) {
    std::vector<jchar> utf16;
    utf16.reserve(value.size());
    const auto * bytes = reinterpret_cast<const unsigned char *>(value.data());
    size_t i = 0;
    while (i < value.size()) {
        uint32_t cp = bytes[i++];
        if (cp < 0x80) {
            // Single byte.
        } else if ((cp & 0xE0) == 0xC0 && i < value.size()) {
            cp = ((cp & 0x1F) << 6) | (bytes[i++] & 0x3F);
        } else if ((cp & 0xF0) == 0xE0 && i + 1 < value.size()) {
            cp = ((cp & 0x0F) << 12) | ((bytes[i] & 0x3F) << 6) | (bytes[i + 1] & 0x3F);
            i += 2;
        } else if ((cp & 0xF8) == 0xF0 && i + 2 < value.size()) {
            cp = ((cp & 0x07) << 18) | ((bytes[i] & 0x3F) << 12) |
                 ((bytes[i + 1] & 0x3F) << 6) | (bytes[i + 2] & 0x3F);
            i += 3;
        } else {
            cp = 0xFFFD;
        }
        if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) cp = 0xFFFD;
        if (cp <= 0xFFFF) {
            utf16.push_back(static_cast<jchar>(cp));
        } else {
            cp -= 0x10000;
            utf16.push_back(static_cast<jchar>(0xD800 + (cp >> 10)));
            utf16.push_back(static_cast<jchar>(0xDC00 + (cp & 0x3FF)));
        }
    }
    if (utf16.empty()) {
        static const jchar emptyText[] = {0};
        return env->NewString(emptyText, 0);
    }
    return env->NewString(utf16.data(), static_cast<jsize>(utf16.size()));
}

bool shouldAbortInference(void *) {
    return g_stop.load();
}

void releaseLocked() {
    if (g_batch != nullptr) {
        llama_batch_ext_free(g_batch);
        g_batch = nullptr;
    }
    if (g_context != nullptr) {
        llama_free(g_context);
        g_context = nullptr;
    }
    if (g_model != nullptr) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    g_vocab = nullptr;
    g_context_size = 0;
}

std::vector<std::string> readJavaStringArray(JNIEnv * env, jobjectArray array) {
    std::vector<std::string> result;
    if (array == nullptr) return result;
    const jsize size = env->GetArrayLength(array);
    result.reserve(static_cast<size_t>(size));
    for (jsize i = 0; i < size; ++i) {
        auto value = static_cast<jstring>(env->GetObjectArrayElement(array, i));
        result.push_back(toUtf8(env, value));
        if (value != nullptr) env->DeleteLocalRef(value);
    }
    return result;
}

std::string applyTemplate(const std::vector<ChatMessage> & messages, bool addAssistant) {
    if (g_model == nullptr) throw std::runtime_error("Model is not loaded");
    const char * tmpl = llama_model_chat_template(g_model, nullptr);
    if (tmpl == nullptr) {
        throw std::runtime_error("GGUF-файл не содержит встроенный chat_template");
    }

    std::vector<llama_chat_message> raw;
    raw.reserve(messages.size());
    size_t textBytes = 0;
    for (const auto & message : messages) {
        raw.push_back({message.role.c_str(), message.content.c_str()});
        textBytes += message.role.size() + message.content.size();
    }

    // llama_chat_apply_template handles the template families supported by
    // llama.cpp. It is not a full arbitrary Jinja interpreter.
    std::vector<char> buffer(std::max<size_t>(4096, textBytes * 2 + 1024));
    int32_t written = llama_chat_apply_template(
        tmpl, raw.data(), static_cast<int32_t>(raw.size()), addAssistant,
        buffer.data(), static_cast<int32_t>(buffer.size()));
    if (written < 0) {
        throw std::runtime_error("llama.cpp не смог применить chat_template этой модели");
    }
    if (static_cast<size_t>(written) >= buffer.size()) {
        buffer.resize(static_cast<size_t>(written) + 1);
        written = llama_chat_apply_template(
            tmpl, raw.data(), static_cast<int32_t>(raw.size()), addAssistant,
            buffer.data(), static_cast<int32_t>(buffer.size()));
        if (written < 0 || static_cast<size_t>(written) >= buffer.size()) {
            throw std::runtime_error("Не удалось выделить буфер для chat_template");
        }
    }
    return std::string(buffer.data(), static_cast<size_t>(written));
}

std::vector<llama_token> tokenize(const std::string & text) {
    if (text.size() > static_cast<size_t>(INT32_MAX)) {
        throw std::runtime_error("Входной текст слишком большой");
    }
    // A fresh context is built for each turn, so add model BOS and parse the
    // special tokens inserted by the selected template.
    const int32_t required = -llama_tokenize(
        g_vocab, text.c_str(), static_cast<int32_t>(text.size()), nullptr, 0, true, true);
    if (required <= 0) throw std::runtime_error("Не удалось токенизировать prompt");
    std::vector<llama_token> tokens(static_cast<size_t>(required));
    const int32_t actual = llama_tokenize(
        g_vocab, text.c_str(), static_cast<int32_t>(text.size()),
        tokens.data(), required, true, true);
    if (actual < 0) throw std::runtime_error("Не удалось токенизировать prompt");
    tokens.resize(static_cast<size_t>(actual));
    return tokens;
}

void setBatchTokens(
    llama_batch_ext * batch,
    const llama_token * tokens,
    int32_t count,
    llama_pos position,
    bool outputLogits) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (index < 0) throw std::runtime_error("Не удалось добавить токен в batch");
        const llama_pos tokenPosition = position + i;
        llama_batch_ext_set_pos(batch, index, &tokenPosition);
    }
    if (outputLogits) {
        llama_batch_ext_set_output_logits(batch, count - 1, true);
    }
}

size_t completeUtf8Prefix(const std::string & bytes) {
    size_t i = 0;
    while (i < bytes.size()) {
        const unsigned char lead = static_cast<unsigned char>(bytes[i]);
        size_t length = 1;
        if ((lead & 0xE0) == 0xC0) length = 2;
        else if ((lead & 0xF0) == 0xE0) length = 3;
        else if ((lead & 0xF8) == 0xF0) length = 4;
        if (i + length > bytes.size()) break;
        bool valid = true;
        for (size_t j = 1; j < length; ++j) {
            if ((static_cast<unsigned char>(bytes[i + j]) & 0xC0) != 0x80) {
                valid = false;
                break;
            }
        }
        i += valid ? length : 1;
    }
    return i;
}

void callOnToken(JNIEnv * env, jobject listener, const std::string & token,
                 int32_t contextUsed, float tokensPerSecond) {
    if (listener == nullptr) return;
    jclass cls = env->GetObjectClass(listener);
    if (cls == nullptr) return;
    jmethodID method = env->GetMethodID(cls, "onToken", "(Ljava/lang/String;IF)V");
    if (method != nullptr) {
        jstring jToken = fromUtf8(env, token);
        env->CallVoidMethod(listener, method, jToken, static_cast<jint>(contextUsed),
                            static_cast<jfloat>(tokensPerSecond));
        if (jToken != nullptr) env->DeleteLocalRef(jToken);
    }
    if (env->ExceptionCheck()) env->ExceptionClear();
    env->DeleteLocalRef(cls);
}

void callOnContextShift(JNIEnv * env, jobject listener, int32_t contextUsed, int32_t droppedTurns) {
    if (listener == nullptr) return;
    jclass cls = env->GetObjectClass(listener);
    if (cls == nullptr) return;
    jmethodID method = env->GetMethodID(cls, "onContextShift", "(II)V");
    if (method != nullptr) {
        env->CallVoidMethod(listener, method, static_cast<jint>(contextUsed),
                            static_cast<jint>(droppedTurns));
    }
    if (env->ExceptionCheck()) env->ExceptionClear();
    env->DeleteLocalRef(cls);
}

void shiftContext(int32_t & currentPosition, int32_t systemKeep) {
    llama_memory_t memory = llama_get_memory(g_context);
    if (memory == nullptr || !llama_memory_can_shift(memory)) {
        throw std::runtime_error("Эта архитектура модели не поддерживает сдвиг KV-кэша");
    }
    const int32_t removable = currentPosition - systemKeep;
    const int32_t discard = removable / 2;
    if (discard <= 0) {
        throw std::runtime_error("Недостаточно места для безопасного сдвига контекста");
    }
    if (!llama_memory_seq_rm(memory, 0, systemKeep, systemKeep + discard)) {
        throw std::runtime_error("llama.cpp не смог удалить старую часть KV-кэша");
    }
    llama_memory_seq_add(memory, 0, systemKeep + discard, currentPosition, -discard);
    currentPosition -= discard;
}
} // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *, void *) {
    llama_backend_init();
    g_backend_initialized = true;
    return JNI_VERSION_1_6;
}

extern "C" JNIEXPORT void JNICALL JNI_OnUnload(JavaVM *, void *) {
    std::lock_guard<std::mutex> guard(g_mutex);
    releaseLocked();
    if (g_backend_initialized) {
        llama_backend_free();
        g_backend_initialized = false;
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_neuro_local_NativeBridge_loadModelFd(
    JNIEnv * env, jobject, jint fileDescriptor, jint contextSize, jint threads) {
    if (fileDescriptor < 0) {
        throwJava(env, "Не удалось открыть выбранный GGUF-файл");
        return nullptr;
    }

    OwnedFd ownedFd(fileDescriptor);
    std::lock_guard<std::mutex> guard(g_mutex);
    g_stop.store(true);
    releaseLocked();

    if (lseek(fileDescriptor, 0, SEEK_SET) < 0) {
        throwJava(env, "Источник файла не поддерживает seek/mmap. Скопируйте GGUF в локальную память телефона и выберите его снова.");
        return nullptr;
    }

    char procPath[64];
    std::snprintf(procPath, sizeof(procPath), "/proc/self/fd/%d", fileDescriptor);

    llama_model_params modelParams = llama_model_default_params();
    modelParams.n_gpu_layers = 0;
    modelParams.load_mode = LLAMA_LOAD_MODE_MMAP;
    g_model = llama_model_load_from_file(procPath, modelParams);
    if (g_model == nullptr) {
        throwJava(env, "llama.cpp не смог загрузить GGUF. Проверьте целостность файла и наличие свободной памяти.");
        return nullptr;
    }

    g_context_size = std::clamp(contextSize, 4096, 32768);
    g_threads = std::clamp(threads, 1, 8);
    llama_context_params contextParams = llama_context_default_params();
    contextParams.n_ctx = static_cast<uint32_t>(g_context_size);
    contextParams.n_batch = static_cast<uint32_t>(std::min(g_context_size, 512));
    contextParams.n_ubatch = static_cast<uint32_t>(std::min(g_context_size, 256));
    contextParams.n_threads = g_threads;
    contextParams.n_threads_batch = g_threads;
    contextParams.type_k = GGML_TYPE_Q8_0;
    contextParams.type_v = GGML_TYPE_Q8_0;
    contextParams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    contextParams.abort_callback = shouldAbortInference;
    contextParams.abort_callback_data = nullptr;

    g_context = llama_init_from_model(g_model, contextParams);
    if (g_context == nullptr) {
        releaseLocked();
        throwJava(env, "Не удалось создать контекст. Уменьшите n_ctx или выберите более компактную модель.");
        return nullptr;
    }
    g_vocab = llama_model_get_vocab(g_model);
    g_batch = llama_batch_ext_init(g_context);
    if (g_batch == nullptr || g_vocab == nullptr) {
        releaseLocked();
        throwJava(env, "llama.cpp не смог выделить batch/vocabulary");
        return nullptr;
    }
    g_stop.store(false);
    LOGI("Loaded model: ctx=%d threads=%d mmap=on kv=Q8_0 flash_attn=AUTO",
         g_context_size, g_threads);
    return fromUtf8(env, "Модель загружена; mmap включён, KV cache Q8_0");
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_neuro_local_NativeBridge_generate(
    JNIEnv * env, jobject,
    jobjectArray rolesArray,
    jobjectArray contentsArray,
    jstring systemPromptValue,
    jfloat temperature,
    jfloat topP,
    jint maxTokens,
    jobject listener) {
    std::unique_lock<std::mutex> guard(g_mutex);
    if (g_model == nullptr || g_context == nullptr || g_batch == nullptr || g_vocab == nullptr) {
        throwJava(env, "Сначала выберите и загрузите GGUF-модель");
        return nullptr;
    }

    g_stop.store(false);
    try {
        const std::vector<std::string> roles = readJavaStringArray(env, rolesArray);
        const std::vector<std::string> contents = readJavaStringArray(env, contentsArray);
        if (roles.size() != contents.size()) {
            throw std::runtime_error("Некорректная история чата");
        }
        const std::string systemPrompt = toUtf8(env, systemPromptValue);
        std::vector<ChatMessage> history;
        history.reserve(roles.size());
        for (size_t i = 0; i < roles.size(); ++i) {
            if (roles[i] != "user" && roles[i] != "assistant") continue;
            history.push_back({roles[i], contents[i]});
        }

        llama_memory_clear(llama_get_memory(g_context), true);

        std::vector<ChatMessage> templateMessages;
        if (!systemPrompt.empty()) templateMessages.push_back({"system", systemPrompt});
        templateMessages.insert(templateMessages.end(), history.begin(), history.end());
        std::string formattedPrompt = applyTemplate(templateMessages, true);
        std::vector<llama_token> promptTokens = tokenize(formattedPrompt);

        const int32_t outputLimit = std::clamp(maxTokens, 1, 2048);
        // Reserve only half of the requested generation budget: long completions
        // then exercise the KV shifter instead of making it dead code.
        const int32_t reserveTokens = std::min<int32_t>(
            std::max<int32_t>(1, outputLimit / 2), std::max<int32_t>(256, g_context_size / 8));
        const int32_t promptLimit = g_context_size - reserveTokens;
        int32_t droppedTurns = 0;
        while (static_cast<int32_t>(promptTokens.size()) > promptLimit) {
            auto firstUser = std::find_if(history.begin(), history.end(), [](const ChatMessage & m) {
                return m.role == "user";
            });
            if (firstUser == history.end()) {
                throw std::runtime_error("System prompt или последнее сообщение не помещается в выбранный контекст");
            }
            const size_t index = static_cast<size_t>(std::distance(history.begin(), firstUser));
            history.erase(history.begin() + static_cast<std::ptrdiff_t>(index));
            if (index < history.size() && history[index].role == "assistant") {
                history.erase(history.begin() + static_cast<std::ptrdiff_t>(index));
            }
            ++droppedTurns;
            templateMessages.clear();
            if (!systemPrompt.empty()) templateMessages.push_back({"system", systemPrompt});
            templateMessages.insert(templateMessages.end(), history.begin(), history.end());
            formattedPrompt = applyTemplate(templateMessages, true);
            promptTokens = tokenize(formattedPrompt);
        }
        if (droppedTurns > 0) {
            callOnContextShift(env, listener, static_cast<int32_t>(promptTokens.size()), droppedTurns);
        }

        // Find the actual token prefix occupied by the system prompt. The KV
        // shifter never removes tokens before this boundary.
        int32_t systemKeep = 0;
        if (!systemPrompt.empty()) {
            std::vector<ChatMessage> onlySystem{{"system", systemPrompt}};
            const auto systemTokens = tokenize(applyTemplate(onlySystem, false));
            const size_t compareLength = std::min(systemTokens.size(), promptTokens.size());
            while (static_cast<size_t>(systemKeep) < compareLength &&
                   systemTokens[static_cast<size_t>(systemKeep)] == promptTokens[static_cast<size_t>(systemKeep)]) {
                ++systemKeep;
            }
        }

        int32_t currentPosition = 0;
        const int32_t batchLimit = std::min<int32_t>(g_context_size, 512);
        size_t promptOffset = 0;
        while (promptOffset < promptTokens.size()) {
            const int32_t chunk = static_cast<int32_t>(std::min<size_t>(
                static_cast<size_t>(batchLimit), promptTokens.size() - promptOffset));
            const bool finalPromptChunk = promptOffset + static_cast<size_t>(chunk) == promptTokens.size();
            setBatchTokens(g_batch, promptTokens.data() + promptOffset, chunk,
                           currentPosition, finalPromptChunk);
            const int32_t decodeResult = llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, g_batch);
            if (decodeResult != 0) {
                if (g_stop.load()) return fromUtf8(env, "");
                throw std::runtime_error("llama.cpp вернул ошибку при обработке prompt");
            }
            currentPosition += chunk;
            promptOffset += static_cast<size_t>(chunk);
        }
        callOnToken(env, listener, "", currentPosition, 0.0f);

        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
            llama_sampler_chain_init(llama_sampler_chain_default_params()), &llama_sampler_free);
        if (sampler == nullptr) throw std::runtime_error("Не удалось создать sampler");
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(40));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(std::clamp(topP, 0.05f, 1.0f), 1));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(std::clamp(temperature, 0.0f, 2.0f)));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

        std::string response;
        std::string pendingUtf8;
        int32_t generated = 0;
        const int64_t startUs = llama_time_us();
        while (generated < outputLimit && !g_stop.load()) {
            const llama_token token = llama_sampler_sample(sampler.get(), g_context, -1);
            if (llama_vocab_is_eog(g_vocab, token)) break;

            std::vector<char> pieceBuffer(256);
            int32_t pieceLength = llama_token_to_piece(
                g_vocab, token, pieceBuffer.data(), static_cast<int32_t>(pieceBuffer.size()), 0, true);
            if (pieceLength < 0) {
                pieceBuffer.resize(static_cast<size_t>(-pieceLength));
                pieceLength = llama_token_to_piece(
                    g_vocab, token, pieceBuffer.data(), static_cast<int32_t>(pieceBuffer.size()), 0, true);
            }
            if (pieceLength < 0) throw std::runtime_error("Не удалось декодировать токен в текст");
            const std::string piece(pieceBuffer.data(), static_cast<size_t>(pieceLength));
            response += piece;
            pendingUtf8 += piece;
            ++generated;
            const float elapsedSeconds = std::max<float>(
                0.001f, static_cast<float>(llama_time_us() - startUs) / 1000000.0f);
            const float tokensPerSecond = static_cast<float>(generated) / elapsedSeconds;
            const size_t safeBytes = completeUtf8Prefix(pendingUtf8);
            if (safeBytes > 0) {
                callOnToken(env, listener, pendingUtf8.substr(0, safeBytes), currentPosition, tokensPerSecond);
                pendingUtf8.erase(0, safeBytes);
            }

            if (g_stop.load()) break;
            if (currentPosition >= g_context_size) {
                const int32_t beforeShift = currentPosition;
                shiftContext(currentPosition, systemKeep);
                LOGI("Context shifted %d -> %d; system prefix=%d",
                     beforeShift, currentPosition, systemKeep);
                callOnContextShift(env, listener, currentPosition, 1);
            }

            setBatchTokens(g_batch, &token, 1, currentPosition, true);
            const int32_t decodeResult = llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, g_batch);
            if (decodeResult != 0) {
                if (g_stop.load()) break;
                throw std::runtime_error("llama.cpp вернул ошибку при генерации");
            }
            ++currentPosition;
        }
        if (!pendingUtf8.empty()) {
            const float elapsedSeconds = std::max<float>(
                0.001f, static_cast<float>(llama_time_us() - startUs) / 1000000.0f);
            callOnToken(env, listener, pendingUtf8, currentPosition,
                        static_cast<float>(generated) / elapsedSeconds);
        }
        return fromUtf8(env, response);
    } catch (const std::exception & exception) {
        LOGE("Inference error: %s", exception.what());
        throwJava(env, exception.what());
        return nullptr;
    } catch (...) {
        throwJava(env, "Неизвестная ошибка native inference");
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_neuro_local_NativeBridge_stop(JNIEnv *, jobject) {
    g_stop.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_neuro_local_NativeBridge_reset(JNIEnv *, jobject) {
    g_stop.store(true);
    std::lock_guard<std::mutex> guard(g_mutex);
    if (g_context != nullptr) {
        llama_memory_clear(llama_get_memory(g_context), true);
    }
    g_stop.store(false);
}

extern "C" JNIEXPORT void JNICALL
Java_com_neuro_local_NativeBridge_release(JNIEnv *, jobject) {
    g_stop.store(true);
    std::lock_guard<std::mutex> guard(g_mutex);
    releaseLocked();
}
