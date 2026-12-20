# NEURO

Оффлайн Android-клиент для локального запуска GGUF LLM на Kotlin, Jetpack Compose, JNI и актуальном `llama.cpp`. Целевая ABI сборки — только `arm64-v8a`.

## Структура репозитория

```text
NEURO/
├── .github/workflows/build.yml
├── app/
│   ├── build.gradle.kts
│   └── src/main/
│       ├── AndroidManifest.xml
│       ├── cpp/
│       │   ├── CMakeLists.txt
│       │   └── native-lib.cpp
│       ├── java/com/neuro/local/
│       │   ├── MainActivity.kt
│       │   ├── NeuroApp.kt
│       │   ├── ChatViewModel.kt
│       │   └── NativeBridge.kt
│       └── res/values/styles.xml
├── build.gradle.kts
├── gradle.properties
└── settings.gradle.kts
```

## Что реализовано

- Compose-интерфейс с тёмной темой, чатом, потоковым выводом, скоростью генерации и счётчиком текущего заполнения KV-контекста.
- Выбор `.gguf` через Storage Access Framework (`ACTION_OPEN_DOCUMENT`) и сохранение persistable read URI permission.
- Модель открывается по дескриптору документа через `/proc/self/fd/<fd>`, `LLAMA_LOAD_MODE_MMAP`; приложение не копирует веса в собственное хранилище.
- JNI bridge на C++17: `llama_model_load_from_file`, `llama_init_from_model`, `llama_chat_apply_template`, токенизация, sampler chain и потоковые callback-и.
- KV cache K/V — `GGML_TYPE_Q8_0`, Flash Attention — `LLAMA_FLASH_ATTN_TYPE_AUTO` (движок выбирает поддерживаемый путь).
- Контекстный сдвиг использует актуальный API `llama_memory_seq_rm` / `llama_memory_seq_add`, оставляя начальный system prompt в KV-кэше. Старые полные пары реплик помечаются исключёнными из истории следующих запросов.
- Кнопки «Новый чат» и «Стоп», освобождение контекста и ресурсов при сбросе/смене модели.
- GitHub Actions собирает unsigned Release APK для `arm64-v8a` при каждом push в `main`, прикладывая файл как Actions Artifact.

## Сборка APK через GitHub Actions

1. Создайте на GitHub пустой репозиторий с именем `NEURO`.
2. Распакуйте этот проект и отправьте всё содержимое в ветку `main`.
3. Откройте вкладку **Actions** → **Build NEURO APK**. Workflow также запускается автоматически при каждом последующем push в `main`.
4. После успешной сборки откройте запуск workflow и скачайте artifact `NEURO-arm64-unsigned-<commit-sha>`. Внутри находится `app-release-unsigned.apk`.

APK не подписан release-ключом. Android может потребовать разрешить установку из выбранного источника. Для публикации в магазине или установки поверх подписанной сборки APK нужно подписать собственным ключом.

## Сборка локально

Требуются JDK 17, Android SDK Platform 36, NDK `30.0.16248370`, CMake `3.31.6` и Gradle `8.14`.

```bash
gradle --no-daemon :app:assembleDebug
# или
gradle --no-daemon :app:assembleRelease
```

Unsigned Release APK: `app/build/outputs/apk/release/app-release-unsigned.apk`.

## Параметры целевого устройства

- ABI: `arm64-v8a` only.
- CPU target: `armv8.2-a+fp16+dotprod`, `GGML_NATIVE=OFF`, KleidiAI включён.
- По умолчанию: `n_threads=4`, `n_threads_batch=4`.
- Модель: mmap; K/V cache: Q8_0; Flash Attention: AUTO.
- `android:largeHeap="true"`; `INTERNET` permission отсутствует.

Четыре потока задают число CPU worker threads, но не закрепляют их за ядрами Cortex-A715: affinity и миграцию потоков контролирует планировщик Android. Фактическая скорость зависит от модели, quantization, температуры устройства и тепловых ограничений.

## Важные ограничения и честные ожидания

- **Очень длинный контекст не гарантирует отсутствие OOM.** Q8 KV cache и mmap уменьшают давление на память, но веса модели, временные буферы, KV-размер конкретной архитектуры, свободная RAM и термальные условия остаются значимыми. Кроме того, выбранное `n_ctx` не означает, что сама модель обучена на такой длине контекста. Для тяжёлых моделей начните с меньшего `n_ctx`.
- Встроенный `llama_chat_apply_template` использует список шаблонов, поддерживаемых самим `llama.cpp`; это не полный Jinja-интерпретатор. Большинство распространённых template-вариантов поддерживаемых Llama/Qwen/Gemma/Mistral обрабатывается движком. GGUF без шаблона либо с неподдерживаемым шаблоном даст понятную ошибку вместо некорректной форматировки.
- Для mmap SAF-провайдер должен предоставлять seekable file descriptor. Некоторые облачные провайдеры дают поток вместо обычного файла. В этом случае предварительно сохраните `.gguf` в локальную память телефона и выберите локальную копию.
- История чата хранится в памяти приложения. При сдвиге KV-кэша старые реплики перестают включаться в последующие запросы модели; исходные сообщения могут оставаться видимыми в ленте.
- При каждом build CMake `FetchContent` забирает `ggml-org/llama.cpp` из `master`, чтобы использовать актуальный API. Это требует сети **во время CI-сборки**. Установленное приложение не содержит сетевых вызовов и не имеет INTERNET permission.
- В этом рабочем окружении Android SDK/NDK и Gradle не установлены, поэтому APK здесь не собран и не прошёл device-run проверку. Файлы проекта и workflow подготовлены для сборки на GitHub Actions.

## Лицензии

`llama.cpp` распространяется по MIT License; проверьте лицензии и условия выбранной GGUF-модели отдельно. Проект не содержит и не скачивает модельные веса.
