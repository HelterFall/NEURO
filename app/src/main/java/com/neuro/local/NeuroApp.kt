package com.neuro.local

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.weight
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Divider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt

private val NeuroBackground = Color(0xFF0D1015)
private val NeuroSurface = Color(0xFF171C24)
private val NeuroAssistant = Color(0xFF1B2430)
private val NeuroAccent = Color(0xFF9AB8FF)
private val NeuroMuted = Color(0xFF9AA5B5)

@Composable
internal fun NeuroApp(
    viewModel: ChatViewModel,
    onChooseModel: () -> Unit
) {
    val state by viewModel.uiState.collectAsState()
    MaterialTheme(
        colorScheme = darkColorScheme(
            primary = NeuroAccent,
            onPrimary = Color(0xFF101722),
            secondary = Color(0xFFB7C7E4),
            background = NeuroBackground,
            surface = NeuroSurface,
            surfaceVariant = Color(0xFF222A35),
            onBackground = Color(0xFFE9EDF4),
            onSurface = Color(0xFFE9EDF4),
            onSurfaceVariant = NeuroMuted,
            error = Color(0xFFFF8B8B)
        )
    ) {
        Surface(modifier = Modifier.fillMaxSize(), color = NeuroBackground) {
            if (state.showSettings) {
                SettingsScreen(
                    state = state,
                    onBack = { viewModel.showSettings(false) },
                    onSettingsChanged = viewModel::updateSettings,
                    onReloadModel = viewModel::reloadModel
                )
            } else {
                ChatScreen(
                    state = state,
                    onNewChat = viewModel::newChat,
                    onSettings = { viewModel.showSettings(true) },
                    onChooseModel = onChooseModel,
                    onInputChanged = viewModel::setInput,
                    onSend = viewModel::sendMessage,
                    onStop = viewModel::stopGeneration
                )
            }
        }
    }
}

@Composable
private fun ChatScreen(
    state: ChatUiState,
    onNewChat: () -> Unit,
    onSettings: () -> Unit,
    onChooseModel: () -> Unit,
    onInputChanged: (String) -> Unit,
    onSend: () -> Unit,
    onStop: () -> Unit
) {
    val listState = rememberLazyListState()
    LaunchedEffect(state.messages.size, state.messages.lastOrNull()?.content?.length) {
        if (state.messages.isNotEmpty()) listState.animateScrollToItem(state.messages.lastIndex)
    }

    Column(modifier = Modifier.fillMaxSize()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(NeuroBackground)
                .padding(start = 18.dp, end = 10.dp, top = 14.dp, bottom = 10.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text("NEURO", fontSize = 21.sp, fontWeight = FontWeight.Bold, letterSpacing = 2.sp)
                Text("Локальный ИИ · оффлайн", color = NeuroMuted, fontSize = 11.sp)
            }
            TextButton(onClick = onNewChat) { Text("Новый чат") }
            TextButton(onClick = onSettings) { Text("Настройки") }
        }

        Divider(color = Color(0xFF252C36))

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = state.modelName ?: "Модель не выбрана",
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1
                )
                Text(
                    text = if (state.modelLoaded) "GGUF · arm64 CPU" else "Выберите локальный файл .gguf",
                    color = NeuroMuted,
                    fontSize = 11.sp
                )
            }
            OutlinedButton(onClick = onChooseModel, enabled = !state.modelLoading) {
                Text(if (state.modelLoaded) "Сменить" else "Открыть GGUF")
            }
        }

        Column(modifier = Modifier.padding(horizontal = 16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "${state.contextUsed} / ${state.loadedContextSize.takeIf { it > 0 } ?: state.settings.contextSize}",
                    color = NeuroMuted,
                    fontSize = 11.sp
                )
                Spacer(Modifier.weight(1f))
                Text(
                    if (state.tokensPerSecond > 0f) "${"%.1f".format(state.tokensPerSecond)} tok/s" else "— tok/s",
                    color = NeuroAccent,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }
            Spacer(Modifier.height(5.dp))
            val contextLimit = (state.loadedContextSize.takeIf { it > 0 } ?: state.settings.contextSize).coerceAtLeast(1)
            LinearProgressIndicator(
                progress = { (state.contextUsed.toFloat() / contextLimit).coerceIn(0f, 1f) },
                modifier = Modifier.fillMaxWidth().height(3.dp),
                color = NeuroAccent,
                trackColor = Color(0xFF252C36)
            )
        }

        if (state.modelLoading || state.generating) {
            LinearProgressIndicator(
                modifier = Modifier.fillMaxWidth().padding(top = 8.dp),
                color = NeuroAccent
            )
        } else {
            Spacer(Modifier.height(8.dp))
        }

        if (!state.modelLoaded && state.messages.isEmpty()) {
            Box(modifier = Modifier.weight(1f).fillMaxWidth().padding(28.dp), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text("NEURO", fontSize = 34.sp, fontWeight = FontWeight.Bold, letterSpacing = 5.sp)
                    Spacer(Modifier.height(12.dp))
                    Text(
                        "Загрузите GGUF-модель из памяти телефона. После загрузки инференс выполняется локально — без сетевого доступа.",
                        color = NeuroMuted,
                        textAlign = TextAlign.Center,
                        lineHeight = 21.sp
                    )
                }
            }
        } else {
            LazyColumn(
                state = listState,
                modifier = Modifier.weight(1f).fillMaxWidth(),
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 14.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                items(state.messages, key = { it.id }) { message ->
                    MessageBubble(message)
                }
            }
        }

        Text(
            text = state.error ?: state.status,
            color = if (state.error != null) MaterialTheme.colorScheme.error else NeuroMuted,
            fontSize = 11.sp,
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 5.dp)
        )

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(NeuroSurface)
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.Bottom,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            OutlinedTextField(
                value = state.input,
                onValueChange = onInputChanged,
                modifier = Modifier.weight(1f),
                enabled = state.modelLoaded && !state.generating,
                placeholder = { Text("Сообщение…", color = NeuroMuted) },
                maxLines = 5,
                keyboardOptions = KeyboardOptions(
                    capitalization = KeyboardCapitalization.Sentences,
                    imeAction = ImeAction.Send
                ),
                keyboardActions = KeyboardActions(onSend = { onSend() }),
                shape = RoundedCornerShape(18.dp)
            )
            Button(
                onClick = if (state.generating) onStop else onSend,
                enabled = state.generating || (state.modelLoaded && state.input.isNotBlank()),
                modifier = Modifier.height(54.dp),
                contentPadding = PaddingValues(horizontal = 13.dp)
            ) {
                Text(if (state.generating) "Стоп" else "Отправить", fontSize = 12.sp)
            }
        }
    }
}

@Composable
private fun MessageBubble(message: ChatMessage) {
    val isUser = message.role == "user"
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start
    ) {
        Surface(
            color = if (isUser) Color(0xFF25364D) else NeuroAssistant,
            shape = RoundedCornerShape(
                topStart = 17.dp,
                topEnd = 17.dp,
                bottomEnd = if (isUser) 5.dp else 17.dp,
                bottomStart = if (isUser) 17.dp else 5.dp
            ),
            modifier = Modifier.fillMaxWidth(0.91f)
        ) {
            Column(modifier = Modifier.padding(horizontal = 14.dp, vertical = 11.dp)) {
                Text(
                    if (isUser) "ВЫ" else "NEURO",
                    color = if (isUser) NeuroAccent else Color(0xFFB7C7E4),
                    fontSize = 9.sp,
                    letterSpacing = 1.2.sp,
                    fontWeight = FontWeight.Bold
                )
                Spacer(Modifier.height(5.dp))
                Text(
                    text = message.content.ifBlank { if (isUser) "" else "…" },
                    fontSize = 14.sp,
                    lineHeight = 21.sp,
                    color = Color(0xFFE8EDF5)
                )
            }
        }
    }
}

@Composable
private fun SettingsScreen(
    state: ChatUiState,
    onBack: () -> Unit,
    onSettingsChanged: (AppSettings) -> Unit,
    onReloadModel: () -> Unit
) {
    val settings = state.settings
    Column(
        modifier = Modifier.fillMaxSize().padding(horizontal = 18.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            TextButton(onClick = onBack) { Text("← Назад") }
            Spacer(Modifier.weight(1f))
            Text("НАСТРОЙКИ", fontSize = 14.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.5.sp)
        }
        Divider(color = Color(0xFF252C36))

        Text("System Prompt", fontWeight = FontWeight.SemiBold)
        OutlinedTextField(
            value = settings.systemPrompt,
            onValueChange = { onSettingsChanged(settings.copy(systemPrompt = it)) },
            modifier = Modifier.fillMaxWidth(),
            minLines = 4,
            maxLines = 7,
            placeholder = { Text("Опишите характер и правила поведения ИИ") }
        )
        Text("Параметры применяются к следующей генерации.", color = NeuroMuted, fontSize = 11.sp)

        SettingSlider(
            title = "Контекст n_ctx",
            valueLabel = settings.contextSize.toString(),
            value = settings.contextSize.toFloat(),
            range = 4096f..32768f,
            steps = 6,
            onValueChange = { onSettingsChanged(settings.copy(contextSize = it.roundToInt())) }
        )
        SettingSlider(
            title = "Temperature",
            valueLabel = "%.2f".format(settings.temperature),
            value = settings.temperature,
            range = 0f..2f,
            steps = 19,
            onValueChange = { onSettingsChanged(settings.copy(temperature = it)) }
        )
        SettingSlider(
            title = "Top-P",
            valueLabel = "%.2f".format(settings.topP),
            value = settings.topP,
            range = 0.05f..1f,
            steps = 18,
            onValueChange = { onSettingsChanged(settings.copy(topP = it)) }
        )
        SettingSlider(
            title = "Потоки CPU",
            valueLabel = settings.threads.toString(),
            value = settings.threads.toFloat(),
            range = 1f..8f,
            steps = 6,
            onValueChange = { onSettingsChanged(settings.copy(threads = it.roundToInt())) }
        )

        if (state.settingsRequireReload) {
            Card(
                colors = CardDefaults.cardColors(containerColor = Color(0xFF252E3A)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(7.dp)) {
                    Text("Для применения n_ctx и числа потоков нужно пересоздать контекст модели.", fontSize = 12.sp)
                    Button(onClick = onReloadModel, enabled = !state.modelLoading) {
                        Text("Перезагрузить модель")
                    }
                }
            }
        }

        Spacer(Modifier.weight(1f))
        Text(
            "KV cache: Q8_0 · mmap: включён · Flash Attention: AUTO · ABI: arm64-v8a",
            color = NeuroMuted,
            fontSize = 10.sp,
            lineHeight = 15.sp
        )
    }
}

@Composable
private fun SettingSlider(
    title: String,
    valueLabel: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    steps: Int,
    onValueChange: (Float) -> Unit
) {
    Column(verticalArrangement = Arrangement.spacedBy(1.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(title, fontSize = 13.sp, fontWeight = FontWeight.Medium)
            Spacer(Modifier.weight(1f))
            Text(valueLabel, color = NeuroAccent, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
        }
        Slider(value = value.coerceIn(range), onValueChange = onValueChange, valueRange = range, steps = steps)
    }
}
