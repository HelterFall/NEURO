package com.neuro.local

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels

class MainActivity : ComponentActivity() {
    private val viewModel: ChatViewModel by viewModels()

    private val openModel = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) {
            try {
                contentResolver.takePersistableUriPermission(
                    uri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION
                )
            } catch (_: SecurityException) {
                // Some document providers grant a transient URI permission only.
            }
            viewModel.loadModel(uri, queryDisplayName(contentResolver, uri))
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            NeuroApp(
                viewModel = viewModel,
                onChooseModel = { openModel.launch(arrayOf("application/octet-stream", "*/*")) }
            )
        }
        if (savedInstanceState == null) viewModel.tryRestoreLastModel()
    }
}
