package com.example.llama

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class ParakeetOnnxTestActivity : Activity() {

    private lateinit var statusText: TextView
    private lateinit var outputText: TextView
    private lateinit var selectButton: Button

    private val executor = Executors.newSingleThreadExecutor()
    private val isActivityDestroyed = AtomicBoolean(false)

    // The ONNX model loading, frontend, encoder and TDT decoder are now
    // handled by the standalone ParakeetEngine class.
    private lateinit var parakeetEngine: ParakeetEngine

    companion object {
        private const val PICK_AUDIO_REQUEST = 601
        private const val SAMPLE_RATE = 16000
        private const val MAX_AUDIO_SECONDS = 30
        private const val LOG_TAG = "BESTIE_PARAKEET_TEST"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        parakeetEngine = ParakeetEngine(this, numThreads = 4)

        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 30, 24, 30)
            setBackgroundColor(Color.rgb(28, 37, 47))
        }

        val title = TextView(this).apply {
            text = "BESTIE PARAKEET AUDIO TEST"
            textSize = 22f
            gravity = Gravity.CENTER
            setTextColor(Color.WHITE)
        }

        statusText = TextView(this).apply {
            text = "Ready.\n\nSelect a WAV recording to begin."
            textSize = 15f
            setTextColor(Color.GREEN)
            setPadding(0, 25, 0, 25)
        }

        selectButton = Button(this).apply {
            text = "SELECT WAV AND TRANSCRIBE"
        }

        outputText = TextView(this).apply {
            text = ""
            textSize = 18f
            setTextColor(Color.WHITE)
            setPadding(0, 30, 0, 20)
        }

        layout.addView(title)
        layout.addView(statusText)
        layout.addView(selectButton)
        layout.addView(outputText)

        val scroll = ScrollView(this)
        scroll.addView(layout)
        setContentView(scroll)

        selectButton.setOnClickListener {
            selectAudio()
        }
    }

    private fun selectAudio() {

        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)

            // Allow WAV files even if Android does not identify
            // their MIME type correctly.
            type = "*/*"

            putExtra(
                Intent.EXTRA_MIME_TYPES,
                arrayOf(
                    "audio/wav",
                    "audio/x-wav",
                    "audio/vnd.wave",
                    "application/octet-stream"
                )
            )
        }

        startActivityForResult(intent, PICK_AUDIO_REQUEST)
    }

    @Deprecated("Using activity result for isolated test")
    override fun onActivityResult(
        requestCode: Int,
        resultCode: Int,
        data: Intent?
    ) {
        super.onActivityResult(requestCode, resultCode, data)

        if (
            requestCode != PICK_AUDIO_REQUEST ||
            resultCode != RESULT_OK ||
            data?.data == null
        ) return

        val uri = data.data!!

        selectButton.isEnabled = false
        outputText.text = ""

        executor.execute {
            try {
                updateStatus("Reading WAV audio...")

                val audioBytes = contentResolver
                    .openInputStream(uri)
                    ?.use { it.readBytes() }
                    ?: throw Exception("Unable to open the selected audio file.")

                val audio = readWav(audioBytes)

                val durationSeconds = audio.size.toDouble() / SAMPLE_RATE

                if (durationSeconds > MAX_AUDIO_SECONDS) {
                    throw Exception(
                        "Audio is ${"%.2f".format(durationSeconds)} seconds long. " +
                            "This test accepts recordings up to $MAX_AUDIO_SECONDS seconds."
                    )
                }

                updateStatus(
                    "Audio loaded successfully.\n\n" +
                        "Samples: ${audio.size}\n" +
                        "Duration: ${"%.2f".format(durationSeconds)} seconds\n\n" +
                        "Checking Parakeet engine..."
                )

                if (!parakeetEngine.isReady()) {
                    updateStatus(
                        "Loading Parakeet ONNX model...\n\n" +
                            "Please wait. This may take a little time."
                    )

                    val initialized = parakeetEngine.initialize()

                    if (!initialized || !parakeetEngine.isReady()) {
                        throw Exception(
                            "Parakeet engine could not be initialized. " +
                                "Check that all model files are present in the parakeet folder."
                        )
                    }
                }

                updateStatus(
                    "Parakeet engine is ready.\n\n" +
                        "Running Tamil / English transcription..."
                )

                val startedAt = System.currentTimeMillis()

                val transcript = parakeetEngine.transcribeFloatSamples(
                    samples = audio,
                    sampleRate = SAMPLE_RATE
                )

                val elapsedSeconds =
                    (System.currentTimeMillis() - startedAt) / 1000.0

                val report = buildString {
                    appendLine("PARAKEET ENGINE TEST")
                    appendLine("====================")
                    appendLine()
                    appendLine("AUDIO")
                    appendLine("Sample rate: $SAMPLE_RATE Hz")
                    appendLine("Channels: Mono")
                    appendLine("Duration: ${"%.2f".format(durationSeconds)} sec")
                    appendLine()
                    appendLine("ENGINE")
                    appendLine("Status: Successful")
                    appendLine("Inference time: ${"%.2f".format(elapsedSeconds)} sec")
                    appendLine()
                    appendLine("RECOGNISED TEXT")
                    appendLine("====================")
                    appendLine()
                    appendLine(transcript.ifBlank { "(No text recognised)" })
                }

                android.util.Log.i(LOG_TAG, report)
                updateStatus("TRANSCRIPTION SUCCESSFUL")

                runOnUiThread {
                    if (!isActivityDestroyed.get()) {
                        outputText.text = report
                    }
                }

            } catch (e: Throwable) {
                android.util.Log.e(LOG_TAG, "Inference failed", e)

                updateStatus(
                    "TEST FAILED\n\n${e.message ?: e.javaClass.simpleName}\n\n" +
                        "Check Logcat for details."
                )
            } finally {
                runOnUiThread {
                    if (!isActivityDestroyed.get()) {
                        selectButton.isEnabled = true
                    }
                }
            }
        }
    }

    // Supports standard PCM16, mono, 16 kHz WAV recordings.
    private fun readWav(bytes: ByteArray): FloatArray {
        if (bytes.size < 44) {
            throw Exception("Invalid WAV file: file is too small.")
        }

        fun readInt(offset: Int): Int {
            if (offset < 0 || offset + 4 > bytes.size) {
                throw Exception("Invalid WAV header.")
            }
            return ByteBuffer.wrap(bytes, offset, 4)
                .order(ByteOrder.LITTLE_ENDIAN)
                .int
        }

        fun readShort(offset: Int): Int {
            if (offset < 0 || offset + 2 > bytes.size) {
                throw Exception("Invalid WAV header.")
            }
            return ByteBuffer.wrap(bytes, offset, 2)
                .order(ByteOrder.LITTLE_ENDIAN)
                .short.toInt() and 0xFFFF
        }

        fun readTag(offset: Int): String {
            if (offset < 0 || offset + 4 > bytes.size) {
                throw Exception("Invalid WAV header.")
            }
            return String(bytes, offset, 4, Charsets.US_ASCII)
        }

        if (readTag(0) != "RIFF" || readTag(8) != "WAVE") {
            throw Exception("Not a valid RIFF/WAVE file.")
        }

        var offset = 12
        var audioFormat = -1
        var channels = -1
        var sampleRate = -1
        var bitsPerSample = -1
        var dataOffset = -1
        var dataSize = -1

        while (offset + 8 <= bytes.size) {
            val tag = readTag(offset)
            val size = readInt(offset + 4)
            val contentOffset = offset + 8

            if (size < 0 || contentOffset.toLong() + size > bytes.size.toLong()) {
                throw Exception("Invalid WAV chunk: $tag")
            }

            when (tag) {
                "fmt " -> {
                    if (size < 16) {
                        throw Exception("Invalid WAV format chunk.")
                    }
                    audioFormat = readShort(contentOffset)
                    channels = readShort(contentOffset + 2)
                    sampleRate = readInt(contentOffset + 4)
                    bitsPerSample = readShort(contentOffset + 14)
                }

                "data" -> {
                    dataOffset = contentOffset
                    dataSize = size
                }
            }

            offset = contentOffset + size + (size % 2)
        }

        if (audioFormat != 1) {
            throw Exception("Only uncompressed PCM WAV is supported.")
        }
        if (channels != 1) {
            throw Exception("Audio must be mono (1 channel).")
        }
        if (sampleRate != SAMPLE_RATE) {
            throw Exception("Audio must be 16000 Hz. Found: $sampleRate Hz.")
        }
        if (bitsPerSample != 16) {
            throw Exception("Audio must be 16-bit PCM.")
        }
        if (dataOffset < 0 || dataSize <= 0) {
            throw Exception("WAV audio data was not found.")
        }
        if (dataSize % 2 != 0) {
            throw Exception("Invalid PCM16 audio data size.")
        }

        val count = dataSize / 2
        val result = FloatArray(count)
        val buffer = ByteBuffer
            .wrap(bytes, dataOffset, dataSize)
            .order(ByteOrder.LITTLE_ENDIAN)

        for (i in 0 until count) {
            result[i] = buffer.short / 32768.0f
        }

        return result
    }

    private fun updateStatus(message: String) {
        runOnUiThread {
            if (!isActivityDestroyed.get()) {
                statusText.text = message
            }
        }
    }

    override fun onDestroy() {
        isActivityDestroyed.set(true)
        executor.shutdownNow()

        // ParakeetEngine closes its ONNX sessions and session options.
        try {
            parakeetEngine.release()
        } catch (e: Exception) {
            android.util.Log.w(LOG_TAG, "Engine cleanup warning", e)
        }

        super.onDestroy()
    }
}
