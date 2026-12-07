package com.arm.aichat

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.core.content.ContextCompat
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

class BestieWhisperRecognizer(
    private val context: Context,
    private val numThreads: Int = 4,
    private val language: String = "",
    private val task: String = "transcribe"
) {
    companion object {
        private const val TAG = "BestieWhisperSTT"
        private const val SAMPLE_RATE = 16000
        private const val CHANNEL_CONFIG = AudioFormat.CHANNEL_IN_MONO
        private const val AUDIO_FORMAT = AudioFormat.ENCODING_PCM_16BIT

        // Silence / utterance timing for natural Tanglish/English/Tamil phrasing
        private const val SPEECH_RMS_THRESHOLD = 0.018f
        private const val SILENCE_END_MS = 950L
        private const val MIN_SPEECH_MS = 350L
        private const val MAX_RECORDING_MS = 25000L
        private const val NO_SPEECH_TIMEOUT_MS = 8000L
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val workerExecutor = Executors.newSingleThreadExecutor()
    private val isRecording = AtomicBoolean(false)
    private val stopRequested = AtomicBoolean(false)
    private val isReleased = AtomicBoolean(false)

    @Volatile
    private var recognizer: OfflineRecognizer? = null

    @Volatile
    private var audioRecord: AudioRecord? = null

    fun defaultModelDirectory(): File {
        val externalDir = context.getExternalFilesDir(null)
        return File(externalDir ?: context.filesDir, "whisper-small")
    }

    fun hasModelFiles(modelDir: File = defaultModelDirectory()): Boolean {
        return encoderFile(modelDir).exists() &&
            decoderFile(modelDir).exists() &&
            tokensFile(modelDir).exists()
    }

    fun encoderFile(modelDir: File = defaultModelDirectory()): File =
        File(modelDir, "small-encoder.int8.onnx")

    fun decoderFile(modelDir: File = defaultModelDirectory()): File =
        File(modelDir, "small-decoder.int8.onnx")

    fun tokensFile(modelDir: File = defaultModelDirectory()): File =
        File(modelDir, "small-tokens.txt")

    @Synchronized
    fun initialize(modelDir: File = defaultModelDirectory()): Boolean {
        if (isReleased.get()) return false
        if (recognizer != null) return true

        val encoder = encoderFile(modelDir)
        val decoder = decoderFile(modelDir)
        val tokens = tokensFile(modelDir)

        if (!encoder.exists() || !decoder.exists() || !tokens.exists()) {
            Log.e(
                TAG,
                "Missing Whisper files in ${modelDir.absolutePath}: " +
                    "encoder=${encoder.exists()}, decoder=${decoder.exists()}, tokens=${tokens.exists()}"
            )
            return false
        }

        return try {
            Log.i(TAG, "Initializing Sherpa-ONNX Whisper from ${modelDir.absolutePath}")
            val whisperConfig = OfflineWhisperModelConfig(
                encoder = encoder.absolutePath,
                decoder = decoder.absolutePath,
                language = language,
                task = task,
                tailPaddings = 10
            )
            val modelConfig = OfflineModelConfig(
                whisper = whisperConfig,
                tokens = tokens.absolutePath,
                numThreads = numThreads,
                debug = false,
                provider = "cpu",
                modelType = "whisper"
            )
            val recognizerConfig = OfflineRecognizerConfig(
                featConfig = FeatureConfig(
                    sampleRate = SAMPLE_RATE,
                    featureDim = 80
                ),
                modelConfig = modelConfig
            )

            recognizer = OfflineRecognizer(config = recognizerConfig)
            Log.i(TAG, "Sherpa-ONNX Whisper READY")
            true
        } catch (e: Throwable) {
            Log.e(TAG, "Failed to initialize Whisper recognizer", e)
            recognizer = null
            false
        }
    }

    fun isReady(): Boolean = recognizer != null && !isReleased.get()

    fun isListening(): Boolean = isRecording.get()

    fun startUtteranceCapture(
        modelDir: File = defaultModelDirectory(),
        onListeningStarted: (() -> Unit)? = null,
        onSpeechDetected: (() -> Unit)? = null,
        onTranscribing: (() -> Unit)? = null,
        onTranscriptReady: (String) -> Unit,
        onNoSpeech: (() -> Unit)? = null,
        onError: (String) -> Unit,
        transcribeCapturedAudio: ((FloatArray) -> String)? = null
    ) {
        if (isReleased.get()) {
            postMain { onError("Recognizer is released") }
            return
        }

        if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            postMain { onError("Microphone permission not granted") }
            return
        }

        if (isRecording.getAndSet(true)) {
            Log.w(TAG, "Already capturing an utterance")
            return
        }

        stopRequested.set(false)

        workerExecutor.execute {
            var recorder: AudioRecord? = null
            try {
                if (
                    transcribeCapturedAudio == null &&
                    recognizer == null &&
                    !initialize(modelDir)
                ) {
                    isRecording.set(false)
                    postMain { onError("Whisper model not ready") }
                    return@execute
                }

                val minBufferBytes = AudioRecord.getMinBufferSize(
                    SAMPLE_RATE,
                    CHANNEL_CONFIG,
                    AUDIO_FORMAT
                )
                if (minBufferBytes <= 0) {
                    isRecording.set(false)
                    postMain { onError("Invalid AudioRecord buffer size: $minBufferBytes") }
                    return@execute
                }

                val bufferSize = maxOf(minBufferBytes * 2, SAMPLE_RATE * 2) // >= 1s buffer
                recorder = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    SAMPLE_RATE,
                    CHANNEL_CONFIG,
                    AUDIO_FORMAT,
                    bufferSize
                )

                if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                    recorder.release()
                    isRecording.set(false)
                    postMain { onError("AudioRecord failed to initialize") }
                    return@execute
                }

                audioRecord = recorder
                recorder.startRecording()
                postMain { onListeningStarted?.invoke() }

                val chunkSamples = ShortArray(SAMPLE_RATE / 10) // 100 ms chunks = 1600 samples
                val collectedSamples = ArrayList<Float>(SAMPLE_RATE * 6)

                val startTimeMs = System.currentTimeMillis()
                var speechStarted = false
                var speechStartMs = 0L
                var lastVoiceMs = 0L
                var notifiedSpeech = false

                while (!stopRequested.get() && !isReleased.get()) {
                    val now = System.currentTimeMillis()
                    if (now - startTimeMs >= MAX_RECORDING_MS) {
                        Log.d(TAG, "Reached max utterance length (${MAX_RECORDING_MS}ms)")
                        break
                    }

                    val read = recorder.read(chunkSamples, 0, chunkSamples.size)
                    if (read < 0) {
                        Log.e(TAG, "AudioRecord.read error code: $read")
                        break
                    }
                    if (read == 0) continue

                    var sumSquares = 0.0
                    for (i in 0 until read) {
                        val normalized = (chunkSamples[i] / 32768.0f).coerceIn(-1.0f, 1.0f)
                        collectedSamples.add(normalized)
                        sumSquares += (normalized * normalized).toDouble()
                    }

                    val rms = sqrt(sumSquares / read).toFloat()
                    val currentTime = System.currentTimeMillis()

                    if (rms >= SPEECH_RMS_THRESHOLD) {
                        if (!speechStarted) {
                            speechStarted = true
                            speechStartMs = currentTime
                        }
                        lastVoiceMs = currentTime
                        if (!notifiedSpeech && (currentTime - speechStartMs) >= 120L) {
                            notifiedSpeech = true
                            postMain { onSpeechDetected?.invoke() }
                        }
                    } else {
                        if (speechStarted) {
                            val silenceElapsed = currentTime - lastVoiceMs
                            val speechDuration = lastVoiceMs - speechStartMs
                            if (silenceElapsed >= SILENCE_END_MS && speechDuration >= MIN_SPEECH_MS) {
                                Log.d(TAG, "End of phrase detected after ${silenceElapsed}ms silence")
                                break
                            }
                        } else if (currentTime - startTimeMs >= NO_SPEECH_TIMEOUT_MS) {
                            Log.d(TAG, "No speech detected within ${NO_SPEECH_TIMEOUT_MS}ms")
                            break
                        }
                    }
                }

                try {
                    recorder.stop()
                } catch (_: Throwable) {
                }
                recorder.release()
                audioRecord = null

                if (stopRequested.get() || isReleased.get()) {
                    isRecording.set(false)
                    return@execute
                }

                if (!speechStarted || collectedSamples.size < (SAMPLE_RATE * MIN_SPEECH_MS / 1000).toInt()) {
                    isRecording.set(false)
                    postMain { onNoSpeech?.invoke() }
                    return@execute
                }

                postMain { onTranscribing?.invoke() }

                val samplesArray = collectedSamples.toFloatArray()
                val text = transcribeCapturedAudio?.invoke(samplesArray)
                    ?: transcribeFloatSamples(samplesArray)

                isRecording.set(false)
                if (text.isBlank()) {
                    postMain { onNoSpeech?.invoke() }
                } else {
                    postMain { onTranscriptReady(text) }
                }
            } catch (e: Throwable) {
                Log.e(TAG, "Error during utterance capture/transcription", e)
                try {
                    recorder?.stop()
                } catch (_: Throwable) {
                }
                try {
                    recorder?.release()
                } catch (_: Throwable) {
                }
                audioRecord = null
                isRecording.set(false)
                if (!stopRequested.get() && !isReleased.get()) {
                    postMain { onError(e.message ?: "Whisper transcription failed") }
                }
            }
        }
    }

    fun transcribeFloatSamples(samples: FloatArray, sampleRate: Int = SAMPLE_RATE): String {
        val currentRecognizer = recognizer ?: return ""
        val stream = currentRecognizer.createStream()
        return try {
            stream.acceptWaveform(samples, sampleRate = sampleRate)
            currentRecognizer.decode(stream)
            val result = currentRecognizer.getResult(stream)
            result.text.trim()
        } finally {
            stream.release()
        }
    }

    fun stopCapture() {
        stopRequested.set(true)
        try {
            audioRecord?.stop()
        } catch (_: Throwable) {
        }
    }

    @Synchronized
    fun release() {
        if (isReleased.getAndSet(true)) return
        stopRequested.set(true)
        try {
            audioRecord?.stop()
        } catch (_: Throwable) {
        }
        try {
            audioRecord?.release()
        } catch (_: Throwable) {
        }
        audioRecord = null

        workerExecutor.execute {
            try {
                recognizer?.release()
            } catch (_: Throwable) {
            }
            recognizer = null
        }
        workerExecutor.shutdown()
        Log.i(TAG, "BestieWhisperRecognizer released")
    }

    private fun postMain(block: () -> Unit) {
        if (!isReleased.get()) {
            mainHandler.post(block)
        }
    }
}
