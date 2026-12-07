package com.example.llama

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Handler
import android.os.Looper
import android.util.Log
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs

class BestieNeuralVoice(
    private val context: Context
) {
    companion object {
        private const val TAG = "BestieNeuralVoice"
        private const val MODEL_ROOT_DIR = "sherpa_models"

        // Tamil Rasa Female Medium assets
        private const val TAMIL_DIR = "bestie_voice/tamil"
        private const val TAMIL_MODEL = "ta_IN-rasa_female-medium-sherpa.onnx"
        private const val TAMIL_TOKENS = "tokens.txt"
        private const val TAMIL_DATA_DIR = "espeak-ng-data"

        // English Amy Medium assets
        private const val ENGLISH_DIR = "bestie_voice/english"
        private const val ENGLISH_MODEL = "en_US-amy-medium.onnx"
        private const val ENGLISH_TOKENS = "tokens.txt"
        private const val ENGLISH_DATA_DIR = "espeak-ng-data"

        // Dynamic peak normalization for consistent Tamil & English volume
        private const val TARGET_PEAK_AMPLITUDE = 0.90f
        private const val MAX_GAIN = 8.0f
        private const val MIN_AUDIBLE_PEAK = 0.005f
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val ttsExecutor = Executors.newSingleThreadExecutor()
    private val isReleased = AtomicBoolean(false)
    private val stopRequested = AtomicBoolean(false)

    @Volatile
    private var tamilTts: OfflineTts? = null

    @Volatile
    private var englishTts: OfflineTts? = null

    @Volatile
    private var activeTrack: AudioTrack? = null

    @Volatile
    private var isInitialized = false

    fun initialize(
        onReady: (() -> Unit)? = null,
        onError: ((Exception) -> Unit)? = null
    ) {
        if (isReleased.get()) {
            onError?.invoke(IllegalStateException("BestieNeuralVoice is already released"))
            return
        }

        ttsExecutor.execute {
            try {
                if (isReleased.get()) return@execute

                Log.i(TAG, "Initializing Piper phonemizer...")
                val tamilDir = ensureModelDirectory(TAMIL_DIR, TAMIL_MODEL, TAMIL_TOKENS, TAMIL_DATA_DIR)
                val englishDir = ensureModelDirectory(ENGLISH_DIR, ENGLISH_MODEL, ENGLISH_TOKENS, ENGLISH_DATA_DIR)
                Log.i(TAG, "Piper phonemizer READY")

                Log.i(TAG, "Loading Tamil Rasa Female Medium...")
                val tamilModelFile = File(tamilDir, TAMIL_MODEL)
                val tamilTokensFile = File(tamilDir, TAMIL_TOKENS)
                val tamilDataDir = File(tamilDir, TAMIL_DATA_DIR)
                val loadedTamil = createOfflineTts(
                    modelPath = tamilModelFile.absolutePath,
                    tokensPath = tamilTokensFile.absolutePath,
                    dataDirPath = if (tamilDataDir.exists()) tamilDataDir.absolutePath else ""
                )
                Log.i(TAG, "Tamil neural voice READY")

                Log.i(TAG, "Loading English Amy Medium...")
                val englishModelFile = File(englishDir, ENGLISH_MODEL)
                val englishTokensFile = File(englishDir, ENGLISH_TOKENS)
                val englishDataDir = File(englishDir, ENGLISH_DATA_DIR)
                val loadedEnglish = createOfflineTts(
                    modelPath = englishModelFile.absolutePath,
                    tokensPath = englishTokensFile.absolutePath,
                    dataDirPath = if (englishDataDir.exists()) englishDataDir.absolutePath else ""
                )
                Log.i(TAG, "English neural voice READY")

                tamilTts = loadedTamil
                englishTts = loadedEnglish
                isInitialized = true

                mainHandler.post {
                    if (!isReleased.get()) {
                        onReady?.invoke()
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Failed to initialize neural voices", e)
                isInitialized = false
                mainHandler.post {
                    if (!isReleased.get()) {
                        onError?.invoke(e)
                    }
                }
            }
        }
    }

    fun speakTamil(
        text: String,
        speed: Float = 1.0f,
        onComplete: (() -> Unit)? = null,
        onError: ((Exception) -> Unit)? = null
    ) {
        speakWithEngine(
            engine = tamilTts,
            voiceLabel = "Tamil Rasa",
            text = text,
            speed = speed,
            onComplete = onComplete,
            onError = onError
        )
    }

    fun speakEnglish(
        text: String,
        speed: Float = 1.0f,
        onComplete: (() -> Unit)? = null,
        onError: ((Exception) -> Unit)? = null
    ) {
        speakWithEngine(
            engine = englishTts,
            voiceLabel = "English Amy",
            text = text,
            speed = speed,
            onComplete = onComplete,
            onError = onError
        )
    }

    private fun speakWithEngine(
        engine: OfflineTts?,
        voiceLabel: String,
        text: String,
        speed: Float,
        onComplete: (() -> Unit)?,
        onError: ((Exception) -> Unit)?
    ) {
        if (isReleased.get()) {
            onError?.invoke(IllegalStateException("BestieNeuralVoice is released"))
            return
        }

        if (!isInitialized || engine == null) {
            onError?.invoke(IllegalStateException("$voiceLabel neural voice is not initialized"))
            return
        }

        val cleanText = text.trim()
        if (cleanText.isEmpty()) {
            mainHandler.post { onComplete?.invoke() }
            return
        }

        stopRequested.set(false)

        ttsExecutor.execute {
            try {
                if (isReleased.get() || stopRequested.get()) return@execute

                Log.i(TAG, "Converting text into phonemes...")
                Log.i(TAG, "Generating neural speech...")

                val clampedSpeed = speed.coerceIn(0.5f, 2.0f)
                val generated = engine.generate(
                    text = cleanText,
                    sid = 0,
                    speed = clampedSpeed
                )

                val samples = generated.samples
                val sampleRate = generated.sampleRate

                if (samples.isEmpty() || sampleRate <= 0) {
                    throw IllegalStateException("Generated empty audio from $voiceLabel")
                }

                if (isReleased.get() || stopRequested.get()) return@execute

                val normalizedSamples = normalizePeak(samples)
                val pcm16 = FloatArray(normalizedSamples.size)
                for (i in normalizedSamples.indices) {
                    pcm16[i] = normalizedSamples[i].coerceIn(-1.0f, 1.0f)
                }

                playFloatAudio(
                    samples = pcm16,
                    sampleRate = sampleRate
                )

                if (!isReleased.get() && !stopRequested.get()) {
                    Log.i(TAG, "Neural speech completed")
                    mainHandler.post { onComplete?.invoke() }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Neural speech generation/playback failed ($voiceLabel)", e)
                mainHandler.post {
                    if (!isReleased.get()) {
                        onError?.invoke(e)
                    }
                }
            }
        }
    }

    private fun normalizePeak(samples: FloatArray): FloatArray {
        var rawPeak = 0.0f
        for (sample in samples) {
            val magnitude = abs(sample)
            if (magnitude > rawPeak) {
                rawPeak = magnitude
            }
        }

        if (rawPeak < MIN_AUDIBLE_PEAK) {
            Log.i(TAG, "Normalizing audio peak from $rawPeak with gain=1.0 (below audible floor)")
            return samples.copyOf()
        }

        val desiredGain = TARGET_PEAK_AMPLITUDE / rawPeak
        val appliedGain = desiredGain.coerceAtMost(MAX_GAIN)
        val output = FloatArray(samples.size)

        for (i in samples.indices) {
            output[i] = (samples[i] * appliedGain).coerceIn(-1.0f, 1.0f)
        }

        val resultingPeak = (rawPeak * appliedGain).coerceAtMost(1.0f)
        Log.i(TAG, "Normalizing audio peak from $rawPeak with gain=$appliedGain")
        Log.i(TAG, "Audio samples=${output.size}, sampleRate=22050, maxAmplitude=$resultingPeak")
        return output
    }

    private fun playFloatAudio(samples: FloatArray, sampleRate: Int) {
        stopCurrentTrack()

        val minBufferBytes = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_FLOAT
        )
        val bufferSizeInBytes = maxOf(minBufferBytes, samples.size * 4)

        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANT)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setSampleRate(sampleRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(bufferSizeInBytes)
            .setTransferMode(AudioTrack.MODE_STATIC)
            .build()

        activeTrack = track

        try {
            val written = track.write(samples, 0, samples.size, AudioTrack.WRITE_BLOCKING)
            Log.i(TAG, "AudioTrack wrote $written samples")

            if (written <= 0 || stopRequested.get() || isReleased.get()) {
                return
            }

            track.play()

            while (!stopRequested.get() && !isReleased.get()) {
                val head = track.playbackHeadPosition
                if (head >= written) {
                    break
                }
                Thread.sleep(25L)
            }

            if (!stopRequested.get() && !isReleased.get()) {
                try {
                    track.stop()
                } catch (_: IllegalStateException) {
                }
                Log.i(TAG, "Audio playback finished successfully")
            }
        } finally {
            stopCurrentTrack()
        }
    }

    private fun stopCurrentTrack() {
        val current = activeTrack
        activeTrack = null
        if (current != null) {
            try {
                if (current.playState == AudioTrack.PLAYSTATE_PLAYING) {
                    current.pause()
                }
                current.flush()
                current.stop()
            } catch (_: Throwable) {
            }
            try {
                current.release()
            } catch (_: Throwable) {
            }
        }
    }

    fun stopAudio() {
        stopRequested.set(true)
        stopCurrentTrack()
    }

    fun release() {
        if (isReleased.getAndSet(true)) return
        stopRequested.set(true)
        stopCurrentTrack()
        isInitialized = false

        ttsExecutor.execute {
            try {
                tamilTts?.release()
            } catch (_: Throwable) {
            }
            tamilTts = null

            try {
                englishTts?.release()
            } catch (_: Throwable) {
            }
            englishTts = null

            Log.i(TAG, "Neural voice resources released")
        }
        ttsExecutor.shutdown()
    }

    private fun createOfflineTts(
        modelPath: String,
        tokensPath: String,
        dataDirPath: String
    ): OfflineTts {
        val vitsConfig = OfflineTtsVitsModelConfig(
            model = modelPath,
            tokens = tokensPath,
            dataDir = dataDirPath,
            noiseScale = 0.667f,
            noiseScaleW = 0.8f,
            lengthScale = 1.0f
        )
        val modelConfig = OfflineTtsModelConfig(
            vits = vitsConfig,
            numThreads = 2,
            debug = false,
            provider = "cpu"
        )
        val ttsConfig = OfflineTtsConfig(
            model = modelConfig,
            maxNumSentences = 1
        )
        return OfflineTts(config = ttsConfig)
    }

    private fun ensureModelDirectory(
        dirName: String,
        modelFileName: String,
        tokensFileName: String,
        dataDirName: String
    ): File {
        val baseDir = File(context.filesDir, "$MODEL_ROOT_DIR/$dirName")
        if (!baseDir.exists()) {
            baseDir.mkdirs()
        }

        copyAssetIfMissing("$dirName/$modelFileName", File(baseDir, modelFileName))
        copyAssetIfMissing("$dirName/$tokensFileName", File(baseDir, tokensFileName))
        copyAssetDirIfMissing("$dirName/$dataDirName", File(baseDir, dataDirName))

        return baseDir
    }

    private fun copyAssetIfMissing(assetPath: String, destFile: File) {
        if (destFile.exists() && destFile.length() > 0L) return
        destFile.parentFile?.mkdirs()

        context.assets.open(assetPath).use { input ->
            FileOutputStream(destFile).use { output ->
                input.copyTo(output)
            }
        }
    }

    private fun copyAssetDirIfMissing(assetDirPath: String, destDir: File) {
        val entries = context.assets.list(assetDirPath) ?: return
        if (entries.isEmpty()) {
            copyAssetIfMissing(assetDirPath, destDir)
            return
        }

        if (!destDir.exists()) {
            destDir.mkdirs()
        }

        for (entry in entries) {
            copyAssetDirIfMissing("$assetDirPath/$entry", File(destDir, entry))
        }
    }
}
