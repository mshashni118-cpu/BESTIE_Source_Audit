package com.example.llama

import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.max
import ai.onnxruntime.TensorInfo
import com.chaquo.python.Python
import org.json.JSONArray
import java.util.concurrent.ExecutorService
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.util.Log
import android.os.SystemClock
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.OnnxTensor
import org.json.JSONObject
import java.nio.LongBuffer
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class BestieIndicTinyVoice(
    private val context: Context
) {

    companion object {
        private const val TAG = "BESTIE_INDIC_TTS"

        private const val ASSET_ROOT =
            "bestie_voice/indic_tiny"

        private const val MODEL_ROOT =
            "bestie_indic_tts"

        private const val TAMIL = "tamil"
        private const val ENGLISH = "english"
    }

    private val executor = Executors.newSingleThreadExecutor()

    private val released = AtomicBoolean(false)
    @Volatile
    private var activeAudioTrack: AudioTrack? = null
    private val playbackStopRequested = AtomicBoolean(false)

    private fun isRequestCancelled(requestId: Long): Boolean {
        return released.get() ||
            speechRequestId.get() != requestId ||
            playbackStopRequested.get()
    }
    @Volatile
    private var speechRequestId = AtomicLong(0L)

    private val environment: OrtEnvironment =
        OrtEnvironment.getEnvironment()

    private data class LanguageModels(
        val encoder: OrtSession,
        val flow: OrtSession,
        val vocoder: OrtSession,
        val configJson: String
    )

    @Volatile
    private var tamilModels: LanguageModels? = null

    @Volatile
    private var englishModels: LanguageModels? = null

    @Volatile
    private var initialized = false

    fun initialize(
        onReady: (() -> Unit)? = null,
        onError: ((Exception) -> Unit)? = null
    ) {

        if (released.get()) {
            onError?.invoke(
                IllegalStateException("Indic Tiny TTS already released")
            )
            return
        }

        executor.execute {
            try {

                Log.i(TAG, "Initializing Indic Tiny TTS")

                tamilModels = loadLanguage(TAMIL)

                Log.i(
                    TAG,
                    "Tamil encoder, flow decoder and vocoder loaded"
                )

                englishModels = loadLanguage(ENGLISH)

                Log.i(
                    TAG,
                    "English encoder, flow decoder and vocoder loaded"
                )

                if (released.get()) return@execute

                initialized = true

                Log.i(TAG, "ALL INDIC TINY MODELS READY")

                onReady?.invoke()

            } catch (e: Exception) {

                initialized = false

                Log.e(
                    TAG,
                    "Indic Tiny TTS initialization failed",
                    e
                )

                onError?.invoke(e)
            }
        }
    }

    private fun loadLanguage(
        language: String
    ): LanguageModels {

        val assetDirectory = "$ASSET_ROOT/$language"

        val destination = File(
            context.filesDir,
            "$MODEL_ROOT/$language"
        )

        if (!destination.exists()) {
            destination.mkdirs()
        }

        val configFile = copyAsset(
            "$assetDirectory/config.json",
            File(destination, "config.json")
        )

        val encoderFile = copyAsset(
            "$assetDirectory/onnx/text_encoder.onnx",
            File(destination, "text_encoder.onnx")
        )

        val flowFile = copyAsset(
            "$assetDirectory/onnx/flow_decoder.onnx",
            File(destination, "flow_decoder.onnx")
        )

        val vocoderFile = copyAsset(
            "$assetDirectory/onnx/vocoder.onnx",
            File(destination, "vocoder.onnx")
        )

        val configJson = configFile.readText(Charsets.UTF_8)

        val options = OrtSession.SessionOptions()

        try {

            options.setIntraOpNumThreads(2)
            options.setInterOpNumThreads(1)

            val encoder = environment.createSession(
                encoderFile.absolutePath,
                options
            )

            Log.i(
                TAG,
                "$language encoder inputs: ${encoder.inputNames}"
            )

            val flow = environment.createSession(
                flowFile.absolutePath,
                options
            )

            Log.i(
                TAG,
                "$language flow inputs: ${flow.inputNames}"
            )

            val vocoder = environment.createSession(
                vocoderFile.absolutePath,
                options
            )

            Log.i(
                TAG,
                "$language vocoder inputs: ${vocoder.inputNames}"
            )

            return LanguageModels(
                encoder = encoder,
                flow = flow,
                vocoder = vocoder,
                configJson = configJson
            )

        } finally {
            options.close()
        }
    }

    private fun copyAsset(
        assetPath: String,
        destination: File
    ): File {

        if (destination.exists() && destination.length() > 0L) {
            return destination
        }

        destination.parentFile?.mkdirs()

        context.assets.open(assetPath).use { input ->

            FileOutputStream(destination).use { output ->

                input.copyTo(output)
            }
        }

        if (!destination.exists() || destination.length() == 0L) {
            throw IllegalStateException(
                "Failed to copy model asset: $assetPath"
            )
        }

        Log.i(
            TAG,
            "Copied $assetPath (${destination.length()} bytes)"
        )

        return destination
    }

    // Production speech function.
// Supports all chunks, male/female voices and playback speed.
    @Synchronized
    fun speak(
        text: String,
        language: String,
        voiceName: String,
        speed: Float = 1.0f,
        onComplete: ((String) -> Unit)? = null,
        onError: ((Exception) -> Unit)? = null
    ) {
        // Stop previous playback and create a new request ID.
        stopAudio()

        val requestId = speechRequestId.get()

        executor.execute {
            try {
                // Ignore outdated speech requests.
                if (requestId != speechRequestId.get() || released.get()) {
                    Log.i(TAG, "Ignoring outdated speech request")
                    return@execute
                }

                if (!isReady()) {
                    throw IllegalStateException(
                        "Indic Tiny TTS is not ready"
                    )
                }

                playbackStopRequested.set(false)

                val lang = when (language.lowercase()) {
                    "ta", "tamil" -> TAMIL
                    "en", "english" -> ENGLISH
                    else -> throw IllegalArgumentException(
                        "Unsupported language: $language"
                    )
                }

                val validVoices = if (lang == TAMIL) {
                    listOf("ta_F", "ta_M")
                } else {
                    listOf("en_lim_F", "en_lim_M")
                }

                require(voiceName in validVoices) {
                    "Invalid $lang voice: $voiceName"
                }

                val models = when (lang) {
                    TAMIL -> tamilModels
                    ENGLISH -> englishModels
                    else -> null
                } ?: throw IllegalStateException(
                    "$lang models are not loaded"
                )

                val actualSpeed = speed.coerceIn(0.5f, 2.0f)

                val config = JSONObject(models.configJson)
                val synthesis = config.getJSONObject("synthesis")

                val baseLengthScale = synthesis
                    .getJSONObject("length_scale")
                    .getDouble(voiceName)
                    .toFloat()

                // Higher speed means shorter duration.
                val lengthScale = baseLengthScale / actualSpeed

                val python = Python.getInstance()
                val frontend = python.getModule("bestie_tts_frontend")

                val jsonResult = frontend.callAttr(
                    "prepare_json",
                    text,
                    lang,
                    models.configJson
                ).toString()

                val json = JSONObject(jsonResult)
                val chunks = json.getJSONArray("chunks")

                if (chunks.length() == 0) {
                    throw IllegalStateException(
                        "No readable speech chunks generated"
                    )
                }

                val ids = config.getJSONObject("ids")

                val languageId = ids.getInt("language")

                val speakerId = ids
                    .getJSONObject("speakers")
                    .getInt(voiceName)

                val styleId = ids
                    .getJSONObject("styles")
                    .getInt("read")

                val sentencePause = synthesis
                    .optDouble("sentence_pause_s", 0.05)
                    .toFloat()
                    .coerceIn(0f, 1f)



                Log.i(
                    TAG,
                    "SPEECH START: language=$lang, voice=$voiceName, " +
                        "speed=$actualSpeed, chunks=${chunks.length()}"
                )

                for (index in 0 until chunks.length()) {

                    if (isRequestCancelled(requestId)) {
                        Log.i(TAG, "Speech request cancelled before chunk ${index + 1}")
                        return@execute
                    }

                    val chunk = chunks.getJSONObject(index)

                    val tokenArray = chunk.getJSONArray("tokens")

                    val tokens = LongArray(tokenArray.length()) { tokenIndex ->
                        tokenArray.getLong(tokenIndex)
                    }

                    if (tokens.isEmpty()) {
                        continue
                    }

                    Log.i(
                        TAG,
                        "SYNTHESIZING CHUNK ${index + 1}/${chunks.length()}: " +
                            "tokens=${tokens.size}"
                    )

                    val waveform = synthesizeChunk(
                        models = models,
                        tokens = tokens,
                        languageId = languageId,
                        speakerId = speakerId,
                        styleId = styleId,
                        lengthScale = lengthScale
                    )

                    if (isRequestCancelled(requestId)) {
                        Log.i(TAG, "Speech request cancelled after synthesis")
                        return@execute
                    }

                    Log.i(
                        TAG,
                        "CHUNK ${index + 1} READY: " +
                            "samples=${waveform.size}, " +
                            "duration=${waveform.size / 24000f}s"
                    )

                    playWaveform(waveform, requestId)

                    if (isRequestCancelled(requestId)) {
                        Log.i(TAG, "Speech request cancelled during playback")
                        return@execute
                    }

                    // Add a short pause between chunks without using AudioTrack.
                    if (
                        index < chunks.length() - 1 &&
                        sentencePause > 0f
                    ) {
                        var remainingPauseMs = (sentencePause * 1000).toLong()

                        while (
                            remainingPauseMs > 0 &&
                            !isRequestCancelled(requestId)
                        ) {
                            val waitMs = minOf(remainingPauseMs, 50L)
                            Thread.sleep(waitMs)
                            remainingPauseMs -= waitMs
                        }

                        if (isRequestCancelled(requestId)) {
                            Log.i(TAG, "Speech request cancelled during pause")
                            return@execute
                        }
                    }
                }

                if (
                    !released.get() &&
                    !playbackStopRequested.get()
                ) {
                    val message =
                        "Speech completed: language=$lang, " +
                            "voice=$voiceName, chunks=${chunks.length()}"

                    Log.i(TAG, "SPEECH COMPLETED: $message")

                    onComplete?.invoke(message)
                }

            } catch (e: Exception) {

                if (!isRequestCancelled(requestId)) {
                    Log.e(TAG, "INDIC TINY SPEECH FAILED", e)
                    onError?.invoke(e)
                }
            }
        }
    }


    // Retain the old test function so existing temporary test calls
// in MainActivity continue to work.
    fun testTextEncoder(
        language: String,
        text: String,
        onComplete: ((String) -> Unit)? = null,
        onError: ((Exception) -> Unit)? = null
    ) {
        val defaultVoice = when (language.lowercase()) {
            "ta", "tamil" -> "ta_F"
            "en", "english" -> "en_lim_F"
            else -> {
                onError?.invoke(
                    IllegalArgumentException("Unsupported language: $language")
                )
                return
            }
        }

        speak(
            text = text,
            language = language,
            voiceName = defaultVoice,
            speed = 1.0f,
            onComplete = onComplete,
            onError = onError
        )
    }


    // Synthesizes one text chunk using the selected speaker.
    private fun synthesizeChunk(
        models: LanguageModels,
        tokens: LongArray,
        languageId: Int,
        speakerId: Int,
        styleId: Int,
        lengthScale: Float
    ): FloatArray {

        val tokenTensor = OnnxTensor.createTensor(
            environment,
            LongBuffer.wrap(tokens),
            longArrayOf(1L, tokens.size.toLong())
        )

        val lengthTensor = OnnxTensor.createTensor(
            environment,
            LongBuffer.wrap(longArrayOf(tokens.size.toLong())),
            longArrayOf(1L)
        )

        val languageTensor = OnnxTensor.createTensor(
            environment,
            LongBuffer.wrap(longArrayOf(languageId.toLong())),
            longArrayOf(1L)
        )

        val speakerTensor = OnnxTensor.createTensor(
            environment,
            LongBuffer.wrap(longArrayOf(speakerId.toLong())),
            longArrayOf(1L)
        )

        val styleTensor = OnnxTensor.createTensor(
            environment,
            LongBuffer.wrap(longArrayOf(styleId.toLong())),
            longArrayOf(1L)
        )

        try {
            val inputs = mapOf(
                "tokens" to tokenTensor,
                "token_lengths" to lengthTensor,
                "language" to languageTensor,
                "speaker" to speakerTensor,
                "style" to styleTensor
            )

            models.encoder.run(inputs).use { result ->

                val muValue = result.get("mu_x")
                    .get().value as Array<Array<FloatArray>>

                val logwValue = result.get("logw")
                    .get().value as Array<Array<FloatArray>>

                val condValue = result.get("cond")
                    .get().value as Array<FloatArray>

                val muX = muValue[0]
                    .flatMap { it.toList() }
                    .toFloatArray()

                val logw = logwValue[0][0]

                val duration = calculateDurations(
                    logw = logw,
                    lengthScale = lengthScale
                )

                val regulated = lengthRegulate(
                    muX = muX,
                    channels = 100,
                    tokenDurations = duration.tokenDurations,
                    totalFrames = duration.totalFrames,
                    paddedFrames = duration.paddedFrames
                )

                val acoustic = decodeFlow(
                    models = models,
                    mu = regulated.mu,
                    mask = regulated.mask,
                    cond = condValue[0],
                    paddedFrames = duration.paddedFrames
                )

                val spectrum = runVocoder(
                    models = models,
                    acoustic = acoustic,
                    totalFrames = duration.totalFrames,
                    paddedFrames = duration.paddedFrames
                )

                return reconstructAudio(spectrum)
            }

        } finally {
            tokenTensor.close()
            lengthTensor.close()
            languageTensor.close()
            speakerTensor.close()
            styleTensor.close()
        }
    }
    private data class DurationResult(
        val tokenDurations: FloatArray,
        val totalFrames: Int,
        val paddedFrames: Int
    )

    private fun calculateDurations(
        logw: FloatArray,
        lengthScale: Float,
        frameMultiple: Int = 2
    ): DurationResult {

        require(logw.isNotEmpty()) {
            "Duration prediction is empty"
        }

        require(lengthScale > 0f) {
            "Length scale must be positive"
        }

        require(frameMultiple > 0) {
            "Frame multiple must be positive"
        }

        // Match the official NumPy FP32 duration calculation.
        val durations = FloatArray(logw.size)

        for (i in logw.indices) {
            val predicted = exp(logw[i])
            durations[i] = ceil(predicted.toDouble()).toFloat() * lengthScale
        }

        val total = durations.sumOf { it.toDouble() }

        val totalFrames = max(total.toFloat(), 1f).toInt()

        val paddedFrames =
            ((totalFrames + frameMultiple - 1) / frameMultiple) *
                frameMultiple

        return DurationResult(
            tokenDurations = durations,
            totalFrames = totalFrames,
            paddedFrames = paddedFrames
        )
    }

    private data class LengthRegulationResult(
        val mu: FloatArray,
        val mask: FloatArray
    )

    private fun lengthRegulate(
        muX: FloatArray,
        channels: Int,
        tokenDurations: FloatArray,
        totalFrames: Int,
        paddedFrames: Int
    ): LengthRegulationResult {

        require(channels > 0)
        require(tokenDurations.isNotEmpty())

        require(muX.size == channels * tokenDurations.size) {
            "Encoder output dimensions do not match token durations"
        }

        // Match the official cumulative duration calculation.
        val cumulative = FloatArray(tokenDurations.size)
        var runningTotal = 0.0

        for (i in tokenDurations.indices) {
            runningTotal += tokenDurations[i].toDouble()
            cumulative[i] = runningTotal.toFloat()
        }

        // Output layout: [channels, paddedFrames]
        val output = FloatArray(channels * paddedFrames)
        val mask = FloatArray(paddedFrames)

        for (frame in 0 until paddedFrames) {

            if (frame >= totalFrames) {
                continue
            }

            mask[frame] = 1f

            // Equivalent to NumPy searchsorted(side="right").
            var tokenIndex = 0

            while (
                tokenIndex < cumulative.size &&
                cumulative[tokenIndex] <= frame.toFloat()
            ) {
                tokenIndex++
            }

            if (tokenIndex >= tokenDurations.size) {
                continue
            }

            for (channel in 0 until channels) {

                val sourceIndex =
                    channel * tokenDurations.size + tokenIndex

                val destinationIndex =
                    channel * paddedFrames + frame

                output[destinationIndex] = muX[sourceIndex]
            }
        }

        return LengthRegulationResult(
            mu = output,
            mask = mask
        )
    }

    private fun decodeFlow(
        models: LanguageModels,
        mu: FloatArray,
        mask: FloatArray,
        cond: FloatArray,
        paddedFrames: Int,
        temperature: Float = 0.667f
    ): FloatArray {

        val channels = 100
        val steps = 4

        require(mu.size == channels * paddedFrames)
        require(mask.size == paddedFrames)
        require(cond.size == 112)

        // Generate Gaussian noise.
        val random = Random.Default
        val x = FloatArray(channels * paddedFrames)

        for (i in x.indices step 2) {
            val u1 = random.nextDouble().coerceAtLeast(1e-12)
            val u2 = random.nextDouble()

            val radius = sqrt(-2.0 * kotlin.math.ln(u1))
            val angle = 2.0 * PI * u2

            x[i] = (radius * cos(angle) * temperature).toFloat()

            if (i + 1 < x.size) {
                x[i + 1] =
                    (radius * sin(angle) * temperature).toFloat()
            }
        }

        val muTensor = OnnxTensor.createTensor(
            environment,
            java.nio.FloatBuffer.wrap(mu),
            longArrayOf(1L, channels.toLong(), paddedFrames.toLong())
        )

        val maskTensor = OnnxTensor.createTensor(
            environment,
            java.nio.FloatBuffer.wrap(mask),
            longArrayOf(1L, 1L, paddedFrames.toLong())
        )

        val condTensor = OnnxTensor.createTensor(
            environment,
            java.nio.FloatBuffer.wrap(cond),
            longArrayOf(1L, 112L)
        )

        try {

            // Four Euler integration steps from 0 to 1.
            for (step in 0 until steps) {

                val t = step.toFloat() / steps
                val nextT = (step + 1).toFloat() / steps
                val dt = nextT - t

                val xTensor = OnnxTensor.createTensor(
                    environment,
                    java.nio.FloatBuffer.wrap(x),
                    longArrayOf(1L, channels.toLong(), paddedFrames.toLong())
                )

                val tTensor = OnnxTensor.createTensor(
                    environment,
                    java.nio.FloatBuffer.wrap(floatArrayOf(t)),
                    longArrayOf(1L)
                )

                try {

                    val inputs = mapOf(
                        "x" to xTensor,
                        "mask" to maskTensor,
                        "mu" to muTensor,
                        "t" to tTensor,
                        "cond" to condTensor
                    )

                    models.flow.run(inputs).use { result ->

                        val velocity = result.get("v")
                            .get().value as Array<Array<FloatArray>>

                        val velocityFlat = velocity[0]
                            .flatMap { it.toList() }
                            .toFloatArray()

                        require(velocityFlat.size == x.size) {
                            "Flow decoder output size mismatch"
                        }

                        // Euler update: x = x + dt * velocity
                        for (i in x.indices) {
                            x[i] += dt * velocityFlat[i]
                        }
                    }

                } finally {
                    xTensor.close()
                    tTensor.close()
                }

                Log.i(
                    TAG,
                    "Flow decoder step ${step + 1}/$steps completed"
                )
            }

        } finally {
            muTensor.close()
            maskTensor.close()
            condTensor.close()
        }

        return x
    }

    private data class VocoderResult(
        val real: FloatArray,
        val imag: FloatArray,
        val frequencyBins: Int,
        val frames: Int
    )

    private fun runVocoder(
        models: LanguageModels,
        acoustic: FloatArray,
        totalFrames: Int,
        paddedFrames: Int
    ): VocoderResult {

        val channels = 100

        require(acoustic.size == channels * paddedFrames)
        require(totalFrames > 0 && totalFrames <= paddedFrames)

        // Read mel normalization values from the model config.
        val config = JSONObject(models.configJson)
        val melStats = config.getJSONArray("mel_stats")

        val melMean = melStats.getDouble(0).toFloat()
        val melStd = melStats.getDouble(1).toFloat()

        // Trim padding and denormalize the mel features.
        val mel = FloatArray(channels * totalFrames)

        for (channel in 0 until channels) {
            for (frame in 0 until totalFrames) {

                val sourceIndex = channel * paddedFrames + frame
                val destinationIndex = channel * totalFrames + frame

                mel[destinationIndex] =
                    acoustic[sourceIndex] * melStd + melMean
            }
        }

        val melTensor = OnnxTensor.createTensor(
            environment,
            java.nio.FloatBuffer.wrap(mel),
            longArrayOf(1L, channels.toLong(), totalFrames.toLong())
        )

        try {

            val inputs = mapOf(
                "mel" to melTensor
            )

            models.vocoder.run(inputs).use { result ->

                val realValue = result.get("real")
                    .get().value as Array<Array<FloatArray>>

                val imagValue = result.get("imag")
                    .get().value as Array<Array<FloatArray>>

                val real = realValue[0]
                    .flatMap { it.toList() }
                    .toFloatArray()

                val imag = imagValue[0]
                    .flatMap { it.toList() }
                    .toFloatArray()

                val frequencyBins = realValue[0].size

                require(real.size == frequencyBins * totalFrames) {
                    "Vocoder real output dimensions are incorrect"
                }

                require(imag.size == frequencyBins * totalFrames) {
                    "Vocoder imaginary output dimensions are incorrect"
                }

                require(real.all { it.isFinite() }) {
                    "Vocoder real output contains invalid values"
                }

                require(imag.all { it.isFinite() }) {
                    "Vocoder imaginary output contains invalid values"
                }

                Log.i(
                    TAG,
                    "VOCODER SUCCESS: real=${real.size}, imag=${imag.size}, " +
                        "frequencyBins=$frequencyBins, frames=$totalFrames"
                )

                return VocoderResult(
                    real = real,
                    imag = imag,
                    frequencyBins = frequencyBins,
                    frames = totalFrames
                )
            }

        } finally {
            melTensor.close()
        }
    }

    private fun reconstructAudio(
        spectrum: VocoderResult
    ): FloatArray {

        val nFft = 1024
        val hopLength = 256
        val frames = spectrum.frames
        val frequencyBins = spectrum.frequencyBins

        require(frequencyBins == 513) {
            "Expected 513 frequency bins, got $frequencyBins"
        }

        require(spectrum.real.size == frequencyBins * frames)
        require(spectrum.imag.size == frequencyBins * frames)

        // Overlap-add output buffer.
        val outputLength = nFft + hopLength * (frames - 1)

        val output = DoubleArray(outputLength)
        val envelope = DoubleArray(outputLength)

        // Periodic Hann window.
        val window = DoubleArray(nFft) { index ->
            0.5 - 0.5 * cos(2.0 * PI * index / nFft)
        }

        // Process each spectrogram frame.
        for (frame in 0 until frames) {

            val real = DoubleArray(nFft)
            val imag = DoubleArray(nFft)

            // Copy the positive-frequency spectrum.
            for (bin in 0 until frequencyBins) {

                val index = bin * frames + frame

                real[bin] = spectrum.real[index].toDouble()
                imag[bin] = spectrum.imag[index].toDouble()
            }

            // DC and Nyquist bins must be real-valued.
            imag[0] = 0.0
            imag[nFft / 2] = 0.0

            // Reconstruct the negative-frequency spectrum
            // using conjugate symmetry.
            for (bin in 1 until nFft / 2) {

                real[nFft - bin] = real[bin]
                imag[nFft - bin] = -imag[bin]
            }

            // Inverse FFT.
            inverseFft(real, imag)

            val offset = frame * hopLength

            // Apply Hann window and overlap-add.
            for (i in 0 until nFft) {

                val sample = real[i] * window[i]

                output[offset + i] += sample

                envelope[offset + i] += window[i] * window[i]
            }
        }

        // Normalize overlap-add envelope.
        for (i in output.indices) {

            if (envelope[i] > 1e-11) {
                output[i] /= envelope[i]
            } else {
                output[i] = 0.0
            }
        }

        // Remove center padding.
        val trim = nFft / 2
        val audioLength = outputLength - nFft

        require(audioLength > 0)

        val audio = FloatArray(audioLength)

        for (i in audio.indices) {
            audio[i] = output[i + trim].toFloat()
        }

        // Check reconstructed waveform.
        require(audio.all { it.isFinite() }) {
            "Reconstructed audio contains invalid values"
        }

        // Conservative audio normalization.
        var peakAmplitude = 0f

        for (sample in audio) {
            peakAmplitude = max(
                peakAmplitude,
                kotlin.math.abs(sample)
            )
        }

// Only reduce volume when necessary.
// Never amplify quiet audio.
        if (peakAmplitude > 0.85f) {
            val normalizationGain = 0.85f / peakAmplitude

            for (i in audio.indices) {
                audio[i] *= normalizationGain
            }
        }

        Log.i(
            TAG,
            "AUDIO NORMALIZATION: originalPeak=$peakAmplitude, targetMaximum=0.85"
        )

        if (peakAmplitude > 0f) {
            val normalizationGain = 0.95f / peakAmplitude

            for (i in audio.indices) {
                audio[i] *= normalizationGain
            }
        }

        Log.i(
            TAG,
            "AUDIO NORMALIZATION: originalPeak=$peakAmplitude, targetPeak=0.95"
        )

        Log.i(
            TAG,
            "iSTFT SUCCESS: samples=${audio.size}, " +
                "duration=${audio.size / 24000f} seconds"
        )

        return audio
    }

    private fun inverseFft(
        real: DoubleArray,
        imag: DoubleArray
    ) {

        val n = real.size

        require(n == imag.size)
        require(n > 0 && (n and (n - 1)) == 0) {
            "FFT size must be a power of two"
        }

        // Bit-reversal permutation.
        var j = 0

        for (i in 1 until n) {

            var bit = n shr 1

            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }

            j = j xor bit

            if (i < j) {

                val tempReal = real[i]
                real[i] = real[j]
                real[j] = tempReal

                val tempImag = imag[i]
                imag[i] = imag[j]
                imag[j] = tempImag
            }
        }

        // Inverse FFT butterfly operations.
        var size = 2

        while (size <= n) {

            val halfSize = size / 2
            val angleStep = 2.0 * PI / size

            for (start in 0 until n step size) {

                for (k in 0 until halfSize) {

                    val angle = angleStep * k

                    val wr = cos(angle)
                    val wi = sin(angle)

                    val even = start + k
                    val odd = even + halfSize

                    val oddReal =
                        wr * real[odd] - wi * imag[odd]

                    val oddImag =
                        wr * imag[odd] + wi * real[odd]

                    val evenReal = real[even]
                    val evenImag = imag[even]

                    real[even] = evenReal + oddReal
                    imag[even] = evenImag + oddImag

                    real[odd] = evenReal - oddReal
                    imag[odd] = evenImag - oddImag
                }
            }

            size = size shl 1
        }

        // Normalize inverse FFT.
        for (i in 0 until n) {
            real[i] /= n.toDouble()
            imag[i] /= n.toDouble()
        }
    }

    @Synchronized
    fun stopAudio() {
        // Invalidate all previously queued or running speech requests.
        speechRequestId.incrementAndGet()

        playbackStopRequested.set(true)

        val track = activeAudioTrack

        if (track != null) {
            try {
                if (track.state == AudioTrack.STATE_INITIALIZED) {
                    track.pause()
                    track.flush()
                }
            } catch (e: Exception) {
                Log.w(TAG, "Audio stop warning: ${e.message}")
            }
        }

        Log.i(TAG, "STOP REQUESTED")
    }


    private fun playWaveform(
        waveform: FloatArray,
        requestId: Long
    ) {
        if (waveform.isEmpty()) return

        val sampleRate = 24000
        val channelConfig = AudioFormat.CHANNEL_OUT_MONO
        val encoding = AudioFormat.ENCODING_PCM_FLOAT

        var track: AudioTrack? = null

        try {
            if (isRequestCancelled(requestId)) return

            val minBufferBytes = AudioTrack.getMinBufferSize(
                sampleRate,
                channelConfig,
                encoding
            )

            if (minBufferBytes <= 0) {
                throw IllegalStateException(
                    "Float PCM audio buffer is not supported"
                )
            }

            val bufferBytes = maxOf(minBufferBytes * 2, 8192)

            val audioFormat = AudioFormat.Builder()
                .setSampleRate(sampleRate)
                .setChannelMask(channelConfig)
                .setEncoding(encoding)
                .build()

            val audioAttributes = AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()

            val audioTrack = AudioTrack.Builder()
                .setAudioAttributes(audioAttributes)
                .setAudioFormat(audioFormat)
                .setBufferSizeInBytes(bufferBytes)
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()

            track = audioTrack

            if (audioTrack.state != AudioTrack.STATE_INITIALIZED) {
                throw IllegalStateException(
                    "Float PCM AudioTrack initialization failed"
                )
            }

            // Register the active AudioTrack so stopAudio() can access it.
            activeAudioTrack = audioTrack

            if (isRequestCancelled(requestId)) return

            audioTrack.play()

            val chunkSize = 2048
            var offset = 0

            while (offset < waveform.size) {

                if (isRequestCancelled(requestId)) {
                    Log.i(TAG, "Audio playback cancelled during writing")
                    break
                }

                val count = minOf(
                    chunkSize,
                    waveform.size - offset
                )

                val written = audioTrack.write(
                    waveform,
                    offset,
                    count,
                    AudioTrack.WRITE_BLOCKING
                )

                if (written < 0) {
                    throw IllegalStateException(
                        "Float PCM audio write failed: $written"
                    )
                }

                if (written == 0) {
                    Thread.sleep(10)
                    continue
                }

                offset += written
            }

            // Wait until submitted audio finishes playing.
            if (!isRequestCancelled(requestId)) {

                val submittedSamples = offset
                var lastPlaybackPosition = 0
                var lastProgressTime = System.currentTimeMillis()

                while (
                    audioTrack.playbackHeadPosition < submittedSamples
                ) {

                    if (isRequestCancelled(requestId)) {
                        Log.i(TAG, "Audio playback cancelled during waiting")
                        break
                    }

                    val currentPosition =
                        audioTrack.playbackHeadPosition

                    if (currentPosition > lastPlaybackPosition) {
                        lastPlaybackPosition = currentPosition
                        lastProgressTime = System.currentTimeMillis()
                    }

                    if (
                        System.currentTimeMillis() -
                        lastProgressTime > 5000
                    ) {
                        throw IllegalStateException(
                            "Float PCM playback timeout"
                        )
                    }

                    Thread.sleep(10)
                }
            }

        } finally {

            // Remove the active reference only if it belongs to this track.
            val currentTrack = track

            if (currentTrack != null) {

                if (activeAudioTrack === currentTrack) {
                    activeAudioTrack = null
                }

                try {
                    if (
                        currentTrack.state == AudioTrack.STATE_INITIALIZED
                    ) {
                        if (
                            currentTrack.playState ==
                            AudioTrack.PLAYSTATE_PLAYING
                        ) {
                            currentTrack.pause()
                        }

                        currentTrack.flush()
                        currentTrack.stop()
                    }

                    currentTrack.release()

                } catch (e: Exception) {
                    Log.w(
                        TAG,
                        "AudioTrack cleanup warning: ${e.message}"
                    )
                }
            }
        }
    }

    fun isReady(): Boolean {
        return initialized && !released.get()
    }

    @Synchronized
    fun release() {

        if (!released.compareAndSet(false, true)) return

        initialized = false

        // Stop active playback and invalidate pending speech.
        stopAudio()

        Log.i(TAG, "Indic Tiny TTS release requested")

        executor.execute {

            closeLanguage(tamilModels)
            tamilModels = null

            closeLanguage(englishModels)
            englishModels = null

            Log.i(TAG, "Indic Tiny TTS models released")
        }

        executor.shutdown()
    }

    private fun closeLanguage(
        models: LanguageModels?
    ) {

        if (models == null) return

        try {
            models.encoder.close()
        } catch (_: Throwable) {
        }

        try {
            models.flow.close()
        } catch (_: Throwable) {
        }

        try {
            models.vocoder.close()
        } catch (_: Throwable) {
        }
    }
}
