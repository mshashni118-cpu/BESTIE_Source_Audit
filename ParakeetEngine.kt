package com.example.llama

import android.content.Context
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Offline Parakeet Tamil Kili ONNX recognizer.
 *
 * Input audio must be normalized mono FloatArray audio at 16 kHz.
 * Model files are read from:
 *   context.getExternalFilesDir(null)/parakeet
 *
 * This class contains no Activity/UI code. Call initialize() off the
 * main thread, then call transcribeFloatSamples() on a worker thread.
 */
class ParakeetEngine(
    context: Context,
    private val numThreads: Int = 4
) {
    companion object {
        private const val TAG = "BESTIE_PARAKEET"

        private const val SAMPLE_RATE = 16000
        private const val FFT_SIZE = 512
        private const val HOP_LENGTH = 160
        private const val MEL_COUNT = 128
        private const val FFT_BINS = 257

        private const val HIDDEN_SIZE = 640
        private const val BLANK_ID = 10236
        private const val VOCAB_SIZE = 10242

        private const val PREEMPHASIS = 0.97f
        private const val LOG_GUARD = 5.960464477539063e-08f
        private const val STD_EPS = 1.0e-5f
        private const val MAX_AUDIO_SAMPLES = SAMPLE_RATE * 40
        private const val MAX_TOKENS = 10000
    }

    private val modelDirectory: File = File(
        context.getExternalFilesDir(null) ?: context.filesDir,
        "parakeet"
    )

    private val environment: OrtEnvironment by lazy {
        OrtEnvironment.getEnvironment()
    }

    private var sessionOptions: OrtSession.SessionOptions? = null
    private var encoderSession: OrtSession? = null
    private var predSession: OrtSession? = null
    private var jointSession: OrtSession? = null

    private var melFilter = FloatArray(0)
    private var window = FloatArray(0)
    private var pieces: List<String> = emptyList()

    @Volatile
    private var ready = false

    @Volatile
    private var released = false

    @Synchronized
    @Throws(Exception::class)
    fun initialize(): Boolean {
        if (released) throw IllegalStateException("ParakeetEngine has been released.")
        if (ready) return true
        BestieLogger.info(
            TAG,
            "Parakeet initialization started"
        )

        val required = listOf(
            "encoder_int8.onnx",
            "encoder_int8.onnx.data",
            "pred.onnx",
            "joint.onnx",
            "frontend.bin",
            "meta.json"
        )

        for (name in required) {
            val file = File(modelDirectory, name)
            if (!file.exists() || file.length() == 0L) {

                BestieLogger.error(
                    TAG,
                    "Parakeet initialization failed: required model file missing: $name"
                )

                throw IllegalStateException(
                    "Missing Parakeet model file: $name\nExpected: ${modelDirectory.absolutePath}"
                )
            }
        }

        loadFrontend()

        val options = OrtSession.SessionOptions()
        options.setIntraOpNumThreads(numThreads)
        sessionOptions = options

        try {
            encoderSession = environment.createSession(
                File(modelDirectory, "encoder_int8.onnx").absolutePath,
                options
            )
            predSession = environment.createSession(
                File(modelDirectory, "pred.onnx").absolutePath,
                options
            )
            jointSession = environment.createSession(
                File(modelDirectory, "joint.onnx").absolutePath,
                options
            )

            ready = true
            Log.i(TAG, "Parakeet ONNX engine ready. ORT ${environment.version}")
            BestieLogger.info(
                TAG,
                "Parakeet ONNX engine initialized successfully"
            )
            return true
        } catch (t: Throwable) {

            BestieLogger.error(
                TAG,
                "Parakeet ONNX initialization failed",
                t
            )

            closeSessions()
            throw t
        }
    }

    /**
     * Transcribes normalized mono FloatArray audio sampled at 16 kHz.
     * The caller must invoke this method from a background thread.
     */
    @Synchronized
    @Throws(Exception::class)
    fun transcribeFloatSamples(samples: FloatArray, sampleRate: Int = SAMPLE_RATE): String {
        if (released) throw IllegalStateException("ParakeetEngine has been released.")
        if (!ready) throw IllegalStateException("ParakeetEngine is not initialized.")
        if (sampleRate != SAMPLE_RATE) {
            throw IllegalArgumentException("Parakeet requires 16000 Hz audio; received $sampleRate Hz.")
        }
        if (samples.isEmpty()) return ""
        if (samples.size > MAX_AUDIO_SAMPLES) {
            throw IllegalArgumentException("Audio is longer than 60 seconds.")
        }

        val audio = FloatArray(samples.size) { i ->
            samples[i].coerceIn(-1.0f, 1.0f)
        }

        return try {

            val (features, featureLength) = extractFeatures(audio)
            val encoded = runEncoder(features, featureLength)
            val tokenIds = decode(encoded.first, encoded.second)

            tokenIdsToText(tokenIds)

        } catch (t: Throwable) {

            BestieLogger.error(
                TAG,
                "Parakeet speech transcription failed",
                t
            )

            throw t
        }
    }

    fun isReady(): Boolean = ready && !released

    fun modelDirectoryPath(): String = modelDirectory.absolutePath

    private fun loadFrontend() {
        val bytes = File(modelDirectory, "frontend.bin").readBytes()
        val expectedFloats = MEL_COUNT * FFT_BINS + 400
        if (bytes.size != expectedFloats * 4) {
            throw IllegalStateException("Invalid frontend.bin size: ${bytes.size}")
        }

        val buffer = ByteBuffer.wrap(bytes)
            .order(ByteOrder.LITTLE_ENDIAN)
            .asFloatBuffer()

        melFilter = FloatArray(MEL_COUNT * FFT_BINS)
        buffer.get(melFilter)

        window = FloatArray(400)
        buffer.get(window)

        val json = JSONObject(File(modelDirectory, "meta.json").readText())
        val array = json.getJSONArray("pieces")
        pieces = List(array.length()) { array.getString(it) }

        if (pieces.size != 10236) {
            throw IllegalStateException("Unexpected tokenizer size: ${pieces.size}")
        }
    }

    private fun extractFeatures(audio: FloatArray): Pair<FloatArray, Int> {
        val sampleCount = audio.size
        if (sampleCount == 0) return Pair(FloatArray(0), 0)

        val emphasized = FloatArray(sampleCount)
        emphasized[0] = audio[0]
        for (i in 1 until sampleCount) {
            emphasized[i] = audio[i] - PREEMPHASIS * audio[i - 1]
        }

        val validFrames = max(sampleCount / HOP_LENGTH, 1)
        val totalFrames = sampleCount / HOP_LENGTH + 1

        val window512 = FloatArray(FFT_SIZE)
        val windowOffset = (FFT_SIZE - window.size) / 2
        for (i in window.indices) {
            window512[windowOffset + i] = window[i]
        }

        val mel = FloatArray(MEL_COUNT * totalFrames)
        val real = DoubleArray(FFT_SIZE)
        val imag = DoubleArray(FFT_SIZE)
        val power = FloatArray(FFT_BINS)

        for (frame in 0 until totalFrames) {
            real.fill(0.0)
            imag.fill(0.0)
            val start = frame * HOP_LENGTH

            for (i in 0 until FFT_SIZE) {
                val audioIndex = start + i - FFT_SIZE / 2
                val sample = if (audioIndex >= 0 && audioIndex < sampleCount) {
                    emphasized[audioIndex]
                } else {
                    0f
                }
                real[i] = sample.toDouble() * window512[i]
            }

            fft(real, imag)

            for (i in 0 until FFT_BINS) {
                power[i] = (real[i] * real[i] + imag[i] * imag[i]).toFloat()
            }

            for (m in 0 until MEL_COUNT) {
                var sum = 0f
                val base = m * FFT_BINS
                for (k in 0 until FFT_BINS) {
                    sum += melFilter[base + k] * power[k]
                }
                mel[m * totalFrames + frame] = ln(sum + LOG_GUARD)
            }
        }

        for (m in 0 until MEL_COUNT) {
            var mean = 0.0
            for (t in 0 until validFrames) {
                mean += mel[m * totalFrames + t]
            }
            mean /= validFrames

            var variance = 0.0
            for (t in 0 until validFrames) {
                val difference = mel[m * totalFrames + t] - mean
                variance += difference * difference
            }
            variance /= max(validFrames - 1, 1)

            val std = sqrt(variance).toFloat() + STD_EPS

            for (t in 0 until validFrames) {
                val index = m * totalFrames + t
                mel[index] = (mel[index] - mean.toFloat()) / std
            }
            for (t in validFrames until totalFrames) {
                mel[m * totalFrames + t] = 0f
            }
        }

        return Pair(mel, validFrames)
    }

    private fun fft(real: DoubleArray, imag: DoubleArray) {
        val n = real.size
        var j = 0

        for (i in 1 until n) {
            var bit = n shr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit

            if (i < j) {
                val tr = real[i]
                real[i] = real[j]
                real[j] = tr

                val ti = imag[i]
                imag[i] = imag[j]
                imag[j] = ti
            }
        }

        var length = 2
        while (length <= n) {
            val angle = -2.0 * Math.PI / length
            val wLengthReal = cos(angle)
            val wLengthImag = sin(angle)
            val half = length / 2
            var start = 0

            while (start < n) {
                var wReal = 1.0
                var wImag = 0.0

                for (k in 0 until half) {
                    val even = start + k
                    val odd = even + half

                    val oddReal = real[odd] * wReal - imag[odd] * wImag
                    val oddImag = real[odd] * wImag + imag[odd] * wReal

                    real[odd] = real[even] - oddReal
                    imag[odd] = imag[even] - oddImag
                    real[even] += oddReal
                    imag[even] += oddImag

                    val nextReal = wReal * wLengthReal - wImag * wLengthImag
                    val nextImag = wReal * wLengthImag + wImag * wLengthReal
                    wReal = nextReal
                    wImag = nextImag
                }
                start += length
            }
            length = length shl 1
        }
    }

    private fun runEncoder(features: FloatArray, featureLength: Int): Pair<FloatArray, Int> {
        val totalFrames = features.size / MEL_COUNT

        val tensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(features),
            longArrayOf(1, MEL_COUNT.toLong(), totalFrames.toLong())
        )
        val lengthTensor = OnnxTensor.createTensor(
            environment,
            LongBuffer.wrap(longArrayOf(featureLength.toLong())),
            longArrayOf(1)
        )

        try {
            val result = encoderSession!!.run(
                mapOf("feats" to tensor, "flen" to lengthTensor)
            )
            result.use {
                val encoded = flatten(result.get("f").get().value)
                val lengthValues = flatten(result.get("n").get().value)
                val encodedLength = lengthValues[0].toInt()

                if (encodedLength <= 0 || encodedLength * HIDDEN_SIZE > encoded.size) {
                    throw IllegalStateException("Invalid encoder output length: $encodedLength")
                }
                return Pair(encoded, encodedLength)
            }
        } finally {
            tensor.close()
            lengthTensor.close()
        }
    }

    private fun decode(encoded: FloatArray, encodedLength: Int): List<Int> {
        val tokenIds = mutableListOf<Int>()
        var h = FloatArray(2 * HIDDEN_SIZE)
        var c = FloatArray(2 * HIDDEN_SIZE)

        var prediction = runPrediction(BLANK_ID, h, c)
        var g = prediction.first
        h = prediction.second.first
        c = prediction.second.second

        var t = 0
        var symbols = 0

        while (t < encodedLength) {
            val frame = encoded.copyOfRange(
                t * HIDDEN_SIZE,
                (t + 1) * HIDDEN_SIZE
            )
            val logits = runJoint(frame, g)

            var bestToken = 0
            var bestScore = Float.NEGATIVE_INFINITY
            for (i in 0..BLANK_ID) {
                if (logits[i] > bestScore) {
                    bestScore = logits[i]
                    bestToken = i
                }
            }

            var bestDuration = 0
            var durationScore = Float.NEGATIVE_INFINITY
            for (i in 0..4) {
                val score = logits[BLANK_ID + 1 + i]
                if (score > durationScore) {
                    durationScore = score
                    bestDuration = i
                }
            }

            if (bestToken == BLANK_ID) {
                t += max(bestDuration, 1)
                symbols = 0
                continue
            }

            tokenIds.add(bestToken)
            prediction = runPrediction(bestToken, h, c)
            g = prediction.first
            h = prediction.second.first
            c = prediction.second.second

            if (bestDuration == 0) {
                symbols++
                if (symbols >= 10) {
                    t++
                    symbols = 0
                }
            } else {
                t += bestDuration
                symbols = 0
            }

            if (tokenIds.size > MAX_TOKENS) {
                throw IllegalStateException("Decoder token limit exceeded.")
            }
        }

        return tokenIds
    }

    private fun runPrediction(
        label: Int,
        h: FloatArray,
        c: FloatArray
    ): Pair<FloatArray, Pair<FloatArray, FloatArray>> {
        val labelTensor = OnnxTensor.createTensor(
            environment,
            LongBuffer.wrap(longArrayOf(label.toLong())),
            longArrayOf(1, 1)
        )
        val hTensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(h),
            longArrayOf(2, 1, HIDDEN_SIZE.toLong())
        )
        val cTensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(c),
            longArrayOf(2, 1, HIDDEN_SIZE.toLong())
        )

        try {
            val result = predSession!!.run(
                mapOf("label" to labelTensor, "h" to hTensor, "c" to cTensor)
            )
            result.use {
                val g = flatten(result.get("g").get().value)
                val h2 = flatten(result.get("h2").get().value)
                val c2 = flatten(result.get("c2").get().value)
                return Pair(g, Pair(h2, c2))
            }
        } finally {
            labelTensor.close()
            hTensor.close()
            cTensor.close()
        }
    }

    private fun runJoint(frame: FloatArray, prediction: FloatArray): FloatArray {
        val fTensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(frame),
            longArrayOf(1, HIDDEN_SIZE.toLong())
        )
        val gTensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(prediction),
            longArrayOf(1, HIDDEN_SIZE.toLong())
        )

        try {
            val result = jointSession!!.run(mapOf("f" to fTensor, "g" to gTensor))
            result.use {
                val logits = flatten(result.get("logits").get().value)
                if (logits.size != VOCAB_SIZE) {
                    throw IllegalStateException("Unexpected joint output: ${logits.size}")
                }
                return logits
            }
        } finally {
            fTensor.close()
            gTensor.close()
        }
    }

    private fun flatten(value: Any): FloatArray {
        val output = ArrayList<Float>()

        fun collect(item: Any?) {
            when (item) {
                null -> return
                is Number -> output.add(item.toFloat())
                else -> {
                    if (item.javaClass.isArray) {
                        val length = java.lang.reflect.Array.getLength(item)
                        for (i in 0 until length) {
                            collect(java.lang.reflect.Array.get(item, i))
                        }
                    }
                }
            }
        }

        collect(value)
        return output.toFloatArray()
    }

    private fun tokenIdsToText(tokenIds: List<Int>): String {
        val result = StringBuilder()
        for (id in tokenIds) {
            if (id in pieces.indices) result.append(pieces[id])
        }
        return result.toString().replace("▁", " ").trim()
    }

    @Synchronized
    fun release() {
        if (released) return
        released = true
        ready = false
        closeSessions()
        melFilter = FloatArray(0)
        window = FloatArray(0)
        pieces = emptyList()
        Log.i(TAG, "Parakeet engine released")
    }

    private fun closeSessions() {
        try { jointSession?.close() } catch (_: Throwable) {}
        try { predSession?.close() } catch (_: Throwable) {}
        try { encoderSession?.close() } catch (_: Throwable) {}
        jointSession = null
        predSession = null
        encoderSession = null

        try { sessionOptions?.close() } catch (_: Throwable) {}
        sessionOptions = null
    }
}
