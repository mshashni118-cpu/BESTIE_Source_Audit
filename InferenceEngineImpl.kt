package com.arm.aichat.internal

import com.arm.aichat.ConversationTurn
import android.content.Context
import android.util.Log
import com.arm.aichat.InferenceEngine
import com.arm.aichat.UnsupportedArchitectureException
import com.arm.aichat.SamplingSettings
import dalvik.annotation.optimization.FastNative
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException

internal class InferenceEngineImpl private constructor(
    private val nativeLibDir: String
) : InferenceEngine {

    companion object {
        private val TAG = InferenceEngineImpl::class.java.simpleName

        @Volatile
        private var instance: InferenceEngine? = null

        internal fun getInstance(context: Context) =
            instance ?: synchronized(this) {
                val nativeLibDir = context.applicationInfo.nativeLibraryDir

                require(nativeLibDir.isNotBlank()) {
                    "Expected a valid native library path!"
                }

                try {
                    Log.i(TAG, "Instantiating InferenceEngineImpl...")
                    InferenceEngineImpl(nativeLibDir).also {
                        instance = it
                    }
                } catch (e: UnsatisfiedLinkError) {
                    Log.e(TAG, "Failed to load native library", e)
                    throw e
                }
            }
    }

    @FastNative
    private external fun init(nativeLibDir: String)

    @FastNative
    private external fun load(modelPath: String): Int

    @FastNative
    private external fun prepare(): Int

    @FastNative
    private external fun setSamplingSettings(
        temperature: Float,
        topP: Float,
        topK: Int,
        repeatPenalty: Float
    ): Int

    @FastNative
    private external fun systemInfo(): String

    @FastNative
    private external fun benchModel(
        pp: Int,
        tg: Int,
        pl: Int,
        nr: Int
    ): String

    @FastNative
    private external fun processSystemPrompt(systemPrompt: String): Int
    private external fun restoreConversationNative(
        systemPrompt: String,
        roles: Array<String>,
        contents: Array<String>
    ): Int

    @FastNative
    private external fun processUserPrompt(
        userPrompt: String,
        predictLength: Int
    ): Int

    @FastNative
    private external fun generateNextToken(): String?

    @FastNative
    private external fun unload()

    @FastNative
    private external fun shutdown()

    private val _state =
        MutableStateFlow<InferenceEngine.State>(
            InferenceEngine.State.Uninitialized
        )

    override val state: StateFlow<InferenceEngine.State> =
        _state.asStateFlow()

    private var _readyForSystemPrompt = false
    private var samplingSettings = SamplingSettings()
    private var currentSystemPrompt: String = ""

    @Volatile
    private var _cancelGeneration = false

    @OptIn(ExperimentalCoroutinesApi::class)
    private val llamaDispatcher =
        Dispatchers.IO.limitedParallelism(1)

    private val llamaScope =
        CoroutineScope(llamaDispatcher + SupervisorJob())

    init {
        llamaScope.launch {
            try {
                check(
                    _state.value is InferenceEngine.State.Uninitialized
                ) {
                    "Cannot load native library in ${_state.value.javaClass.simpleName}!"
                }

                _state.value = InferenceEngine.State.Initializing

                Log.i(TAG, "Loading native library...")

                System.loadLibrary("ai-chat")

                init(nativeLibDir)

                _state.value = InferenceEngine.State.Initialized

                Log.i(
                    TAG,
                    "Native library loaded! System info:\n${systemInfo()}"
                )

            } catch (e: Exception) {
                Log.e(TAG, "Failed to load native library", e)
                throw e
            }
        }
    }

    override suspend fun loadModel(pathToModel: String) =
        withContext(llamaDispatcher) {

            check(
                _state.value is InferenceEngine.State.Initialized
            ) {
                "Cannot load model in ${_state.value.javaClass.simpleName}!"
            }

            try {
                Log.i(TAG, "Checking model file: $pathToModel")

                File(pathToModel).let {
                    require(it.exists()) { "File not found" }
                    require(it.isFile) { "Not a valid file" }
                    require(it.canRead()) { "Cannot read file" }
                }

                Log.i(TAG, "Loading model...")

                _readyForSystemPrompt = false
                _state.value = InferenceEngine.State.LoadingModel

                if (load(pathToModel) != 0) {
                    throw UnsupportedArchitectureException()
                }

                if (prepare() != 0) {
                    throw IOException("Failed to prepare resources")
                }

                Log.i(TAG, "Model loaded!")

                _readyForSystemPrompt = true
                _cancelGeneration = false

                _state.value = InferenceEngine.State.ModelReady

            } catch (e: Exception) {
                Log.e(TAG, "Error loading model: $pathToModel", e)
                _state.value = InferenceEngine.State.Error(e)
                throw e
            }
        }
    override suspend fun updateSamplingSettings(
        settings: SamplingSettings
    ) = withContext(llamaDispatcher) {

        require(settings.temperature in 0.1f..1.5f) {
            "Temperature must be between 0.1 and 1.5"
        }

        require(settings.topP in 0.1f..1.0f) {
            "Top-P must be between 0.1 and 1.0"
        }

        require(settings.topK in 1..100) {
            "Top-K must be between 1 and 100"
        }

        require(settings.repeatPenalty in 1.0f..2.0f) {
            "Repeat penalty must be between 1.0 and 2.0"
        }

        check(
            _state.value is InferenceEngine.State.ModelReady
        ) {
            "Load the model before updating sampling settings."
        }

        val result = setSamplingSettings(
            settings.temperature,
            settings.topP,
            settings.topK,
            settings.repeatPenalty
        )

        if (result != 0) {
            throw RuntimeException("Failed to update sampling settings")
        }

        samplingSettings = settings

        Log.i(TAG, "Sampling settings updated: $settings")

        Unit
    }
    override suspend fun setSystemPrompt(prompt: String) =
        withContext(llamaDispatcher) {

            require(prompt.isNotBlank()) {
                "Cannot process empty system prompt!"
            }

            check(_readyForSystemPrompt) {
                "System prompt must be set immediately after model loading!"
            }

            check(
                _state.value is InferenceEngine.State.ModelReady
            ) {
                "Cannot process system prompt in ${_state.value.javaClass.simpleName}!"
            }

            Log.i(TAG, "Sending system prompt...")

            _readyForSystemPrompt = false
            _state.value = InferenceEngine.State.ProcessingSystemPrompt

            val result = processSystemPrompt(prompt)

            if (result != 0) {
                val error = RuntimeException(
                    "Failed to process system prompt: $result"
                )

                _state.value = InferenceEngine.State.Error(error)
                throw error
            }

// Save the system prompt for conversation restoration.
            currentSystemPrompt = prompt

            Log.i(TAG, "System prompt processed!")

            _state.value = InferenceEngine.State.ModelReady
        }


    override suspend fun resetConversation(systemPrompt: String) =
        withContext(llamaDispatcher) {

            require(systemPrompt.isNotBlank()) {
                "Cannot reset conversation with an empty system prompt!"
            }

            check(
                _state.value is InferenceEngine.State.ModelReady
            ) {
                "Cannot reset conversation while the model is busy!"
            }

            Log.i(TAG, "Resetting conversation context...")

            _cancelGeneration = false
            _state.value = InferenceEngine.State.ProcessingSystemPrompt

            try {

                // Native processSystemPrompt clears the old conversation
                // and KV cache, then stores the new system prompt.
                val result = processSystemPrompt(systemPrompt)

                if (result != 0) {
                    throw RuntimeException(
                        "Failed to reset conversation: $result"
                    )
                }

                currentSystemPrompt = systemPrompt

                Log.i(TAG, "Conversation context reset successfully.")

                _state.value = InferenceEngine.State.ModelReady

            } catch (e: Exception) {

                Log.e(TAG, "Conversation reset failed", e)

                _state.value = InferenceEngine.State.Error(e)

                throw e
            }
        }

    override suspend fun restoreConversation(
        messages: List<ConversationTurn>
    ) = withContext(llamaDispatcher) {

        check(_state.value is InferenceEngine.State.ModelReady) {
            "Cannot restore conversation while the model is busy!"
        }

        require(currentSystemPrompt.isNotBlank()) {
            "System prompt is not available!"
        }

        require(messages.all {
            (it.role == "user" || it.role == "assistant") &&
                it.content.isNotBlank()
        }) {
            "Invalid conversation messages!"
        }

        Log.i(TAG, "Restoring conversation with ${messages.size} messages...")

        _cancelGeneration = false
        _state.value = InferenceEngine.State.ProcessingSystemPrompt

        try {

            val roles = messages.map { it.role }.toTypedArray()
            val contents = messages.map { it.content }.toTypedArray()

            val result = restoreConversationNative(
                currentSystemPrompt,
                roles,
                contents
            )

            if (result != 0) {
                throw RuntimeException(
                    "Failed to restore conversation: $result"
                )
            }

            Log.i(TAG, "Conversation restored successfully.")

            _state.value = InferenceEngine.State.ModelReady

        } catch (e: Exception) {

            Log.e(TAG, "Conversation restoration failed", e)

            _state.value = InferenceEngine.State.Error(e)

            throw e
        }
    }

    override fun sendUserPrompt(
        message: String,
        predictLength: Int
    ): Flow<String> = flow {

        require(message.isNotEmpty()) {
            "User prompt discarded because it is empty!"
        }

        check(
            _state.value is InferenceEngine.State.ModelReady
        ) {
            "User prompt discarded: ${_state.value.javaClass.simpleName}"
        }

        try {
            Log.i(TAG, "Sending user prompt...")

            // Reset cancellation for every new prompt
            _cancelGeneration = false

            _readyForSystemPrompt = false
            _state.value = InferenceEngine.State.ProcessingUserPrompt

            val result = processUserPrompt(message, predictLength)

            if (result != 0) {
                Log.e(
                    TAG,
                    "Native prompt processing failed: $result"
                )

                throw IllegalStateException(
                    "Native inference failed with code $result. " +
                        "Model recovery is required."
                )
            }

            Log.i(TAG, "User prompt processed. Generating response...")

            _state.value = InferenceEngine.State.Generating

            while (!_cancelGeneration) {

                val token = generateNextToken()

                if (token == null) {
                    break
                }

                if (token.isNotEmpty()) {
                    emit(token)
                }
            }

            if (_cancelGeneration) {
                Log.i(TAG, "Generation stopped by user")
            } else {
                Log.i(TAG, "Generation completed")
            }

            _state.value = InferenceEngine.State.ModelReady

        } catch (e: CancellationException) {

            Log.i(TAG, "Generation flow cancelled")

            _state.value = InferenceEngine.State.ModelReady

            throw e

        } catch (e: Exception) {

            Log.e(TAG, "Error during generation", e)

            _state.value = InferenceEngine.State.Error(e)

            throw e
        }

    }.flowOn(llamaDispatcher)

    // Public method to stop current generation
    override fun stopGeneration() {

        val currentState = _state.value

        if (
            currentState is InferenceEngine.State.Generating ||
            currentState is InferenceEngine.State.ProcessingUserPrompt
        ) {
            Log.i(TAG, "Stop generation requested")
            _cancelGeneration = true
        }
    }

    override suspend fun bench(
        pp: Int,
        tg: Int,
        pl: Int,
        nr: Int
    ): String = withContext(llamaDispatcher) {

        check(
            _state.value is InferenceEngine.State.ModelReady
        ) {
            "Benchmark request discarded: $state"
        }

        Log.i(TAG, "Starting benchmark")

        _readyForSystemPrompt = false
        _state.value = InferenceEngine.State.Benchmarking

        benchModel(pp, tg, pl, nr).also {
            _state.value = InferenceEngine.State.ModelReady
        }
    }

    override fun cleanUp() {

        _cancelGeneration = true

        runBlocking(llamaDispatcher) {

            when (val currentState = _state.value) {

                is InferenceEngine.State.ModelReady,
                is InferenceEngine.State.Error -> {

                    Log.i(TAG, "Starting native model cleanup...")

                    _readyForSystemPrompt = false

                    _state.value = InferenceEngine.State.UnloadingModel

                    try {

                        // Actually release native resources.
                        unload()

                        _state.value = InferenceEngine.State.Initialized

                        Log.i(TAG, "Native model cleanup completed successfully")

                    } catch (e: Exception) {

                        Log.e(TAG, "Native model cleanup failed", e)

                        _state.value = InferenceEngine.State.Error(e)

                        throw e
                    }
                }

                is InferenceEngine.State.Initialized -> {

                    Log.i(TAG, "Model already unloaded")
                }

                else -> {

                    throw IllegalStateException(
                        "Cannot unload model in ${currentState.javaClass.simpleName}"
                    )
                }
            }
        }
    }

    override fun destroy() {

        _cancelGeneration = true

        runBlocking(llamaDispatcher) {

            _readyForSystemPrompt = false

            when (_state.value) {

                is InferenceEngine.State.Uninitialized -> {}

                is InferenceEngine.State.Initialized -> shutdown()

                else -> {
                    unload()
                    shutdown()
                }
            }
        }

        llamaScope.cancel()
    }
}
