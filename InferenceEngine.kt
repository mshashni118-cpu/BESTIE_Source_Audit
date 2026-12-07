package com.arm.aichat

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow

/**
 * Adjustable sampling parameters for local AI inference.
 */
data class SamplingSettings(
    val temperature: Float = 0.3f,
    val topP: Float = 0.95f,
    val topK: Int = 40,
    val repeatPenalty: Float = 1.0f
)
/**
 * A message used to rebuild the previous conversation context.
 */
data class ConversationTurn(
    val role: String,
    val content: String
)

/**
 * Interface defining the core LLM inference operations.
 */
interface InferenceEngine {

    val state: StateFlow<State>

    suspend fun loadModel(pathToModel: String)

    suspend fun setSystemPrompt(systemPrompt: String)

    suspend fun resetConversation(systemPrompt: String)

    suspend fun restoreConversation(
        messages: List<ConversationTurn>
    )

    suspend fun updateSamplingSettings(settings: SamplingSettings)

    fun sendUserPrompt(
        message: String,
        predictLength: Int = DEFAULT_PREDICT_LENGTH
    ): Flow<String>

    fun stopGeneration()

    suspend fun bench(
        pp: Int,
        tg: Int,
        pl: Int,
        nr: Int = 1
    ): String

    fun cleanUp()

    fun destroy()

    sealed class State {
        object Uninitialized : State()
        object Initializing : State()

        object Initialized : State()

        object LoadingModel : State()
        object UnloadingModel : State()
        object ModelReady : State()

        object Benchmarking : State()
        object ProcessingSystemPrompt : State()
        object ProcessingUserPrompt : State()

        object Generating : State()

        data class Error(val exception: Exception) : State()
    }

    companion object {
        const val DEFAULT_PREDICT_LENGTH = 1024
    }
}

val InferenceEngine.State.isUninterruptible
    get() = this is InferenceEngine.State.Initializing ||
        this is InferenceEngine.State.LoadingModel ||
        this is InferenceEngine.State.UnloadingModel ||
        this is InferenceEngine.State.Benchmarking ||
        this is InferenceEngine.State.ProcessingSystemPrompt ||
        this is InferenceEngine.State.ProcessingUserPrompt

val InferenceEngine.State.isModelLoaded: Boolean
    get() = this is InferenceEngine.State.ModelReady ||
        this is InferenceEngine.State.Benchmarking ||
        this is InferenceEngine.State.ProcessingSystemPrompt ||
        this is InferenceEngine.State.ProcessingUserPrompt ||
        this is InferenceEngine.State.Generating

class UnsupportedArchitectureException : Exception()
