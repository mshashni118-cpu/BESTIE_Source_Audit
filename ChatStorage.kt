package com.example.llama

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

data class Conversation(
    val id: String,
    var title: String,
    var updatedAt: Long,
    val messages: MutableList<Message>
)

object ChatStorage {

    private const val PREF_NAME = "local_ai_chat_history"

    // Old storage key - retained for migration.
    private const val KEY_CONVERSATIONS = "conversations"

    // SAVE CONVERSATIONS FOR A SPECIFIC MODE
    fun save(
        context: Context,
        conversations: List<Conversation>,
        mode: String = "STUDY"
    ) {

        val preferences = context.getSharedPreferences(
            PREF_NAME,
            Context.MODE_PRIVATE
        )

        val modeKey = "conversations_${mode.uppercase()}"

        val jsonArray = JSONArray()

        conversations.forEach { conversation ->

            val chatObject = JSONObject()

            chatObject.put("id", conversation.id)
            chatObject.put("title", conversation.title)
            chatObject.put("updatedAt", conversation.updatedAt)

            val messageArray = JSONArray()

            conversation.messages.forEach { message ->

                val messageObject = JSONObject()

                messageObject.put("id", message.id)
                messageObject.put("content", message.content)
                messageObject.put("originalContent", message.originalContent)
                messageObject.put("isUser", message.isUser)
                messageObject.put("modelPrompt", message.modelPrompt)

                messageArray.put(messageObject)
            }

            chatObject.put("messages", messageArray)

            jsonArray.put(chatObject)
        }

        preferences.edit()
            .putString(modeKey, jsonArray.toString())
            .apply()
    }

    // LOAD CONVERSATIONS FOR A SPECIFIC MODE
    fun load(
        context: Context,
        mode: String = "STUDY"
    ): MutableList<Conversation> {

        val result = mutableListOf<Conversation>()

        val preferences = context.getSharedPreferences(
            PREF_NAME,
            Context.MODE_PRIVATE
        )

        val modeKey = "conversations_${mode.uppercase()}"

        // Migrate existing conversations into STUDY.
        val savedData = if (
            mode.uppercase() == "STUDY" &&
            !preferences.contains(modeKey)
        ) {

            val oldData = preferences.getString(
                KEY_CONVERSATIONS,
                "[]"
            ) ?: "[]"

            preferences.edit()
                .putString(modeKey, oldData)
                .apply()

            oldData

        } else {

            preferences.getString(modeKey, "[]") ?: "[]"
        }

        try {

            val jsonArray = JSONArray(savedData)

            for (i in 0 until jsonArray.length()) {

                val chatObject = jsonArray.getJSONObject(i)

                val messages = mutableListOf<Message>()

                val messageArray =
                    chatObject.getJSONArray("messages")

                for (j in 0 until messageArray.length()) {

                    val messageObject =
                        messageArray.getJSONObject(j)

                    messages.add(
                        Message(
                            id = messageObject.getString("id"),
                            content = messageObject.getString("content"),
                            isUser = messageObject.getBoolean("isUser"),
                            originalContent = messageObject.optString(
                                "originalContent",
                                messageObject.getString("content")
                            ),
                            modelPrompt = messageObject.optString(
                                "modelPrompt",
                                ""
                            ).takeIf { it.isNotBlank() }
                        )
                    )
                }

                result.add(
                    Conversation(
                        id = chatObject.getString("id"),
                        title = chatObject.getString("title"),
                        updatedAt = chatObject.getLong("updatedAt"),
                        messages = messages
                    )
                )
            }

        } catch (e: Exception) {

            e.printStackTrace()
        }

        return result
    }

    // DELETE ONE CONVERSATION
    fun delete(
        context: Context,
        conversationId: String,
        mode: String = "STUDY"
    ) {

        val conversations = load(context, mode)

        conversations.removeAll {
            it.id == conversationId
        }

        save(context, conversations, mode)
    }
}
