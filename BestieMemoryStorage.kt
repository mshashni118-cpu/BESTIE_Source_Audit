package com.example.llama

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

data class BestieMemory(
    val id: String,
    val content: String,
    val createdAt: Long,
    val updatedAt: Long
)

object BestieMemoryStorage {

    private const val PREF_NAME = "bestie_memory_storage"
    private const val KEY_MEMORIES = "saved_memories"

    private fun preferences(context: Context) =
        context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)

    fun getAll(context: Context): MutableList<BestieMemory> {

        val memories = mutableListOf<BestieMemory>()

        val json = preferences(context).getString(KEY_MEMORIES, "[]")
            ?: "[]"

        try {
            val array = JSONArray(json)

            for (i in 0 until array.length()) {
                val item = array.getJSONObject(i)

                memories.add(
                    BestieMemory(
                        id = item.getString("id"),
                        content = item.getString("content"),
                        createdAt = item.getLong("createdAt"),
                        updatedAt = item.getLong("updatedAt")
                    )
                )
            }
        } catch (_: Exception) {
        }

        return memories
    }

    private fun saveAll(
        context: Context,
        memories: List<BestieMemory>
    ) {
        val array = JSONArray()

        memories.forEach { memory ->
            val item = JSONObject().apply {
                put("id", memory.id)
                put("content", memory.content)
                put("createdAt", memory.createdAt)
                put("updatedAt", memory.updatedAt)
            }

            array.put(item)
        }

        preferences(context)
            .edit()
            .putString(KEY_MEMORIES, array.toString())
            .apply()
    }

    fun add(context: Context, content: String): Boolean {

        val text = content.trim()

        if (text.isEmpty()) return false

        val memories = getAll(context)

        val now = System.currentTimeMillis()

        memories.add(
            BestieMemory(
                id = UUID.randomUUID().toString(),
                content = text,
                createdAt = now,
                updatedAt = now
            )
        )

        saveAll(context, memories)

        return true
    }

    fun update(
        context: Context,
        id: String,
        newContent: String
    ): Boolean {

        val text = newContent.trim()

        if (text.isEmpty()) return false

        val memories = getAll(context)

        val index = memories.indexOfFirst { it.id == id }

        if (index == -1) return false

        memories[index] = memories[index].copy(
            content = text,
            updatedAt = System.currentTimeMillis()
        )

        saveAll(context, memories)

        return true
    }

    fun delete(context: Context, id: String): Boolean {

        val memories = getAll(context)

        val removed = memories.removeAll { it.id == id }

        if (removed) saveAll(context, memories)

        return removed
    }

    fun clearAll(context: Context) {

        preferences(context)
            .edit()
            .remove(KEY_MEMORIES)
            .apply()
    }
}
