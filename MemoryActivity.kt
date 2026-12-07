package com.example.llama

import android.app.Activity
import android.os.Bundle
import android.graphics.Color
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.app.AlertDialog

class MemoryActivity : Activity() {

    private lateinit var root: LinearLayout
    private lateinit var memoryList: LinearLayout
    private lateinit var memoryCount: TextView

    private val screenBackgroundColor = Color.rgb(16, 20, 24)
    private val panel = Color.rgb(23, 30, 38)
    private val white = Color.WHITE
    private val muted = Color.rgb(154, 168, 184)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(this@MemoryActivity.screenBackgroundColor)
            setPadding(20, 20, 20, 20)
        }

        val heading = TextView(this).apply {
            text = "BESTIE MEMORY"
            textSize = 23f
            setTextColor(white)
            gravity = Gravity.CENTER
            setPadding(10, 20, 10, 20)
        }

        val description = TextView(this).apply {
            text = "Manage what BESTIE remembers about you."
            textSize = 14f
            setTextColor(muted)
            gravity = Gravity.CENTER
            setPadding(10, 10, 10, 20)
        }

        memoryCount = TextView(this).apply {
            textSize = 15f
            setTextColor(white)
            setBackgroundColor(panel)
            setPadding(16, 16, 16, 16)
        }

        val addButton = Button(this).apply {
            text = "ADD MEMORY"
            setOnClickListener {
                showMemoryDialog()
            }
        }

        val clearButton = Button(this).apply {
            text = "CLEAR ALL MEMORIES"
            setOnClickListener {
                confirmClearAll()
            }
        }

        val scrollView = ScrollView(this)

        memoryList = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }

        scrollView.addView(memoryList)

        val backButton = Button(this).apply {
            text = "BACK TO CHAT"
            setOnClickListener {
                finish()
            }
        }

        root.addView(heading)
        root.addView(description)
        root.addView(memoryCount)
        root.addView(addButton)
        root.addView(clearButton)

        root.addView(
            scrollView,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        )

        root.addView(backButton)

        setContentView(root)

        refreshMemories()
    }

    override fun onResume() {
        super.onResume()

        if (::memoryList.isInitialized) {
            refreshMemories()
        }
    }

    private fun refreshMemories() {

        memoryList.removeAllViews()

        val memories = BestieMemoryStorage.getAll(this)

        memoryCount.text = "SAVED MEMORIES: ${memories.size}"

        if (memories.isEmpty()) {

            val emptyText = TextView(this).apply {
                text = "No memories saved yet.\n\nTap ADD MEMORY to save your first memory."
                textSize = 15f
                setTextColor(muted)
                gravity = Gravity.CENTER
                setBackgroundColor(panel)
                setPadding(20, 35, 20, 35)
            }

            memoryList.addView(emptyText)
            return
        }

        memories.forEach { memory ->

            val card = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setBackgroundColor(panel)
                setPadding(16, 16, 16, 16)
            }

            val content = TextView(this).apply {
                text = memory.content
                textSize = 15f
                setTextColor(white)
            }

            val buttons = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.END
            }

            val editButton = Button(this).apply {
                text = "EDIT"
                setOnClickListener {
                    showMemoryDialog(memory.id, memory.content)
                }
            }

            val deleteButton = Button(this).apply {
                text = "DELETE"
                setOnClickListener {
                    confirmDelete(memory.id)
                }
            }

            buttons.addView(editButton)
            buttons.addView(deleteButton)

            card.addView(content)
            card.addView(buttons)

            memoryList.addView(
                card,
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply {
                    bottomMargin = 12
                }
            )
        }
    }

    private fun showMemoryDialog(
        memoryId: String? = null,
        existingContent: String = ""
    ) {

        val input = EditText(this).apply {
            setText(existingContent)
            setTextColor(white)
            setHintTextColor(muted)
            hint = "Enter something BESTIE should remember"
            setPadding(20, 15, 20, 15)
        }

        val dialog = AlertDialog.Builder(this)
            .setTitle(
                if (memoryId == null) "ADD MEMORY"
                else "EDIT MEMORY"
            )
            .setView(input)
            .setPositiveButton("SAVE", null)
            .setNegativeButton("CANCEL", null)
            .create()

        dialog.setOnShowListener {

            dialog.getButton(AlertDialog.BUTTON_POSITIVE)
                .setOnClickListener {

                    val text = input.text.toString().trim()

                    if (text.isEmpty()) {
                        input.error = "Please enter a memory"
                        return@setOnClickListener
                    }

                    val success = if (memoryId == null) {
                        BestieMemoryStorage.add(this, text)
                    } else {
                        BestieMemoryStorage.update(this, memoryId, text)
                    }

                    if (success) {
                        dialog.dismiss()
                        refreshMemories()
                    }
                }
        }

        dialog.show()
    }

    private fun confirmDelete(id: String) {

        AlertDialog.Builder(this)
            .setTitle("DELETE MEMORY")
            .setMessage("Are you sure you want to delete this memory?")
            .setPositiveButton("DELETE") { _, _ ->

                BestieMemoryStorage.delete(this, id)
                refreshMemories()
            }
            .setNegativeButton("CANCEL", null)
            .show()
    }

    private fun confirmClearAll() {

        AlertDialog.Builder(this)
            .setTitle("CLEAR ALL MEMORIES")
            .setMessage("This will permanently delete all saved memories. Continue?")
            .setPositiveButton("CLEAR ALL") { _, _ ->

                BestieMemoryStorage.clearAll(this)
                refreshMemories()
            }
            .setNegativeButton("CANCEL", null)
            .show()
    }
}
