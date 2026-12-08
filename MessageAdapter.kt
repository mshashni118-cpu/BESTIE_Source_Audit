package com.example.llama

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Color
import android.text.Spannable
import android.text.SpannableStringBuilder
import android.text.method.LinkMovementMethod
import android.text.style.BackgroundColorSpan
import android.text.style.ClickableSpan
import android.text.style.ForegroundColorSpan
import android.text.style.TypefaceSpan
import android.text.style.RelativeSizeSpan
import android.text.style.StyleSpan
import android.graphics.Typeface
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.recyclerview.widget.RecyclerView
import io.noties.markwon.Markwon
import io.noties.markwon.inlineparser.MarkwonInlineParserPlugin
import io.noties.markwon.ext.latex.JLatexMathPlugin
import io.noties.markwon.AbstractMarkwonPlugin
import io.noties.markwon.MarkwonSpansFactory
import io.noties.markwon.core.CoreProps
import org.commonmark.node.Heading
data class Message(
    val id: String,
    var content: String,
    val isUser: Boolean,
    var originalContent: String = content,
    var modelPrompt: String? = null
)

class MessageAdapter(
    private val messages: List<Message>,
    private val onEditMessage: (Int, String) -> Unit = { _, _ -> }
) : RecyclerView.Adapter<RecyclerView.ViewHolder>() {

    companion object {
        private const val VIEW_TYPE_USER = 1
        private const val VIEW_TYPE_ASSISTANT = 2

        private val CODE_BLOCK_REGEX =
            Regex("```([A-Za-z0-9_+.#-]*)[ \\t]*\\r?\\n([\\s\\S]*?)```")
    }

    override fun getItemViewType(position: Int): Int {
        return if (messages[position].isUser) {
            VIEW_TYPE_USER
        } else {
            VIEW_TYPE_ASSISTANT
        }
    }

    override fun onCreateViewHolder(
        parent: ViewGroup,
        viewType: Int
    ): RecyclerView.ViewHolder {

        val inflater = LayoutInflater.from(parent.context)

        return if (viewType == VIEW_TYPE_USER) {

            val view = inflater.inflate(
                R.layout.item_message_user,
                parent,
                false
            )

            UserMessageViewHolder(view)

        } else {

            val view = inflater.inflate(
                R.layout.item_message_assistant,
                parent,
                false
            )

            AssistantMessageViewHolder(view)
        }
    }

    override fun onBindViewHolder(
        holder: RecyclerView.ViewHolder,
        position: Int
    ) {

        bindMessage(holder, messages[position])
    }

    private fun bindMessage(
        holder: RecyclerView.ViewHolder,
        message: Message
    ) {
        val context = holder.itemView.context
        val textView = holder.itemView.findViewById<TextView>(R.id.msg_content)
        val copyButton = holder.itemView.findViewById<Button>(R.id.copy_message)

        if (message.isUser) {

            textView.text = message.content
            textView.movementMethod = null

            val editButton = holder.itemView.findViewById<Button>(
                R.id.edit_message
            )

            editButton.setOnClickListener {
                val position = holder.bindingAdapterPosition

                if (position != RecyclerView.NO_POSITION) {
                    onEditMessage(position, message.content)
                }
            }

            editButton.setOnClickListener {
                val position = holder.bindingAdapterPosition

                if (position != RecyclerView.NO_POSITION) {
                    onEditMessage(position, message.content)
                }
                val editButton = holder.itemView.findViewById<Button>(
                    R.id.edit_message
                )

                editButton.setOnClickListener {
                    val position = holder.bindingAdapterPosition

                    if (position != RecyclerView.NO_POSITION) {
                        onEditMessage(position, message.content)
                    }
                }
            }

        } else {

            textView.text = buildAssistantText(context, message.content)
            textView.movementMethod = LinkMovementMethod.getInstance()
            textView.linksClickable = true
        }

        copyButton.isEnabled = message.content.isNotBlank()

        copyButton.setOnClickListener {
            copyToClipboard(
                context,
                if (message.isUser) "Your message" else "AI response",
                if (message.isUser) message.content else message.originalContent
            )
        }
    }

    // Update an existing message without replacing its ViewHolder.
    fun updateMessage(
        position: Int,
        newContent: String
    ) {

        if (position !in messages.indices) return

        val message = messages[position]

        message.content = newContent

        val holder = findBoundHolder(position)

        if (holder != null) {

            bindMessage(holder, message)
        } else {

            notifyItemChanged(position)
        }
    }

    private fun findBoundHolder(
        position: Int
    ): RecyclerView.ViewHolder? {

        // The RecyclerView is not directly owned by this adapter.
        // Normal RecyclerView notification is used when no holder is available.

        return null
    }

    private fun buildAssistantText(
        context: Context,
        originalText: String
    ): CharSequence {

        val textSize = 16f *
            context.resources.displayMetrics.scaledDensity

        val markwon = Markwon.builder(context)

            .usePlugin(MarkwonInlineParserPlugin.create())

            .usePlugin(object : AbstractMarkwonPlugin() {

                override fun configureSpansFactory(
                    builder: MarkwonSpansFactory.Builder
                ) {

                    builder.setFactory(Heading::class.java) { _, props ->

                        val level = CoreProps.HEADING_LEVEL.require(props)

                        val headingColor = when (level) {
                            1 -> Color.rgb(100, 181, 246)
                            2 -> Color.rgb(77, 208, 225)
                            else -> Color.rgb(129, 212, 250)
                        }

                        val headingSize = when (level) {
                            1 -> 1.45f
                            2 -> 1.25f
                            else -> 1.12f
                        }

                        arrayOf<Any>(
                            ForegroundColorSpan(headingColor),
                            StyleSpan(Typeface.BOLD),
                            RelativeSizeSpan(headingSize)
                        )
                    }
                }
            })
            .usePlugin(
                JLatexMathPlugin.create(
                    textSize,
                    object : JLatexMathPlugin.BuilderConfigure {

                        override fun configureBuilder(
                            builder: JLatexMathPlugin.Builder
                        ) {
                            builder.inlinesEnabled(true)
                        }
                    }
                )
            )
            .build()

        val matches = CODE_BLOCK_REGEX.findAll(originalText).toList()

        if (matches.isEmpty()) {
            return applySpecialTextColors(
                markwon.toMarkdown(originalText)
            )
        }

        val result = SpannableStringBuilder()

        var previousEnd = 0

        for (match in matches) {

            // Render normal Markdown before code.
            val normalText = originalText.substring(
                previousEnd,
                match.range.first
            )

            result.append(markwon.toMarkdown(normalText))

            val language = match.groupValues[1].ifBlank {
                "CODE"
            }

            val code = match.groupValues[2].trimEnd('\r', '\n')

            val label = "[ COPY $language ]"

            val labelStart = result.length

            result.append(label)
            result.append("\n")

            result.setSpan(
                object : ClickableSpan() {

                    override fun onClick(widget: View) {

                        copyToClipboard(
                            context,
                            "Code",
                            code
                        )
                    }

                    override fun updateDrawState(
                        ds: android.text.TextPaint
                    ) {

                        ds.color = Color.rgb(25, 118, 210)
                        ds.isUnderlineText = false
                        ds.isFakeBoldText = true
                    }
                },
                labelStart,
                labelStart + label.length,
                Spannable.SPAN_EXCLUSIVE_EXCLUSIVE
            )

            val codeStart = result.length

            result.append(code)

            val codeEnd = result.length

            if (codeEnd > codeStart) {

                result.setSpan(
                    TypefaceSpan("monospace"),
                    codeStart,
                    codeEnd,
                    Spannable.SPAN_EXCLUSIVE_EXCLUSIVE
                )

                result.setSpan(
                    BackgroundColorSpan(
                        Color.rgb(242, 244, 247)
                    ),
                    codeStart,
                    codeEnd,
                    Spannable.SPAN_EXCLUSIVE_EXCLUSIVE
                )

                result.setSpan(
                    ForegroundColorSpan(
                        Color.rgb(32, 33, 36)
                    ),
                    codeStart,
                    codeEnd,
                    Spannable.SPAN_EXCLUSIVE_EXCLUSIVE
                )
            }

            result.append("\n")

            previousEnd = match.range.last + 1
        }

        // Render remaining Markdown.
        val remainingText = originalText.substring(previousEnd)

        result.append(markwon.toMarkdown(remainingText))

        return applySpecialTextColors(result)
    }

    private fun applySpecialTextColors(
        text: CharSequence
    ): CharSequence {

        val styled = SpannableStringBuilder(text)

        val specialLabels = listOf(
            "Warning Note:" to Color.rgb(255, 82, 82),
            "Success Note:" to Color.rgb(129, 199, 132)
        )

        for ((label, color) in specialLabels) {

            var start = 0

            while (true) {

                val index = styled.indexOf(label, start, ignoreCase = true)

                if (index < 0) break

                val lineEnd = styled.indexOf("\n", index)
                    .let { if (it < 0) styled.length else it }

                styled.setSpan(
                    ForegroundColorSpan(color),
                    index,
                    lineEnd,
                    Spannable.SPAN_EXCLUSIVE_EXCLUSIVE
                )

                start = lineEnd
            }
        }

        return styled
    }

    private fun copyToClipboard(
        context: Context,
        label: String,
        text: String
    ) {

        val clipboard = context.getSystemService(
            Context.CLIPBOARD_SERVICE
        ) as ClipboardManager

        clipboard.setPrimaryClip(
            ClipData.newPlainText(label, text)
        )

        Toast.makeText(
            context,
            if (label == "Code") "Code copied" else "Text copied",
            Toast.LENGTH_SHORT
        ).show()
    }

    override fun getItemCount(): Int {
        return messages.size
    }

    class UserMessageViewHolder(view: View) :
        RecyclerView.ViewHolder(view)

    class AssistantMessageViewHolder(view: View) :
        RecyclerView.ViewHolder(view)
}
