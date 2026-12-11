package com.example.llama.knowledge

import java.util.Locale

/** Builds literal FTS4 terms so user text cannot inject FTS operators or syntax. */
object KnowledgeQueryParser {
    private val wordPattern = Regex("[\\p{L}\\p{N}]+")
    private const val MAX_TERMS = 12

    fun toFtsMatchExpression(text: String): String? {
        val safeText = text.replace('"', ' ').trim()
        if (safeText.isEmpty()) return null

        // Let SQLite's unicode61 tokenizer split Tamil script and its combining marks.
        if (safeText.any { Character.UnicodeScript.of(it.code) == Character.UnicodeScript.TAMIL }) {
            val phrase = safeText.replace(Regex("\\s+"), " ")
            if (!wordPattern.containsMatchIn(phrase)) return null
            return "\"$phrase\""
        }

        val terms = wordPattern.findAll(text)
            .map { it.value.lowercase(Locale.ROOT) }
            .distinct()
            .take(MAX_TERMS)
            .toList()

        if (terms.isEmpty()) return null
        // FTS4 standard syntax uses whitespace for implicit AND; the word AND is a term.
        return terms.joinToString(" ") { term -> "\"$term\"" }
    }
}
