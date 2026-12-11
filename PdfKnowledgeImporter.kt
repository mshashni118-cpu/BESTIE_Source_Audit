package com.example.llama.knowledge

import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.text.PDFTextStripper
import java.io.InputStream
import java.security.MessageDigest

data class PdfKnowledgePage(val pageNumber: Int, val text: String)

/** Extracts selectable PDF text and turns it into searchable, page-aware records. */
object PdfKnowledgeImporter {
    const val MAX_CHUNK_CHARACTERS = 1_200

    fun sha256(input: InputStream): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
        while (true) {
            val count = input.read(buffer)
            if (count < 0) break
            digest.update(buffer, 0, count)
        }
        return digest.digest().joinToString("") { byte -> "%02x".format(byte) }
    }

    fun extractPages(
        input: InputStream,
        ocrScannedPage: ((PDDocument, Int) -> String)? = null,
    ): List<PdfKnowledgePage> {
        PDDocument.load(input).use { document ->
            // Preserve PDF content-stream order. Geometric sorting can interleave
            // lines from separate columns before the adaptive reader is applied.
            val stripper = PDFTextStripper()
            return (0 until document.numberOfPages).mapNotNull { pageIndex ->
                stripper.startPage = pageIndex + 1
                stripper.endPage = pageIndex + 1
                val selectableText = stripper.getText(document).trim()
                val text = selectableText.ifBlank {
                    ocrScannedPage?.invoke(document, pageIndex)?.trim().orEmpty()
                }
                text.takeIf(String::isNotBlank)?.let {
                    PdfKnowledgePage(pageNumber = pageIndex + 1, text = it)
                }
            }
        }
    }

    fun createRecords(
        sourceName: String,
        subject: KnowledgeSubject,
        pages: List<PdfKnowledgePage>,
        nowEpochMillis: Long = System.currentTimeMillis(),
    ): List<KnowledgeRecordEntity> {
        val documentTitle = sourceName.substringAfterLast('/').substringAfterLast('\\')
            .substringBeforeLast('.', missingDelimiterValue = sourceName)
            .ifBlank { "PDF document" }
        val records = mutableListOf<KnowledgeRecordEntity>()

        pages.forEach { page ->
            splitIntoChunks(page.text).forEachIndexed { chunkIndex, chunk ->
                val partLabel = if (chunkIndex == 0) "" else " (Part ${chunkIndex + 1})"
                records += KnowledgeRecordEntity(
                    topic = subject.displayName,
                    subtopic = documentTitle,
                    language = detectLanguage(chunk),
                    title = "$documentTitle - Page ${page.pageNumber}$partLabel",
                    answer = chunk,
                    sourceName = sourceName,
                    pageNumber = page.pageNumber,
                    keywords = "$documentTitle ${subject.displayName}",
                    createdAtEpochMillis = nowEpochMillis,
                    updatedAtEpochMillis = nowEpochMillis,
                )
            }
        }
        return records
    }

    private fun splitIntoChunks(pageText: String): List<String> {
        val words = pageText.replace('\u0000', ' ')
            .split(Regex("\\s+"))
            .filter(String::isNotBlank)
        val chunks = mutableListOf<String>()
        var current = StringBuilder()

        for (word in words) {
            var remaining = word
            while (remaining.length > MAX_CHUNK_CHARACTERS) {
                if (current.isNotEmpty()) {
                    chunks += current.toString()
                    current = StringBuilder()
                }
                chunks += remaining.substring(0, MAX_CHUNK_CHARACTERS)
                remaining = remaining.substring(MAX_CHUNK_CHARACTERS)
            }

            val addedLength = remaining.length + if (current.isEmpty()) 0 else 1
            if (current.length + addedLength > MAX_CHUNK_CHARACTERS) {
                chunks += current.toString()
                current = StringBuilder()
            }
            if (current.isNotEmpty()) current.append(' ')
            current.append(remaining)
        }

        if (current.isNotEmpty()) chunks += current.toString()
        return chunks
    }

    private fun detectLanguage(text: String): String = when {
        text.any { Character.UnicodeScript.of(it.code) == Character.UnicodeScript.TAMIL } -> "ta"
        text.any(Char::isLetter) -> "en"
        else -> "und"
    }
}

val KnowledgeSubject.displayName: String
    get() = when (this) {
        KnowledgeSubject.GENERAL -> "General"
        KnowledgeSubject.MATHS -> "Mathematics"
        KnowledgeSubject.TAMIL -> "Tamil"
        KnowledgeSubject.SCIENCE -> "Science"
        KnowledgeSubject.PROGRAMMING -> "Programming"
        KnowledgeSubject.ENGINEERING -> "Engineering"
        KnowledgeSubject.STOCK -> "Stock market"
    }
