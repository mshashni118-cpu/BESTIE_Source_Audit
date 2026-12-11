package com.example.llama.knowledge

import java.security.MessageDigest

/** Small built-in fixtures for validating separate Maths and Tamil subject databases. */
object KnowledgeSampleSeeder {
    suspend fun seed(database: KnowledgeDatabase, subject: KnowledgeSubject): Int {
        val pack = samplePack(subject) ?: return 0
        val dao = database.knowledgeDao()

        val fingerprint = sha256(
            buildString {
                append(subject.name)
                append('\n')
                pack.records.forEach { record ->
                    append(record.topic).append('|')
                    append(record.subtopic.orEmpty()).append('|')
                    append(record.language).append('|')
                    append(record.title).append('|')
                    append(record.question.orEmpty()).append('|')
                    append(record.answer).append('|')
                    append(record.formula.orEmpty()).append('|')
                    append(record.example.orEmpty()).append('|')
                    append(record.keywords.orEmpty()).append('\n')
                }
            },
        )
        val source = KnowledgeSourceEntity(
            id = "builtin-${subject.name.lowercase()}-v1",
            sourceName = pack.sourceName,
            sha256 = fingerprint,
            importedAtEpochMillis = System.currentTimeMillis(),
        )

        dao.insertSource(source)
        val savedSource = dao.getSourceByHash(fingerprint)
            ?: error("Could not register the built-in ${subject.name.lowercase()} sample")
        if (dao.recordCountForSource(savedSource.id) > 0) return 0

        val now = System.currentTimeMillis()
        return dao.insertRecords(
            pack.records.map { record ->
                record.copy(
                    sourceName = savedSource.sourceName,
                    createdAtEpochMillis = now,
                    updatedAtEpochMillis = now,
                    sourceDocumentId = savedSource.id,
                )
            },
        ).size
    }

    private data class SamplePack(
        val sourceName: String,
        val records: List<KnowledgeRecordEntity>,
    )

    private fun samplePack(subject: KnowledgeSubject): SamplePack? = when (subject) {
        KnowledgeSubject.MATHS -> SamplePack(
            sourceName = "BESTIE Maths sample v1",
            records = listOf(
                KnowledgeRecordEntity(
                    topic = "Algebra",
                    subtopic = "Quadratic equations",
                    language = "en",
                    title = "Quadratic formula",
                    question = "How do I solve a quadratic equation?",
                    answer = "For ax² + bx + c = 0 with a ≠ 0, substitute a, b, and c into the quadratic formula.",
                    formula = "x = (-b ± √(b² - 4ac)) / (2a)",
                    example = "For x² - 5x + 6 = 0, the roots are 2 and 3.",
                    difficulty = "beginner",
                    chapter = "Quadratic equations",
                    keywords = "quadratic formula roots discriminant algebra",
                    createdAtEpochMillis = 0L,
                    updatedAtEpochMillis = 0L,
                ),
            ),
        )

        KnowledgeSubject.TAMIL -> SamplePack(
            sourceName = "BESTIE Tamil sample v1",
            records = listOf(
                KnowledgeRecordEntity(
                    topic = "தமிழ் இலக்கணம்",
                    subtopic = "வினைச்சொல்",
                    language = "ta",
                    title = "வினைச்சொல் என்றால் என்ன?",
                    question = "வினைச்சொல் என்றால் என்ன?",
                    answer = "ஒரு செயலைக் குறிக்கும் சொல் வினைச்சொல் எனப்படும். எடுத்துக்காட்டுகள்: படித்தான், ஓடுகிறது.",
                    example = "மாணவி புத்தகம் படிக்கிறாள்.",
                    difficulty = "தொடக்கம்",
                    chapter = "சொல்வகைகள்",
                    keywords = "வினைச்சொல் வினை சொல் செயல் vinai sol verb",
                    createdAtEpochMillis = 0L,
                    updatedAtEpochMillis = 0L,
                ),
            ),
        )

        else -> null
    }

    private fun sha256(text: String): String = MessageDigest.getInstance("SHA-256")
        .digest(text.toByteArray(Charsets.UTF_8))
        .joinToString(separator = "") { byte -> "%02x".format(byte) }
}
