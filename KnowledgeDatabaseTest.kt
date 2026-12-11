package com.example.llama.knowledge

import android.content.Context
import androidx.room.Room
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Exercises the schema and FTS index without opening or changing an installed subject database. */
@RunWith(AndroidJUnit4::class)
class KnowledgeDatabaseTest {
    @Test
    fun pdfImporterKeepsPageAndLanguageMetadataWithinChunkLimit() {
        val records = PdfKnowledgeImporter.createRecords(
            sourceName = "Science book.pdf",
            subject = KnowledgeSubject.SCIENCE,
            pages = listOf(
                PdfKnowledgePage(3, "concept ".repeat(220)),
                PdfKnowledgePage(4, "தமிழ் அறிவியல்"),
            ),
            nowEpochMillis = 10L,
        )

        assertTrue(records.isNotEmpty())
        assertTrue(records.all { it.answer.length <= PdfKnowledgeImporter.MAX_CHUNK_CHARACTERS })
        assertTrue(records.filter { it.pageNumber == 3 }.size >= 2)
        assertTrue(records.filter { it.pageNumber == 3 }.all { it.language == "en" })
        assertEquals("ta", records.single { it.pageNumber == 4 }.language)
        assertTrue(records.all { it.sourceName == "Science book.pdf" })
        assertEquals(10L, records.first().createdAtEpochMillis)
        assertTrue(PdfKnowledgeImporter.createRecords(
            "Scanned.pdf",
            KnowledgeSubject.SCIENCE,
            emptyList(),
        ).isEmpty())
    }

    @Test
    fun knowledgeContextIncludesSourcesAndRespectsItsBudget() {
        val record = KnowledgeRecordEntity(
            topic = "Algebra",
            language = "en",
            title = "Quadratic formula",
            answer = "A".repeat(1_000),
            sourceName = "Algebra textbook",
            chapter = "Chapter 2",
            pageNumber = 19,
            createdAtEpochMillis = 1L,
            updatedAtEpochMillis = 1L,
        )
        val result = KnowledgeRouteResult(
            subjectsSearched = listOf(KnowledgeSubject.MATHS),
            records = listOf(KnowledgeRoutedRecord(KnowledgeSubject.MATHS, record)),
        )

        val context = KnowledgeContextBuilder.build(result, maxCharacters = 240)

        assertTrue(context.length <= 240)
        assertTrue(context.contains("Algebra textbook"))
        assertTrue(context.contains("Chapter: Chapter 2"))
        assertTrue(context.contains("Page: 19"))
        assertEquals("", KnowledgeContextBuilder.build(result.copy(records = emptyList())))
    }

    @Test
    fun routerUsesModeAndSubjectCuesWithoutForcingNormalChatThroughKnowledge() {
        assertEquals(
            listOf(KnowledgeSubject.MATHS),
            KnowledgeRouter.plan("GENERAL", "What is the quadratic formula?").subjects,
        )
        assertEquals(
            listOf(KnowledgeSubject.SCIENCE),
            KnowledgeRouter.plan("STUDY", "Explain photosynthesis").subjects,
        )
        assertEquals(
            listOf(KnowledgeSubject.TAMIL),
            KnowledgeRouter.plan("TAMIL", "How do I say hello?").subjects,
        )
        assertEquals(
            listOf(KnowledgeSubject.TAMIL),
            KnowledgeRouter.plan("GENERAL", "வினைச்சொல் என்றால் என்ன?").subjects,
        )
        assertEquals(
            listOf(KnowledgeSubject.STOCK),
            KnowledgeRouter.plan("STOCK", "Explain stop loss").subjects,
        )
        assertEquals(
            listOf(KnowledgeSubject.MATHS, KnowledgeSubject.SCIENCE, KnowledgeSubject.GENERAL),
            KnowledgeRouter.plan("GENERAL", "Compare Pythagoras and photosynthesis").subjects,
        )

        val normalChat = KnowledgeRouter.plan("GENERAL", "Tell me a joke")
        assertEquals(emptyList<KnowledgeSubject>(), normalChat.subjects)
        assertEquals(KnowledgeRouteSkipReason.NO_RECOGNIZED_SUBJECT, normalChat.skipReason)

        val livePrice = KnowledgeRouter.plan("STOCK", "What is the current share price?")
        assertEquals(emptyList<KnowledgeSubject>(), livePrice.subjects)
        assertEquals(KnowledgeRouteSkipReason.LIVE_MARKET_DATA, livePrice.skipReason)
    }

    @Test
    fun generalModeRoutesGeneralQuestionsAndBookReferencesToGeneralDatabase() {
        assertEquals("general.db", KnowledgeSubject.GENERAL.databaseFileName)
        assertEquals(
            listOf(KnowledgeSubject.GENERAL),
            KnowledgeRouter.plan("GENERAL", "What is urban planning?").subjects,
        )
        assertEquals(
            listOf(KnowledgeSubject.SCIENCE, KnowledgeSubject.GENERAL),
            KnowledgeRouter.plan("GENERAL", "What does my book say about photosynthesis?").subjects,
        )
        assertEquals(
            listOf(KnowledgeSubject.GENERAL),
            KnowledgeRouter.plan("GENERAL", "Explain a topic from my uploaded PDF").subjects,
        )
        val generalPdfRecord = PdfKnowledgeImporter.createRecords(
            sourceName = "Business notes.pdf",
            subject = KnowledgeSubject.GENERAL,
            pages = listOf(PdfKnowledgePage(1, "Starting a small business.")),
        ).single()
        assertEquals("General", generalPdfRecord.topic)
    }

    @Test
    fun samplePacksAreSearchableAndSeedOnlyOnce() = runBlocking {
        val context: Context = InstrumentationRegistry.getInstrumentation().targetContext
        val mathsDb = Room.inMemoryDatabaseBuilder(context, KnowledgeDatabase::class.java).build()
        try {
            assertEquals(1, KnowledgeSampleSeeder.seed(mathsDb, KnowledgeSubject.MATHS))
            assertEquals(0, KnowledgeSampleSeeder.seed(mathsDb, KnowledgeSubject.MATHS))
            val mathsQuery = KnowledgeQueryParser.toFtsMatchExpression(
                "How do I solve a quadratic equation?",
            )!!
            assertEquals("Quadratic formula", mathsDb.knowledgeDao().search(mathsQuery, 10).single().title)
        } finally {
            mathsDb.close()
        }

        val tamilDb = Room.inMemoryDatabaseBuilder(context, KnowledgeDatabase::class.java).build()
        try {
            assertEquals(1, KnowledgeSampleSeeder.seed(tamilDb, KnowledgeSubject.TAMIL))
            val tamilQuery = KnowledgeQueryParser.toFtsMatchExpression("வினைச்சொல் என்றால் என்ன")!!
            assertEquals("வினைச்சொல் என்றால் என்ன?", tamilDb.knowledgeDao().search(tamilQuery, 10).single().title)

            val tanglishQuery = KnowledgeQueryParser.toFtsMatchExpression("vinai sol verb")!!
            assertEquals("வினைச்சொல் என்றால் என்ன?", tamilDb.knowledgeDao().search(tanglishQuery, 10).single().title)
        } finally {
            tamilDb.close()
        }
    }

    @Test
    fun sourceAndEnglishTamilRecordsCanBeStoredAndSearched() = runBlocking {
        val context: Context = InstrumentationRegistry.getInstrumentation().targetContext
        val database = Room.inMemoryDatabaseBuilder(context, KnowledgeDatabase::class.java).build()

        try {
            val dao = database.knowledgeDao()
            val source = KnowledgeSourceEntity(
                id = "instrumentation-source",
                sourceName = "test-book.pdf",
                sha256 = "test-hash",
                importedAtEpochMillis = 1L,
            )
            dao.insertSource(source)
            assertNotNull(dao.getSourceByHash("test-hash"))

            val englishId = dao.insertRecord(
                KnowledgeRecordEntity(
                    topic = "Algebra",
                    language = "en",
                    title = "Quadratic formula",
                    answer = "The quadratic formula solves a quadratic equation.",
                    keywords = "quadratic equation",
                    createdAtEpochMillis = 2L,
                    updatedAtEpochMillis = 2L,
                    sourceDocumentId = source.id,
                ),
            )
            val tamilId = dao.insertRecord(
                KnowledgeRecordEntity(
                    topic = "வடிவியல்",
                    language = "ta",
                    title = "வட்டம்",
                    answer = "வட்டத்தின் ஆரம் மற்றும் விட்டம்",
                    keywords = "வட்டம் ஆரம்",
                    createdAtEpochMillis = 3L,
                    updatedAtEpochMillis = 3L,
                ),
            )

            assertEquals(englishId, dao.search("quadratic", 10).single().id)
            assertEquals(tamilId, dao.search("வட்டம்", 10).single().id)
            assertEquals(2, dao.recordCount())
        } finally {
            database.close()
        }
    }
}
