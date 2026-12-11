package com.example.llama.knowledge

import android.content.Context
import java.util.UUID

sealed interface KnowledgeDocumentImportResult {
    data class Imported(val recordCount: Int) : KnowledgeDocumentImportResult
    data class AlreadyImported(val recordCount: Int) : KnowledgeDocumentImportResult
}

/** App-facing persistence API. Retrieval policy and chat integration are later stages. */
class KnowledgeRepository(context: Context, private val subject: KnowledgeSubject) {
    private val database = KnowledgeDatabaseRegistry.get(context, subject)
    private val dao = database.knowledgeDao()

    /** Adds the built-in example records explicitly; repeated calls do not duplicate them. */
    suspend fun seedSampleData(): Int = KnowledgeSampleSeeder.seed(database, subject)

    suspend fun registerSource(
        sourceName: String,
        sha256: String,
        importedAtEpochMillis: Long = System.currentTimeMillis(),
    ): KnowledgeSourceEntity {
        val source = KnowledgeSourceEntity(
            id = UUID.randomUUID().toString(),
            sourceName = sourceName,
            sha256 = sha256.lowercase(),
            importedAtEpochMillis = importedAtEpochMillis,
        )
        dao.insertSource(source)
        return dao.getSourceByHash(source.sha256)
            ?: error("Knowledge source could not be saved")
    }

    suspend fun addRecord(record: KnowledgeRecordEntity): Long = dao.insertRecord(record)

    suspend fun addRecords(records: List<KnowledgeRecordEntity>): List<Long> =
        dao.insertRecords(records)

    /** Saves page chunks under a deduplicated source record in this subject database. */
    suspend fun importDocumentRecords(
        sourceName: String,
        sha256: String,
        records: List<KnowledgeRecordEntity>,
    ): KnowledgeDocumentImportResult {
        require(records.isNotEmpty()) { "There is no selectable text to save" }
        val source = registerSource(sourceName, sha256)
        val existingCount = dao.recordCountForSource(source.id)
        if (existingCount > 0) {
            return KnowledgeDocumentImportResult.AlreadyImported(existingCount)
        }

        val now = System.currentTimeMillis()
        val linkedRecords = records.map { record ->
            record.copy(
                sourceName = source.sourceName,
                sourceDocumentId = source.id,
                createdAtEpochMillis = now,
                updatedAtEpochMillis = now,
            )
        }
        return KnowledgeDocumentImportResult.Imported(
            recordCount = dao.insertRecords(linkedRecords).count { it >= 0L },
        )
    }

    suspend fun getRecord(id: Long): KnowledgeRecordEntity? = dao.getRecord(id)

    /** The caller supplies a safely quoted FTS4 MATCH expression. */
    suspend fun search(matchQuery: String, limit: Int = 20): List<KnowledgeRecordEntity> {
        validateLimit(limit)
        require(matchQuery.isNotBlank()) { "Search query must not be blank" }
        return dao.search(matchQuery, limit)
    }

    /** Converts ordinary English, Tamil, or Tanglish text into a quoted FTS4 query. */
    suspend fun searchText(text: String, limit: Int = 20): List<KnowledgeRecordEntity> {
        validateLimit(limit)
        val matchQuery = KnowledgeQueryParser.toFtsMatchExpression(text) ?: return emptyList()
        return dao.search(matchQuery, limit)
    }

    suspend fun recordCount(): Int = dao.recordCount()

    private fun validateLimit(limit: Int) {
        require(limit in 1..100) { "Search limit must be between 1 and 100" }
    }
}
