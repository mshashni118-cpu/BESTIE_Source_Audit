package com.example.llama.knowledge

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query

@Dao
interface KnowledgeDao {
    @Insert(onConflict = OnConflictStrategy.IGNORE)
    suspend fun insertSource(source: KnowledgeSourceEntity): Long

    @Query("SELECT * FROM knowledge_sources WHERE sha256 = :sha256 LIMIT 1")
    suspend fun getSourceByHash(sha256: String): KnowledgeSourceEntity?

    @Query("SELECT * FROM knowledge_sources WHERE id = :id LIMIT 1")
    suspend fun getSourceById(id: String): KnowledgeSourceEntity?

    @Insert
    suspend fun insertRecord(record: KnowledgeRecordEntity): Long

    @Insert
    suspend fun insertRecords(records: List<KnowledgeRecordEntity>): List<Long>

    @Query("SELECT * FROM knowledge_records WHERE id = :id LIMIT 1")
    suspend fun getRecord(id: Long): KnowledgeRecordEntity?

    @Query(
        """
        SELECT records.* FROM knowledge_records AS records
        INNER JOIN knowledge_records_fts
            ON records.id = knowledge_records_fts.rowid
        WHERE knowledge_records_fts MATCH :matchQuery
        LIMIT :limit
        """,
    )
    suspend fun search(matchQuery: String, limit: Int): List<KnowledgeRecordEntity>

    @Query("SELECT COUNT(*) FROM knowledge_records")
    suspend fun recordCount(): Int

    @Query("SELECT COUNT(*) FROM knowledge_records WHERE source_document_id = :sourceId")
    suspend fun recordCountForSource(sourceId: String): Int
}
