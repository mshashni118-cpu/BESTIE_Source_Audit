package com.example.llama.knowledge

import androidx.room.ColumnInfo
import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Fts4
import androidx.room.Index
import androidx.room.PrimaryKey
import androidx.room.FtsOptions

/** Independent local databases keep subjects isolated and can be opened on demand. */
enum class KnowledgeSubject(val databaseFileName: String) {
    GENERAL("general.db"),
    MATHS("maths.db"),
    TAMIL("tamil.db"),
    SCIENCE("science.db"),
    PROGRAMMING("programming.db"),
    ENGINEERING("engineering.db"),
    STOCK("stock.db"),
}

@Entity(
    tableName = "knowledge_sources",
    indices = [Index(value = ["sha256"], unique = true)],
)
data class KnowledgeSourceEntity(
    @PrimaryKey val id: String,
    @ColumnInfo(name = "source_name") val sourceName: String,
    @ColumnInfo(name = "sha256") val sha256: String,
    @ColumnInfo(name = "imported_at") val importedAtEpochMillis: Long,
)

@Entity(
    tableName = "knowledge_records",
    foreignKeys = [
        ForeignKey(
            entity = KnowledgeSourceEntity::class,
            parentColumns = ["id"],
            childColumns = ["source_document_id"],
            onDelete = ForeignKey.SET_NULL,
        ),
    ],
    indices = [Index("source_document_id"), Index("topic"), Index("language")],
)
data class KnowledgeRecordEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val topic: String,
    val subtopic: String? = null,
    val language: String = "und",
    val title: String,
    val question: String? = null,
    val answer: String,
    val formula: String? = null,
    val example: String? = null,
    val difficulty: String? = null,
    @ColumnInfo(name = "source_name") val sourceName: String? = null,
    val chapter: String? = null,
    @ColumnInfo(name = "page_number") val pageNumber: Int? = null,
    val keywords: String? = null,
    @ColumnInfo(name = "created_at") val createdAtEpochMillis: Long,
    @ColumnInfo(name = "updated_at") val updatedAtEpochMillis: Long,
    @ColumnInfo(name = "source_document_id") val sourceDocumentId: String? = null,
)

/** External-content FTS4 index; Room maintains it when knowledge_records changes. */
@Fts4(
    contentEntity = KnowledgeRecordEntity::class,
    tokenizer = FtsOptions.TOKENIZER_UNICODE61,
)
@Entity(tableName = "knowledge_records_fts")
data class KnowledgeRecordFtsEntity(
    val topic: String,
    val subtopic: String?,
    val language: String,
    val title: String,
    val question: String?,
    val answer: String,
    val formula: String?,
    val example: String?,
    val difficulty: String?,
    @ColumnInfo(name = "source_name") val sourceName: String?,
    val chapter: String?,
    @ColumnInfo(name = "page_number") val pageNumber: Int?,
    val keywords: String?,
    @ColumnInfo(name = "created_at") val createdAtEpochMillis: Long,
    @ColumnInfo(name = "updated_at") val updatedAtEpochMillis: Long,
    @ColumnInfo(name = "source_document_id") val sourceDocumentId: String?,
)
