package com.example.llama.knowledge

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase

@Database(
    entities = [
        KnowledgeSourceEntity::class,
        KnowledgeRecordEntity::class,
        KnowledgeRecordFtsEntity::class,
    ],
    version = 1,
    exportSchema = true,
)
abstract class KnowledgeDatabase : RoomDatabase() {
    abstract fun knowledgeDao(): KnowledgeDao
}

/** Opens only the subject database requested by the caller. */
object KnowledgeDatabaseRegistry {
    private val databases = mutableMapOf<KnowledgeSubject, KnowledgeDatabase>()

    @Synchronized
    fun get(context: Context, subject: KnowledgeSubject): KnowledgeDatabase {
        return databases.getOrPut(subject) {
            Room.databaseBuilder(
                context.applicationContext,
                KnowledgeDatabase::class.java,
                subject.databaseFileName,
            ).build()
        }
    }

    @Synchronized
    fun closeAll() {
        databases.values.forEach(KnowledgeDatabase::close)
        databases.clear()
    }
}
