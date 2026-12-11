package com.example.llama.knowledge

import android.content.Context
import kotlinx.coroutines.CancellationException
import java.util.Locale

enum class KnowledgeRouteStatus {
    SKIPPED,
    NO_RESULTS,
    RESULTS,
    PARTIAL_DATABASE_FAILURE,
    DATABASE_UNAVAILABLE,
}

enum class KnowledgeRouteSkipReason {
    EMPTY_QUERY,
    UNKNOWN_MODE,
    NO_RECOGNIZED_SUBJECT,
    LIVE_MARKET_DATA,
}

data class KnowledgeRoutePlan(
    val subjects: List<KnowledgeSubject>,
    val skipReason: KnowledgeRouteSkipReason? = null,
)

data class KnowledgeRoutedRecord(
    val subject: KnowledgeSubject,
    val record: KnowledgeRecordEntity,
) {
    val sourceName: String? get() = record.sourceName
    val chapter: String? get() = record.chapter
    val pageNumber: Int? get() = record.pageNumber
}

data class KnowledgeRouteResult(
    val subjectsSearched: List<KnowledgeSubject>,
    val records: List<KnowledgeRoutedRecord>,
    val unavailableSubjects: List<KnowledgeSubject> = emptyList(),
    val skipReason: KnowledgeRouteSkipReason? = null,
) {
    val status: KnowledgeRouteStatus
        get() = when {
            skipReason != null -> KnowledgeRouteStatus.SKIPPED
            records.isNotEmpty() && unavailableSubjects.isNotEmpty() ->
                KnowledgeRouteStatus.PARTIAL_DATABASE_FAILURE
            records.isNotEmpty() -> KnowledgeRouteStatus.RESULTS
            unavailableSubjects.isNotEmpty() -> KnowledgeRouteStatus.DATABASE_UNAVAILABLE
            else -> KnowledgeRouteStatus.NO_RESULTS
        }
}

/** Selects only relevant local subject databases, then searches each selected database. */
class KnowledgeRouter(context: Context) {
    private val appContext = context.applicationContext

    suspend fun route(
        mode: String,
        query: String,
        limitPerSubject: Int = 3,
    ): KnowledgeRouteResult {
        require(limitPerSubject in 1..5) { "Limit per subject must be between 1 and 5" }
        val plan = plan(mode, query)
        if (plan.subjects.isEmpty()) {
            return KnowledgeRouteResult(
                subjectsSearched = emptyList(),
                records = emptyList(),
                skipReason = plan.skipReason,
            )
        }

        val records = mutableListOf<KnowledgeRoutedRecord>()
        val unavailable = mutableListOf<KnowledgeSubject>()
        for (subject in plan.subjects) {
            try {
                val found = KnowledgeRepository(appContext, subject)
                    .searchText(query, limitPerSubject)
                records += found.map { KnowledgeRoutedRecord(subject, it) }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                unavailable += subject
            }
        }

        return KnowledgeRouteResult(
            subjectsSearched = plan.subjects,
            records = records,
            unavailableSubjects = unavailable,
        )
    }

    companion object {
        private val studySubjects = setOf(
            KnowledgeSubject.MATHS,
            KnowledgeSubject.SCIENCE,
            KnowledgeSubject.PROGRAMMING,
            KnowledgeSubject.ENGINEERING,
        )

        private val subjectKeywords = linkedMapOf(
            KnowledgeSubject.MATHS to listOf(
                "math", "maths", "mathematics", "arithmetic", "algebra", "geometry",
                "trigonometry", "calculus", "statistics", "formula", "equation", "theorem",
                "quadratic", "pythagoras", "pythagorean", "triangle", "fraction", "integral",
                "derivative", "probability",
            ),
            KnowledgeSubject.TAMIL to listOf(
                "tamil", "thirukkural", "thirukural", "தமிழ்", "திருக்குறள்", "வினைச்சொல்",
                "இலக்கணம்", "literature", "vocabulary",
            ),
            KnowledgeSubject.SCIENCE to listOf(
                "science", "physics", "chemistry", "biology", "photosynthesis", "atom",
                "molecule", "force", "gravity", "energy", "ecosystem", "chemical", "gene",
                "dna", "heat", "light",
            ),
            KnowledgeSubject.PROGRAMMING to listOf(
                "programming", "coding", "code", "pointer", "python", "java", "compiler",
                "function", "variable", "algorithm", "recursion", "array", "c++", "c language",
                "data structure", "loop",
            ),
            KnowledgeSubject.ENGINEERING to listOf(
                "engineering", "mechanical", "electrical", "electronics", "civil engineering",
                "circuit", "turbine", "motor", "structural", "bridge design",
            ),
            KnowledgeSubject.STOCK to listOf(
                "stock", "stocks", "share market", "trading", "trader", "technical analysis",
                "fundamental analysis", "risk management", "portfolio", "nse", "bse",
                "candlestick", "brokerage", "valuation", "dividend", "stop loss",
            ),
        )

        private val liveMarketCues = listOf(
            "live price", "current price", "today's price", "today price", "price today",
            "right now", "latest price", "nifty now", "sensex now", "nifty level", "sensex level",
        )

        private val generalKnowledgeCues = listOf(
            "what ", "what's ", "what’s ", "why ", "how ", "who ", "where ",
            "when ", "which ", "explain ", "describe ", "define ", "summarize ",
            "summarise ", "compare ", "difference between ", "according to ",
            "tell me about ", "can you explain ",
        )

        private val documentReferenceCues = listOf(
            "my book", "this book", "the book", "my pdf", "this pdf", "the pdf",
            "uploaded document", "uploaded pdf", "from the document", "in the document",
            "according to the book", "according to my book",
        )

        /** Pure route planning, shared by chat integration and instrumentation tests. */
        fun plan(mode: String, query: String): KnowledgeRoutePlan {
            val normalized = query.trim().lowercase(Locale.ROOT)
            if (normalized.isEmpty()) {
                return KnowledgeRoutePlan(emptyList(), KnowledgeRouteSkipReason.EMPTY_QUERY)
            }

            val modeKey = mode.trim().uppercase(Locale.ROOT)
            if (modeKey !in setOf("GENERAL", "STUDY", "STOCK", "TAMIL")) {
                return KnowledgeRoutePlan(emptyList(), KnowledgeRouteSkipReason.UNKNOWN_MODE)
            }

            if (isLiveMarketDataRequest(normalized)) {
                return KnowledgeRoutePlan(emptyList(), KnowledgeRouteSkipReason.LIVE_MARKET_DATA)
            }

            val recognized = subjectKeywords.mapNotNull { (subject, keywords) ->
                subject.takeIf { keywords.any { keyword -> containsKeyword(normalized, keyword) } }
            }.toMutableList()
            if (normalized.any { Character.UnicodeScript.of(it.code) == Character.UnicodeScript.TAMIL } &&
                KnowledgeSubject.TAMIL !in recognized
            ) {
                recognized += KnowledgeSubject.TAMIL
            }
            val selected = when (modeKey) {
                "TAMIL" -> listOf(KnowledgeSubject.TAMIL)
                "STOCK" -> recognized.filter { it == KnowledgeSubject.STOCK }
                "STUDY" -> recognized.filter { it in studySubjects }
                else -> when {
                    documentReferenceCues.any { cue -> normalized.contains(cue) } ->
                        (recognized + KnowledgeSubject.GENERAL).distinct()
                    recognized.isNotEmpty() ->
                        if (generalKnowledgeCues.any { cue -> normalized.startsWith(cue) }) {
                            (recognized + KnowledgeSubject.GENERAL).distinct()
                        } else {
                            recognized
                        }
                    generalKnowledgeCues.any { cue -> normalized.startsWith(cue) } ->
                        listOf(KnowledgeSubject.GENERAL)
                    else -> emptyList()
                }
            }

            return if (selected.isEmpty()) {
                KnowledgeRoutePlan(emptyList(), KnowledgeRouteSkipReason.NO_RECOGNIZED_SUBJECT)
            } else {
                KnowledgeRoutePlan(selected.distinct())
            }
        }

        private fun containsKeyword(query: String, keyword: String): Boolean {
            if (keyword.any { Character.UnicodeScript.of(it.code) == Character.UnicodeScript.TAMIL }) {
                return query.contains(keyword)
            }
            val pattern = Regex(
                "(?<![\\p{L}\\p{N}])${Regex.escape(keyword)}(?![\\p{L}\\p{N}])",
            )
            return pattern.containsMatchIn(query)
        }

        private fun isLiveMarketDataRequest(query: String): Boolean {
            val mentionsMarket = listOf("stock", "share", "nifty", "sensex", "market")
                .any { containsKeyword(query, it) }
            val hasLiveCue = liveMarketCues.any { query.contains(it) } ||
                (mentionsMarket && listOf("today", "live", "current", "latest", "now")
                    .any { containsKeyword(query, it) } && query.contains("price"))
            return mentionsMarket && hasLiveCue
        }
    }
}
