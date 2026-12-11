package com.example.llama.knowledge

import android.content.Context
import android.graphics.Bitmap
import com.googlecode.tesseract.android.TessBaseAPI
import java.io.File

/** Offline printed-text OCR for English and Tamil. */
object LocalOcrService {
    private const val DATA_DIRECTORY = "tesseract"
    private val languages = listOf("eng", "tam")

    fun recognize(context: Context, bitmap: Bitmap): String {
        val root = File(context.filesDir, DATA_DIRECTORY)
        val tessdata = File(root, "tessdata")
        if (!tessdata.exists() && !tessdata.mkdirs()) {
            throw IllegalStateException("Could not create the local OCR data folder.")
        }
        languages.forEach { language ->
            val assetName = "tessdata/$language.traineddata"
            val destination = File(tessdata, "$language.traineddata")
            if (!destination.isFile || destination.length() == 0L) {
                context.assets.open(assetName).use { input ->
                destination.outputStream().use { output -> input.copyTo(output) }
                }
            }
        }

        val api = TessBaseAPI()
        try {
            check(api.init(root.absolutePath, languages.joinToString("+"))) {
                "English and Tamil OCR data could not be initialized."
            }
            api.setImage(bitmap)
            return api.getUTF8Text().orEmpty().trim()
        } finally {
            api.recycle()
        }
    }
}
