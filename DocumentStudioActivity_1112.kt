
package com.example.llama

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Path
import android.graphics.PointF
import android.graphics.pdf.PdfRenderer
import android.graphics.RectF
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.os.ParcelFileDescriptor
import android.os.Handler
import android.os.Looper
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.WindowInsets
import android.widget.ImageView
import android.widget.PopupMenu
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import android.content.res.ColorStateList
import android.graphics.Color
import android.view.Gravity
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView.ScaleType
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.button.MaterialButton
import com.arm.aichat.AiChat
import com.arm.aichat.InferenceEngine
import com.tom_roush.pdfbox.android.PDFBoxResourceLoader
import com.tom_roush.pdfbox.contentstream.PDFGraphicsStreamEngine
import com.tom_roush.pdfbox.cos.COSName
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.pdmodel.PDPage
import com.tom_roush.pdfbox.pdmodel.graphics.image.PDImage
import com.tom_roush.pdfbox.text.PDFTextStripper
import com.tom_roush.pdfbox.rendering.PDFRenderer as PDFBoxRenderer
import com.tom_roush.pdfbox.rendering.ImageType
import com.tom_roush.pdfbox.rendering.RenderDestination
import com.tom_roush.pdfbox.text.TextPosition
import com.example.llama.knowledge.KnowledgeDocumentImportResult
import com.example.llama.knowledge.LocalOcrService
import com.example.llama.knowledge.KnowledgeRepository
import com.example.llama.knowledge.KnowledgeSubject
import com.example.llama.knowledge.PdfKnowledgeImporter
import com.example.llama.knowledge.displayName
import java.io.IOException
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlinx.coroutines.runBlocking

private class PdfImageBoundsCollector(page: PDPage) : PDFGraphicsStreamEngine(page) {

    val imageBounds = mutableListOf<RectF>()
    private var currentPoint = PointF(0f, 0f)

    override fun drawImage(pdImage: PDImage) {
        val transform = graphicsState.currentTransformationMatrix
        val pageBox = currentPage.cropBox
        val rotation = ((currentPage.rotation % 360) + 360) % 360

        val corners = listOf(
            transform.transformPoint(0f, 0f),
            transform.transformPoint(1f, 0f),
            transform.transformPoint(0f, 1f),
            transform.transformPoint(1f, 1f)
        )

        val displayPoints = corners.map { point ->
            when (rotation) {
                90 -> PointF(
                    point.y - pageBox.lowerLeftY,
                    point.x - pageBox.lowerLeftX
                )
                180 -> PointF(
                    pageBox.upperRightX - point.x,
                    point.y - pageBox.lowerLeftY
                )
                270 -> PointF(
                    pageBox.upperRightY - point.y,
                    pageBox.upperRightX - point.x
                )
                else -> PointF(
                    point.x - pageBox.lowerLeftX,
                    pageBox.upperRightY - point.y
                )
            }
        }

        imageBounds.add(
            RectF(
                displayPoints.minOf { it.x },
                displayPoints.minOf { it.y },
                displayPoints.maxOf { it.x },
                displayPoints.maxOf { it.y }
            )
        )
    }

    override fun appendRectangle(p0: PointF, p1: PointF, p2: PointF, p3: PointF) {
        currentPoint = p3
    }

    override fun clip(windingRule: Path.FillType) = Unit

    override fun moveTo(x: Float, y: Float) {
        currentPoint = PointF(x, y)
    }

    override fun lineTo(x: Float, y: Float) {
        currentPoint = PointF(x, y)
    }

    override fun curveTo(x1: Float, y1: Float, x2: Float, y2: Float, x3: Float, y3: Float) {
        currentPoint = PointF(x3, y3)
    }

    override fun getCurrentPoint(): PointF = currentPoint

    override fun closePath() = Unit

    override fun endPath() = Unit

    override fun strokePath() = Unit

    override fun fillPath(windingRule: Path.FillType) = Unit

    override fun fillAndStrokePath(windingRule: Path.FillType) = Unit

    override fun shadingFill(shadingName: COSName) = Unit
}

class DocumentStudioActivity : Activity() {

    companion object {
        private const val REQUEST_PDF = 1001
        private const val REQUEST_VISION_PROJECTOR = 1002
    }

    private lateinit var pdfImage: ImageView
    private lateinit var pdfPageList: RecyclerView
    private lateinit var pdfPageHorizontalScroll: HorizontalScrollView
    private lateinit var pdfTextView: TextView
    private lateinit var pdfTextScrollView: ScrollView
    private lateinit var pageStatus: TextView
    private lateinit var documentStatus: TextView

    private lateinit var previousButton: MaterialButton
    private lateinit var nextButton: MaterialButton
    private lateinit var androidButton: MaterialButton
    private lateinit var pdfBoxButton: MaterialButton
    private lateinit var imageButton: MaterialButton
    private lateinit var importKnowledgeButton: MaterialButton
    private lateinit var visionProjectorButton: MaterialButton
    private lateinit var ocrPageButton: MaterialButton

    private var fileDescriptor: ParcelFileDescriptor? = null
    private var pdfRenderer: PdfRenderer? = null

    private var pdfBoxDocument: PDDocument? = null
    private var pdfBoxRenderer: PDFBoxRenderer? = null

    private var pdfUri: Uri? = null

    private var currentPage = 0
    private var currentBitmap: Bitmap? = null
    private var reflowTouchStartY = 0f
    private var reflowPinchActive = false
    private var reflowFontSizeSp = 16f
    private var continuousPageZoom = 1f
    private var continuousPageBaseWidth = 0
    private lateinit var reflowScaleDetector: ScaleGestureDetector
    private var pageRenderExecutor: ExecutorService? = null
    private val pageImageMatrix = Matrix()
    private var pageZoom = 1f
    private var lastImageTouchX = 0f
    private var lastImageTouchY = 0f
    private var imageGestureActive = false
    private var doubleTapHandled = false
    private lateinit var pageScaleDetector: ScaleGestureDetector
    private lateinit var pageGestureDetector: GestureDetector

    private var selectedEngine = "ANDROID"
    private var showingText = false
    private var showingContinuousReflow = false
    private var isRendering = false
    private var isImporting = false
    private var isDestroyed = false

    private val mainHandler = Handler(Looper.getMainLooper())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        setContentView(R.layout.activity_document_studio)
        applyReaderSystemInsets()

        pdfImage = findViewById(R.id.pdf_page_image)
        pdfPageList = findViewById(R.id.pdf_page_list)
        pdfPageHorizontalScroll = findViewById(R.id.pdf_page_horizontal_scroll)
        pdfPageList.layoutManager = LinearLayoutManager(this)
        pdfPageList.addOnScrollListener(object : RecyclerView.OnScrollListener() {
            override fun onScrolled(recyclerView: RecyclerView, dx: Int, dy: Int) {
                val firstVisible =
                    (recyclerView.layoutManager as? LinearLayoutManager)
                        ?.findFirstVisibleItemPosition()
                        ?: RecyclerView.NO_POSITION
                if (firstVisible != RecyclerView.NO_POSITION && currentPage != firstVisible) {
                    currentPage = firstVisible
                    updateNavigation()
                }
            }
        })
        pdfTextView = findViewById(R.id.pdf_page_text)
        pdfTextScrollView = findViewById(R.id.pdf_page_text_scroll)
        reflowScaleDetector = ScaleGestureDetector(
            this,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    reflowFontSizeSp =
                        (reflowFontSizeSp * detector.scaleFactor).coerceIn(12f, 34f)
                    pdfTextView.setTextSize(
                        android.util.TypedValue.COMPLEX_UNIT_SP,
                        reflowFontSizeSp
                    )
                    return true
                }
            }
        )
        pdfTextView.setOnTouchListener { view, event ->
            if (showingContinuousReflow) {
                reflowScaleDetector.onTouchEvent(event)
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> reflowTouchStartY = event.y
                    MotionEvent.ACTION_POINTER_DOWN -> {
                        if (event.pointerCount >= 2) {
                            reflowPinchActive = true
                            view.parent?.requestDisallowInterceptTouchEvent(true)
                        }
                    }
                    MotionEvent.ACTION_MOVE -> {
                        if (reflowPinchActive || reflowScaleDetector.isInProgress) {
                            view.parent?.requestDisallowInterceptTouchEvent(true)
                        }
                        val verticalDrag = kotlin.math.abs(event.y - reflowTouchStartY) >
                            (8f * resources.displayMetrics.density)
                        if (verticalDrag && !reflowPinchActive) {
                            // Text selection may ask the parent not to intercept.
                            // Let the outer reader scroll take vertical swipes.
                            view.parent?.requestDisallowInterceptTouchEvent(false)
                        }
                    }
                    MotionEvent.ACTION_POINTER_UP -> {
                        reflowPinchActive = false
                        view.parent?.requestDisallowInterceptTouchEvent(false)
                    }
                    MotionEvent.ACTION_UP,
                    MotionEvent.ACTION_CANCEL -> {
                        reflowPinchActive = false
                        view.parent?.requestDisallowInterceptTouchEvent(false)
                    }
                }
            }
            false
        }
        configurePageImageGestures()

        pageStatus = findViewById(R.id.pdf_page_status)
        documentStatus = findViewById(R.id.pdf_document_status)

        previousButton = findViewById(R.id.pdf_previous_button)
        nextButton = findViewById(R.id.pdf_next_button)

        androidButton =
            findViewById(R.id.pdf_renderer_android_button)

        pdfBoxButton =
            findViewById(R.id.pdf_renderer_pdfbox_button)

        imageButton =
            findViewById(R.id.pdf_show_image_button)

        importKnowledgeButton =
            findViewById(R.id.pdf_import_knowledge_button)
        importKnowledgeButton.isEnabled = false

        visionProjectorButton = findViewById(R.id.pdf_vision_projector_button)
        visionProjectorButton.setOnClickListener { chooseVisionProjector() }

        ocrPageButton = findViewById(R.id.pdf_ocr_page_button)
        ocrPageButton.setOnClickListener { runOcrOnCurrentPage() }

        findViewById<MaterialButton>(
            R.id.document_studio_back
        ).setOnClickListener {
            finish()
        }

        findViewById<MaterialButton>(
            R.id.document_studio_more
        ).setOnClickListener { view ->
            showMoreActions(view)
        }

        findViewById<MaterialButton>(
            R.id.pdf_open_button
        ).setOnClickListener {
            openPdfPicker()
        }

        importKnowledgeButton.setOnClickListener {
            chooseKnowledgeSubject()
        }

        previousButton.setOnClickListener {
            showPage(currentPage - 1)
        }

        nextButton.setOnClickListener {
            showPage(currentPage + 1)
        }

        androidButton.setOnClickListener {
            selectAndroidRenderer()
        }

        pdfBoxButton.setOnClickListener {
            selectPdfBoxRenderer()
        }

        imageButton.setOnClickListener {
            showImageView()
        }

        updateEngineButtons()
        updateViewButtons()
        updateNavigation()
    }

    private fun configurePageImageGestures() {
        pdfImage.scaleType = ImageView.ScaleType.MATRIX
        pdfImage.contentDescription =
            "PDF page preview. Pinch to zoom, drag to pan, double-tap to reset."

        pageScaleDetector = ScaleGestureDetector(
            this,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    val nextZoom = (pageZoom * detector.scaleFactor).coerceIn(1f, 5f)
                    val scaleFactor = nextZoom / pageZoom
                    if (scaleFactor != 1f) {
                        pageImageMatrix.postScale(
                            scaleFactor,
                            scaleFactor,
                            detector.focusX,
                            detector.focusY
                        )
                        pageZoom = nextZoom
                        constrainPageImageMatrix()
                        imageGestureActive = true
                    }
                    return true
                }
            }
        )

        pageGestureDetector = GestureDetector(
            this,
            object : GestureDetector.SimpleOnGestureListener() {
                override fun onDown(event: MotionEvent): Boolean = true

                override fun onDoubleTap(event: MotionEvent): Boolean {
                    if (pageZoom > 1.01f) {
                        resetPageImageZoom()
                    } else {
                        zoomPageImageTo(2f, event.x, event.y)
                    }
                    doubleTapHandled = true
                    imageGestureActive = true
                    return true
                }
            }
        )

        pdfImage.setOnTouchListener { view, event ->
            pageScaleDetector.onTouchEvent(event)
            pageGestureDetector.onTouchEvent(event)

            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    lastImageTouchX = event.x
                    lastImageTouchY = event.y
                    imageGestureActive = pageZoom > 1.01f
                    doubleTapHandled = false
                    view.parent?.requestDisallowInterceptTouchEvent(imageGestureActive)
                }

                MotionEvent.ACTION_POINTER_DOWN -> {
                    if (event.pointerCount >= 2) {
                        imageGestureActive = true
                        view.parent?.requestDisallowInterceptTouchEvent(true)
                    }
                }

                MotionEvent.ACTION_MOVE -> {
                    if (pageScaleDetector.isInProgress) {
                        imageGestureActive = true
                    } else if (pageZoom > 1.01f) {
                        val deltaX = event.x - lastImageTouchX
                        val deltaY = event.y - lastImageTouchY
                        pageImageMatrix.postTranslate(deltaX, deltaY)
                        constrainPageImageMatrix()
                        imageGestureActive = true
                    }
                    lastImageTouchX = event.x
                    lastImageTouchY = event.y
                }

                MotionEvent.ACTION_POINTER_UP -> {
                    val remainingIndex = if (event.actionIndex == 0) 1 else 0
                    if (remainingIndex < event.pointerCount) {
                        lastImageTouchX = event.getX(remainingIndex)
                        lastImageTouchY = event.getY(remainingIndex)
                    }
                }
            }

            if (event.actionMasked == MotionEvent.ACTION_UP ||
                event.actionMasked == MotionEvent.ACTION_CANCEL
            ) {
                imageGestureActive = false
                doubleTapHandled = false
                view.parent?.requestDisallowInterceptTouchEvent(false)
            }

            // Keep receiving the stream after ACTION_DOWN. At 1x the parent
            // ScrollView can still intercept a vertical swipe for page reading.
            true
        }
    }

    private fun zoomPageImageTo(targetZoom: Float, focusX: Float, focusY: Float) {
        val boundedZoom = targetZoom.coerceIn(1f, 5f)
        val scaleFactor = boundedZoom / pageZoom
        if (scaleFactor == 1f) return

        pageImageMatrix.postScale(scaleFactor, scaleFactor, focusX, focusY)
        pageZoom = boundedZoom
        constrainPageImageMatrix()
        pdfImage.imageMatrix = pageImageMatrix
    }

    private fun resetPageImageZoom() {
        pageZoom = 1f
        val drawable = pdfImage.drawable ?: return
        val viewWidth = pdfImage.width.toFloat()
        val viewHeight = pdfImage.height.toFloat()
        if (viewWidth <= 0f || viewHeight <= 0f) return

        val source = RectF(
            0f,
            0f,
            drawable.intrinsicWidth.toFloat(),
            drawable.intrinsicHeight.toFloat()
        )
        val destination = RectF(0f, 0f, viewWidth, viewHeight)
        pageImageMatrix.setRectToRect(
            source,
            destination,
            Matrix.ScaleToFit.CENTER
        )
        pdfImage.imageMatrix = pageImageMatrix
    }

    private fun constrainPageImageMatrix() {
        val drawable = pdfImage.drawable ?: return
        val imageBounds = RectF(
            0f,
            0f,
            drawable.intrinsicWidth.toFloat(),
            drawable.intrinsicHeight.toFloat()
        )
        pageImageMatrix.mapRect(imageBounds)

        val viewWidth = pdfImage.width.toFloat()
        val viewHeight = pdfImage.height.toFloat()
        if (viewWidth <= 0f || viewHeight <= 0f) return

        val deltaX = when {
            imageBounds.width() <= viewWidth ->
                (viewWidth - imageBounds.width()) / 2f - imageBounds.left
            imageBounds.left > 0f -> -imageBounds.left
            imageBounds.right < viewWidth -> viewWidth - imageBounds.right
            else -> 0f
        }

        val deltaY = when {
            imageBounds.height() <= viewHeight ->
                (viewHeight - imageBounds.height()) / 2f - imageBounds.top
            imageBounds.top > 0f -> -imageBounds.top
            imageBounds.bottom < viewHeight -> viewHeight - imageBounds.bottom
            else -> 0f
        }

        pageImageMatrix.postTranslate(deltaX, deltaY)
        pdfImage.imageMatrix = pageImageMatrix
    }

    private fun applyReaderSystemInsets() {
        window.setDecorFitsSystemWindows(false)
        window.statusBarColor = Color.rgb(23, 30, 38)
        window.navigationBarColor = Color.rgb(23, 30, 38)

        val root = findViewById<View>(R.id.document_studio_root)
        val baseLeft = root.paddingLeft
        val baseTop = root.paddingTop
        val baseRight = root.paddingRight
        val baseBottom = root.paddingBottom

        root.setOnApplyWindowInsetsListener { view, insets ->
            val safeInsets = insets.getInsets(
                WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout()
            )
            view.setPadding(
                baseLeft + safeInsets.left,
                baseTop + safeInsets.top,
                baseRight + safeInsets.right,
                baseBottom + safeInsets.bottom
            )
            insets
        }
        root.requestApplyInsets()
    }

    private fun showMoreActions(anchor: View) {
        PopupMenu(this, anchor).apply {
            menu.add(0, 1, 0, "Save PDF to knowledge")
            menu.add(0, 2, 1, "Select Gemma vision projector")
            menu.add(0, 3, 2, "Extract PDF text")
            menu.add(0, 4, 3, "Show page image")
            menu.add(0, 5, 4, "Use Android page renderer")
            menu.add(0, 6, 5, "Read all pages (reflow)")

            setOnMenuItemClickListener { item ->
                when (item.itemId) {
                    1 -> chooseKnowledgeSubject()
                    2 -> chooseVisionProjector()
                    3 -> selectPdfBoxRenderer()
                    4 -> showImageView()
                    5 -> selectAndroidRenderer()
                    6 -> startContinuousReflow()
                    else -> return@setOnMenuItemClickListener false
                }
                true
            }
            show()
        }
    }

    private fun openPdfPicker() {

        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "application/pdf"
        }

        startActivityForResult(intent, REQUEST_PDF)
    }

    @Deprecated("Using legacy activity result for PDF selection")
    override fun onActivityResult(
        requestCode: Int,
        resultCode: Int,
        data: Intent?
    ) {
        super.onActivityResult(requestCode, resultCode, data)

        if (requestCode == REQUEST_PDF &&
            resultCode == RESULT_OK
        ) {
            data?.data?.let { uri ->
                openPdf(uri)
            }
        }

        if (requestCode == REQUEST_VISION_PROJECTOR && resultCode == RESULT_OK) {
            data?.data?.let(::copyVisionProjector)
        }
    }

    private fun chooseVisionProjector() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        startActivityForResult(intent, REQUEST_VISION_PROJECTOR)
    }

    /** Runs OCR for the visible page and shows the recognized text directly. */
    private fun runOcrOnCurrentPage() {
        if (pdfUri == null) {
            Toast.makeText(this, "Open a PDF first.", Toast.LENGTH_SHORT).show()
            return
        }
        if (isRendering || isImporting) return

        if (pdfBoxDocument == null || pdfBoxRenderer == null) {
            documentStatus.text = "Preparing the PDF page for OCR..."
            ensurePdfBoxLoaded {
                if (!isDestroyed) runOcrOnCurrentPage()
            }
            return
        }

        val pageIndex = currentPage
        val renderer = pdfBoxRenderer ?: return
        val engine = AiChat.getInferenceEngine(applicationContext)
        val projectorFile = File(filesDir, "models/vision/mmproj-gemma4-e2b.gguf")

        isRendering = true
        ocrPageButton.isEnabled = false
        updateNavigation()
        showTextView()
        pdfTextView.text = "Running offline OCR on page ${pageIndex + 1}..."
        documentStatus.text = "Recognizing English and Tamil print..."

        Thread {
            var bitmap: Bitmap? = null
            var imageFile: File? = null
            var resultText = ""
            var status = ""
            try {
                val renderedPage = renderer.renderImage(
                    pageIndex,
                    1.5f,
                    ImageType.RGB,
                    RenderDestination.VIEW,
                )
                bitmap = renderedPage

                val printedText = LocalOcrService.recognize(applicationContext, renderedPage)
                var visionText = ""
                if (projectorFile.isFile &&
                    engine.state.value is InferenceEngine.State.ModelReady
                ) {
                    val renderedImageFile = File(cacheDir, "document-studio-ocr-page-${pageIndex + 1}.jpg")
                    imageFile = renderedImageFile
                    renderedImageFile.outputStream().buffered().use { output ->
                        check(renderedPage.compress(Bitmap.CompressFormat.JPEG, 92, output)) {
                            "Could not prepare the page image for Gemma vision."
                        }
                    }
                    visionText = runBlocking {
                        engine.loadVisionProjector(projectorFile.absolutePath)
                        engine.recognizeImage(
                            renderedImageFile.absolutePath,
                            "Transcribe all visible text on this page accurately, including English, Tamil, " +
                                "and handwriting. Preserve mathematical functions, equations, and chemical " +
                                "formulas in readable plain text or LaTeX. Do not summarize or invent text.",
                            768,
                        )
                    }.trim()
                }

                resultText = buildString {
                    append("PAGE ${pageIndex + 1} - OCR RESULTS\n\n")
                    if (printedText.isNotBlank()) {
                        append("ENGLISH / TAMIL PRINT OCR\n")
                        append(printedText)
                        append("\n\n")
                    }
                    if (visionText.isNotBlank()) {
                        append("LOCAL GEMMA VISION (HANDWRITING / FORMULAS)\n")
                        append(visionText)
                    }
                    if (printedText.isBlank() && visionText.isBlank()) {
                        append("No text was recognized on this page.")
                    }
                }
                status = if (visionText.isNotBlank()) {
                    "OCR complete: printed text and Gemma vision results are shown."
                } else if (projectorFile.isFile) {
                    "Printed OCR complete. Load the local Gemma model in chat to run vision OCR too."
                } else {
                    "Printed OCR complete. Select the Gemma vision projector for handwriting and formulas."
                }
            } catch (error: Exception) {
                resultText = "OCR failed on page ${pageIndex + 1}: ${error.message ?: "Unable to read this page."}"
                status = "Page OCR failed."
            } finally {
                bitmap?.recycle()
                imageFile?.delete()
            }

            mainHandler.post {
                if (isDestroyed) return@post
                isRendering = false
                ocrPageButton.isEnabled = true
                pdfTextView.text = resultText
                documentStatus.text = status
                updateNavigation()
            }
        }.start()
    }

    private fun copyVisionProjector(uri: Uri) {
        visionProjectorButton.isEnabled = false
        documentStatus.text = "Copying the Gemma vision projector to app storage..."
        Thread {
            var result = ""
            try {
                val destination = File(filesDir, "models/vision/mmproj-gemma4-e2b.gguf")
                destination.parentFile?.mkdirs()
                contentResolver.openInputStream(uri)?.use { input ->
                    destination.outputStream().buffered().use { output -> input.copyTo(output) }
                } ?: throw IOException("Unable to open the selected projector file.")
                if (destination.length() < 1024L * 1024L) {
                    destination.delete()
                    throw IOException("The selected file is too small to be a Gemma projector.")
                }
                val engine = AiChat.getInferenceEngine(applicationContext)
                if (engine.state.value is InferenceEngine.State.ModelReady) {
                    runBlocking { engine.loadVisionProjector(destination.absolutePath) }
                    result = "Gemma vision projector loaded. Scanned pages can now use local image OCR."
                } else {
                    result = "Projector copied. Load the local Gemma model in chat, then select this projector again."
                }
            } catch (error: Exception) {
                result = "Vision projector setup failed: ${error.message ?: "Unable to load file"}"
            }
            mainHandler.post {
                if (isDestroyed) return@post
                visionProjectorButton.isEnabled = true
                documentStatus.text = result
                Toast.makeText(this, result, Toast.LENGTH_LONG).show()
            }
        }.start()
    }

    private fun openPdf(uri: Uri) {

        closePdf()

        try {

            try {
                contentResolver.takePersistableUriPermission(
                    uri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION
                )
            } catch (_: SecurityException) {
            }

            pdfUri = uri

            val descriptor =
                contentResolver.openFileDescriptor(uri, "r")
                    ?: throw IOException("Unable to open PDF")

            val renderer = PdfRenderer(descriptor)

            if (renderer.pageCount <= 0) {
                renderer.close()
                descriptor.close()
                throw IOException("PDF contains no pages")
            }

            fileDescriptor = descriptor
            pdfRenderer = renderer
            importKnowledgeButton.isEnabled = true

            currentPage = 0
            selectedEngine = "ANDROID"
            showingText = false

            showImageView()

            documentStatus.text = "PDF opened successfully"

            updateEngineButtons()
            showPage(0)

        } catch (e: Exception) {

            closePdf()

            documentStatus.text = "Unable to open PDF"

            Toast.makeText(
                this,
                "PDF error: ${e.message}",
                Toast.LENGTH_LONG
            ).show()
        }
    }

    private fun chooseKnowledgeSubject() {
        if (isImporting) return
        if (pdfUri == null) {
            Toast.makeText(this, "Open a PDF first.", Toast.LENGTH_SHORT).show()
            return
        }

        val subjects = KnowledgeSubject.values()
        AlertDialog.Builder(this)
            .setTitle("Save this PDF to which knowledge area?")
            .setItems(subjects.map { it.displayName }.toTypedArray()) { _, index ->
                subjects.getOrNull(index)?.let(::importPdfIntoKnowledge)
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun importPdfIntoKnowledge(subject: KnowledgeSubject) {
        val uri = pdfUri ?: return
        if (isImporting) return

        isImporting = true
        importKnowledgeButton.isEnabled = false
        documentStatus.text = "Reading PDF text and checking scanned pages for ${subject.displayName}..."

        Thread {
            var statusMessage = ""
            var toastMessage = ""
            try {
                PDFBoxResourceLoader.init(applicationContext)
                val sourceName = getPdfDisplayName(uri)
                val sha256 = contentResolver.openInputStream(uri)?.use {
                    PdfKnowledgeImporter.sha256(it)
                } ?: throw IOException("Unable to read the selected PDF")

                val engine = AiChat.getInferenceEngine(applicationContext)
                val projectorFile = File(filesDir, "models/vision/mmproj-gemma4-e2b.gguf")
                var useGemmaVision = projectorFile.isFile &&
                    engine.state.value is InferenceEngine.State.ModelReady
                if (useGemmaVision) {
                    try {
                        runBlocking { engine.loadVisionProjector(projectorFile.absolutePath) }
                    } catch (_: Exception) {
                        useGemmaVision = false
                    }
                }

                var pdfBoxPageRenderer: PDFBoxRenderer? = null
                val pages = contentResolver.openInputStream(uri)?.use { stream ->
                    PdfKnowledgeImporter.extractPages(stream) { document, pageIndex ->
                        mainHandler.post {
                            if (!isDestroyed) documentStatus.text =
                                "Running offline English and Tamil OCR on scanned page ${pageIndex + 1}..."
                        }
                        val renderer = pdfBoxPageRenderer ?: PDFBoxRenderer(document).also {
                            pdfBoxPageRenderer = it
                        }
                        val bitmap = renderer.renderImage(
                            pageIndex, 2.0f, ImageType.RGB, RenderDestination.VIEW
                        )
                        try {
                            val printedText = LocalOcrService.recognize(applicationContext, bitmap)
                            if (!useGemmaVision) return@extractPages printedText

                            val imageFile = File(cacheDir, "vision-ocr-page-${pageIndex + 1}.jpg")
                            imageFile.outputStream().buffered().use { output ->
                                bitmap.compress(Bitmap.CompressFormat.JPEG, 92, output)
                            }
                            try {
                                val visionText = runBlocking {
                                    engine.recognizeImage(
                                        imageFile.absolutePath,
                                        "Transcribe all visible text exactly, including handwriting. " +
                                            "Preserve Tamil and English. Express mathematical functions, " +
                                            "equations, and chemical formulas accurately using plain text or LaTeX. " +
                                            "Do not summarize or invent unreadable content.",
                                        768,
                                    )
                                }.trim()
                                listOf(
                                    printedText.takeIf(String::isNotBlank)?.let { "Printed OCR:\n$it" },
                                    visionText.takeIf(String::isNotBlank)?.let { "Gemma image reading:\n$it" },
                                ).filterNotNull().joinToString("\n\n")
                            } finally {
                                imageFile.delete()
                            }
                        } finally {
                            bitmap.recycle()
                        }
                    }
                } ?: throw IOException("Unable to read the selected PDF")

                if (pages.isEmpty()) {
                    throw IOException(
                        "No text or readable scanned-page content was found."
                    )
                }

                val records = PdfKnowledgeImporter.createRecords(
                    sourceName = sourceName,
                    subject = subject,
                    pages = pages,
                )
                val result = runBlocking {
                    KnowledgeRepository(applicationContext, subject)
                        .importDocumentRecords(sourceName, sha256, records)
                }

                when (result) {
                    is KnowledgeDocumentImportResult.Imported -> {
                        statusMessage = "Saved ${result.recordCount} text chunks to ${subject.displayName}."
                        toastMessage = statusMessage
                    }
                    is KnowledgeDocumentImportResult.AlreadyImported -> {
                        statusMessage = "This PDF is already in ${subject.displayName} (${result.recordCount} chunks)."
                        toastMessage = "This PDF was already imported."
                    }
                }
            } catch (error: Exception) {
                statusMessage = "PDF import failed: ${error.message ?: "Unable to read PDF"}"
                toastMessage = statusMessage
            }

            mainHandler.post {
                if (isDestroyed) return@post
                isImporting = false
                importKnowledgeButton.isEnabled = pdfUri != null
                documentStatus.text = statusMessage
                Toast.makeText(this, toastMessage, Toast.LENGTH_LONG).show()
            }
        }.start()
    }

    private fun getPdfDisplayName(uri: Uri): String {
        contentResolver.query(
            uri,
            arrayOf(OpenableColumns.DISPLAY_NAME),
            null,
            null,
            null,
        )?.use { cursor ->
            val nameColumn = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (nameColumn >= 0 && cursor.moveToFirst()) {
                cursor.getString(nameColumn)?.takeIf(String::isNotBlank)?.let { return it }
            }
        }
        return uri.lastPathSegment?.substringAfterLast('/')?.takeIf(String::isNotBlank)
            ?: "PDF document"
    }

    private fun selectAndroidRenderer() {

        if (pdfRenderer == null || isRendering) return

        closePdfBox()

        selectedEngine = "ANDROID"

        updateEngineButtons()

        if (!showingText) {
            showPage(currentPage)
        } else {
            documentStatus.text =
                "Text view remains open. Select PAGE IMAGE to view the PDF."
        }
    }

    private fun selectPdfBoxRenderer() {

        if (pdfUri == null || isRendering) return

        // Android remains the page image renderer.
        selectedEngine = "ANDROID"

        updateEngineButtons()

        // PDFBox performs text extraction and analysis.
        extractCurrentPage()
    }

    private fun ensurePdfBoxLoaded(onReady: () -> Unit) {

        if (pdfBoxDocument != null && pdfBoxRenderer != null) {
            onReady()
            return
        }

        val uri = pdfUri ?: return

        if (isRendering) return

        isRendering = true
        updateNavigation()

        documentStatus.text = "Loading PDFBox..."

        Thread {

            var loadedDocument: PDDocument? = null

            try {

                PDFBoxResourceLoader.init(applicationContext)

                val inputStream =
                    contentResolver.openInputStream(uri)
                        ?: throw IOException("Unable to read PDF")

                inputStream.use {
                    loadedDocument = PDDocument.load(it)
                }

                val renderer = PDFBoxRenderer(loadedDocument!!)

                renderer.defaultDestination =
                    RenderDestination.VIEW

                mainHandler.post {

                    if (isDestroyed) {
                        loadedDocument?.close()
                        return@post
                    }

                    pdfBoxDocument = loadedDocument
                    pdfBoxRenderer = renderer

                    isRendering = false

                    documentStatus.text = "PDFBox ready"

                    updateNavigation()

                    onReady()
                }

            } catch (e: Exception) {

                try {
                    loadedDocument?.close()
                } catch (_: Exception) {
                }

                mainHandler.post {

                    if (isDestroyed) return@post

                    isRendering = false

                    updateNavigation()

                    documentStatus.text =
                        "Unable to load PDFBox document"

                    Toast.makeText(
                        this,
                        "PDFBox error: ${e.message}",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }

        }.start()
    }

    private fun showPage(pageIndex: Int) {

        if (isRendering) return

        if (showingContinuousReflow) return

        if (showingText) {
            currentPage = pageIndex
            extractCurrentPage()
            return
        }

        if (pdfPageList.visibility == View.VISIBLE) {
            val renderer = pdfRenderer ?: return
            if (pageIndex !in 0 until renderer.pageCount) return
            currentPage = pageIndex
            (pdfPageList.layoutManager as? LinearLayoutManager)
                ?.scrollToPositionWithOffset(pageIndex, 0)
            updateNavigation()
            return
        }

        if (selectedEngine == "PDFBOX") {
            showPdfBoxPage(pageIndex)
        } else {
            showAndroidPage(pageIndex)
        }
    }

    private fun showAndroidPage(pageIndex: Int) {

        val renderer = pdfRenderer ?: return

        if (pageIndex !in 0 until renderer.pageCount) return

        try {

            val page = renderer.openPage(pageIndex)

            try {

                val screenWidth =
                    resources.displayMetrics.widthPixels - 32

                val targetWidth =
                    screenWidth.coerceAtMost(1600)

                val scale =
                    targetWidth.toFloat() / page.width

                var bitmapWidth = targetWidth

                var bitmapHeight =
                    (page.height * scale).toInt().coerceAtLeast(1)

                val maxPixels = 8_000_000L

                if (bitmapWidth.toLong() * bitmapHeight > maxPixels) {

                    val reduction = kotlin.math.sqrt(
                        maxPixels.toDouble() /
                            (bitmapWidth.toLong() * bitmapHeight)
                    ).toFloat()

                    bitmapWidth =
                        (bitmapWidth * reduction).toInt().coerceAtLeast(1)

                    bitmapHeight =
                        (bitmapHeight * reduction).toInt().coerceAtLeast(1)
                }

                val bitmap = Bitmap.createBitmap(
                    bitmapWidth,
                    bitmapHeight,
                    Bitmap.Config.ARGB_8888
                )

                bitmap.eraseColor(Color.WHITE)

                page.render(
                    bitmap,
                    null,
                    null,
                    PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY
                )

                currentPage = pageIndex

                displayBitmap(bitmap)

                documentStatus.text =
                    "Rendering engine: ANDROID"

            } finally {
                page.close()
            }

        } catch (e: Exception) {

            Toast.makeText(
                this,
                "Unable to display page: ${e.message}",
                Toast.LENGTH_SHORT
            ).show()
        }
    }

    private fun showPdfBoxPage(pageIndex: Int) {

        val renderer = pdfBoxRenderer ?: return
        val document = pdfBoxDocument ?: return

        if (pageIndex !in 0 until document.numberOfPages) return

        isRendering = true
        updateNavigation()

        documentStatus.text = "PDFBox rendering page..."

        Thread {

            try {

                val bitmap = renderer.renderImage(
                    pageIndex,
                    1.5f,
                    ImageType.RGB,
                    RenderDestination.VIEW
                )

                mainHandler.post {

                    if (isDestroyed) {
                        bitmap.recycle()
                        return@post
                    }

                    isRendering = false

                    currentPage = pageIndex

                    displayBitmap(bitmap)

                    documentStatus.text =
                        "Rendering engine: PDFBOX"
                }

            } catch (e: Exception) {

                mainHandler.post {

                    if (isDestroyed) return@post

                    isRendering = false

                    updateNavigation()

                    Toast.makeText(
                        this,
                        "PDFBox rendering error: ${e.message}",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }

        }.start()
    }

    private fun displayBitmap(bitmap: Bitmap) {

        currentBitmap?.let {
            if (!it.isRecycled) it.recycle()
        }

        currentBitmap = bitmap

        pdfImage.setImageBitmap(bitmap)
        pdfImage.post { resetPageImageZoom() }

        pageStatus.text =
            "Page ${currentPage + 1}"

        updateNavigation()
    }

    private fun showImageView() {

        showingText = false
        showingContinuousReflow = false

        pdfImage.visibility = View.GONE
        pdfPageList.visibility = View.VISIBLE
        pdfTextScrollView.visibility = View.GONE

        val renderer = pdfRenderer
        if (renderer != null &&
            (pdfPageList.adapter as? ContinuousPdfPageAdapter)?.sourceRenderer !== renderer
        ) {
            pageRenderExecutor?.shutdownNow()
            pageRenderExecutor = Executors.newSingleThreadExecutor()
            pdfPageList.adapter = ContinuousPdfPageAdapter(renderer)
        }

        updateViewButtons()

        if (pdfRenderer != null) {
            showPage(currentPage)
        }
        pdfPageList.post {
            if (continuousPageBaseWidth <= 0) {
                continuousPageBaseWidth = pdfPageList.width
            }
            applyContinuousPageZoom(continuousPageZoom, 0f, 0f)
        }
    }

    private fun applyContinuousPageZoom(targetZoom: Float, focusX: Float, focusY: Float) {
        val baseWidth = continuousPageBaseWidth.takeIf { it > 0 } ?: pdfPageList.width
        if (baseWidth <= 0) return

        val oldZoom = continuousPageZoom
        val newZoom = targetZoom.coerceIn(1f, 4f)
        continuousPageZoom = newZoom
        val targetWidth = if (newZoom <= 1.01f) {
            ViewGroup.LayoutParams.MATCH_PARENT
        } else {
            (baseWidth * newZoom).toInt()
        }

        val listParams = pdfPageList.layoutParams
        if (listParams.width != targetWidth) {
            listParams.width = targetWidth
            pdfPageList.layoutParams = listParams
        }

        val ratio = if (oldZoom > 0f) newZoom / oldZoom else 1f
        val keepX = (pdfPageHorizontalScroll.scrollX + focusX) * ratio - focusX
        val keepY = (pdfPageList.scrollY + focusY) * ratio - focusY
        for (childIndex in 0 until pdfPageList.childCount) {
            (pdfPageList.getChildViewHolder(pdfPageList.getChildAt(childIndex))
                as? ContinuousPdfPageAdapter.PageHolder)?.updateForZoom()
        }
        pdfPageHorizontalScroll.post {
            pdfPageHorizontalScroll.scrollTo(keepX.toInt().coerceAtLeast(0), 0)
            pdfPageList.scrollTo(0, keepY.toInt().coerceAtLeast(0))
        }
    }

    private fun showTextView(continuousReflow: Boolean = false) {

        showingText = true
        showingContinuousReflow = continuousReflow

        pdfImage.visibility = View.GONE
        pdfPageList.visibility = View.GONE
        pdfTextScrollView.visibility = View.VISIBLE

        updateViewButtons()
    }

    /** Extracts every text page into one phone-width, continuously scrolling reader. */
    private fun startContinuousReflow() {
        if (pdfUri == null) {
            Toast.makeText(this, "Open a PDF first.", Toast.LENGTH_SHORT).show()
            return
        }
        if (isRendering || isImporting) return

        if (pdfBoxDocument == null) {
            documentStatus.text = "Preparing all pages for reflow..."
            ensurePdfBoxLoaded {
                if (!isDestroyed) startContinuousReflow()
            }
            return
        }

        val document = pdfBoxDocument ?: return
        val pageCount = document.numberOfPages
        showTextView(continuousReflow = true)
        isRendering = true
        updateNavigation()
        pdfTextView.text = "Preparing page 1 of $pageCount..."
        pdfTextScrollView.scrollTo(0, 0)
        documentStatus.text = "Continuous reflow: preparing the first page..."

        Thread {
            var foundSelectableText = false
            var failureMessage: String? = null
            try {
                val stripper = PDFTextStripper().apply {
                    setLineSeparator("\n")
                }
                for (pageNumber in 1..pageCount) {
                    stripper.setStartPage(pageNumber)
                    stripper.setEndPage(pageNumber)
                    val pageText = stripper.getText(document)
                    val paragraphs = reflowParagraphs(pageText)
                    if (paragraphs.isNotEmpty()) foundSelectableText = true

                    val pageBlock = buildString {
                        if (pageNumber > 1) append("\n\n────────────────────\n\n")
                        append("PAGE $pageNumber\n\n")
                        if (paragraphs.isNotEmpty()) {
                            append(paragraphs)
                        } else {
                            append("No embedded text on this page. Use OCR to read scanned pages.")
                        }
                    }

                    mainHandler.post {
                        if (isDestroyed || !showingContinuousReflow) return@post
                        if (pageNumber == 1) pdfTextView.text = ""
                        pdfTextView.append(pageBlock)
                        documentStatus.text =
                            "Reflowing page $pageNumber of $pageCount… Keep scrolling to read."
                    }
                }
            } catch (error: Exception) {
                failureMessage = "Unable to reflow this PDF: ${error.message ?: "Unknown error"}"
            }

            mainHandler.post {
                if (isDestroyed) return@post
                isRendering = false
                if (showingContinuousReflow) {
                    failureMessage?.let { pdfTextView.append("\n\n$it") }
                    documentStatus.text = when {
                        failureMessage != null -> "Continuous reflow stopped with an error."
                        foundSelectableText -> "Reflow ready: $pageCount pages."
                        else -> "No embedded text found. Run OCR on scanned pages."
                    }
                }
                updateNavigation()
                pdfTextView.requestLayout()
            }
        }.start()
    }

    private fun reflowParagraphs(pageText: String): String {
        val paragraphs = mutableListOf<String>()
        val currentLines = mutableListOf<String>()

        fun finishParagraph() {
            if (currentLines.isNotEmpty()) {
                paragraphs.add(currentLines.joinToString(" "))
                currentLines.clear()
            }
        }

        pageText.lineSequence().forEach { line ->
            val cleanLine = line.trim().replace(Regex("\\s+"), " ")
            if (cleanLine.isEmpty()) {
                finishParagraph()
            } else {
                currentLines.add(cleanLine)
            }
        }
        finishParagraph()
        return paragraphs.joinToString("\n\n")
    }

    private fun extractCurrentPage() {

        if (pdfUri == null) return

        showTextView()

        if (isRendering) {
            pdfTextView.text =
                "Please wait for the current operation..."
            return
        }

        if (pdfBoxDocument == null) {

            pdfTextView.text =
                "Loading PDF for text extraction..."

            ensurePdfBoxLoaded {
                if (!isDestroyed) extractCurrentPage()
            }

            return
        }

        val document = pdfBoxDocument ?: return

        if (currentPage !in 0 until document.numberOfPages) return

        isRendering = true
        updateNavigation()

        pdfTextView.text =
            "Analysing text layout, image overlap, headings and bullets..."

        Thread {

            data class TextLine(
                val text: String,
                val left: Float,
                val top: Float,
                val width: Float,
                val height: Float,
                val fontSize: Float,
                val fontName: String
            )

            try {

                val page = document.getPage(currentPage)
                val imageCollector = PdfImageBoundsCollector(page)
                imageCollector.processPage(page)
                val imageBounds = imageCollector.imageBounds

                val lines = mutableListOf<TextLine>()

                val stripper = object : PDFTextStripper() {

                    override fun writeString(
                        text: String,
                        textPositions: MutableList<TextPosition>
                    ) {

                        val cleanText = text.trim()

                        if (cleanText.isNotEmpty() &&
                            textPositions.isNotEmpty()
                        ) {

                            val left =
                                textPositions.minOf { it.xDirAdj }

                            val top =
                                textPositions.minOf { it.yDirAdj }

                            val right = textPositions.maxOf {
                                it.xDirAdj + it.widthDirAdj
                            }

                            val bottom = textPositions.maxOf {
                                it.yDirAdj + it.heightDir
                            }

                            val first = textPositions.first()

                            lines.add(
                                TextLine(
                                    text = cleanText,
                                    left = left,
                                    top = top,
                                    width = right - left,
                                    height = bottom - top,
                                    fontSize = first.fontSizeInPt,
                                    fontName = first.font?.name ?: "Unknown"
                                )
                            )
                        }
                    }
                }

                stripper.startPage = currentPage + 1
                stripper.endPage = currentPage + 1
                stripper.getText(document)

                val fontSizes = lines
                    .map { it.fontSize }
                    .filter { it > 0f }
                    .sorted()

                val typicalFontSize = if (fontSizes.isNotEmpty()) {
                    fontSizes[fontSizes.size / 2]
                } else {
                    0f
                }

                val paragraphs =
                    mutableListOf<MutableList<TextLine>>()

                for (line in lines) {

                    val previous =
                        paragraphs.lastOrNull()?.lastOrNull()

                    val newParagraph =
                        previous == null ||
                            kotlin.math.abs(
                                line.left - previous.left
                            ) > 12f ||
                            kotlin.math.abs(
                                line.fontSize - previous.fontSize
                            ) > 1.5f ||
                            line.top - (previous.top + previous.height) >
                            kotlin.math.max(
                                previous.height * 2.5f,
                                14f
                            )

                    if (newParagraph) {
                        paragraphs.add(mutableListOf(line))
                    } else {
                        paragraphs.last().add(line)
                    }
                }

                // -------------------------------------------------
                // STAGE 5: IMAGE-ASSOCIATED TEXT AND ADAPTIVE READING ORDER
                // -------------------------------------------------

                val pageBox = page.cropBox
                val pageRotation = ((page.rotation % 360) + 360) % 360
                val isQuarterTurn = pageRotation == 90 || pageRotation == 270

                val pageWidth =
                    if (isQuarterTurn) pageBox.height else pageBox.width

                val pageHeight =
                    if (isQuarterTurn) pageBox.width else pageBox.height

                fun getRegion(
                    paragraph: List<TextLine>
                ): String {

                    val blockLeft =
                        paragraph.minOf { it.left }

                    val blockRight =
                        paragraph.maxOf { it.left + it.width }

                    val blockWidth =
                        blockRight - blockLeft

                    val blockCenter =
                        (blockLeft + blockRight) / 2f

                    val pageCenter =
                        pageWidth / 2f

                    return when {

                        blockWidth >= pageWidth * 0.65f ->
                            "FULL WIDTH"

                        kotlin.math.abs(
                            blockCenter - pageCenter
                        ) <= pageWidth * 0.12f ->
                            "CENTRE"

                        blockCenter < pageCenter ->
                            "LEFT COLUMN"

                        else ->
                            "RIGHT COLUMN"
                    }
                }

                fun isFooter(
                    paragraph: List<TextLine>
                ): Boolean {

                    val top =
                        paragraph.minOf { it.top }

                    return top >= pageHeight * 0.85f
                }

                fun isImageAssociatedLabel(
                    paragraph: List<TextLine>
                ): Boolean {

                    if (imageBounds.isEmpty() || isFooter(paragraph)) {
                        return false
                    }

                    val text = paragraph.joinToString(" ") { it.text }
                    val averageFontSize = paragraph
                        .map { it.fontSize }
                        .average()
                        .toFloat()

                    val typicalHeading =
                        text.length <= 40 &&
                            typicalFontSize > 0f &&
                            averageFontSize >= typicalFontSize * 1.2f

                    val fontName = paragraph.first().fontName
                    val isBold =
                        fontName.contains("Bold", true) ||
                            fontName.contains("Black", true) ||
                            fontName.contains("Heavy", true)

                    if (!typicalHeading || !isBold || getRegion(paragraph) != "CENTRE") {
                        return false
                    }

                    val blockLeft = paragraph.minOf { it.left }
                    val blockTop = paragraph.minOf { it.top }
                    val blockRight = paragraph.maxOf { it.left + it.width }
                    val blockBottom = paragraph.maxOf { it.top + it.height }
                    val blockWidth = blockRight - blockLeft
                    val blockHeight = blockBottom - blockTop
                    val blockArea = blockWidth * blockHeight

                    if (blockArea <= 0f) return false

                    return imageBounds.any { image ->
                        val overlapWidth = kotlin.math.max(
                            0f,
                            kotlin.math.min(blockRight, image.right) -
                                kotlin.math.max(blockLeft, image.left)
                        )
                        val overlapHeight = kotlin.math.max(
                            0f,
                            kotlin.math.min(blockBottom, image.bottom) -
                                kotlin.math.max(blockTop, image.top)
                        )
                        val overlapRatio =
                            (overlapWidth * overlapHeight) / blockArea
                        val imageHeight = image.height()
                        val relativeVerticalPosition =
                            if (imageHeight > 0f) (blockTop - image.top) / imageHeight
                            else -1f

                        overlapRatio >= 0.75f &&
                            image.width() > 0f &&
                            blockWidth <= image.width() * 0.60f &&
                            kotlin.math.abs(
                                (blockLeft + blockRight) / 2f - image.centerX()
                            ) <= image.width() * 0.12f &&
                            relativeVerticalPosition in 0.15f..0.85f
                    }
                }

                val imageAssociatedParagraphs = paragraphs
                    .filter { isImageAssociatedLabel(it) }
                    .toSet()

                val leftCount = paragraphs.count {
                    getRegion(it) == "LEFT COLUMN" &&
                        !isFooter(it)
                }

                val rightCount = paragraphs.count {
                    getRegion(it) == "RIGHT COLUMN" &&
                        !isFooter(it)
                }

                val isTwoColumn =
                    leftCount >= 2 && rightCount >= 2

                fun readingOrderRank(paragraph: MutableList<TextLine>): Int =
                    when {
                        isFooter(paragraph) -> 5
                        paragraph in imageAssociatedParagraphs -> 4
                        getRegion(paragraph) == "FULL WIDTH" -> 0
                        getRegion(paragraph) == "LEFT COLUMN" -> 1
                        getRegion(paragraph) == "RIGHT COLUMN" -> 2
                        else -> 3
                    }

                val orderedParagraphs =
                    if (isTwoColumn) {

                        val verticalBands =
                            mutableListOf<MutableList<MutableList<TextLine>>>()

                        paragraphs
                            .sortedBy { paragraph -> paragraph.minOf { it.top } }
                            .forEach { paragraph ->
                                val paragraphTop = paragraph.minOf { it.top }
                                val currentBand = verticalBands.lastOrNull()
                                val currentBandBottom = currentBand
                                    ?.maxOfOrNull { block ->
                                        block.maxOf { it.top + it.height }
                                    }

                                if (currentBand == null ||
                                    currentBandBottom == null ||
                                    paragraphTop > currentBandBottom + 14f
                                ) {
                                    verticalBands.add(mutableListOf(paragraph))
                                } else {
                                    currentBand.add(paragraph)
                                }
                            }

                        verticalBands.flatMap { band ->
                            band.sortedWith(
                                compareBy<MutableList<TextLine>> {
                                    readingOrderRank(it)
                                }.thenBy { paragraph ->
                                    paragraph.minOf { line -> line.top }
                                }
                            )
                        }

                    } else {

                        paragraphs.sortedWith(
                            compareBy<MutableList<TextLine>> {
                                when {
                                    isFooter(it) -> 2
                                    it in imageAssociatedParagraphs -> 1
                                    else -> 0
                                }
                            }.thenBy { paragraph ->
                                paragraph.minOf { line -> line.top }
                            }
                        )
                    }

                // -------------------------------------------------
                // END OF STAGE 5
                // -------------------------------------------------

                val result = buildString {

                    append(
                        "PAGE ${currentPage + 1} - STRUCTURED TEXT ANALYSIS\n\n"
                    )

                    append(
                        "TYPICAL FONT SIZE: ${
                            "%.1f".format(
                                java.util.Locale.US,
                                typicalFontSize
                            )
                        } pt\n\n"
                    )

                    append(
                        "PAGE LAYOUT: ${
                            if (isTwoColumn) "TWO COLUMN" else "SINGLE COLUMN"
                        }\n\n"
                    )

                    append("PDF IMAGE OBJECTS: ${imageBounds.size}\n\n")

                    if (paragraphs.isEmpty()) {

                        append("No selectable text found.")

                    } else {

                        var blockNumber = 0

                        orderedParagraphs.forEach { paragraph ->

                            val first = paragraph.first()

                            val blockLeft =
                                paragraph.minOf { it.left }

                            val blockRight =
                                paragraph.maxOf {
                                    it.left + it.width
                                }

                            val blockWidth =
                                blockRight - blockLeft

                            val blockCenter =
                                (blockLeft + blockRight) / 2f

                            val pageCenter =
                                pageWidth / 2f

                            val region = when {

                                blockWidth >= pageWidth * 0.65f ->
                                    "FULL WIDTH"

                                kotlin.math.abs(
                                    blockCenter - pageCenter
                                ) <= pageWidth * 0.12f ->
                                    "CENTRE"

                                blockCenter < pageCenter ->
                                    "LEFT COLUMN"

                                else ->
                                    "RIGHT COLUMN"
                            }

                            val text =
                                paragraph.joinToString(" ") {
                                    it.text
                                }

                            val averageFontSize = paragraph
                                .map { it.fontSize }
                                .average()
                                .toFloat()

                            val fontName =
                                first.fontName

                            val isBold =
                                fontName.contains("Bold", true) ||
                                    fontName.contains("Black", true) ||
                                    fontName.contains("Heavy", true)

                            val isShortText =
                                text.length <= 80

                            val isHeading =
                                isShortText &&
                                    typicalFontSize > 0f &&
                                    averageFontSize >= typicalFontSize * 1.2f

                            val isIntroductoryText =
                                !isHeading &&
                                    isBold &&
                                    text.length > 80

                            val type = when {

                                isHeading ->
                                    "HEADING CANDIDATE"

                                isIntroductoryText ->
                                    "BOLD INTRODUCTORY TEXT"

                                else ->
                                    "PARAGRAPH"
                            }

                            blockNumber++

                            append("BLOCK $blockNumber\n")
                            append("TYPE: $type\n")
                            append(
                                "REGION: ${
                                    if (paragraph in imageAssociatedParagraphs) {
                                        "IMAGE-ASSOCIATED"
                                    } else {
                                        region
                                    }
                                }\n"
                            )

                            if (paragraph in imageAssociatedParagraphs) {
                                append(
                                    "IMAGE ASSOCIATION: POSSIBLE (short, bold, centered text overlapping a PDF image)\n"
                                )
                            }

                            if (text.contains("❯")) {

                                val bullets = text
                                    .split("❯")
                                    .map { it.trim() }
                                    .filter { it.isNotEmpty() }

                                append(
                                    "BULLET COUNT: ${bullets.size}\n"
                                )

                                bullets.forEachIndexed { index, bullet ->

                                    append("BULLET ${index + 1}: ")
                                    append("$bullet\n")
                                }

                            } else {

                                append("TEXT: $text\n")
                            }

                            append(
                                "POSITION: X=${
                                    "%.1f".format(
                                        java.util.Locale.US,
                                        first.left
                                    )
                                }, Y=${
                                    "%.1f".format(
                                        java.util.Locale.US,
                                        first.top
                                    )
                                }\n"
                            )

                            append(
                                "SIZE: W=${
                                    "%.1f".format(
                                        java.util.Locale.US,
                                        paragraph.maxOf {
                                            it.left + it.width
                                        } - paragraph.minOf {
                                            it.left
                                        }
                                    )
                                }, H=${
                                    "%.1f".format(
                                        java.util.Locale.US,
                                        paragraph.maxOf {
                                            it.top + it.height
                                        } - paragraph.minOf {
                                            it.top
                                        }
                                    )
                                }\n"
                            )

                            append(
                                "FONT SIZE: ${
                                    "%.1f".format(
                                        java.util.Locale.US,
                                        averageFontSize
                                    )
                                } pt\n"
                            )

                            append("FONT: $fontName\n")
                            append("BOLD FONT: $isBold\n\n")
                        }
                    }
                }

                mainHandler.post {

                    if (isDestroyed) return@post

                    isRendering = false

                    pdfTextView.text = result

                    documentStatus.text =
                        "Text and image-association analysis completed"

                    updateNavigation()
                }

            } catch (e: Exception) {

                mainHandler.post {

                    if (isDestroyed) return@post

                    isRendering = false

                    pdfTextView.text =
                        "Extraction error: ${e.message}"

                    updateNavigation()
                }
            }

        }.start()
    }

    private fun updateEngineButtons() {

        androidButton.backgroundTintList =
            ColorStateList.valueOf(
                if (selectedEngine == "ANDROID")
                    Color.rgb(22, 134, 106)
                else
                    Color.rgb(57, 67, 79)
            )

        pdfBoxButton.backgroundTintList =
            ColorStateList.valueOf(
                if (selectedEngine == "PDFBOX")
                    Color.rgb(22, 134, 106)
                else
                    Color.rgb(57, 67, 79)
            )
    }

    private fun updateViewButtons() {

        imageButton.backgroundTintList =
            ColorStateList.valueOf(
                if (!showingText)
                    Color.rgb(22, 134, 106)
                else
                    Color.rgb(57, 67, 79)
            )

        pdfBoxButton.backgroundTintList =
            ColorStateList.valueOf(
                if (showingText)
                    Color.rgb(22, 134, 106)
                else
                    Color.rgb(57, 67, 79)
            )
    }

    private fun updateNavigation() {

        val pageCount = if (selectedEngine == "PDFBOX") {
            pdfBoxDocument?.numberOfPages
                ?: pdfRenderer?.pageCount
        } else {
            pdfRenderer?.pageCount
        }

        if (showingContinuousReflow && pageCount != null) {
            previousButton.isEnabled = false
            nextButton.isEnabled = false
            pageStatus.text = "Reflow · $pageCount pages"
            return
        }

        previousButton.isEnabled =
            !isRendering &&
                pageCount != null &&
                currentPage > 0

        nextButton.isEnabled =
            !isRendering &&
                pageCount != null &&
                currentPage < pageCount - 1

        pageStatus.text = if (pageCount == null) {
            "No PDF opened"
        } else {
            "Page ${currentPage + 1} / $pageCount"
        }
    }

    /** Renders only visible PDF pages and recycles their bitmaps as they leave the list. */
    private inner class ContinuousPdfPageAdapter(
        val sourceRenderer: PdfRenderer
    ) : RecyclerView.Adapter<ContinuousPdfPageAdapter.PageHolder>() {

        override fun getItemCount(): Int = sourceRenderer.pageCount

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): PageHolder {
            val density = resources.displayMetrics.density
            val image = ImageView(this@DocumentStudioActivity).apply {
                scaleType = ScaleType.MATRIX
                setBackgroundColor(Color.WHITE)
                contentDescription = "PDF page. Pinch to zoom, drag to pan, swipe to scroll."
            }
            val placeholder = TextView(this@DocumentStudioActivity).apply {
                gravity = Gravity.CENTER
                setTextColor(Color.rgb(205, 216, 228))
                textSize = 14f
            }
            val container = FrameLayout(this@DocumentStudioActivity).apply {
                setBackgroundColor(Color.rgb(37, 46, 56))
                addView(
                    image,
                    FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        (480f * density).toInt()
                    ).apply {
                        leftMargin = (8f * density).toInt()
                        rightMargin = (8f * density).toInt()
                        topMargin = (4f * density).toInt()
                        bottomMargin = (8f * density).toInt()
                    }
                )
                addView(
                    placeholder,
                    FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        (480f * density).toInt()
                    )
                )
                layoutParams = RecyclerView.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                )
            }
            return PageHolder(container, image, placeholder)
        }

        override fun onBindViewHolder(holder: PageHolder, position: Int) {
            holder.boundPage = position
            holder.showPlaceholder("Loading page ${position + 1}…")

            val executor = pageRenderExecutor ?: return
            executor.execute {
                if (isDestroyed || holder.boundPage != position ||
                    sourceRenderer !== pdfRenderer
                ) return@execute

                var renderedBitmap: Bitmap? = null
                var renderedWidth = 0
                var renderedHeight = 0
                try {
                    synchronized(sourceRenderer) {
                        if (isDestroyed || holder.boundPage != position ||
                            sourceRenderer !== pdfRenderer
                        ) return@synchronized

                        val page = sourceRenderer.openPage(position)
                        try {
                            val density = resources.displayMetrics.density
                            val targetWidth = (resources.displayMetrics.widthPixels -
                                (32f * density).toInt()).coerceIn(480, 1400)
                            var width = targetWidth
                            var height = (page.height.toFloat() * width / page.width)
                                .toInt().coerceAtLeast(1)
                            val maxPixels = 3_500_000L
                            if (width.toLong() * height > maxPixels) {
                                val reduction = kotlin.math.sqrt(
                                    maxPixels.toDouble() / (width.toLong() * height)
                                ).toFloat()
                                width = (width * reduction).toInt().coerceAtLeast(1)
                                height = (height * reduction).toInt().coerceAtLeast(1)
                            }

                            val bitmap = Bitmap.createBitmap(
                                width,
                                height,
                                Bitmap.Config.ARGB_8888
                            )
                            bitmap.eraseColor(Color.WHITE)
                            page.render(
                                bitmap,
                                null,
                                null,
                                PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY
                            )
                            renderedBitmap = bitmap
                            renderedWidth = width
                            renderedHeight = height
                        } finally {
                            page.close()
                        }
                    }

                    val bitmap = renderedBitmap ?: return@execute
                    val width = renderedWidth
                    val height = renderedHeight
                    mainHandler.post {
                        if (!isDestroyed && holder.boundPage == position &&
                            sourceRenderer === pdfRenderer && pdfPageList.adapter === this
                        ) {
                            holder.showBitmap(bitmap, width, height)
                        } else if (!bitmap.isRecycled) {
                            bitmap.recycle()
                        }
                    }
                } catch (error: Exception) {
                    mainHandler.post {
                        if (!isDestroyed && holder.boundPage == position) {
                            holder.showPlaceholder("Unable to render page ${position + 1}")
                        }
                    }
                }
            }
        }

        override fun onViewRecycled(holder: PageHolder) {
            holder.clear()
            super.onViewRecycled(holder)
        }

        inner class PageHolder(
            private val container: FrameLayout,
            private val pageImage: ImageView,
            private val placeholder: TextView
        ) : RecyclerView.ViewHolder(container) {

            @Volatile
            var boundPage: Int = RecyclerView.NO_POSITION

            private val matrix = Matrix()
            private var zoom = 1f
            private var lastX = 0f
            private var lastY = 0f
            private var zoomGesture = false
            private var bitmap: Bitmap? = null

            private val scaleDetector = ScaleGestureDetector(
                this@DocumentStudioActivity,
                object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                    override fun onScale(detector: ScaleGestureDetector): Boolean {
                        val nextZoom =
                            (continuousPageZoom * detector.scaleFactor).coerceIn(1f, 4f)
                        if (nextZoom != continuousPageZoom) {
                            applyContinuousPageZoom(nextZoom, detector.focusX, detector.focusY)
                            zoomGesture = true
                        }
                        return true
                    }
                }
            )

            private val doubleTapDetector = GestureDetector(
                this@DocumentStudioActivity,
                object : GestureDetector.SimpleOnGestureListener() {
                    override fun onDown(event: MotionEvent): Boolean = true

                    override fun onDoubleTap(event: MotionEvent): Boolean {
                        if (continuousPageZoom > 1.01f) {
                            applyContinuousPageZoom(1f, event.x, event.y)
                        } else {
                            applyContinuousPageZoom(2f, event.x, event.y)
                        }
                        zoomGesture = true
                        return true
                    }
                }
            )

            init {
                pageImage.setOnTouchListener { view, event ->
                    scaleDetector.onTouchEvent(event)
                    doubleTapDetector.onTouchEvent(event)
                    when (event.actionMasked) {
                        MotionEvent.ACTION_DOWN -> {
                            lastX = event.x
                            lastY = event.y
                            zoomGesture = zoom > 1.01f
                        }
                        MotionEvent.ACTION_POINTER_DOWN -> {
                            zoomGesture = true
                            view.parent?.requestDisallowInterceptTouchEvent(true)
                        }
                        MotionEvent.ACTION_MOVE -> {
                            if (scaleDetector.isInProgress) {
                                zoomGesture = true
                                view.parent?.requestDisallowInterceptTouchEvent(true)
                            } else {
                                // At every zoom level, the scroll containers move the
                                // enlarged continuous document horizontally and vertically.
                                zoomGesture = false
                                view.parent?.requestDisallowInterceptTouchEvent(false)
                            }
                            lastX = event.x
                            lastY = event.y
                        }
                        MotionEvent.ACTION_UP,
                        MotionEvent.ACTION_CANCEL -> {
                            zoomGesture = false
                            view.parent?.requestDisallowInterceptTouchEvent(false)
                        }
                    }
                    view.parent?.requestDisallowInterceptTouchEvent(
                        zoomGesture || scaleDetector.isInProgress
                    )
                    true
                }
            }

            fun showPlaceholder(message: String) {
                bitmap?.let { if (!it.isRecycled) it.recycle() }
                bitmap = null
                pageImage.setImageDrawable(null)
                pageImage.visibility = View.INVISIBLE
                placeholder.text = message
                placeholder.visibility = View.VISIBLE
                val density = resources.displayMetrics.density
                val placeholderHeight = (480f * density).toInt()
                (pageImage.layoutParams as? FrameLayout.LayoutParams)?.let { params ->
                    params.height = placeholderHeight
                    pageImage.layoutParams = params
                }
                container.layoutParams?.let { params ->
                    params.height = placeholderHeight
                    container.layoutParams = params
                }
            }

            fun showBitmap(rendered: Bitmap, width: Int, height: Int) {
                bitmap = rendered
                pageImage.setImageBitmap(rendered)
                pageImage.visibility = View.VISIBLE
                placeholder.visibility = View.GONE
                updateForZoom()
            }

            fun updateForZoom() {
                val imageBitmap = bitmap ?: return
                val density = resources.displayMetrics.density
                val availableWidth = (pdfPageList.width - (16f * density).toInt())
                    .takeIf { it > 0 } ?: imageBitmap.width
                val displayHeight =
                    (imageBitmap.height.toFloat() * availableWidth / imageBitmap.width)
                        .toInt().coerceAtLeast(1)
                (pageImage.layoutParams as? FrameLayout.LayoutParams)?.let { params ->
                    params.height = displayHeight
                    pageImage.layoutParams = params
                }
                container.layoutParams?.let { params ->
                    params.height = displayHeight + (12f * density).toInt()
                    container.layoutParams = params
                }
                pageImage.post { resetZoom() }
            }

            fun clear() {
                boundPage = RecyclerView.NO_POSITION
                bitmap?.let { if (!it.isRecycled) it.recycle() }
                bitmap = null
                pageImage.setImageDrawable(null)
                matrix.reset()
            }

            private fun resetZoom() {
                val imageBitmap = bitmap ?: return
                if (pageImage.width <= 0 || pageImage.height <= 0) {
                    pageImage.post { resetZoom() }
                    return
                }
                matrix.setRectToRect(
                    RectF(0f, 0f, imageBitmap.width.toFloat(), imageBitmap.height.toFloat()),
                    RectF(0f, 0f, pageImage.width.toFloat(), pageImage.height.toFloat()),
                    Matrix.ScaleToFit.CENTER
                )
                pageImage.imageMatrix = matrix
            }
        }
    }

    private fun closePdfBox() {

        try {
            pdfBoxDocument?.close()
        } catch (_: Exception) {
        }

        pdfBoxDocument = null
        pdfBoxRenderer = null
    }

    private fun closePdf() {

        closePdfBox()

        val oldRenderer = pdfRenderer
        pdfRenderer = null
        pageRenderExecutor?.shutdownNow()
        pageRenderExecutor = null
        pdfPageList.adapter = null
        if (oldRenderer != null) {
            synchronized(oldRenderer) {
                try {
                    oldRenderer.close()
                } catch (_: Exception) {
                }
            }
        }

        currentBitmap?.let {
            if (!it.isRecycled) it.recycle()
        }

        currentBitmap = null

        pdfImage.setImageDrawable(null)
        pdfImage.visibility = View.VISIBLE
        pdfTextScrollView.visibility = View.GONE
        pdfTextView.text = ""

        try {
            fileDescriptor?.close()
        } catch (_: Exception) {
        }

        fileDescriptor = null
        pdfUri = null
        if (::importKnowledgeButton.isInitialized) {
            importKnowledgeButton.isEnabled = false
        }

        currentPage = 0
        showingText = false
        showingContinuousReflow = false
        isRendering = false

        updateNavigation()
    }

    override fun onDestroy() {

        isDestroyed = true

        closePdf()

        super.onDestroy()
    }
}
