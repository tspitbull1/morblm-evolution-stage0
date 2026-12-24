package ua.morblm.chat

import android.Manifest
import android.annotation.SuppressLint
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.webkit.URLUtil
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * MorbLM Chat Native Android Wrapper for Samsung Galaxy S26 Ultra (Android 16 / SDK 36).
 *
 * Features:
 * - True-Black OLED (#000000) edge-to-edge chrome with cutout + IME resize inset handling
 * - Native Gallery, S26 Ultra Camera (FileProvider), Video & Document picker
 * - DownloadListener & window.MorbLMNative JS bridge (DownloadManager -> Downloads/MorbLM/)
 * - Built-in offline fallback page + unobtrusive floating reconnect bar when offline
 */
class MainActivity : AppCompatActivity() {

    private lateinit var prefs: ServerPrefs
    private lateinit var bridge: MorbLMBridge
    private lateinit var rootContainer: LinearLayout
    private lateinit var offlineBar: LinearLayout
    private lateinit var offlineBarLabel: TextView
    private lateinit var loadingProgress: ProgressBar
    private lateinit var webView: WebView

    private var pendingFilePathCallback: ValueCallback<Array<Uri>>? = null
    private var pendingFileChooserParams: WebChromeClient.FileChooserParams? = null
    private var pendingCameraFile: File? = null
    private var pendingCameraUri: Uri? = null
    private var cameraPermissionAskedThisSession = false
    private var lastBackPressMs = 0L

    private val fileChooserLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        val callback = pendingFilePathCallback
        pendingFilePathCallback = null
        pendingFileChooserParams = null

        if (callback == null) {
            clearPendingCamera()
            return@registerForActivityResult
        }

        val uris: Array<Uri>? = try {
            if (result.resultCode == RESULT_OK) {
                val data = result.data
                val clipData = data?.clipData
                when {
                    clipData != null && clipData.itemCount > 0 -> {
                        Array(clipData.itemCount) { idx -> clipData.getItemAt(idx).uri }
                    }
                    data?.data != null -> {
                        arrayOf(data.data!!)
                    }
                    pendingCameraFile != null &&
                        pendingCameraFile!!.exists() &&
                        pendingCameraFile!!.length() > 0L &&
                        pendingCameraUri != null -> {
                        arrayOf(pendingCameraUri!!)
                    }
                    else -> null
                }
            } else {
                null
            }
        } catch (_: Exception) {
            null
        } finally {
            clearPendingCamera()
        }

        callback.onReceiveValue(uris)
    }

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        val params = pendingFileChooserParams
        if (pendingFilePathCallback != null) {
            launchFileAndCameraChooser(params, includeCamera = granted)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        prefs = ServerPrefs(this)
        bridge = MorbLMBridge(this, prefs)

        configureOledEdgeToEdge()
        buildLayout()
        configureWebView()
        configureBackNavigation()

        if (savedInstanceState == null) {
            loadServerUrl(prefs.getServerUrl())
        } else {
            webView.restoreState(savedInstanceState)
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        webView.saveState(outState)
    }

    override fun onDestroy() {
        cancelPendingFileChooser()
        webView.removeJavascriptInterface(JS_INTERFACE_NAME)
        webView.destroy()
        super.onDestroy()
    }

    @Suppress("DEPRECATION")
    private fun configureOledEdgeToEdge() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.statusBarColor = Color.BLACK
        window.navigationBarColor = Color.BLACK

        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.isAppearanceLightStatusBars = false
        controller.isAppearanceLightNavigationBars = false
    }

    private fun buildLayout() {
        val density = resources.displayMetrics.density
        fun dp(v: Int): Int = (v * density).toInt()

        rootContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.BLACK)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
        }

        // Apply Android 16 edge-to-edge insets (status bar, S26 Ultra cutout, nav bar, and IME keyboard)
        ViewCompat.setOnApplyWindowInsetsListener(rootContainer) { view, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or
                    WindowInsetsCompat.Type.displayCutout() or
                    WindowInsetsCompat.Type.ime()
            )
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }

        // Unobtrusive native reconnect bar (visible ONLY when backend is unreachable / offline)
        offlineBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(Color.parseColor("#0D1117"))
            setPadding(dp(12), dp(6), dp(12), dp(6))
            visibility = View.GONE
        }

        offlineBarLabel = TextView(this).apply {
            text = "Офлайн · ${prefs.getServerUrl()}"
            setTextColor(Color.parseColor("#D29922"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            isSingleLine = true
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }

        val barBtnBg = GradientDrawable().apply {
            setColor(Color.parseColor("#161B22"))
            setStroke(dp(1), Color.parseColor("#30363D"))
            cornerRadius = dp(8).toFloat()
        }

        val serverBtn = Button(this).apply {
            text = "🌐 Сервер"
            isAllCaps = false
            setTextColor(Color.parseColor("#38BDF8"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            background = barBtnBg.constantState?.newDrawable()?.mutate() ?: barBtnBg
            setPadding(dp(10), dp(4), dp(10), dp(4))
            minHeight = dp(36)
            minimumHeight = dp(36)
            minWidth = 0
            minimumWidth = 0
            setOnClickListener { showServerSettingsDialog() }
        }

        val retryBtn = Button(this).apply {
            text = "🔄"
            isAllCaps = false
            setTextColor(Color.parseColor("#2EA043"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            background = barBtnBg.constantState?.newDrawable()?.mutate() ?: barBtnBg
            setPadding(dp(10), dp(4), dp(10), dp(4))
            minHeight = dp(36)
            minimumHeight = dp(36)
            minWidth = 0
            minimumWidth = 0
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                marginStart = dp(6)
            }
            setOnClickListener { loadServerUrl(prefs.getServerUrl()) }
        }

        offlineBar.addView(offlineBarLabel)
        offlineBar.addView(serverBtn)
        offlineBar.addView(retryBtn)
        rootContainer.addView(offlineBar)

        // Slim 2dp OLED cyan loading bar
        loadingProgress = ProgressBar(
            this,
            null,
            android.R.attr.progressBarStyleHorizontal
        ).apply {
            max = 100
            visibility = View.GONE
            progressDrawable?.setTint(Color.parseColor("#38BDF8"))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                dp(2)
            )
        }
        rootContainer.addView(loadingProgress)

        webView = WebView(this).apply {
            setBackgroundColor(Color.BLACK)
            overScrollMode = View.OVER_SCROLL_NEVER
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        }
        rootContainer.addView(webView)

        setContentView(rootContainer)
    }

    @SuppressLint("SetJavaScriptEnabled")
    private fun configureWebView() {
        with(webView.settings) {
            javaScriptEnabled = true
            domStorageEnabled = true
            allowFileAccess = true
            allowContentAccess = true
            mediaPlaybackRequiresUserGesture = false
            mixedContentMode = WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE
            cacheMode = WebSettings.LOAD_DEFAULT
            useWideViewPort = true
            loadWithOverviewMode = true
            setSupportZoom(false)
            builtInZoomControls = false
            displayZoomControls = false
            textZoom = 100
            userAgentString = "$userAgentString MorbLMAndroid/2.0"
        }

        webView.addJavascriptInterface(bridge, JS_INTERFACE_NAME)

        webView.setDownloadListener { url, _, contentDisposition, mimeType, _ ->
            val guessed = URLUtil.guessFileName(url, contentDisposition, mimeType)
            bridge.downloadFile(url, guessed)
        }

        webView.webViewClient = object : WebViewClient() {
            override fun shouldOverrideUrlLoading(
                view: WebView,
                request: WebResourceRequest
            ): Boolean {
                val targetUri = request.url ?: return false
                val urlStr = targetUri.toString()

                if (urlStr.startsWith("file:///android_asset/")) {
                    return false
                }

                val configuredHost = runCatching { Uri.parse(prefs.getServerUrl()).host }.getOrNull()
                val targetHost = targetUri.host
                if (targetHost != null && targetHost == configuredHost) {
                    return false
                }

                val scheme = targetUri.scheme?.lowercase(Locale.US)
                if (scheme == "http" || scheme == "https") {
                    try {
                        startActivity(Intent(Intent.ACTION_VIEW, targetUri))
                        return true
                    } catch (_: ActivityNotFoundException) {
                        return false
                    }
                }
                return false
            }

            override fun onReceivedError(
                view: WebView,
                request: WebResourceRequest,
                error: WebResourceError
            ) {
                super.onReceivedError(view, request, error)
                if (request.isForMainFrame) {
                    val failingUrl = request.url?.toString().orEmpty()
                    if (!failingUrl.startsWith(OFFLINE_ASSET_URL)) {
                        showOfflineFallback()
                    }
                }
            }

            override fun onPageFinished(view: WebView, url: String?) {
                super.onPageFinished(view, url)
                loadingProgress.visibility = View.GONE
                val isOffline = url?.startsWith(OFFLINE_ASSET_URL) == true
                offlineBar.visibility = if (isOffline) View.VISIBLE else View.GONE
                if (isOffline) {
                    offlineBarLabel.text = "Офлайн · ${prefs.getServerUrl()}"
                } else {
                    view.evaluateJavascript(
                        "window.__MORBLM_ANDROID__=true;window.dispatchEvent(new CustomEvent('morblm:native-ready'));",
                        null
                    )
                }
            }
        }

        webView.webChromeClient = object : WebChromeClient() {
            override fun onProgressChanged(view: WebView?, newProgress: Int) {
                if (newProgress in 1..99) {
                    loadingProgress.visibility = View.VISIBLE
                    loadingProgress.progress = newProgress
                } else {
                    loadingProgress.visibility = View.GONE
                }
            }

            override fun onShowFileChooser(
                webView: WebView?,
                filePathCallback: ValueCallback<Array<Uri>>,
                fileChooserParams: FileChooserParams?
            ): Boolean {
                // Always close any prior pending callback so WebView never freezes
                cancelPendingFileChooser()

                pendingFilePathCallback = filePathCallback
                pendingFileChooserParams = fileChooserParams

                val acceptsCamera = shouldOfferCamera(fileChooserParams)
                val hasCameraPerm = ContextCompat.checkSelfPermission(
                    this@MainActivity,
                    Manifest.permission.CAMERA
                ) == PackageManager.PERMISSION_GRANTED

                if (acceptsCamera && !hasCameraPerm && !cameraPermissionAskedThisSession) {
                    cameraPermissionAskedThisSession = true
                    cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                } else {
                    launchFileAndCameraChooser(
                        params = fileChooserParams,
                        includeCamera = acceptsCamera && hasCameraPerm
                    )
                }
                return true
            }
        }
    }

    private fun configureBackNavigation() {
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                val current = webView.url.orEmpty()
                if (webView.canGoBack() && !current.startsWith(OFFLINE_ASSET_URL)) {
                    webView.goBack()
                    return
                }
                val now = System.currentTimeMillis()
                if (now - lastBackPressMs < 1800L) {
                    finish()
                } else {
                    lastBackPressMs = now
                    Toast.makeText(
                        this@MainActivity,
                        "Натисніть «Назад» ще раз для виходу",
                        Toast.LENGTH_SHORT
                    ).show()
                }
            }
        })
    }

    fun loadServerUrl(url: String) {
        val normalized = ServerPrefs.normalizeUrl(url)
        offlineBar.visibility = View.GONE
        loadingProgress.visibility = View.VISIBLE
        loadingProgress.progress = 15
        webView.loadUrl(normalized)
    }

    fun showServerSettingsDialog() {
        ServerSettingsDialog.show(
            activity = this,
            prefs = prefs,
            onOpenTermux = { bridge.openTermux() },
            onSaved = { newUrl -> loadServerUrl(newUrl) }
        )
    }

    private fun showOfflineFallback() {
        offlineBarLabel.text = "Офлайн · ${prefs.getServerUrl()}"
        offlineBar.visibility = View.VISIBLE
        webView.loadUrl(OFFLINE_ASSET_URL)
    }

    private fun shouldOfferCamera(params: WebChromeClient.FileChooserParams?): Boolean {
        val acceptTypes = params?.acceptTypes
        if (acceptTypes == null || acceptTypes.isEmpty()) return true
        val cleaned = acceptTypes.filter { it.isNotBlank() }
        if (cleaned.isEmpty()) return true
        return cleaned.any { token ->
            val lower = token.lowercase(Locale.US)
            lower == "*/*" ||
                lower.startsWith("image/") ||
                lower == ".jpg" ||
                lower == ".jpeg" ||
                lower == ".png" ||
                lower == ".webp"
        }
    }

    private fun launchFileAndCameraChooser(
        params: WebChromeClient.FileChooserParams?,
        includeCamera: Boolean
    ) {
        try {
            val mimeTypes = resolveMimeTypes(params?.acceptTypes)
            val allowMultiple =
                params?.mode == WebChromeClient.FileChooserParams.MODE_OPEN_MULTIPLE

            val documentIntent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "*/*"
                putExtra(Intent.EXTRA_MIME_TYPES, mimeTypes)
                if (allowMultiple) {
                    putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
                }
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }

            val cameraIntent: Intent? = if (includeCamera) createCameraCaptureIntent() else null

            // If HTML input explicitly requests capture (e.g. <input capture="environment">), launch camera directly
            if (params?.isCaptureEnabled == true && cameraIntent != null) {
                fileChooserLauncher.launch(cameraIntent)
                return
            }

            val chooserIntent = Intent.createChooser(
                documentIntent,
                getString(R.string.chooser_title)
            )
            if (cameraIntent != null) {
                chooserIntent.putExtra(Intent.EXTRA_INITIAL_INTENTS, arrayOf(cameraIntent))
            }

            fileChooserLauncher.launch(chooserIntent)
        } catch (e: Exception) {
            Toast.makeText(
                this,
                "Не вдалося відкрити вибір файлів: ${e.localizedMessage ?: "error"}",
                Toast.LENGTH_SHORT
            ).show()
            cancelPendingFileChooser()
        }
    }

    private fun createCameraCaptureIntent(): Intent? {
        val captureIntent = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
        if (captureIntent.resolveActivity(packageManager) == null) {
            return null
        }
        return try {
            val cameraDir = File(cacheDir, "camera").apply { mkdirs() }
            val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val photoFile = File(cameraDir, "morblm_s26_$timestamp.jpg")
            val photoUri = FileProvider.getUriForFile(
                this,
                "$packageName.fileprovider",
                photoFile
            )
            pendingCameraFile = photoFile
            pendingCameraUri = photoUri

            captureIntent.apply {
                putExtra(MediaStore.EXTRA_OUTPUT, photoUri)
                addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
        } catch (_: Exception) {
            clearPendingCamera()
            null
        }
    }

    private fun resolveMimeTypes(acceptTypes: Array<String>?): Array<String> {
        val defaultMimes = arrayOf(
            "image/*",
            "video/*",
            "application/pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "text/*"
        )
        if (acceptTypes == null || acceptTypes.isEmpty()) {
            return defaultMimes
        }

        val resolved = LinkedHashSet<String>()
        for (raw in acceptTypes) {
            for (token in raw.split(',')) {
                val item = token.trim().lowercase(Locale.US)
                if (item.isEmpty()) continue
                when (item) {
                    "*/*" -> return defaultMimes
                    ".pdf" -> resolved.add("application/pdf")
                    ".docx" -> resolved.add("application/vnd.openxmlformats-officedocument.wordprocessingml.document")
                    ".doc" -> resolved.add("application/msword")
                    ".xlsx" -> resolved.add("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                    ".xls" -> resolved.add("application/vnd.ms-excel")
                    ".csv" -> {
                        resolved.add("text/csv")
                        resolved.add("text/comma-separated-values")
                        resolved.add("text/plain")
                    }
                    ".txt", ".md" -> resolved.add("text/*")
                    ".jpg", ".jpeg", ".png", ".webp", ".heic" -> resolved.add("image/*")
                    ".mp4", ".mov", ".mkv", ".webm" -> resolved.add("video/*")
                    else -> {
                        if (item.contains('/')) {
                            resolved.add(item)
                        } else if (item.startsWith('.')) {
                            val ext = item.removePrefix(".")
                            val mapped = android.webkit.MimeTypeMap.getSingleton()
                                .getMimeTypeFromExtension(ext)
                            if (!mapped.isNullOrBlank()) {
                                resolved.add(mapped)
                            }
                        }
                    }
                }
            }
        }
        return if (resolved.isEmpty()) defaultMimes else resolved.toTypedArray()
    }

    private fun cancelPendingFileChooser() {
        pendingFilePathCallback?.onReceiveValue(null)
        pendingFilePathCallback = null
        pendingFileChooserParams = null
        clearPendingCamera()
    }

    private fun clearPendingCamera() {
        pendingCameraFile = null
        pendingCameraUri = null
    }

    companion object {
        const val JS_INTERFACE_NAME = "MorbLMNative"
        const val OFFLINE_ASSET_URL = "file:///android_asset/offline.html"
    }
}
