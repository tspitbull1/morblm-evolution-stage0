package ua.morblm.chat

import android.app.ActivityManager
import android.app.DownloadManager
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.webkit.CookieManager
import android.webkit.JavascriptInterface
import android.webkit.MimeTypeMap
import android.widget.Toast
import org.json.JSONObject
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Native Android <-> WebView JavaScript bridge exposed as `window.MorbLMNative`.
 */
class MorbLMBridge(
    private val activity: MainActivity,
    private val prefs: ServerPrefs
) {

    @JavascriptInterface
    fun isNativeApp(): Boolean = true

    @JavascriptInterface
    fun getServerUrl(): String = prefs.getServerUrl()

    @JavascriptInterface
    fun setServerUrl(url: String) {
        val normalized = prefs.setServerUrl(url)
        activity.runOnUiThread {
            activity.loadServerUrl(normalized)
        }
    }

    @JavascriptInterface
    fun openServerSettings() {
        activity.runOnUiThread {
            activity.showServerSettingsDialog()
        }
    }

    @JavascriptInterface
    fun retryConnection() {
        activity.runOnUiThread {
            activity.loadServerUrl(prefs.getServerUrl())
        }
    }

    @JavascriptInterface
    fun openTermux() {
        activity.runOnUiThread {
            val launchIntent = activity.packageManager.getLaunchIntentForPackage("com.termux")
            if (launchIntent != null) {
                activity.startActivity(launchIntent)
            } else {
                Toast.makeText(
                    activity,
                    activity.getString(R.string.termux_not_installed),
                    Toast.LENGTH_LONG
                ).show()
            }
        }
    }

    @JavascriptInterface
    fun copyToClipboard(text: String) {
        activity.runOnUiThread {
            val clipboard = activity.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
            clipboard?.setPrimaryClip(ClipData.newPlainText("MorbLM", text))
            Toast.makeText(activity, "Скопійовано у буфер обміну", Toast.LENGTH_SHORT).show()
        }
    }

    @JavascriptInterface
    fun downloadFile(url: String, filename: String) {
        val resolvedUrl = resolveDownloadUrl(url)
        val safeName = sanitizeFilename(filename, resolvedUrl)

        activity.runOnUiThread {
            try {
                val uri = Uri.parse(resolvedUrl)
                val scheme = uri.scheme?.lowercase(Locale.US)
                if (scheme != "http" && scheme != "https") {
                    Toast.makeText(
                        activity,
                        activity.getString(R.string.download_failed),
                        Toast.LENGTH_SHORT
                    ).show()
                    return@runOnUiThread
                }

                val request = DownloadManager.Request(uri).apply {
                    setTitle(safeName)
                    setDescription("MorbLM Chat — збереження у Downloads/MorbLM/")
                    setNotificationVisibility(
                        DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED
                    )
                    setDestinationInExternalPublicDir(
                        Environment.DIRECTORY_DOWNLOADS,
                        "MorbLM/$safeName"
                    )
                    setAllowedOverMetered(true)
                    setAllowedOverRoaming(true)

                    val ext = MimeTypeMap.getFileExtensionFromUrl(safeName)
                        .ifEmpty { safeName.substringAfterLast('.', "") }
                        .lowercase(Locale.US)
                    val mime = MimeTypeMap.getSingleton().getMimeTypeFromExtension(ext)
                    if (!mime.isNullOrBlank()) {
                        setMimeType(mime)
                    }

                    val cookies = runCatching { CookieManager.getInstance().getCookie(resolvedUrl) }.getOrNull()
                    if (!cookies.isNullOrBlank()) {
                        addRequestHeader("Cookie", cookies)
                    }
                }

                val dm = activity.getSystemService(Context.DOWNLOAD_SERVICE) as DownloadManager
                dm.enqueue(request)

                Toast.makeText(
                    activity,
                    activity.getString(R.string.download_started, safeName),
                    Toast.LENGTH_LONG
                ).show()
            } catch (e: Exception) {
                Toast.makeText(
                    activity,
                    "${activity.getString(R.string.download_failed)}: ${e.localizedMessage ?: "error"}",
                    Toast.LENGTH_LONG
                ).show()
            }
        }
    }

    @JavascriptInterface
    fun getDeviceInfoJson(): String {
        val am = activity.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)

        val totalMb = memInfo.totalMem / (1024L * 1024L)
        val availMb = memInfo.availMem / (1024L * 1024L)
        val usedMb = (totalMb - availMb).coerceAtLeast(0L)
        val usedPct = if (totalMb > 0L) {
            ((usedMb.toDouble() / totalMb.toDouble()) * 1000.0).roundToInt() / 10.0
        } else {
            0.0
        }

        return JSONObject().apply {
            put("app_version", "2.0.0")
            put("package_name", activity.packageName)
            put("manufacturer", Build.MANUFACTURER)
            put("model", Build.MODEL)
            put("device", Build.DEVICE)
            put("android_version", Build.VERSION.RELEASE)
            put("sdk_int", Build.VERSION.SDK_INT)
            put("total_ram_mb", totalMb)
            put("available_ram_mb", availMb)
            put("used_ram_mb", usedMb)
            put("ram_used_percent", usedPct)
            put("low_memory", memInfo.lowMemory)
            put("server_url", prefs.getServerUrl())
            put("server_mode", prefs.getServerMode())
        }.toString()
    }

    private fun resolveDownloadUrl(rawUrl: String): String {
        val trimmed = rawUrl.trim()
        if (trimmed.startsWith("http://", ignoreCase = true) ||
            trimmed.startsWith("https://", ignoreCase = true)
        ) {
            return trimmed
        }
        val base = prefs.getServerUrl().trimEnd('/')
        return if (trimmed.startsWith("/")) {
            "$base$trimmed"
        } else {
            "$base/$trimmed"
        }
    }

    private fun sanitizeFilename(rawName: String, url: String): String {
        val candidate = rawName.trim().ifEmpty {
            Uri.parse(url).lastPathSegment?.takeIf { it.isNotBlank() }
                ?: "morblm_export_${System.currentTimeMillis()}"
        }
        val cleaned = candidate
            .substringAfterLast('/')
            .substringAfterLast('\\')
            .replace(Regex("[^A-Za-z0-9._\\-\\u0400-\\u04FF]"), "_")
            .trim('.')
        return cleaned.ifEmpty { "morblm_file_${System.currentTimeMillis()}" }
    }
}
