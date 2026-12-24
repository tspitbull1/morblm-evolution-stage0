package ua.morblm.chat

import android.content.Context
import android.content.SharedPreferences

/**
 * Persistent server configuration for MorbLM Chat.
 * Supports seamless switching between local Termux backend (127.0.0.1:8765)
 * and remote Fasolka workstation over LAN or Tailscale (http://<ip>:8765).
 */
class ServerPrefs(context: Context) {

    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun getServerUrl(): String {
        val saved = prefs.getString(KEY_SERVER_URL, DEFAULT_TERMUX_URL)
        return normalizeUrl(saved ?: DEFAULT_TERMUX_URL)
    }

    fun setServerUrl(rawUrl: String): String {
        val normalized = normalizeUrl(rawUrl)
        val mode = if (isLocalhostUrl(normalized)) MODE_TERMUX else MODE_FASOLKA
        val editor = prefs.edit()
            .putString(KEY_SERVER_URL, normalized)
            .putString(KEY_SERVER_MODE, mode)
        if (mode == MODE_FASOLKA) {
            editor.putString(KEY_FASOLKA_URL, normalized)
        }
        editor.apply()
        return normalized
    }

    fun getServerMode(): String {
        val current = getServerUrl()
        return if (isLocalhostUrl(current)) MODE_TERMUX else MODE_FASOLKA
    }

    fun getFasolkaUrl(): String {
        return prefs.getString(KEY_FASOLKA_URL, DEFAULT_FASOLKA_URL) ?: DEFAULT_FASOLKA_URL
    }

    fun setFasolkaUrl(rawUrl: String) {
        val normalized = normalizeUrl(rawUrl)
        if (!isLocalhostUrl(normalized)) {
            prefs.edit().putString(KEY_FASOLKA_URL, normalized).apply()
        }
    }

    companion object {
        const val PREFS_NAME = "morblm_prefs"
        const val KEY_SERVER_URL = "server_url"
        const val KEY_SERVER_MODE = "server_mode"
        const val KEY_FASOLKA_URL = "fasolka_url"

        const val MODE_TERMUX = "termux"
        const val MODE_FASOLKA = "fasolka"

        const val DEFAULT_TERMUX_URL = "http://127.0.0.1:8765"
        const val DEFAULT_FASOLKA_URL = "http://100.64.0.1:8765"

        fun normalizeUrl(raw: String): String {
            var cleaned = raw.trim()
            if (cleaned.isEmpty()) {
                return DEFAULT_TERMUX_URL
            }
            if (!cleaned.startsWith("http://", ignoreCase = true) &&
                !cleaned.startsWith("https://", ignoreCase = true)
            ) {
                cleaned = "http://$cleaned"
            }
            return cleaned.trimEnd('/')
        }

        fun isLocalhostUrl(url: String): Boolean {
            val lower = url.lowercase()
            return lower.startsWith("http://127.0.0.1") ||
                lower.startsWith("https://127.0.0.1") ||
                lower.startsWith("http://localhost") ||
                lower.startsWith("https://localhost")
        }
    }
}
