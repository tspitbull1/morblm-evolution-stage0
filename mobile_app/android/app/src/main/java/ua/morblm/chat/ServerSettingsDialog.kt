package ua.morblm.chat

import android.app.Activity
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.util.TypedValue
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

/**
 * Native OLED True-Black Connection Switcher Dialog.
 * Allows switching between Termux localhost (127.0.0.1:8765) and Fasolka LAN/Tailscale,
 * with live async /api/health latency ping.
 */
object ServerSettingsDialog {

    private val pingExecutor = Executors.newSingleThreadExecutor()

    fun show(
        activity: Activity,
        prefs: ServerPrefs,
        onOpenTermux: () -> Unit,
        onSaved: (String) -> Unit
    ) {
        val density = activity.resources.displayMetrics.density
        fun dp(v: Int): Int = (v * density).toInt()

        val root = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(16), dp(20), dp(8))
            setBackgroundColor(Color.parseColor("#0D1117"))
        }

        val subtitle = TextView(activity).apply {
            text = "Оберіть бекенд MorbLM v2.0 (Termux на S26 Ultra або Fasolka у LAN/Tailscale):"
            setTextColor(Color.parseColor("#8B949E"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setPadding(0, 0, 0, dp(12))
        }
        root.addView(subtitle)

        val currentUrl = prefs.getServerUrl()
        val isLocal = ServerPrefs.isLocalhostUrl(currentUrl)
        var updatingFromRadio = false

        val radioGroup = RadioGroup(activity).apply {
            orientation = RadioGroup.VERTICAL
        }

        val rbTermux = RadioButton(activity).apply {
            id = android.view.View.generateViewId()
            text = "📱 Localhost (Termux) — 127.0.0.1:8765"
            setTextColor(Color.parseColor("#F0F6FC"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            minHeight = dp(48)
        }

        val rbFasolka = RadioButton(activity).apply {
            id = android.view.View.generateViewId()
            text = "💻 Fasolka (LAN / Tailscale)"
            setTextColor(Color.parseColor("#F0F6FC"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            minHeight = dp(48)
        }

        radioGroup.addView(rbTermux)
        radioGroup.addView(rbFasolka)
        root.addView(radioGroup)

        val urlLabel = TextView(activity).apply {
            text = "URL сервера:"
            setTextColor(Color.parseColor("#8B949E"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setPadding(0, dp(10), 0, dp(4))
        }
        root.addView(urlLabel)

        val inputBg = GradientDrawable().apply {
            setColor(Color.parseColor("#000000"))
            setStroke(dp(1), Color.parseColor("#30363D"))
            cornerRadius = dp(10).toFloat()
        }

        val urlInput = EditText(activity).apply {
            setText(currentUrl)
            hint = "http://100.x.y.z:8765"
            setHintTextColor(Color.parseColor("#484F58"))
            setTextColor(Color.parseColor("#F0F6FC"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            typeface = Typeface.MONOSPACE
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
            isSingleLine = true
            background = inputBg
            setPadding(dp(12), dp(12), dp(12), dp(12))
            minHeight = dp(48)
        }
        root.addView(urlInput)

        val pingRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(12), 0, dp(4))
        }

        val btnBg = GradientDrawable().apply {
            setColor(Color.parseColor("#161B22"))
            setStroke(dp(1), Color.parseColor("#38BDF8"))
            cornerRadius = dp(10).toFloat()
        }

        val pingButton = Button(activity).apply {
            text = "🩺 Ping /api/health"
            isAllCaps = false
            setTextColor(Color.parseColor("#38BDF8"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            background = btnBg
            setPadding(dp(14), dp(8), dp(14), dp(8))
            minHeight = dp(44)
        }

        val pingStatus = TextView(activity).apply {
            text = "Натисніть для перевірки"
            setTextColor(Color.parseColor("#8B949E"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setPadding(dp(12), 0, 0, 0)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }

        pingRow.addView(pingButton)
        pingRow.addView(pingStatus)
        root.addView(pingRow)

        if (isLocal) {
            rbTermux.isChecked = true
        } else {
            rbFasolka.isChecked = true
        }

        radioGroup.setOnCheckedChangeListener { _, checkedId ->
            updatingFromRadio = true
            if (checkedId == rbTermux.id) {
                urlInput.setText(ServerPrefs.DEFAULT_TERMUX_URL)
            } else if (checkedId == rbFasolka.id) {
                urlInput.setText(prefs.getFasolkaUrl())
            }
            urlInput.setSelection(urlInput.text.length)
            updatingFromRadio = false
        }

        urlInput.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: Editable?) {
                if (updatingFromRadio) return
                val text = s?.toString()?.trim().orEmpty()
                if (ServerPrefs.isLocalhostUrl(text)) {
                    if (!rbTermux.isChecked) rbTermux.isChecked = true
                } else if (text.isNotEmpty()) {
                    if (!rbFasolka.isChecked) rbFasolka.isChecked = true
                }
            }
        })

        pingButton.setOnClickListener {
            val targetBase = ServerPrefs.normalizeUrl(urlInput.text.toString())
            pingStatus.text = "Перевірка $targetBase..."
            pingStatus.setTextColor(Color.parseColor("#D29922"))
            pingButton.isEnabled = false

            pingExecutor.execute {
                val startNs = System.nanoTime()
                var success = false
                val summary = try {
                    val conn = (URL("$targetBase/api/health").openConnection() as HttpURLConnection).apply {
                        requestMethod = "GET"
                        connectTimeout = 2500
                        readTimeout = 2500
                        instanceFollowRedirects = true
                    }
                    val code = conn.responseCode
                    val body = try {
                        (if (code in 200..299) conn.inputStream else conn.errorStream)
                            ?.bufferedReader()
                            ?.use { it.readText() }
                            .orEmpty()
                    } finally {
                        conn.disconnect()
                    }
                    val ms = (System.nanoTime() - startNs) / 1_000_000L
                    if (code in 200..299) {
                        val json = runCatching { JSONObject(body) }.getOrNull()
                        val ver = json?.optString("version", "2.0").orEmpty()
                        val mobile12 = if (json?.optBoolean("mobile_12gb", false) == true) " · 12GB" else ""
                        success = true
                        "✓ Онлайн · ${ms} ms · v$ver$mobile12"
                    } else {
                        "✗ HTTP $code (${ms} ms)"
                    }
                } catch (e: Exception) {
                    val reason = e.javaClass.simpleName
                    "✗ Недоступний ($reason)"
                }

                activity.runOnUiThread {
                    if (!activity.isFinishing && !activity.isDestroyed) {
                        pingButton.isEnabled = true
                        pingStatus.text = summary
                        pingStatus.setTextColor(
                            Color.parseColor(if (success) "#2EA043" else "#F85149")
                        )
                    }
                }
            }
        }

        val dialog = AlertDialog.Builder(activity, R.style.Theme_MorbLM_Dialog)
            .setTitle(R.string.server_settings_title)
            .setView(root)
            .setPositiveButton("Зберегти") { _, _ ->
                val saved = prefs.setServerUrl(urlInput.text.toString())
                onSaved(saved)
            }
            .setNeutralButton("💻 Termux") { _, _ ->
                onOpenTermux()
            }
            .setNegativeButton("Скасувати", null)
            .create()

        dialog.setOnShowListener {
            dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.setTextColor(Color.parseColor("#38BDF8"))
            dialog.getButton(AlertDialog.BUTTON_NEUTRAL)?.setTextColor(Color.parseColor("#2EA043"))
            dialog.getButton(AlertDialog.BUTTON_NEGATIVE)?.setTextColor(Color.parseColor("#8B949E"))
        }

        dialog.show()
    }
}
