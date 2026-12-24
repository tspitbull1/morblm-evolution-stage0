# Preserve MorbLM WebView JavascriptInterface methods
-keepclassmembers class ua.morblm.chat.MorbLMBridge {
    @android.webkit.JavascriptInterface <methods>;
}
