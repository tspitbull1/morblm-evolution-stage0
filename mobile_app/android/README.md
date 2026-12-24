# MorbLM Chat — Native Android APK (Samsung Galaxy S26 Ultra)

Native Kotlin + AndroidX WebView wrapper (`ua.morblm.chat`) built for **Android 16 (SDK 36)** / `targetSdk = 35` / `minSdk = 26`.

## Features

- **OLED True-Black Chrome (`#000000`)** with Android 16 edge-to-edge inset handling (status bar, punch-hole cutout, navigation bar, and `adjustResize` IME keyboard insets).
- **Server Switcher (`SharedPreferences: morblm_prefs`)**:
  - `📱 Localhost (Termux)` → `http://127.0.0.1:8765`
  - `💻 Fasolka (LAN / Tailscale)` → user-editable `http://<ip>:8765` with live `/api/health` latency ping.
- **Native Gallery, S26 Ultra Camera, Video & Document Picker** (`WebChromeClient.onShowFileChooser` + `FileProvider` `ua.morblm.chat.fileprovider` + runtime `CAMERA` permission).
- **Native Downloads (`DownloadListener` + `window.MorbLMNative`)**: saves EXIF-stripped photos, redacted images, `.docx` reports, and chat exports straight to `Downloads/MorbLM/` via `DownloadManager`.
- **Built-in Offline Fallback (`assets/offline.html`)**: 1-tap reconnect, server switcher, Termux launcher, and 3-line setup command.

## Build from Source

```bash
cd mobile_app/android
ANDROID_HOME=/opt/android-sdk gradle assembleDebug
```

Compiled APK output:
- `mobile_app/android/app/build/outputs/apk/debug/app-debug.apk`
- Ready-to-sideload copy: `mobile_app/dist/MorbLM-Chat-S26Ultra.apk`

## Install on Samsung Galaxy S26 Ultra

```bash
adb install -r mobile_app/dist/MorbLM-Chat-S26Ultra.apk
```
Or transfer `mobile_app/dist/MorbLM-Chat-S26Ultra.apk` to the phone and tap to install (enable *Install unknown apps* if prompted).
