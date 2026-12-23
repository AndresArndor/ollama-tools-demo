# Ollama Chat for Android

A small native Android shell around this project's existing web interface. It
uses the phone's Android System WebView; model inference, tools, history and
computer telemetry continue to run on the Linux PC. Minimum Android 8 (API 26),
target API 35; intended for the user's Android 12 / MIUI 14 phone.

## Install and connect

1. Copy `build/ollama-chat.apk` to the phone, or download it from the PC's chat
   server at `/static/downloads/ollama-chat.apk` when that artifact is installed.
2. Open the APK and allow installation from the app opening it if Android asks.
3. Open **Ollama Chat**. In **Connection settings**, enter the PC's address, such
   as `http://192.168.1.10:8080`, and the chat server's access token. Leave the
   token empty if server authentication is disabled. There is no separate
   username/password login in the current server.
4. **Test** checks the server/API and credentials without saving. **Save &
   connect** saves and opens the chat. Use the permanent **Connection** button
   to edit either setting later, including replacing or clearing the token.

Use the PC's actual reachable address, not `localhost` on the phone. The PC and
chat server must remain running. For access outside the home LAN, use your
existing VPN/reachable HTTPS setup; this APK does not create remote access.
If HTTPS is used, the certificate must be trusted by Android. Redirecting server
addresses must be replaced with their final address in Connection settings.

The native reconnect button reloads the page and attaches to the existing
server-side generation. Back first dismisses an image preview/history drawer,
then minimizes the app. Android/MIUI may suspend or kill the client in the
background; that does not cancel the server job. Reopen/reconnect to restore it.
Unsent drafts are not guaranteed to survive page reload or process termination.

## Features and handling

- Shared chat UI with history, live output, retry/copy, the context meter, and both
  Computer load and Benchmarks views. Refresh or reconnect to pick up server-side
  interface updates.
- On the touch keyboard, Enter adds a line and **Send** submits the message.
- Android document picker follows the web attachment control for images, audio,
  or video. Image selection supports multiple files. The picker uses no broad
  storage permission, and cancelling it sends no attachment.
- To send a voice recording from the APK, record it in another app and attach the
  file in a chat with an audio-capable model.
- Image previews and pasted image URLs use the existing web UI.
- Native support for JavaScript confirmations/prompts used by chat creation and
  deletion. External HTTP/HTTPS links open in another app.
- Keyboard and system-bar insets handled by the native layout.
- Editable URL/token, show-token toggle, explicit connection test, reconnect and
  offline/error screens. Certificates are never silently bypassed.
- The app uses INTERNET plus Bluetooth connect/advertise permissions for the
  optional relay; it does not request microphone, camera, all-files or contacts
  access. HTTP is supported for the existing LAN server.
- No token, server address or user chat data is embedded in the APK. Native saved
  tokens use Android Keystore AES-GCM. The existing web UI also stores its login
  token in the app's private WebView site storage. App backup is disabled.
- Tokens are injected before the chat JavaScript starts, only for the configured
  server origin. There is no exposed native JavaScript bridge. HTTPS pages cannot
  load mixed HTTP content; external navigations do not receive native credentials.

## Bluetooth SPP text bridge

The Android app contains a foreground Bluetooth SPP text relay for paired
clients that implement the documented text protocol. It forwards messages to
the Ollama Chat server configured in this app. The Android phone still needs
Wi-Fi or another network path to the PC.

Tap **Bluetooth**, grant Android's Bluetooth permissions, start the bridge and
accept the discoverability prompt. Pair the client from its Bluetooth settings
and connect to the SPP service. Each Bluetooth connection creates a saved chat
on the server. This version uses Bluetooth SPP text, not headset audio.
Rebuild the APK to include the relay.

Keep Android System WebView current. Physical Xiaomi/MIUI behavior still needs
checking on the user's device; a compiled APK and host checks are not a physical
phone test.

## Build locally

No Gradle/plugin downloads or third-party application dependencies are needed.
Use a JDK 17+ and the official Android SDK platform 35 / build-tools 35.0.0:

```bash
export JAVA_HOME=/path/to/jdk-17
export ANDROID_HOME=/path/to/android-sdk
./android/build-apk.sh
```

If the tools are installed outside a standard SDK layout, set
`ANDROID_BUILD_TOOLS` to the build-tools directory and `ANDROID_PLATFORM_JAR` to
`android.jar` as well. The script runs host-side URL/origin validation checks,
compiles Java/resources, builds DEX, aligns/signs the APK, verifies its signature,
and prints manifest/package information. Output is `android/build/ollama-chat.apk`.

The signing key is generated once and retained at
`~/.local/share/ollama-chat-android/client.keystore` (or
`OLLAMA_ANDROID_SIGNING_DIR/client.keystore`). It is a local development signing
key, with the standard `android` store/key password. Keep the same key and
increase the manifest versionCode for future updates that should install over
this APK. Do not commit or distribute the private key. APKs signed with a
different key require uninstalling the old app first, losing its local settings.

The build environment created in this session is cached outside the project at
`~/.cache/ollama-android-build/`; source and build instructions do not depend on
scripts left in `/tmp`. Installed build-tool archives were fetched from the
Google repository/CDN, with official repository checksums; the JDK uses the
Adoptium release checksum.
