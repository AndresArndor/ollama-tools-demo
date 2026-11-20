# Ollama Chat for PocketBook Verse Pro 634

A native InkView / ARM Linux client for the **PocketBook Verse Pro 634**, including
Passion Red. This is separate from the Android APK: PocketBook firmware does not
run Android applications. The PC still runs Ollama, tools, history and generation.

## Install

For the ZIP download, extract `ollama-chat-pocketbook.zip` on your computer and
copy its `applications/ollama-chat.app` to the reader’s `applications/` folder.
Do not try to install the Android APK on the reader.

Copy `build/ollama-chat.app` to the reader's `applications/` folder over USB, eject
it safely, and open **Ollama Chat** in Applications. No root or firmware change is
required for the usual PocketBook application mechanism. This build targets the
B288 / ARM soft-float platform used by the monochrome Verse Pro; the Verse Pro
**Color** PB634K3 is a different device and is not this target.

1. Enable Wi-Fi on the reader. Use **Options → Connection** to enter the PC's reachable URL,
   such as `http://192.168.1.10:8080`, followed by the existing access token. Leave
   the token empty if server authentication is disabled. `localhost` means the
   reader, not the PC. The PC and Flask server must remain running.
2. Open a chat from **Chats**, or tap **New** and optionally name it (blank creates
   an automatic name). Select the model below the title.
3. Tap **Write**, enter a message using the native keyboard, then **Send**.
4. Use the page buttons / **Previous** / page counter to move through text. New
   output follows the end until you page manually; **Options → Go to latest output**
   resumes following. Returned thinking is always included in the transcript.
5. **Options → Tool router** enables/disables the preliminary router. With it
   disabled the model can still call the normal tools directly. The footer shows
   **router On/Off**. CPU/GPU, Thinking and coding mode also live in Options.
6. **Generation settings** (top row) edits Temperature, Maximum output tokens,
   Tool iterations, Inference timeout and Model keep-alive, using the same ranges
   as the web UI. Existing chat settings are read from the server, and every Send
   or Retry includes the selected values. Reset restores the web defaults.
7. **Options → Latest attempt actions / All saved attempts** retries a saved
   turn, edits its prompt as a new attempt, selects an alternative context branch,
   or deletes an alternative attempt. Retry/edit retain saved attachments and the
   original turn; editing never overwrites it. Use **Clear unsent draft** to cancel
   an edit. Deletion has a confirmation menu and remains guarded by the server.
8. **Options → Delete current chat** deletes a chat after confirmation. Active
   generations cannot be deleted. **STOP** cancels the viewed generation; leaving
   the app does not cancel it. Context expansion choices appear when requested,
   with RAM preflight still enforced by the server. CPU is the default each launch.

Menus have six entries per page to fit smaller/rotated windows. Use **Next list
page / Previous list page** to find additional Options, chats, models or attempts.
Tap anywhere outside a menu window to close it without activating the controls
behind it. Back/Left also closes menus. This applies to app menus and confirmation
windows; the firmware keyboard and Wi-Fi dialogs keep their system controls.

For the existing failed router requests: switch **Tool router** to **DISABLED**,
then open **Latest attempt actions → Retry this attempt**. A Retry normally reuses
its original router setting; an explicit toggle overrides that setting for the
next request, including Retry. Once explicitly changed on the reader, the router
choice stays saved across reloads, chats and app restarts until you toggle it again.
Before that first explicit choice, the client follows the saved chat/run setting.
Local settings are also retained for startup/new-chat defaults where applicable;
per-chat changes are sent with the next generation and saved by the server.
Custom tool-iteration counts are retained when coding mode changes.

Network requests run off the UI thread. Streams detach every four seconds and
resume by generation ID/event cursor; a request is never automatically submitted
twice. A failed Send with an uncertain outcome checks server history first.
Partial/incomplete output and Retry remain server-owned. The display refreshes
at most once every two seconds during generation, with occasional full refreshes.
Stop is queued behind the current network request (normally a four-second stream
read; control requests have a 20-second timeout).
The layout uses the current screen, canvas and firmware clipping window, including
its origin. Text is clipped inside each control/transcript rectangle; row heights
adapt to the available height. Rotation and inset windows recalculate pagination
and touch targets.

Version 1.2 waits until the firmware finishes showing the application before its
first paint and before automatic connection. Initialization does not draw or
open network dialogs. The native system panel is explicitly disabled for the
app's full-screen layout; orientation events apply the new orientation before
recalculating geometry. Repaints are suspended while the Wi-Fi dialog runs.
A full app repaint follows its return.

Display lifecycle diagnostics are stored in
`/mnt/ext1/system/config/ollama-chat.json.display.log` (bounded to approximately
64 KiB). They include version, event phase, screen/canvas dimensions, stride,
depth, clipping rectangle, orientation and font heights. They contain no URLs,
tokens, messages, model output or reasoning. If stretching persists, provide
this file plus the firmware version and a photo of the affected screen; the
host shim cannot establish what the firmware's actual framebuffer does.

Opening a menu/keyboard pauses client stream reading, not server work. After a
network interruption or reader sleep, tap the **↻** button beside the chat title if necessary.

## Scope and limitations

Text chat, optional chat names, history, in-chat model changes, Thinking,
CPU/GPU, router control, all five generation settings, normal tools, coding
workspace, per-attempt Retry/edit/branch/deletion, chat deletion and context
expansion are supported. Returned thinking stays visible during generation and after completion. Context usage updates from stream events. Input/output
counts and elapsed time appear in saved transcripts; actual generation rate is
shown when supplied by the live metrics event. Confirmed workspace changes and
tool receipts remain visible.

The following features stay in the full web/Android interface:

- Uploading or rendering images; the native transcript marks saved attachments,
  and server-side Retry/edit retain them.
- Rich Markdown/code rendering, clickable links and system-wide clipboard copy.
- Graphical system dashboard, benchmark controls and animated context meter.
- Selecting/deleting multiple chats at once (individual deletion is supported).

This is a native text client, not full web-interface parity. It does not run
models or generated programs on the reader. The audit did not change the backend
router or promise that a small model will select/use tools correctly.

The last chat/server/token are saved to
`/mnt/ext1/system/config/ollama-chat.json` using atomic replacement and owner-only
permissions where supported. **The token is stored as plain text**, unlike the
Android client's Keystore. USB access/backups of the reader may expose it. No
credentials are included in the distributed application. HTTP is supported for
LAN use; HTTPS verifies the server certificate using firmware trust settings.
Redirects are rejected, including when testing credentials. Use the final server
origin without a URL path, query, or embedded login. This client does not create
remote access or a VPN.

Large responses are bounded (8 MiB per HTTP response, 1 MiB per displayed saved
transcript/thinking/answer). Oversized history should be opened in the full web
client. Menus show six entries per page. Unsent drafts stay in memory and do not
survive exit. Plain Retry preserves an unrelated draft; editing asks you to clear
an existing draft first. The native keyboard accepts up to 20,000 UTF-8 bytes;
larger saved prompts can be retried unchanged but edited in the web client.

Compilation and host tests do not establish real-device compatibility. Launch,
font rendering, keyboard, Wi-Fi, firmware libraries and suspend/resume must be
checked on the actual reader. If it fails to launch, report the exact firmware
version from Settings → About device → Software.

## Build

`./pocketbook/build-app.sh` builds using the official PocketBook B288 SDK. Set
`POCKETBOOK_SDK` to its `SDK-B288` directory. The bootstrap script can instead
fetch the compiler/header/library subset listed in `sdk-files.json` to
`~/.cache/ollama-pocketbook-build/`; it verifies each file against its Git blob
hash. The official 6.5 SDK provides a conservative firmware ABI baseline; the
client only uses established InkView APIs. No SDK libraries are copied to the
reader and no system libraries are replaced.

Vendored cJSON 1.7.19 is MIT licensed; see `vendor/LICENSE.cJSON`. The application
links the reader's InkView and libcurl dynamically. SDK sources:
https://github.com/pocketbook/SDK_6.3.0/tree/6.5

Run host checks with `python3 pocketbook/tests/run-host-tests.py` after SDK
bootstrap. They compile the protocol and native UI against an isolated InkView
shim plus the host's libcurl, and use a temporary local HTTP fixture. They cover
Unicode authentication, URL/path encoding, event deduplication, retained thinking,
recovery resets, incomplete outcomes, bounded buffers, saved file receipts,
redirect refusal, HTTP authentication errors, oversized/truncated responses, in-chat model switching, normal
completion, Stop before/after stream attachment, and an uncertain Send followed by
reattachment with exactly one submission. They never call real Ollama or modify
real chats. Layout checks also assert drawing/clipping bounds and touch targets
for portrait, landscape, inset windows and smaller canvases (including 600×800).
Startup checks also replace the canvas between INIT and SHOW, require that
painting waits until after SHOW returns, and simulate a native Wi-Fi popup that
changes canvas dimensions while dispatching nested events/timers. Those callbacks
must not repaint the app over the popup. Diagnostic contents are checked for
expected lifecycle phases and absence of test request data. The shim does not
simulate actual E Ink rendering or firmware behavior.

Version 1.3 audit checks cover server settings restoration, all five setting ranges,
router toggles in the native menu, explicit Retry overrides, stable older-turn
selection, image-preserving retry/edit payloads, branch/delete access with
confirmation, context/metrics parsing, named/automatic chat creation payloads and
multi-page menu access. UI fixtures verify that non-default settings loaded from
the server reach actual HTTP message requests, including after reconnection.

Version 1.4 uses app-drawn menus with outside-tap dismissal. Host checks cover
all four outside edges, confirmation cancellation, selection and Back/Left.

Version 1.5 preserves explicit router preferences across chat/model/thinking
reloads, active-run metadata and restarts; saved-attempt Retry respects that choice.

Version 1.6 adds output text selection: long-press in the transcript, drag to the
end of the desired passage, and lift your finger. The highlighted text can be
**Copied** to the app clipboard or **Put in Write** for editing. Write appends it
to an existing draft with a newline; it never submits automatically. Use
**Options → Paste copied text into Write** to paste later. The clipboard stays in
app memory until exit and is not a system-wide clipboard. Selection is within
the displayed page; use Clear selection before changing pages. Selection holds
the displayed transcript steady while server generation continues. Copy/Write
accept up to 20,000 UTF-8 bytes and reject oversized selections/drafts without
truncation. Firmware keyboard clipboard integration is not exposed by this SDK.

Version 1.7 checks Wi-Fi readiness before every HTTP operation, including Send,
manual reconnect and stream recovery. If disconnected, firmware connection setup
runs before the request. Cancelling/failed setup sends nothing and retains the
draft. Automatic connection attempts have a 15-second cooldown; tapping **↻**
lets you try immediately. The top-right **↻** button reloads the current chat,
or reconnects to the configured server if needed, and reattaches to active runs.
If a network request is in progress, reconnect waits for it to finish. It never
resubmits a prompt or cancels a run. Separate Reconnect and Wi-Fi Options entries
were removed. Host fixtures simulate sleeping Wi-Fi before Send and during
response recovery, plus rejected connection setup with no POST/draft loss.

Version 1.8 moves Generation settings into the top row and Connection into
Options. The second row contains Model and Options. The Show/Hide thinking
button is removed: returned thinking is always included in live and saved
transcripts, including after completion. The separate Thinking generation
setting (Auto/On/Off) remains available in Options.

### Server chat commands

In **Write**, enter `/help`, `/compact`, `/context`, `/changes [path]`, or
`/instructions` and tap **Send**. Use `/instructions set TEXT` to replace saved
chat instructions or `/instructions clear` to remove them. Commands run on the
PC and their results appear in the transcript; this requires an updated server,
not a new reader binary. `/compact` keeps full history and the newest four
successful turns while summarizing older selected turns when that reduces
context. `/changes` reports recorded workspace operations, not current disk diffs.
