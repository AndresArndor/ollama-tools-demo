# Ollama tools demo

A local Ollama chat application with a tool-calling CLI and a web interface.
The web app supports persistent chats, streamed replies, model-supported media
attachments, a confined coding workspace, server monitoring, and model benchmarks.
The same server can also run a Telegram bot and serve native clients.

- [Install and run the app](#install-and-run-on-linux) or [enable web startup with systemd](#enable-web-startup-with-systemd).
- [Open the computer dashboard](#live-computer-dashboard) or [compare models](#integrated-gpu-activity-and-cpugpu-benchmarks).
- [Configure the Telegram bot](TELEGRAM.md), [install the Android client](android/README.md), or [install the PocketBook client](pocketbook/README.md).

## Install and run on Linux

On Debian or Ubuntu, install Git and Python virtual-environment support, then
clone the project and install its Python dependencies.

```bash
sudo apt install git python3-venv
mkdir -p ~/ai
cd ~/ai
git clone https://github.com/AndresArndor/ollama-tools-demo.git
cd ollama-tools-demo
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Install Ollama if needed. If the installation provides an `ollama.service`
unit, start it and enable it at boot with `sudo systemctl enable --now ollama`.
For a foreground Ollama instance, run `ollama serve` in a separate terminal.
Use one instance for the default port. [Ollama Linux installation guide](https://docs.ollama.com/linux)

Choose an installed model from `ollama list` or download one. The commands
below use `qwen3.5:0.8b` as an example.

```bash
ollama pull qwen3.5:0.8b
OLLAMA_MODEL=qwen3.5:0.8b .venv/bin/python web_app.py
```

Open `http://127.0.0.1:8080`. For access from another device, see the
[LAN binding and authentication instructions](#local-network-web-ui).
To try the CLI from the same checkout, run
`.venv/bin/python main.py --model qwen3.5:0.8b "What is today's date?"`.

### Enable web startup with systemd

After confirming the foreground web app works, Ctrl+C that foreground process
when it is idle. Leave Ollama running. Create the unit directory with
`mkdir -p ~/.config/systemd/user` and save the following unit as
`~/.config/systemd/user/ollama-chat.service`. Adjust the checkout path and model
if you used different values above.

```ini
[Unit]
Description=Ollama Chat web app

[Service]
Type=simple
WorkingDirectory=%h/ai/ollama-tools-demo
Environment=OLLAMA_MODEL=qwen3.5:0.8b
ExecStart=%h/ai/ollama-tools-demo/.venv/bin/python web_app.py --host 127.0.0.1 --port 8080
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now ollama-chat.service
systemctl --user status ollama-chat.service
curl -fsS http://127.0.0.1:8080/health
```

The user service starts when your user session starts. To run it at boot and
keep it running after logout, enable lingering with
`sudo loginctl enable-linger "$USER"`. Check service logs with
`journalctl --user -u ollama-chat.service -e`.
For LAN access, change `--host` to `0.0.0.0`. To enable authentication for
the service, add `EnvironmentFile=%h/.config/ollama-chat.env` under `[Service]`.
Create that file with owner-only permissions (`chmod 600 ~/.config/ollama-chat.env`)
and set `OLLAMA_WEB_TOKEN` there. After editing the unit, wait until all chats
and benchmarks are idle, then run `systemctl --user daemon-reload` and
`systemctl --user restart ollama-chat.service`.

### CLI settings

`OLLAMA_URL`, `OLLAMA_MODEL`, and `OLLAMA_HISTORY_FILE` can override defaults. Ollama's response timeout defaults to 600 seconds (10 minutes) per model call and can be changed with `--timeout SECONDS`. Use `--help` for context, logging, temperature, and tool-loop controls.

Thinking and answer text are streamed to the terminal as Ollama generates them.
Thinking defaults to Auto (off for weather, on otherwise); pass `--think` or
`--no-think` to override it. Keeping the default
`--keep-alive 15m` avoids reloading the model between nearby invocations.

#### Amazfit Bip generation alerts

The web service can send a short Bluetooth alert after saving a successful web
or Telegram reply, or once an LLM Dialogue finishes. Ubuntu must be paired with
the original Bip in BlueZ, the watch must already have accepted the Huami key,
and it must be within Bluetooth reach. The system Python uses the
Ubuntu packages `python3-dbus`, `python3-gi`, and `python3-cryptography`.

Enable alerts in the user service with these settings, using your watch address
and the path to its owner-readable 16-byte pairing key:

```ini
[Service]
Environment=OLLAMA_BIP_ADDRESS=AA:BB:CC:DD:EE:FF
Environment=OLLAMA_BIP_KEY_FILE=%h/.config/ollama-bip-test/auth.key
```

Bluetooth delivery runs in the background and attempts a brief reconnect if the
watch is disconnected. Alerts may fail if the watch cannot be reached. Generation
alerts contain only completion status.

With the same Bip configuration, the regular web chat and CLI expose watch tools.
Ask to measure your pulse or to set a one-time watch alarm in a given number of
minutes or at the next occurrence of a local clock time. The alarm uses the laptop's local time and replaces the first watch
alarm slot. Keep the watch clock in sync with the laptop. The watch must be
connected. The tools attempt a brief reconnect when needed. A pulse
measurement can take up to 45 seconds.

Ask to update the Bip weather and show the full report. The tool uses one
forecast for the watch's Weather screen and the chat reply. Specify a city or
use the app's usual weather location. The default is three forecast days,
including today. Chat still gets the report if Bluetooth delivery fails.

## Cameras and smart watches

Open **More → Cameras** in the chat sidebar to add a local ONVIF or RTSP camera. Enter
its private IPv4 address, port and camera credentials. ONVIF discovers the media
stream automatically; RTSP accepts the configured stream path. Use the snapshot
button to check the connection and camera placement. The monitoring toggle on
each camera card starts or pauses automatic monitoring. Choose an installed vision
model and a prompt for analysis. **Saved prompts** manages
named reusable prompts. Load a saved prompt into a camera, edit its copy, or save
the camera text as a new prompt. Editing a saved prompt affects future selections;
existing cameras keep their configured text. Add up to sixteen named analysis
rules per camera, each with its own prompt, enabled switch, trigger, interval,
cooldown and output token limit (128–2048, default 256). The model receives the
chosen budget and an instruction to finish within it. Notification conditions
are configured separately from the description prompt. Combine up to eight
presence, absence, or change conditions with AND or OR, or choose to notify
after every successful analysis. For condition rules, one image-grounded model
call returns a state and short evidence for each target; the application evaluates
the operators and combination without a second text-only classification call. Unknown evidence
does not satisfy a condition. Change conditions compare observations with the
previous successful monitoring event for the same rule; the first observation
establishes a baseline, and manual tests do not alter it. Existing rules can
continue to use the notification instructions in their prompt. The camera's
model, motion zones, motion sensitivity and notification destinations are shared
by its rules. Sensitivity checks overlapping local image areas within each zone,
or across the full frame when no zones are set. It compensates broad local
brightness changes and can ignore a changing timestamp at the top left. A motion
trigger needs a compact high-contrast changed region in two consecutive samples,
with that region staying nearby or moving naturally between samples. Frame-wide
exposure shifts are normalized before differencing. Event details
include a small heatmap, detector measurements, and up to twelve recent compact
color samples with their motion scores. Confirmed events are analyzed using both
the full frame and an enlarged crop around the changed region. Samples are stored only for
confirmed motion events and load on demand. Existing single-prompt cameras appear as one rule. Select a
rule to test manually; tests save an event without sending notifications.
Periodic and motion rules capture independently of inference. Coincident rules
can share a snapshot and enter the FIFO analysis queue, and the capture worker
continues sampling while Ollama analyzes queued frames. A rule coalesces repeat
automatic triggers while its earlier analysis is pending; the queue holds at most
64 outstanding jobs. Motion zones use image percentages, and the per-rule
cooldown limits repeat analyses. Motion rules can optionally record a
5-, 15-, or 60-second MP4 clip alongside the image analysis (default 15 seconds).
Enable Record audio to include AAC audio if the camera provides an audio stream.
Coincident rules with the same recording duration and audio setting share a clip;
recordings are held in memory and saved with the event only when its notification
conditions match. Clips are encoded as H.264 at up to 1280×720, with up to four
recordings running concurrently. A failed recording still allows the photo alert. Play saved
videos from the camera event history, or switch between photo and video in the
event viewer. Periodic and manual triggers do not record clips. Motion sampling can miss short visits, and
recognition depends on the selected model. For legacy prompt-based rules, a
negative notification decision is checked against the generated description. Camera analysis uses the CPU-first
[processor scheduler](#cpu-and-gpu-selection). Chat requests can join the server
queue during camera analysis. The last 100 events per camera include the
rule name, thumbnail, full photograph, saved motion video (when available), result and delivery status. Use Select in
the event history to delete selected events or clear the saved history. New
monitoring events can continue to appear after history is cleared.

## Notifications

Open **More → Settings → Notifications** in the sidebar or mobile history drawer.

- **Sound** plays a chime after a successful chat reply. It starts on. The switch
  is saved separately in each browser or Android WebView. **Test sound** works
  even when muted and leaves the switch unchanged.
- **Camera alerts** lists saved cameras. Expand a camera, choose any combination
  of Telegram contacts, watches and pagers, then select **Save recipients**.
  You can also open that camera’s list from **Manage notifications** in its editor.
  Save a new camera before choosing recipients. Pager changes require localhost.
- **Edit notification rules** opens the camera’s analysis rules, including
  conditions and cooldowns. Save rule changes and recipient changes separately.
  Back preserves drafts while moving between the two editors.
- **Telegram** shows bot availability and the eligible contact count. Use
  **Configure Telegram bot** or **More → Telegram bot** to manage bot access.

**More → Settings → Notifications → Smart watches** manages saved Bluetooth watches, their pairing key file paths,
the default watch for chat tools, and reply completion alerts. Existing Bip service
settings are imported on first use. The original Amazfit Bip is the supported watch
adapter. The notification dispatcher supports explicitly selected Telegram private-chat
recipients, saved watches and POCSAG pagers. For a public-access bot, **Camera alerts**
lists users who have contacted it. For restricted access, it lists allowed users.
Blocked users are excluded.
Recipients must be selected individually for each camera. Telegram sends a photo
and caption, or a photo-and-video album for a recorded event. The Bip sends short text.
Camera, watch and pager settings and camera history are stored locally in
`.telegram/devices.sqlite3` (override with `OLLAMA_DEVICE_DB`). The camera password
and stream credentials are kept out of settings responses. Device management follows the app’s configured access-token policy, including on
LAN clients and the Android app. Camera connections keep Tuya pairing intact.

**More → Settings → Notifications → Pagers (POCSAG)** connects one Pi-Star transmitter to multiple
alphanumeric receivers. Manage pagers on localhost. Each camera can alert several
pagers with its public name. Each receiver can send a short completion alert
or the first part of the generated reply. Reply text is opt-in and broadcast
publicly, including replies to Telegram users.
Read [Set up local POCSAG paging](POCSAG.md) before enabling radio transmissions.

## Persistent chats

Start an interactive chat (a timestamped ID is created automatically):

```bash
python3 main.py --chat
```

Start or resume a named chat, optionally with its first message:

```bash
python3 main.py --chat research "Continue our comparison"
python3 main.py --chat research
python3 main.py --list-chats
```

Chats are stored as separate JSON files in `chats/` (override with
`OLLAMA_CHAT_DIR`). Each turn stores its complete Ollama transcript—including tool
calls and the exact bounded tool results used—along with model, timing, generated
and prompt token counts, generation speed, tool trace, and stop reason. Recent whole turns are automatically
loaded up to the context budget. Private model thinking is displayed live and,
by default, is not reinserted into later prompts. The web UI can opt in through
**Generation settings → Include previous thinking**. `/info` shows the active
chat and `/exit` ends it.
The interactive prompt supports Left/Right cursor movement, Home/End,
Backspace/Delete, and Up/Down navigation through commands entered during the
current process. Input history stays in memory and is not written to a separate
readline history file.
The same cursor navigation and editing support is enabled for the ordinary
`Инструкция для модели:` prompt when `--chat` is not used.

`--no-log` prevents CLI chat turns from being persisted. Successful web chat turns
are saved regardless of their contents.

When unsummarized history exceeds 20,000 characters, chat mode automatically
creates a rolling JSON summary with thinking disabled and temperature zero. It
keeps the newest four turns verbatim and never deletes or rewrites original turns
or tool results. Exact tool provenance is extracted deterministically into a
source ledger rather than entrusted to the summarizer. Use `--summary-model NAME`
or `OLLAMA_SUMMARY_MODEL` to select a smaller model; use `--no-auto-compact` to
disable this behavior. Invalid model output is rejected and raw context remains in use.
Resuming a named chat uses the model stored in that chat unless `--model` is
explicitly supplied. CLI empty/failed model turns are not saved or compacted; the web UI retains
interrupted attempts separately from successful prompt context. Factual
lookup wording such as “find the founding date” routes through Wikipedia even when
the tool is not named explicitly. `--max-output-tokens` bounds each generation.

The post-answer footer reports the active model, first-call input tokens,
cumulative input tokens across all tool rounds, generated tokens, and the exact number of injected context
messages/characters. Ollama's input-token count includes the system prompt, tool
schemas, current request, and chat history, so it is deliberately not labeled as
history-only tokens. Per-call token counts are retained in the chat JSON metadata.

Arithmetic expressions and calculation wording automatically require the
`calculator` tool, even if the user does not name it. Date-like numeric strings
are excluded from this routing rule to avoid unnecessary calculator calls.

CLI requests are logged regardless of their contents unless `--no-log` is passed.
Existing `history.log` data is not automatically deleted.

## Exhaustive diagnostic log

Every new user turn creates an independent JSON Lines trace in `debug_traces/`.
`debug.log` points to the latest trace; older traces remain available, including
failed and cancelled attempts. An existing legacy `debug.log` is archived before
the pointer is installed. It records the complete request transcript and tool schemas, private
model thinking and raw Ollama stream chunks, full unbounded tool outputs before
they are shortened for model context, protocol decisions, response headers and
error bodies, runtime/memory state, and `journalctl` output for the Ollama service.
Set `OLLAMA_DEBUG_LOG` to use another path.

Diagnostic logging is independent of `--no-log`: it exists for debugging and can contain passwords, health information, complete
file contents returned by tools, and private model reasoning. Do not share it
without reviewing it first. Each request retains its own trace. Raw stream
chunks are written in short batches, and other events flush pending records.
Terminal events flush immediately so failures remain available. Traces are not automatically
expired; remove old files when they are no longer needed. The web UI shows the
trace filename with failed attempts that reached generation. Repetition failures
also record whether thinking or answer text looped.

## Reliability behavior

- Ollama calls have connect/read timeouts and response validation.
- Tool arguments are type-checked; tool failures become structured results.
- Identical calls are cached/rejected and repeated no-progress rounds stop early.
- Wikipedia search requires explicit selection when entity identity is uncertain. Pagination uses explicit offsets.
- Filesystem tools cannot escape the project, exclude sensitive names, and bound results.
- Calculator expression size, type, depth, exponent, and result size are bounded.
- Weather forecasts use Open-Meteo as the primary worldwide source and MET Norway as an
  independent fallback. Places can be resolved by name or exact coordinates; when no place is
  supplied, IP geolocation is attempted and clearly labeled approximate. Longer forecasts sample
  hourly points to remain inside the tool-result context limit while retaining daily summaries.

The optional `weather_location.json` supplies an exact local default when a weather request omits
its location; this is preferred over approximate IP geolocation. Change or remove that file for a
different installation. Alternatively set `OLLAMA_WEATHER_DEFAULT_LOCATION` or point
`OLLAMA_WEATHER_LOCATION_FILE` at another JSON file containing `name`, `latitude`, and `longitude`.

## Local-network web UI

Apache and Nginx are not required for a small trusted home/office LAN. The web
entry point uses Waitress and provides optional token-protected access, streamed thinking
and answers, tool output, model selection, chat history, new chats, and confirmed
chat deletion.

For vision or audio models, open **Media** to the right of **Generation settings**
to attach files, add an image link or compare faces. Available actions depend on
the model and server configuration. **Record audio** sits beside **Thinking** on
mobile and inside **Media** on desktop. Closing **Media** keeps attachment previews
and active recording controls visible.

**Generation settings** includes a temperature slider from 0 to 2, plus controls
for maximum output tokens, tool iterations, inference timeout, and model keep-alive.
**Include previous thinking** is off by default. When enabled, recent completed
turns from the same model replay Ollama's saved `thinking` field with their
assistant message, within the existing context budget. Failed or incomplete
turns and turns from another model remain excluded. Raw context mode omits thinking.
It has separate **Enable router** and **Disable tools** controls.
Disable tools sends the message without model tools and takes precedence over
routing and Coding workspace. The selection is saved with the chat and each
attempt. The message API accepts the boolean `tools_disabled`.

**Raw context** checks and locks **Disable tools**. Clearing Raw context also
clears Disable tools. In Raw context mode, Ollama receives the visible conversation turns and current
message or attachments without app-added instructions, summary memory, tool
schemas or tool results. Slash-prefixed text goes to the model as a message.
Ollama still uses the selected model's chat template. The message API accepts
the boolean `raw_mode`.

After [installing the project](#install-and-run-on-linux), make sure Ollama is
running, then bind the site to all LAN interfaces:

```bash
.venv/bin/python web_app.py --host 0.0.0.0 --port 8080
```

Authentication is disabled by default for simpler local development. On another device, open
`http://LAPTOP_IP:8080` and use the GUI. Find the laptop's IP
with `hostname -I`. If a firewall blocks access, allow TCP port 8080 only from
your local subnet; the exact firewall command depends on the firewall in use.
To opt back into authentication, pass `--token VALUE` or set `OLLAMA_WEB_TOKEN`.
Tokens are transmitted in a Unicode-safe encoded request header, so custom tokens may contain
non-Latin characters; surrounding whitespace is removed by the GUI.

This is plain HTTP and is appropriate only on a network you trust. Do not expose
port 8080 through the router to the public internet. With authentication disabled,
any device that can reach the port can read chats and invoke enabled tools. For untrusted Wi-Fi, remote access, TLS,
or a public hostname, use a VPN such as Tailscale or place this service behind a
properly configured HTTPS reverse proxy; that is when Nginx or Apache becomes
useful. Deleting a chat from the GUI permanently removes its JSON file after a
confirmation dialog.

Use `GET /health` to check whether the web app can reach the configured
Ollama API. It returns JSON with separate `web` and `ollama` statuses and
responds with HTTP 200 when both are healthy or 503 when the Ollama probe
fails. The probe calls Ollama's version endpoint without loading a model or
running inference. If app authentication is enabled, send the usual API token.

## Change the model in an existing chat

**Generation settings → Unload all models** releases the models currently
resident in Ollama. The app blocks this operation during chat or Telegram
generation, title generation, model preload, and benchmarks. Models can load
again on the next request.

Use the model selector beneath the chat name, including on mobile with history
closed. Selecting an installed model saves it immediately for that chat; the
next message or Retry uses it. The chat ID, title and original turns stay intact,
and earlier replies retain their recorded model. Changing the selection does
not run inference or load the new model; memory and image/tool capability checks
still apply when sending. Wait for the viewed chat's generation to finish before
changing its model. The authenticated API is `PATCH /api/chats/<id>/model` with
`{"model": "qwen3:8b"}`.

## LLM Dialogue

Open **LLM Dialogue** from the chat sidebar. Choose an installed model for each
speaker, give them a shared situation and optional private instructions, then
choose who starts or select Random. Both speakers can use the same model.
Only the shared situation, the current speaker's instructions, and visible
conversation turns are sent to the speaker. Dialogue runs with tools disabled.

Each reply counts as one turn. The transcript is saved in chat history. **Stop**
ends the run and keeps any partial reply. **Exit to chats** stops the run and
returns to the previous regular chat. Refreshing an active dialogue reconnects
to the same run. Dialogue shares the app's model access with chats, Telegram,
and benchmarks, so wait for other model activity to finish before starting.

## Remote Agent over SSH

Remote Agent is disabled by default. See the [remote host and key setup guide](remote_host/README.md)
before enabling it. It requires authenticated localhost web access, a dedicated SSH key and a
separate Linux sandbox host. The model receives no local tools in this mode.

Under **Generation settings**, select **Remote Agent**, then **Test connection**.
Submit a self-contained text task and confirm the host and limits. Each approval allows
arbitrary shell scripts and deletion throughout the shared remote workspace. The model can
inspect output, stop a command, fix problems and rerun checks. **Stop Agent** cancels the
task. Closing the page only detaches the browser. Retry needs new approval and may repeat
side effects. A fresh pre-task snapshot is created on each run. Test the connection to list
the last five snapshots and explicitly restore one if needed.

Remote runs bypass exhaustive diagnostic logging. Live terminal output and reasoning are
held for authenticated local replay. Saved chats contain the request, assistant answer
(including partial answers), host alias and execution metadata. Answers can quote sensitive
files and remain visible to ordinary chat readers. Keep secrets out of the workspace and
chat. Only the current task is sent to the model in this mode.

## Confined coding workspace

Enable **Coding workspace** in **Generation settings** before sending a coding
request. This mode exposes `workspace_files` and `page_check`: normal project-wide read/list,
weather, Wikipedia and other tools are unavailable for that request. The mode is
saved with each attempt and chat; Retry uses the original attempt's mode, while
CPU/GPU can still be changed. Switching the checkbox affects the next new request.
No models are downloaded automatically. Start with your installed tool-capable
`qwen3:8b`, CPU, and a small task.

The permitted root is the fixed `coding_workspace/` directory inside this project,
created on first use. Tool paths are relative to it; for example
`experiment_01/solution.py`, not an absolute path. Subdirectories are created as
needed by create. The model cannot select a different root.

- `list`: list a directory (`path="."` for the root), following `next_offset`.
- `read`: return exact text, a numbered preview, current SHA-256 and character
  pagination (`offset`, `limit`, `next_offset`). Maximum page: 4,000 characters.
- `create`: save a complete new UTF-8 file; existing entries are never overwritten.
- `edit`: require the current `expected_sha256` plus `old_text` occurring exactly
  once and `new_text`. Include surrounding text if the match is ambiguous.
- `history`: list prior versions of a path; supply a returned `revision` to read
  that snapshot. Restore by reading the current file and editing with its current
  hash. Old snapshots are not the current version.

Edits save a recoverable original under `coding_workspace/.history/` before
atomic replacement. The tool reserves that directory; use history to inspect it.
Successful writes return their hash and a bounded diff, displayed live and in
saved tool history. Creates refuse overwrite and repeated edits with an obsolete
hash fail, so retrying never blindly reapplies the same mutation. Already completed
file changes remain after Stop, failed inference, Retry or deleting a chat. Chat
deletion does not delete workspace files or revisions. Inspect current files
before continuing; these operations do not provide a transactional rollback of a
whole coding task. Validation failures leave target files unchanged; an I/O error
can require reading the file to establish whether publication completed.

Limits: 128 KiB per file, 16 MiB total storage, 512 files and 512 directories,
including revision history. Parent-directory quota checks are conservative.
Workspace tools accept UTF-8 text without NUL bytes. Absolute paths, `..`, symbolic
links, hard-linked files, special files, `.git`, internal history and temporary
paths are rejected. On Linux, paths are walked using directory descriptors and
`O_NOFOLLOW`; writes use the same parent descriptor and atomic publication.
Application operations are serialized across threads and processes with a
workspace directory lock. This confines model-requested file operations; it is
not a security boundary against another process with the same OS permissions.

Coding requests use native structured tool calls instead of the short routing
completion, allow 12 rounds by default (ordinary chat keeps 4), and reread files
without the ordinary identical-call cache. Models lacking tool support are
rejected. No shell, dependency installation or general test runner is supplied.
Only static-site JavaScript can execute in the isolated browser checker described
below. Other generated programs are not executed. A generated answer alone is
not evidence that code passes tests.

If a coding response ends with thinking only, no completed workspace operation,
or an unresolved failed write, the app makes at most one focused recovery within
the existing round allowance. It keeps the original tools, request, images and
confirmed tool results, requests Thinking Off for the recovery, and does not
resend returned thinking. Actual thinking remains visible and saved. Models may
still ignore Thinking Off; normal loop and context protections continue to apply.
The recovery asks the model to inspect current files and avoid repeating completed
writes. Coding attempts never use the generic tool-free final-answer fallback.

An attempt with no completed workspace operation, an unresolved failed write, an
empty final response or an exhausted tool allowance is saved as incomplete with
Retry, even if a model claims it succeeded. Confirmed writes remain saved. Metrics
record actual files changed and distinguish inspected workspaces from changed
files; this verifies filesystem activity, not whether the generated program is
correct or the whole user request was fulfilled. Read-only workspace work can
complete without a write. A reply asking for essential details without performing
any workspace operation is retained as an incomplete coding attempt.

CLI example:

```bash
.venv/bin/python main.py --coding --model qwen3:8b --context-tokens 4096 \
  "Create experiment_01/solution.py containing a function that reverses a string."
```

Use `--coding --chat NAME` for a persistent CLI coding conversation. Use
`--max-tool-iterations N` to override the round allowance. Web API requests accept
`"coding_mode": true`. Existing accepted attempts retain their original tool mode.
All normal chat persistence and diagnostic logging policies still apply, including
full tool arguments/results in diagnostic traces.

## CPU and GPU selection

**Run on → Auto (CPU first)** is the default for web messages and retries.
Explicit CPU and GPU selections pin a request to that processor. An explicit GPU
request can run alone even with automatic parallel processing off. Auto preloads
use CPU. The camera uses Auto. Telegram has its own Run on setting and preserves
existing selections. The CLI still defaults to CPU and supports `--device gpu`.
The scheduler coordinates the web service and its workers. Separate CLI or
Ollama clients operate independently.

Under **More → Settings → Processor mode**, select candidate GPU models and
enable **GPU parallel processing**. Both the switch and model selections start
off. **Also while a display is on** defaults to off. By default, automatic GPU
work starts only when Linux DRM reports that all connected host displays,
including external monitors, are off. An unknown display state blocks new
parallel jobs. Turn the switch on to allow parallel work regardless of display
state. Changes affect pending and future requests. Running jobs keep their
assigned device.

The model list ranks installed models by verified GPU text tokens per second
from saved speed tests. Untested models appear last. A checkbox alone does
not qualify a model. Use **Test parallel performance** to test the exact
CPU model, GPU model and text/vision workloads. Each new model digest or
Ollama version needs a fresh passing result. Other workloads wait for CPU.
A GPU model must be selected and fit the combined RAM estimate. Integrated
graphics shares host memory. The app verifies GPU placement before sending
an automatic GPU prompt. If verification fails, the job waits for CPU.

Web, Telegram and camera workers share one CPU position and one GPU position.
Oldest eligible work goes first. A GPU job can pass earlier CPU-only work.
Requests for the same underlying model wait. One chat keeps a single active
or queued request. Refresh or navigate away and return to resume the same
stream. **Stop** cancels queued web work. Server restarts interrupt pending
web requests. Automatic titles run only when capacity is idle. Dialogue,
model management and benchmarks still require exclusive access.

The authenticated `GET` and `PUT /api/settings/processor` endpoints read and
replace server-wide settings in the device database. `GET /api/inference/availability`
includes the live processor assignments and wait times. Its `available` flag
means fully idle. Web clients submit normally and follow numbered status
events `processor_queued`, `processor_loading` and `processor_assigned`.

### Parallel processing benchmark

**Computer load → Benchmarks → Parallel processing** compares sequential
CPU execution against a CPU job followed by a GPU job starting when the
first CPU token arrives. Text uses a repeatable raw prompt. Vision uses two
bundled images, never a live camera or Telegram account. The three paired
trials alternate order, starting with a cold second model and then two
warmed runs. Each uses a 4,096-token context and up to 96 generated tokens.
The app verifies placement, records token overlap, load and response times,
memory, swap counters and temperatures, and unloads both test models afterward.
Keep other Ollama clients idle. Results describe the tested workloads only.

To qualify, each pair needs matching token counts, overlapping token streams,
no suspend interruption, at most 10% extra CPU completion time and shorter
combined wall time. The report shows median paired differences. A failed or
inconclusive measurement keeps the pair queued. Reports are saved alongside
the existing speed and quality results and are available via the same status,
cancellation and download controls.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## Context budgeting and weather comparisons

Every model call explicitly requests a 16,384-token context window. Override it
with `--context-tokens N` in the CLI or `context_tokens` in the web message API.
The input and reserved output must fit together. The guard estimates tokens from
model-visible text, with separate ASCII and Cyrillic ratios, structural overhead,
and 25% headroom. It does not equate UTF-8 bytes with tokens. This remains an
estimate rather than the model's exact tokenizer count. Estimated budgets and
Ollama's actual prompt counts are retained in diagnostics for comparison.

Resolved candidate snippets are removed from the request copy once selected
source content is present. If a request still exceeds its estimated budget, the
guard removes older thinking text and progressively shortens tool text. Source
titles, URLs, user messages, tool schemas, and tool-call IDs are preserved.
Shortened article chunks expose the correct next offset so omitted text can be
retrieved later. Every compaction is logged, and full originals stay in diagnostics
and the stored transcript. Requests that still cannot fit fail before being sent;
user messages and conversation turns are not silently discarded. Increasing context may increase memory use and prompt latency.

Weather results supplied to the model use compact daily summaries, retaining
units, location, forecast timezone, and source. Tomorrow is resolved separately
from each forecast's local date. Explicit hourly requests retain hourly data.
Full raw tool results, including recovered provider failures, remain in the
diagnostic log. Approximate-location caveats appear only for approximate locations.

For explicit comparisons of multiple places tomorrow, complete daily results can
produce a deterministic table and a recommendation explaining warmth, wind, and
precipitation tradeoffs. This avoids a second model generation changing units or
omitting a location. Missing requested dates or required measurements trigger one retry with a corrected
forecast horizon. If recovery fails, a deterministic partial result explains the
missing evidence and the turn is not saved as successful. Tomorrow requires at
least two forecast days because the provider includes today; the app corrects
short horizons before fetching. This guard covers this specific comparison shape;
it is not a general factual validator for all generated answers. Turn metadata
separates completion, evidence sufficiency, answer validation, and success.
No-progress and tool-limit outcomes are unsuccessful. If a transport failure
coincides with an out-of-memory event in the Ollama service log, the error names
the memory failure and links the retained trace.

## Weather comparison detail and latency

Comparisons include feels-like temperature and maximum gusts when supplied by the
provider. Missing optional measurements are labeled unavailable. The probability
column is explicitly the maximum precipitation probability; recommendations state
that warmth and lighter wind are preferences for walking or ordinary outdoor
activities, rather than a universal comfort score.

Thinking defaults to Auto: it is disabled for weather requests and enabled for
other requests. Use `--think` or `--no-think` to override this in the CLI, or choose
Auto/On/Off in the web composer. API clients may omit `think` for Auto.

Direct current-weather questions that list multiple places, such as “Weather in
Paris (France) and Berlin (Germany)?”, use the same forecast path with either
router setting. Use parentheses for location qualifiers. The app looks up each
name and renders the returned current conditions and observation time in a table.
An unresolved location gets its own row and the turn is marked partial.
Coordinates proposed by the model must match a pair in the user request,
otherwise the weather tool receives the place name for geocoding.

Independent weather calls are fetched concurrently with up
to three workers. Identical calls are fetched only once, and results are added to
the conversation in the original call order. Non-weather tools retain their
existing execution order. Cancellation stops waiting and prevents saving the
turn; network requests already running finish under their existing timeouts.

Successful named-location resolution is cached in memory for 24 hours and
forecasts for five minutes, with at most 128 entries in each cache. Forecast cache
keys include provider, coordinates, forecast horizon, and units. Cached forecasts
retain their original retrieval timestamp and are identified in the comparison.
Forecasts from a previous local date are not reused across midnight. Caches reset
on process restart. Qualified place names skip the configured local-country bias.

Chat metadata includes `phase_timings` for model loading, prompt processing,
generation, total model wall time, and tool wall time. Each weather trace also
records geocoding and forecast-fetch durations. Parallel tool durations overlap;
they should not be added to estimate elapsed time.
When Ollama reports `prompt_eval_cached_count`, live status shows the exact
number and share of prompt tokens read from its KV cache. Older Ollama responses
fall back to a timing-based estimate and label it as inferred.

The existing Nominatim fallback serializes requests and limits their start rate
to one per second within the server process, with cached resolution and
OpenStreetMap attribution. Its endpoint is configurable through
`OLLAMA_NOMINATIM_URL`. The public endpoint's restrictions are described in the
[Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/).


Wikipedia lookups start with a summary even if the model initially requests full
text. After a summary has been retrieved for that entity, the model may request
full text if needed. Explicit user requests for a full article or nonzero page
offsets are honored immediately. This keeps routine overview requests small while
preserving access to detailed source material.

## Context meter and expansion

When idle, the composer displays used context in red and remaining capacity in
green, with token counts. Saved-conversation usage is estimated. While generating,
this display is replaced by a schematic dark-green Chevrolet Niva driving past
Ararat; token numbers are hidden. Context measurements continue internally and
return to the red/green display after completion, cancellation, or failure. The
`≈` marker distinguishes estimates from Ollama's exact prompt-plus-generation
counts. This measures context occupancy, not cumulative billing or answer progress.
The animated scene becomes static when the OS requests reduced motion.

If a web request still cannot fit after compaction, or a generation stops because
its context window is full, the worker waits for a choice. The dialog shows token
usage, reserved output when applicable, and host RAM used/available/total from
Linux `/proc/meminfo`. Choose ×2, ×1.5, or cancel. The choice retries the current
model call with the same transcript; tool calls already executed are retained.
If text from that call had streamed, it is replaced when the call restarts.
The increased context limit applies to the rest of the current turn. Auto sizes
the next request from its contents. A larger context may fail if the model or machine cannot support it;
that failure is reported and retained in diagnostics.

An output-token cap is separate from a full context and does not open this dialog.
Stopping generation also cancels a pending decision. Closing the stream leaves
the worker running; reopening the chat reconnects to its replayable stream.
CLI requests retain their existing actionable context-budget errors.

## Compare faces locally

**Compare faces** opens a two-photo dialog when the optional OpenCV environment
and both model files are installed. Each JPEG, PNG or WebP must be at most
16 MiB and contain one detectable face. The dialog shows **Unlikely match**
below 0.212, **Inconclusive** from 0.212 up to 0.363, and **Possible match**
at 0.363 or higher. These cutoffs are the lowest and highest cosine thresholds
in the [OpenCV SFace benchmark table](https://legacy-docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html),
and the raw similarity appears below the label. Photos and scores stay out of
chat history, and the comparison runs without Ollama.

The web service defaults to `~/venvs/face-match/bin/python` with
`opencv-python-headless` installed and `~/.local/share/opencv-face-match/` with
`face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx`.
Set `OLLAMA_FACE_PYTHON` and `OLLAMA_FACE_MODELS` on the web service to use
different paths. The authenticated endpoint is `POST /api/images/compare-faces`.

## Images and vision models

Choose an installed vision model (the existing `qwen3.5:0.8b` supports vision),
then use **Attach images**, drop files onto the page, or paste a direct image URL
into an empty message field. **Image link** also accepts direct URLs while you
compose a caption. Pasted clipboard images are supported too. Previews have a
remove button. You can send images without a caption; the app asks the model to
describe them. Click a sent image to view its full normalized version.

Upload limits are four JPEG/PNG/WebP images per message, 32 MiB per input image,
and 64 megapixels per image. Images are oriented using EXIF, resized to a maximum
edge of 1,536 pixels, and encoded as JPEG. Transparency becomes white. Animated
images, GIF, SVG, HEIC, malformed/truncated files and empty images are rejected.
These models analyze images and return text; this feature does not generate or
edit image files.

Online links are downloaded by the server; browser CORS permissions are not
required. Use a direct image URL, not a webpage containing the image. Every
redirect is checked, connections are pinned to a resolved public IP, HTTPS
certificates are verified, and embedded credentials and private/local addresses
are rejected. Downloads have size and timeout limits. Sites requiring login or
blocking downloads may require downloading the file yourself and uploading it.
The app shows errors inline and retains valid attachments and the caption after
failed sends or cancellation. Navigating to another chat clears unsent images.

The selected model's capabilities are checked with Ollama. Text-only models cannot
process current or historical images; choose a vision model or start a new text
chat. Tool and thinking fields are omitted for models that do not support them.
Direct image questions omit unrelated function tools; explicitly request tools
such as Wikipedia or the calculator when needed.

Accepted web requests save the normalized image bytes in the user message and small
thumbnails in attachment metadata. Images remain available after reload and for
follow-up questions within the loaded history, even if an online source changes.
Full saved images use the same API authentication as chats. Deleting a chat
removes its embedded images. Context estimates reserve visual tokens by image
resolution; base64 bytes are never counted as prose. Actual image-token cost
varies by model; Ollama's reported input count replaces the estimate at call end.

CLI usage:

```bash
.venv/bin/python main.py --model qwen3.5:0.8b --no-think \
  --image ./photo.jpg "Describe this image."
# Repeat --image for multiple images. With --chat, images attach to the first turn.
```

The web API accepts `POST /api/images` with either `{ "url": "https://..." }` or
`{ "name": "photo.png", "data": "BASE64_OR_DATA_URL" }`. It returns a validated
image object. Include its `data`, `name`, and optional `source_url` in the `images`
array of a chat message. Direct image objects/URLs are also validated when sent
to the message endpoint. The total HTTP request limit is 48 MiB, so use individual
preparation requests before sending several large files.

Protocol references: [Ollama vision](https://docs.ollama.com/capabilities/vision)
and [Ollama chat API](https://docs.ollama.com/api/chat).

The normal chat prompt tells models to inspect relevant attachments directly and
label uncertain interpretations. When the prompt includes media, only tools
selected by the router or explicitly requested by name are offered to the answer
model. Coding workspace uses its own tool set.

### Audio and video attachments

The web composer shows **Attach audio** when Ollama reports `audio` for the
selected model. The browser decodes supported audio files and sends mono 16 kHz
PCM WAV. Clips are limited to 30 seconds each.

**Record audio** uses the microphone on the device running the browser. Tap
once to record and again to stop, or wait for the 30-second limit. Preview the
clip in the composer and send it when ready. The browser needs microphone
permission and a secure context. On the server PC you can use localhost. In a
phone browser, use a trusted HTTPS address for the PC. For plain HTTP over the
LAN or the Android WebView app, record a clip on the device and use
**Media → Attach audio**.

**Attach video** appears for models with `vision`. The browser samples four
evenly spaced frames from a clip of up to 60 seconds and sends them in order
as images. The soundtrack is omitted. Video uses all four attachment slots.
Both file pickers accept files up to 32 MiB that the browser can decode.

## Delete selected chats

Click **Select** beside **New chat** to enter history selection mode. Check
individual chats or **Select all**, then use **Delete selected**. **Delete all**
is available in the same mode without manually selecting each chat. Both actions
show the count and ask for confirmation. **Done** exits selection mode.

Deletion removes chat JSON files, including their embedded images. The open chat
is cleared if deleted. Active generations and locked chats are skipped rather
than cancelled; the result names any skipped or failed chats so they can be
retried. Already-removed chats are handled without failing the whole operation.
Network failures refresh the list and retain selections that still exist.
Diagnostic traces are separate from chat history and are not deleted here.

The authenticated `POST /api/chats/delete` endpoint accepts an explicit `ids`
array, validates all IDs before deleting any files, and returns `deleted`,
`missing`, and `failed` lists. Delete all uses a snapshot confirmed by the user;
chats added afterward with different IDs are not included. The browser sends
large selections in batches of 500 IDs.

## Answer actions and thinking display

Assistant answers have **Copy**, **Retry**, and, when Piper is available, **Read aloud**. Copy copies only the
answer text, excluding thinking, labels, tools, metrics, and button captions. It
uses the browser clipboard API where available and a user-initiated copy fallback
for ordinary HTTP LAN access. If copying is blocked, the UI explains that manual
copying is needed. User messages and expanded thinking sections also have a
Copy action for their own text.

Read aloud uses the project-local Piper installation in `.piper/.venv` and
voices in `.piper/voices`. It plays on the device running the browser. Choose
**Auto**, **English (Lessac)**, or **Russian (Irina)** under **Generation settings**.
Auto chooses from the dominant English or Russian script in the answer. The
voice choice is saved in that browser. Fenced code and link destinations are
skipped during playback. The speech request stays within the local app.

Retry uses the original request, its saved images, and only the conversation
preceding that request, with the currently selected model and thinking setting.
It appends an alternative answer and preserves the original and later turns.
Retries of older turns exclude rolling summaries that contain that turn or later
turns. A stable source key detects stale requests. Saved images are reused rather
than downloaded again. Failed or cancelled attempts preserve existing answers and append an incomplete attempt.
Retry controls are disabled during generation or bulk deletion. A stopped request
can be retried even when it produced no answer text. Unrelated unsent drafts are
preserved while retrying saved answers.

Live thinking starts expanded. On completion, cancellation, or failure it collapses
to **Show thinking**. Click or tap to expand it to **Hide thinking**, then tap again
to collapse it. Saved turns expose their original thinking in the same
collapsed display after reload. Private thinking is excluded from later prompts
unless **Include previous thinking** is enabled in Generation settings; the
setting applies to recent completed turns from the same model, within the normal
context budget. Cancelled and failed web attempts retain partial thinking, output, the request,
and images, with an incomplete status and Retry action. They are excluded from
subsequent model context.


## Composer controls during generation

On touch-first devices, Enter inserts a new line and **Send** submits the message.
On desktop, Enter sends and Shift+Enter inserts a new line.

Send is replaced by Stop in the same position while a request runs. The Thinking
selector, context meter, and Send/Stop control share a 44px height, including on
narrow screens. The attachment thumbnails below Attach images remain clickable
during generation and open the same full-image viewer used by sent images;
removing or adding attachments remains disabled until the request ends.

## Live computer dashboard

Click the animated car, or the context meter while idle, to open a translucent
system dashboard over the conversation. The response remains visible behind it,
and generation and Stop continue working. Close it with × or Escape. On desktop,
you can also click outside the dashboard to dismiss it. Drag the title bar to
move it or drag any corner to resize it. Both dashboard views share the same
size and position while the page is open.

The dashboard polls approximately once per second only while open and the browser
tab is visible. It measures the computer running this server, even when opened
from a phone: CPU usage and per-core activity, frequency, load averages, RAM and
swap, available temperature/GPU sensors, disk space and transfer rates, network
traffic, Linux pressure metrics, and Ollama's loaded models and allocations.
Unavailable sensors are labelled accordingly; CPU and transfer rates need two
samples to warm up. RAM usage is total minus available memory. Ollama model
allocation is memory allocation, not GPU utilization.

The read-only `/api/system/metrics` endpoint follows the app's authentication
settings, disables response caching, and uses short internal caches to limit
sampling overhead. It adds no dependencies or background sampler. Monitoring
failures display stale-data status and retry without interrupting generation.
Linux metric definitions: [proc documentation](https://www.kernel.org/doc/html/latest/filesystems/proc.html).
Loaded-model information: [Ollama API](https://docs.ollama.com/api/ps).

## Refreshing during generation

Refreshing or closing a browser connection does not cancel an accepted request.
On reopening that chat, the page restores the pending request and its image
previews, replays thinking/output, and resumes following the same generation.
Stop remains available and Send stays hidden until the generation ends. Multiple
viewers can follow the same generation without consuming each other's events.
Context-expansion decisions also replay; already-resolved decisions are dismissed.

Replay buffers are held in server memory, with completed buffers expiring after
an hour when another request starts. Successful answers remain in saved history.
Restarting the server cannot resume a generation or its in-memory replay buffer.

## Browsing during generation and repetition recovery

History remains usable during generation. Opening another chat detaches only the
browser's stream reader; the server continues the request. History marks running
chats, and a banner offers a return to a background generation. Returning replays
its current output or loads its completed saved answer. Background completion
updates the history indicator without inserting output into the chat being read.

Auto Thinking is disabled for newly attached images. Explicit Thinking On is
honored, but a sustained, exactly repetitive stream is stopped early. Image
requests get one focused recovery with Thinking Off and the same images, including
when the original request already had Thinking Off. The UI explains the restart and clears the abandoned partial output.
A second loop, or a loop without thinking, reports an error and is not saved as a
successful answer. This limits runaway generation; it cannot guarantee that a
small vision model will read blurry or difficult text correctly. Legibility
instructions ask the model to mark unreadable text instead of filling gaps.


## Interrupted attempts and loop detection

Web requests and their normalized images are saved before model processing. A
cancelled or failed attempt retains partial output, thinking, an error reason,
and a Retry action after reload. In-progress records left by a server restart
are displayed as interrupted. Existing successful turns are preserved; incomplete
attempts are excluded from future prompt context.

Loop detection covers exact periodic output and, for reasoning, sustained reuse
of normalized word sequences with little new vocabulary. This catches repeated
passages with small changes in wording or punctuation. It applies even if a model
returns thinking despite Thinking Off. Detection does not impose an additional
thinking-length or time cap; existing generation/context limits still apply.
This is a conservative lexical heuristic, not a guarantee of detecting every
semantic loop. Image requests retain the single focused recovery attempt described above, even
when the original request already had Thinking Off.

## Automatic topic titles

After the first successful web answer, the chat receives a short topic title in
history and the chat heading. Its internal ID and saved filename stay stable, so
image links, retries, selection/deletion, and live generation remain intact.
The title stays unchanged during follow-up questions. Cancelled/failed attempts
do not trigger naming.

A request-based fallback is saved immediately. A short, text-only background
request can refine it using the first request and answer. It reuses the reply's
context size, device, and keep-alive after checking the loaded model. The
fallback remains when the runner is unavailable, keep-alive is zero, or naming
fails. Naming uses Thinking Off where supported, with a bounded low-thinking
request for models that require thinking and support Low. The UI refreshes
pending titles automatically.

## Live output and connection recovery

The UI displays thinking actually returned by the model, including when a model
ignores Thinking Off. Before the first token, a status line distinguishes waiting
for image processing/model output from a blank response. Growing text follows the
bottom of the conversation when already near the bottom; scrolling up pauses
that following. The background-generation banner has a dedicated layout row so
it cannot push the message area or composer outside the viewport.

Generation events carry sequential IDs. If a stream ends unexpectedly or becomes
silent for 45 seconds (normal waiting sends heartbeats), the browser reconnects
to the same generation after its last received event, up to three times. It does
not resend the request or duplicate already displayed text. Explicit server
errors and cancellation are terminal, rather than reasons to start another run.

## Context memory preflight

Before web model requests and context increases, the server estimates host RAM
from model metadata: quantized weights with a CPU expansion allowance, FP16 KV
cache (layers × KV heads × key/value width × context × 2 bytes), working space,
and a separate OS/application reserve. It credits the matching model's current
host allocation when estimating a reload. Swap is not counted as usable RAM.
The estimate is conservative and cannot guarantee that every workload will fit.
GPU offload no longer bypasses this check. When Vulkan identifies only integrated
GPUs, GPU allocations count as shared system RAM and the matching loaded model
allocation is credited once. Mixed/unknown/discrete placement uses a conservative
host estimate rather than assuming extra RAM.

Auto sizes each request from its conversation, attachments, tool schemas and
output allowance, with extra room for the prompt template and tools. It can
reuse a suitable loaded context on the selected device. If memory limits rule
out the preferred size, the server automatically uses a smaller safe size when
the estimated request still fits. The configured output token count is a
maximum: if it is the reason the request does not fit, the server reduces the
output allowance for that request to the remaining safe context and reports the
reduced limit in the live status. The saved setting stays unchanged for later
requests. If direct tool mode cannot fit its full tool list, Auto can temporarily
enable compact tool routing for that request and reports the override; the saved
router preference stays unchanged. Routed arguments are still checked against
the selected tool's full schema. Requests whose estimated prompt alone cannot
fit are saved with an explanation. An unsafe context increase leaves the context decision pending.
The paused context dialog disables increases that the current RAM estimate rejects. If a smaller
increase is safe but neither ×1.5 nor ×2 fits, it offers the current safe context limit instead.
Every choice is checked again when approved; a change in RAM availability keeps the decision pending.
If metadata is unavailable, the conservative limit is 16,384 tokens.

Connection and HTTP failures inspect the Ollama service log for OOM evidence,
including Linux/systemd's “killed by the OOM killer” wording, and report memory
exhaustion rather than a generic connection error when that evidence is present.


## Focused recovery after an image reasoning loop

A detected loop carries its partial output to one recovery request. The app
extracts a bounded, deduplicated set of quoted or CJK candidate readings, labels
them as unverified guesses, and resends the original conversation/images with a
direct-answer instruction. For inscriptions, the model is asked for a legible
transcription and translation, with uncertain characters marked `[unclear]` and
brief alternatives where needed. It may reject the candidates or say the image
is unreadable; candidates are never treated as established facts.

This works even if a model produced thinking despite Thinking Off. The UI
explains the recovery and replaces abandoned partial output. A second loop
terminates with the existing incomplete-history behavior. Cancellation prevents
the retry. No additional thinking-time/length cap is introduced; the existing
output/context limits and RAM preflight remain in effect.

## Tool routing before answer generation

When tools are available, a separate structured routing step runs before the
answer model can speculate. It reads the actual tool descriptions and parameter
schemas, the current request and a short text-only conversation excerpt. It can
select any available tool, reuse supplied context, proceed with creative or
self-contained reasoning/vision, ask for missing details, or explain that the
available tools cannot verify a request. It does not rely on a list of entities,
dates or particular lookup verbs.

Routing uses a raw JSON-constrained completion with Thinking Off to avoid chat
templates that open a thinking section anyway. Its decision has a bounded output
allowance and a transport timeout, separate from ordinary answer thinking. It
adds a model call: the installed CPU-only 4B model took about 30 seconds in the
Russian-question check. Malformed decisions fail with clarification, not a
speculative answer. Routing remains model-dependent and cannot guarantee every
intent will be classified correctly.

A routed tool call enters the existing argument validation, execution, caching,
selection and provenance pipeline before answer generation. Wikipedia query
checks preserve supplied names/qualifiers, permit grammatical endings, and avoid
silently expanding abbreviated names. Initial selections must come from prior
returned candidates; pagination must use a previously returned next offset.
The browser shows “Choosing a tool…” and the selected tool while this runs.
Diagnostics record the route and its elapsed time. Existing specialized weather,
arithmetic and tool-result handling remains in effect after routing.

When a routed lookup returns candidates rather than source content, another
structured decision selects an exact returned candidate or presents a
clarification. It does not begin an unrestricted answer attempt while that
selection is unresolved. Existing source-selection validation still applies.

## Android APK client

The native Android client is in `android/`; see [its build and installation
instructions](android/README.md). The signed local build is
`android/build/ollama-chat.apk`, with a download copy at
`/static/downloads/ollama-chat.apk` on the running chat server.

It reuses this server's interface in Android System WebView and adds an always
available **Connection** button to edit/test the server URL and access token.
The PC continues to run Ollama and all chat/tool processing. The APK contains no
server credentials. Android 12 is within the supported API range; physical MIUI
behavior must still be checked on the user's device. Native changes do not
require restarting this web service.

The Android APK also has an optional Bluetooth SPP text relay for compatible
paired clients. Android still needs its network path to the PC. The relay has
not yet been checked against a physical external client.

The shared web interface plays a short, locally synthesized two-note chime when
a generation completes successfully. The first keyboard or pointer interaction
unlocks audio under browser/WebView autoplay rules. Cancelled, failed and
incomplete attempts remain silent, and replayed terminal events cannot ring the
same generation twice. Because this behavior is served by the PC, the Android
client receives it without an APK rebuild after refreshing the page.


## Integrated GPU activity and CPU/GPU benchmarks

The computer dashboard has a GPU activity card with clock speed and memory type.
Where the driver exposes `gpu_busy_percent`, that counter is used. On the Intel
i915 host here, unprivileged monitoring uses the change in
`gt/gt*/rc6_residency_ms` relative to elapsed time. The card labels this as an
**activity estimate**, not exact engine utilization. It includes display/desktop
work, not just Ollama, and returns warming/unavailable states instead of fake
zeroes when counters are missing, disabled, reset or stale. Exact Intel engine
counters may require privileges; the app does not change kernel permissions.
Optional `vulkaninfo --summary` metadata is cached to identify integrated/shared
memory. Sampling still runs only while the dashboard is being polled.

Open **Computer load → Benchmarks** to choose installed models and view the
results in the same dashboard. During a run, the green **Benchmarking** banner
opens Benchmarks directly. **Run tests** beside a chart runs that category's
full set for the checked models and carries forward the rest of the comparison.
**Run only the new cases** applies to the main suite button and includes every
Logic, Philosophy of science, and Coding question alongside the designated
easy and hard cases in the other quality categories. It skips speed tests.
Each score uses the cases selected for that category as
its denominator. The graphs label older results by version
or source run, and show pass counts alongside percentages.
The full suite runs the speed comparison first, then runs each model's quality
categories together to reuse loaded weights.
Each model that reports thinking support has a **Thinking** selector for scored
tests. Benchmark default uses off when supported or the first advertised
reasoning level. Select On, Off, Auto or a model-specific effort level, such as
Low, Medium or High for GPT-OSS. Auto lets Ollama use the model default.
A saved quality result shows the requested thinking setting alongside its
score. The CPU/GPU speed comparison keeps its fixed raw-text workload.


| Test | What it scores |
| --- | --- |
| Speed | Verified CPU and GPU text generation with warmed runs |
| Reasoning precision | 23 exact-answer tasks covering arithmetic, probability, combinatorics, algebra and trigonometry. The seven equation cases grade the full solution sets. |
| Logic | 12 exact-answer questions on entailment, conditionals, quantifiers, consistency and Boolean constraints |
| Philosophy of science | 12 multiple-choice questions on scientific inference, testability, causation, replication and theory acceptance |
| Coding | 32 short tasks across Bash, Ruby, C, C++, C#, Python, Go, and Brainfuck, with two code-reading and two code-writing tasks per language |
| Fact-checking with sources | 8 source packets graded on both the verdict and the supporting record IDs |
| Self-correction | 13 follow-ups graded on whether the model changes or keeps its prior answer and the final value |
| Fixture tool tasks | 13 tasks including single lookups, calculation, dependent lookups and stale records |
| Image recognition | 18 fixed images covering OCR, shape counting, route following and table filtering. Text fixtures include English, Russian, Traditional Chinese, Simplified Chinese, Japanese, Persian, Arabic and Hindi. |
| Voice recognition | 6 fixed English and Russian synthetic clips, clean and with background noise, scored by word error rate |

The quality tests use CPU and a 4,096-token context by default. The
`local-v11` suite caps each Ollama call at 1,000 generated tokens, including any
thinking the model emits. A case that makes several calls gets that budget on
each call. This limit is separate from chat generation settings. The suite runs with
local fixtures and without saved chat contents. The tool tasks use local
fixture records and a calculator. Capability checks leave unsupported tests
blank in the graphs. The suite accepts text generation models, including `gemma3:270m`.
The model list identifies embedding-only models such as `all-minilm` separately.
Image and voice fixtures are under
`benchmark_fixtures/`. These are small repeatable test sets. The synthetic
speech score covers these clips and does not characterize human accents or
microphone quality.
Coding tasks use exact output and constrained snippet references. The benchmark
compares text and never executes generated code. Equivalent snippets outside the
accepted reference forms can be marked as misses.

The speed portion defaults to 4,096-token context, up to 64 output tokens, three trials per mode.
The test alternates CPU/GPU order, performs warm-up before every measured run,
uses identical prompts per pair, and verifies placement with Ollama `/api/ps`.
CPU requests use `num_gpu=0`; GPU requests use `num_gpu=999`. If those placements
are not observed, the result is inconclusive rather than a claimed speedup.
Warm-up/load work is excluded from the median generation-token rate. Reports
also retain input processing, first-token, wall-time and allocation measurements.
A small prompt makes prefill rates noisy; this does not measure image processing
or answer quality. Other Ollama clients must remain idle for a fair comparison.

The server prevents app chat/title generations from overlapping the benchmark.
Cancellation is available in the dashboard. Automatic GPU selection is restored
after completion/cancellation/failure; no Ollama service settings are changed.
The selected model is left cached at the benchmark context (normal chat requests
set their own context). The benchmark status is polled while running even when
the dashboard is closed, to unlock the composer when it ends; this is separate
from hardware-metric polling. JSON reports are saved in `benchmark_results/`.
The Benchmarks view shows overall progress and a timestamped activity log with
the current stage and case outcomes. The separate **Model output** pane shows
recent text, thinking, and tool calls as they arrive. The live buffer holds up
to 65,536 characters in memory and is omitted from the JSON report. When live
output is unavailable in an older run, the pane shows recent recorded case
responses and marks cases that produced no recorded response. The output pane
follows the bottom, pauses when you scroll up, and catches up when you return
to the bottom.
No benchmark prompt/output is added to chat history.

For a coordinated command-line run through the same app API:

```bash
.venv/bin/python benchmark_ollama.py --model qwen3:8b --context 4096 --tokens 64 --repeats 3
```

Set `OLLAMA_WEB_TOKEN` if server authentication is enabled; use `--server` for a
different app address. CLI Ctrl+C requests server-side cancellation. The API
provides authenticated `POST /api/benchmarks`, `GET /api/benchmarks/current`,
and `POST /api/benchmarks/<id>/cancel`. Supply `models` as an array to run the
full suite, or `model` as a string to run the speed-only comparison used by
the CLI. Supply `category` with `models` to run one full category and retain
other scores. The dashboard also retrieves the latest saved scores for models
and categories omitted from a new run, including older suite versions. For a
newly installed model, choose that model and run the full suite. The
new-cases-only option skips speed and uses a reduced question set. Set
`retry_from` to the latest completed suite ID and supply the
selected models and matching context, token, and repeat settings to add models
or retry a subset while retaining the other scores. A run that only adds new
models can use different case coverage. Each quality score shows its pass count. Open **Details** and
select a case to see its prompt, expected result, model response, and grading
checks. The suite releases its previous model when switching models to
keep warm model allocations from blocking the next model’s RAM check. If a
benchmark preflight fails for lack of RAM, it releases unrelated cached models
and rechecks for up to ten seconds. This includes the interval after a runner
disappears from Ollama's model list while Linux is still reclaiming memory.
`GET /api/benchmarks/models` lists eligible models, capabilities and
thinking options. Supply a `thinking` object keyed by selected model name, for
example `{"gpt-oss:20b":"high","laguna-xs-2.1:latest":"on"}`, to override quality
thinking for particular models. Values use the model's advertised options or
`auto`; omission preserves the benchmark default. The configuration is saved
and reused on resume.
The local-v9 and later tool tests request a plain final value while native tools are
available. When needed, a separate schema-constrained call extracts the final
value from the draft alone, without tools, the original question or reference
answer. This avoids the Laguna parser misinterpreting final JSON as a tool call.
Previously stated bare values cannot be changed by this formatting call.
For a controlled tool comparison, send `category: "agentic"` and
`tool_assistance: true` to additionally recover validated single JSON tool calls
from ordinary text. The default native tool score still requires the specified
tool calls and dependency order.
Self-correction uses typed answer schemas, explicit keep/revise decisions, and
one tool-free extraction when a model returns an explanatory answer field.
The local-v10 self-correction grader also recognizes unambiguous answer-field
aliases while recording the original format failure.
Local-v11 fact-checking fixtures present the claim, supplied records, and task
in separate sections. The schema restricts verdicts and source IDs and uses an
array for citations. Correct comma-separated citations still receive evidence
credit, with the original schema compliance recorded separately.
Fact-checking, self-correction and tool tests report their individual checks, format
compliance, and strict pass counts separately. The main score represents task
correctness. The format metric for self-correction measures the original
response, and the tool metric measures the final structured response. Saved
older scores retain their original suite versions.
Quality cases are checkpointed on disk. Use **Resume benchmark** to continue the
latest interrupted or cancelled suite. Completed categories and quality cases
carry forward, and an interrupted speed category repeats from its first trial.
Pairs that overlap system suspend are excluded from speed summaries.
Reports keep their suite version. A subset retry requires the same version as
the current suite, so older scores stay identifiable. Benchmark creation validates model and
size limits and rejects overlapping jobs. The Android client gets these dashboard
changes from the server without rebuilding its APK.

### Recorded comparison on this laptop

On 2026-11-10, Ollama 0.32.14, `qwen3:8b`, context 4096, 64 output tokens,
three trials per mode on Intel UHD 620 Vulkan / i7-8650U:

| Median measurement | CPU | GPU |
| --- | ---: | ---: |
| Generation tokens/s | 2.889 | 1.952 |
| Prompt tokens/s (short prompt) | 18.857 | 5.763 |
| Time to first token | 1.991 s | 5.836 s |
| Measured run wall time | 24.141 s | 38.616 s |

CPU was about 48% faster at generation in this test. All samples generated 64
output tokens, reported 4096 context, and had the expected CPU/GPU placement.
This is evidence for this model/workload, not a rule for other models or images.
Automatic GPU selection was restored afterward. The full report is
`benchmark_results/adbf0225f0c34d0b8aabdf1b92cab2f8.json`.

### Parallel trials on this laptop

On 2026-12-25 with Ollama 0.40.16, 31 GiB usable RAM and Intel UHD 620,
none of the four combinations met the 10% CPU time and combined completion
criteria. Each row represents three paired trials. The vision input was
two synthetic fixtures. These results do not predict every camera image,
prompt length or model combination.

| CPU | GPU | Observed outcome |
| --- | --- | --- |
| GPT-OSS 20B text | Qwen 3.5 0.8B vision | Median CPU time +38.53%, combined time +0.50 s |
| GPT-OSS 20B text | Qwen 3.5 0.8B text | Median CPU time +33.64%, combined time +0.30 s |
| Qwen 3.5 0.8B vision | GPT-OSS 20B text | No simultaneous token generation in any trial. Image prompt caching also varied. |
| Qwen 3.5 0.8B vision | Gemma 3 270M text | No cold overlap. Warm CPU time +10.96% and +15.76%. |

For the text/text pair, median second-request response time fell from 19.08 s
to 13.81 s. The additional CPU time exceeded the limit in every trial.
Keep automatic parallel processing off for these combinations.

## PocketBook Verse Pro 634 client

The native PocketBook client is in [`pocketbook/`](pocketbook/README.md). It targets
the monochrome Verse Pro 634 (including Passion Red) using PocketBook's Linux /
InkView platform, separately from the Android APK. Inference and files remain on
the PC. It provides an E Ink text interface with chat history, in-chat model
selection, Thinking, CPU/GPU, router control, all generation settings, coding
workspace, Stop, per-attempt Retry/edit/branch actions and context decisions.
See its README for installation, credential storage, build steps and validation
limits. Physical reader compatibility still requires a device check.

## Chat commands

Enter these in the normal composer (web/Android), PocketBook **Write**, or the
interactive CLI chat. The server handles them directly; no model tool or native
client rebuild is needed. Replies stay in history but are excluded from future
model prompts. Commands cannot be retried/edited as inference attempts; enter
the command again. Send commands without image attachments.

- `/help`: list commands and syntax.
- `/compact`: manually summarize older successful, selected turns, retaining the
  newest four verbatim and all original history. Uses the chat model, the selected
  CPU/GPU mode, timeout and keep-alive, with RAM preflight and bounded context.
  It costs one model request. Invalid summaries, insufficient history, or a
  summary that does not reduce the currently selected context leave context
  unchanged. Reports estimated history tokens before/after; this is not a
  guarantee of faster output generation.
- `/context`: show the saved summary, retained turn/image counts, tools,
  instructions size and estimated next-request context before the new message.
- `/changes [path]`: show the latest 30 recorded successful create/edit operations
  and bounded diff previews in this chat, including writes from incomplete or
  alternate attempts. Optional exact relative path filters results. This is an
  operation log, not a current disk diff or Git status.
- `/instructions`: display persistent instructions for the current chat.
  `/instructions set TEXT` replaces them (1–8,000 characters, multiline allowed);
  `/instructions clear` removes them. They are included in subsequent context
  even after compaction and never expand tool access beyond `coding_workspace`.

Commands require the chat to be idle and use the normal replayable response
stream. An active benchmark blocks message submission as before. With CLI
`--no-log`, instructions last for that process only and `/compact` is disabled.
Unknown slash commands return help guidance rather than being sent to a model.


## Static site experiments

Coding mode can create and revise multiple static sites at
`coding_workspace/sites/<name>/index.html`, with relative CSS, JS, JSON, SVG and
text assets. Names use letters, digits, underscores and hyphens (up to 64
characters). The existing file tool, quotas, version checks and revisions apply.

The normal web launcher starts a separate static preview listener on **8082**,
using the same bind address as the chat. Override with `OLLAMA_PREVIEW_PORT`;
it must differ from the chat port. Bind failures prevent startup. The **Sites**
button lists sites with an `index.html` and opens them on that separate origin:
`http://PC_ADDRESS:8082/sites/<name>/`. On PocketBook, the model can report the
same address, which can be opened in the reader browser. There is no native
client rebuild. When deploying via another WSGI launcher, explicitly run
`site_preview.create_preview_app()` on a separate origin/port as well.

Only designated public text assets are served. Hidden files, revisions, links,
project files and executable server scripts are excluded; directories are not
listed. Previews have no chat API or embedded token. Static previews are readable
by clients that can reach the preview port. Do not place secrets in published
site assets. A sandboxed Content Security Policy allows local scripts/styles but
blocks fetch/WebSockets, forms, frames and external resources. Use local assets,
inline SVG or data images; package installation and external CDNs are unsupported.
Do not proxy generated pages onto the chat origin or remove that sandbox policy.

Install the checker dependency and browser once:

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m playwright install --no-shell chromium
```

The new **`page_check`** tool takes `site`, optional HTML `path`, viewport `width`
(320–1440), and up to five `actions`. `click`, `fill`, and `assert_text` take a
CSS `selector`. `wait` takes a bounded duration in milliseconds. After clicking a
playback control, `assert_audio` can verify that a Web Audio source started on a
running context. Audibility on the user's device requires a listening check.
Widths up to 720 pixels use a touch-enabled mobile browser context. The report
compares the page's actual layout width against the requested viewport, including
when a missing viewport tag causes the browser to use a wider layout.
Use `assert_audio_replaced` after a second click to check that previously active
Web Audio stopped and a new source started. Audio assertions take only an action
name.
The tool opens a bounded snapshot in a fresh
sandboxed Chromium context, intercepts all HTTP requests and serves only that
site's snapshot. No arbitrary URL or JavaScript evaluation input is accepted.
External navigation is blocked, service workers/downloads/popups are disabled,
and no credentials or real browser profile are loaded. Each check has a 30-second
wall limit, supports Stop, and runs at most one browser worker per app process (up to eight checks per coding run).
On Ubuntu with restricted user namespaces, it uses the installed `chrome` AppArmor
profile through `aa-exec` so Chromium can create its own sandbox. The browser
sandbox stays enabled; no system settings are changed. Install/enable an appropriate
Chrome profile if your OS does not provide it.
It defers when available RAM is below 512 MiB; this is a conservative guard, not
a memory guarantee. A site snapshot is limited to 128 assets / 2 MiB.

Results include rendered text, headings/controls, console/JavaScript errors,
missing assets, horizontal overflow, basic image/input accessibility findings,
and action assertions. With `screenshot: true`, vision-capable models additionally receive a viewport
screenshot for that round; ordinary DOM/layout/interaction checks skip image processing; screenshots are transient, while check receipts and
structured results remain in chat records. A passing check is partial evidence,
not a complete accessibility audit or proof of correct behavior/design.

To try a bounded experiment, enable **Coding workspace**, use a tool-capable
model, and send:

> Create sites/counter/index.html with a responsive counter and an Add button.
> Use page_check to click Add and assert that the count becomes 1. Check at widths
> 390 and 1024. Fix issues and check again within the available tool rounds.
> Report the preview address, checks performed and any remaining limitations.

The existing coding loop defaults to 12 model/tool rounds, bounded output per
model call and the configured inference timeout. Set **Tool iterations** in
Generation settings to control the web/reader allowance (maximum 12). Stop
cancels the run; confirmed files survive. There is no unbounded/background
self-improvement controller. The model decides improvements from actual check
results within the run. A final response with unchecked/failed/stale site edits
is retained as incomplete with Retry. An edit invalidates previous checks for
that site, including previously tested viewports; a desktop pass does not erase
an unresolved mobile failure. Read-only tasks do not force site checks.

Changes to executable browser code, including JavaScript files, inline scripts,
and event handlers, also require a passing interaction followed by an assertion
on the same saved snapshot. Choose the interaction and expected result from the
original request. The app gives the model one focused chance to collect that
evidence within the tool-round budget. If the check is still missing, the
attempt stays incomplete and the edits remain saved. Layout edits that
preserve executable code can pass with page-load checks.

Verification: normal regressions use mocked inference and temporary workspaces.
Run real-browser integration tests separately with no benchmark running:

```bash
OLLAMA_BROWSER_TESTS=1 OLLAMA_DEBUG_LOG=/tmp/ollama-agent-tests/sites.log \
  .venv/bin/python -m unittest discover -s tests -p test_site_preview.py -v
```

A hand-written starter is included at `examples/sites/counter/index.html` and
installed as `sites/preview-demo/index.html` for this local trial. Open it from
**Sites → preview-demo**; it was checked at 390 and 1024 pixels, including the
Add action. Model experiments should create their own site names.


### Recovery for small-model site and compaction failures

Coding requests from the browser now raise the ordinary default of four tool
rounds to twelve when no explicit limit was chosen. Manual limits remain in
force, including an explicitly chosen four. API clients can send
`tool_iterations_explicit: true/false` with their generation settings; legacy
clients that supply a limit without this flag retain that limit. The reader
already applies its own coding default. Existing failed attempts are not rewritten.

Workspace reads default to up to 4,000 characters. Set a smaller limit for a
targeted slice and follow `next_offset` when more source is needed.

Explicit site requests advertise `page_check` from the first round. Other coding
requests advertise it after a successful site HTML create/read/edit. Execution
requires that HTML step in the current run. Browser corrections append check
findings while preserving the prompt prefix for cache reuse. A missing site returns the exact workspace path and guidance
to create it first, without reserving unrelated nonexistent site names as failed
checks. `site="sites/name"` is accepted as an alias of `site="name"`. A full relative
`path="sites/name/index.html"` also identifies the site without a separate
`site` argument; conflicting identities and traversal are rejected. For a new file only, `workspace_files.create` also accepts complete
`new_text` when `content` is omitted and no `old_text` anchor was supplied. This
never overwrites an existing file or bypasses edit hashes. Missing content gets
an explicit corrective error.

Rolling summaries now use a raw `/api/generate` completion constrained by the
full memory JSON schema, avoiding chat templates that open reasoning or swallow
structured output. Empty, incomplete, truncated or nonreducing manual summaries
are rejected with a specific reason, preserving existing context and originals.
Compaction request/response and terminal outcomes have their own diagnostic trace.

Site validation additionally allows up to two focused corrections for distinct
failed check states within the original tool-round limit. Failed actions report
the selector and any available evidence about what intercepted the click.
Identical checks on the same snapshot are skipped. Different viewports or
actions can still be checked. Requests covering mobile and desktop require
passes at both sizes on the final version of the same page. Reported behavior
failures require a passing interaction followed by an assertion.

## HTTP API and generation recovery

The [OpenAPI contract](openapi.yaml) lists the available routes. Use `Authorization:
Bearer TOKEN` when token authentication is enabled, or send the UTF-8 token
encoded as base64 in `X-Ollama-Token`. The encoded header takes precedence.
API calls return a server-assigned `X-Request-ID`. JSON errors include `error`,
`code`, and `request_id`. A generation error or cancellation carries the
accepting request's ID in its event data.

To send a turn to an existing chat on a server with authentication disabled:

```sh
curl -iN http://localhost:8080/api/chats/my-chat/messages \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: example-send-1' \
  -d '{"message":"Summarize our conversation."}'
```

Capture `X-Generation-ID` from the response headers. The HTTP 200 response
streams UTF-8 newline-delimited JSON. Each numbered event has `id`, `type`,
and `data`. Append `content` and `thinking` chunks in order. Heartbeats have
no ID and keep the connection alive. Status, tool, and context events carry
progress information. `context_required` contains the ID to send to
`POST /api/chats/my-chat/context` when approving an expansion.
`done`, `cancelled`, and `error` terminate the stream. Check
`data.success` and `data.persisted` for the outcome and saved-attempt status.

If the connection drops before the headers arrive, repeat the same POST with
the same JSON body and idempotency key. After receiving the generation ID,
resume after the last numbered event your client has already processed:

```sh
curl -iN 'http://localhost:8080/api/chats/my-chat/generation/GENERATION_ID?after=5'
```

A key belongs to one chat and one submission. Reusing it with different JSON
returns HTTP 409 and `idempotency_conflict`. Rejections before acceptance,
including a busy chat, leave the key available. Use a new key for each
intentional new send, Retry, or edit. Keys associated with saved attempts are
retained until the attempt or chat is deleted.

Replay covers the latest generation per chat while the web process is running,
for up to one hour after it finishes. If the original replay is gone, a
duplicate POST returns HTTP 409 with `generation_replay_unavailable`,
the generation ID, and `chat_url`. A resume GET for an unavailable buffer
returns HTTP 404 with the same error code. Reload the chat and match the
generation ID to the saved turn's `generation_id`. If it was interrupted by a restart, use the saved attempt's
`retry_key` and index to start a deliberate retry.

## Telegram bot

See the [Telegram bot README](TELEGRAM.md) for setup, conversation expiry,
reply limits, and how the bot compares with the main web chat.

## Scheduled tasks

Send `/task` in a web chat or the Telegram bot for examples. A free-form command
such as `/task Remind me to stretch in 20 minutes` asks the selected model to
extract one task. The app validates and saves it immediately when the details
are complete. Common English and Russian phrasing is parsed directly. If a
recognized task is missing only its trigger, reply with the time alone, such as
`in 20 minutes` or `через 20 минут`, within 15 minutes. Use `/task cancel draft`
to discard it. For other clarifications, send an updated `/task` command.
To create a task without model interpretation, send `/task WHEN | ACTION | DETAILS`. Use a future ISO timestamp with a timezone
offset, such as `YYYY-MM-DDT09:00+04:00`, a delay such as `in 20m`, or `next-message` to trigger once
when the next ordinary message is accepted in that conversation. Use
`/task list` to get pending task IDs and `/task cancel ID` to cancel a task
before its result is prepared. On a tool-capable model, a natural-language
request can produce a command to review and send. Relative delays count from
command submission and accept seconds (`s`), minutes (`m`), hours (`h`), or days
(`d`), up to 365 days.

Both modes support `remind` with reminder text and `weather` with a city.
Web chat also supports `calculate` with an expression. The scheduler executes
these actions directly. It stores schedules and recent results in SQLite under
`.telegram/tasks.sqlite3` by default, or at `OLLAMA_TASK_DB` if configured.
Due tasks resume when the app comes back online. Web results appear under
**Scheduled task results** in the originating chat. Telegram results arrive
as private bot messages.

**Generation settings → Pending tasks limit** defaults to 5 and applies across
web chats and separately to each Telegram sender. An administrator can set it
from 0 to 50. Setting 0 stops new tasks while existing tasks finish.
