# Ollama tools demo

A defensive command-line tool-calling loop for a local Ollama model. Tools are discovered from `tools/`, validated, executed with bounded inputs/results, and returned to the model until an answer is produced or progress stops.

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
ollama serve
python3 main.py "Какое сегодня число?"
```

`OLLAMA_URL`, `OLLAMA_MODEL`, and `OLLAMA_HISTORY_FILE` can override defaults. Ollama's response timeout defaults to 600 seconds (10 minutes) per model call and can be changed with `--timeout SECONDS`. Use `--help` for context, logging, temperature, and tool-loop controls.

Thinking and answer text are streamed to the terminal as Ollama generates them.
Thinking defaults to Auto (off for weather, on otherwise); pass `--think` or
`--no-think` to override it. Keeping the default
`--keep-alive 5m` avoids reloading the model between nearby invocations.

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
loaded up to the context budget. Private model thinking is displayed live but is
not reinserted into later prompts. `/info` shows the active chat and `/exit` ends it.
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
without reviewing it first. Each request retains its own trace, and records are flushed incrementally so
failures during model loading remain available. Traces are not automatically
expired; remove old files when they are no longer needed.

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

On this Debian/Ubuntu machine, install virtual-environment support once, then set
up the project:

```bash
sudo apt install python3-venv
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Make sure Ollama is running, then bind the site to all LAN interfaces:

```bash
ollama serve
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

## Change the model in an existing chat

Use the model selector beneath the chat name, including on mobile with history
closed. Selecting an installed model saves it immediately for that chat; the
next message or Retry uses it. The chat ID, title and original turns stay intact,
and earlier replies retain their recorded model. Changing the selection does
not run inference or load the new model; memory and image/tool capability checks
still apply when sending. Wait for the viewed chat's generation to finish before
changing its model. The authenticated API is `PATCH /api/chats/<id>/model` with
`{"model": "qwen3:8b"}`.

## Confined coding workspace

Enable **Coding workspace** in the attachment toolbar before sending a coding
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

Chat inference defaults to CPU, including tool routing and automatic titles.
Use **Run on → GPU** beside Thinking to request GPU offload for the next message
or Retry. The choice applies to that request; it does not change the Ollama
service configuration or interrupt an existing generation. Ollama may reload
the model when placement changes. GPU requests use the same offload control as
the benchmark; actual placement depends on Ollama and available hardware.
The CLI also defaults to CPU; pass `--device gpu` to request GPU inference.
CLI rolling summaries use CPU. Memory checks still apply in either mode.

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

Independent weather calls in one model response are fetched concurrently with up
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
Successful turns retain the increased context limit for subsequent requests in
that chat. A larger context may fail if the model or machine cannot support it;
that failure is reported and retained in diagnostics.

An output-token cap is separate from a full context and does not open this dialog.
Stopping generation also cancels a pending decision. Closing the stream leaves
the worker running; reopening the chat reconnects to its replayable stream.
CLI requests retain their existing actionable context-budget errors.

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

Every assistant answer has **Copy** and **Retry** buttons. Copy copies only the
answer text, excluding thinking, labels, tools, metrics, and button captions. It
uses the browser clipboard API where available and a user-initiated copy fallback
for ordinary HTTP LAN access. If copying is blocked, the UI explains that manual
copying is needed.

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
collapsed display after reload; private thinking remains excluded from later model
prompts. Cancelled and failed web attempts retain partial thinking, output, the request,
and images, with an incomplete status and Retry action. They are excluded from
subsequent model context.


## Composer controls during generation

Send is replaced by Stop in the same position while a request runs. The Thinking
selector, context meter, and Send/Stop control share a 44px height, including on
narrow screens. The attachment thumbnails below Attach images remain clickable
during generation and open the same full-image viewer used by sent images;
removing or adding attachments remains disabled until the request ends.

## Live computer dashboard

Click the animated car, or the context meter while idle, to open a translucent
system dashboard over the conversation. The response remains visible behind it,
and generation and Stop continue working. Close it with × or Escape.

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

A request-based fallback is saved immediately. A background, text-only request to
the selected model then refines it using the first request and answer, with
Thinking Off, a 32-token output allowance, and a short timeout. It does not send
images, tools, or the complete history. If naming fails or the model returns no
title, the fallback remains. The UI refreshes pending titles automatically.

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

An unsafe context increase returns an explanation and leaves the context decision
pending. A request using an unsafe saved context is preserved as an incomplete
attempt; if a smaller estimated fit exists, the chat context is reset and the UI
explains that Retry is available. If metadata is unavailable, increases beyond
16,384 tokens are rejected instead of proceeding without a memory estimate.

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

Use **Benchmark selected model** in the dashboard for the default short text
test: 4,096-token context, up to 64 output tokens, three trials per mode.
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
No benchmark prompt/output is added to chat history.

For a coordinated command-line run through the same app API:

```bash
.venv/bin/python benchmark_ollama.py --model qwen3:8b --context 4096 --tokens 64 --repeats 3
```

Set `OLLAMA_WEB_TOKEN` if server authentication is enabled; use `--server` for a
different app address. CLI Ctrl+C requests server-side cancellation. The API
provides authenticated `POST /api/benchmarks`, `GET /api/benchmarks/current`,
and `POST /api/benchmarks/<id>/cancel`. Benchmark creation validates model and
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
(320–1440), and up to five `actions` (`click`, `fill`, `assert_text`, each with a
CSS `selector` and optional `value`). It opens a bounded snapshot in a fresh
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

`page_check` becomes available after a successful HTML create/read/edit in the
current coding run. A missing site returns the exact workspace path and guidance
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
failed check states within the original tool-round limit. An early final answer
with genuine browser findings receives those findings and an instruction to edit
and recheck; repeated unchanged states do not trigger unlimited recovery.
