# Project handoff for coding agents

## Start here

This is the user's local Ollama chat application, with a Python tool-calling CLI
and a Flask/Waitress web UI. Read this file and the relevant README sections,
then inspect the actual code before changing behavior. The README is detailed
but grew over time; code and tests are the authority when descriptions differ.
This file is a handoff, not a transcript of the previous coding conversation.

Work autonomously within the requested scope. Prefer fixes that apply across
wording, languages and topics rather than patches for individual examples.
Keep the user informed during sustained work. Do not spawn subagents unless the
user or applicable instructions explicitly request delegation.

## Critical rule: protect running generations

**Never restart the app or Ollama while a user generation or benchmark is active.** Do not
cancel an active run merely to deploy a change. An idle-looking browser or an
unchanged chat file does not prove that generation has stopped: image processing
can take several minutes before the first output token.

The web service is normally `ollama-chat.service` in the user's systemd instance,
on port 8080. Ollama is normally the system service `ollama`, on port 11434.
Verify these settings rather than assuming they cannot change.

- Check authenticated `GET /api/chats`; `generating: true` identifies active chats.
  Also check `/api/benchmarks/current` for `state=running`.
  On builds with Telegram support, check `/api/telegram` for `generating: true`.
  Follow the configured authentication policy; never print or hardcode tokens.
- If API access is unavailable, inspect the current web service MainPID and
  diagnostic traces whose `dialog_start.process.pid` matches it. A started run
  without `dialog_complete`, `attempt_failed`, or `attempt_cancelled` may still
  be active. Old traces from earlier processes do not establish current activity.
- Recheck immediately before restarting an idle service. Once safe, use
  `systemctl --user restart ollama-chat.service`, allow startup time, and verify
  the API responds. Restarting Ollama is rarely needed for app code changes.
- If activation must wait, state that clearly. Any scheduled activation must
  check for idle state again; do not claim a queued update is already active.

Static CSS/JS assets have mtime-based versioning. Static-only changes normally
need a browser refresh, not a backend restart. Document-only changes need neither.

## Code map

- `main.py`: model calls, streaming, tool execution/validation, loop detection,
  image-loop recovery, CLI and answer metrics.
- `tool_routing.py`: structured tool routing before answer generation; uses the
  actual available schemas. Raw JSON completion avoids problematic chat thinking
  templates. Ambiguous routed results get structured selection or clarification.
- `tool_loader.py`, `tools/`: tool discovery for calculator, date/time, ham-radio
  reference, project directory/file reading, weather, Wikipedia, and the
  coding workspace and page checks.
- `summary_memory.py`: bounded raw schema-constrained `/api/generate` summaries,
  avoiding chat thinking templates; original turns are never rewritten.
- `chat_store.py`: atomic JSON persistence, stable chat IDs, prompt context,
  compaction and source ledger. `chat_titles.py`: best-effort topic naming.
- `web_app.py`: authenticated APIs, generation workers, replay buffers, context
  decisions, cancellation, history operations and title jobs.
- `web/index.html`, `web/static/app.js`, `web/static/app.css`: browser UI.
- `response_context.py`: payload estimates/compaction and weather evidence.
- `context_runtime.py`: per-request context progress and expansion control.
- `context_memory.py`: estimated host-RAM preflight for requests/expansion.
- `image_inputs.py`: bounded image upload/URL validation and normalized images.
- `site_preview.py`: separate static-only preview origin (default port 8082),
  descriptor-confined public assets under `coding_workspace/sites/<name>/`.
- `tools/page_check.py`, `site_browser.py`: coding-only bounded Playwright checks,
  intercepted snapshot resources, no external network or arbitrary URL/eval input.
  Chromium sandbox stays enabled; Ubuntu uses the installed `chrome` AppArmor
  profile via `aa-exec` when user namespaces are restricted. Browser dependency:
  `.venv/bin/python -m playwright install --no-shell chromium`. Real browser tests
  are opt-in (`OLLAMA_BROWSER_TESTS=1`, `tests/test_site_preview.py`), separate
  from benchmarks. Site edits require fresh checks to finish successfully.
- `system_metrics.py`, `gpu_monitor.py`: cached host/GPU telemetry. Intel RC6
  readings estimate activity; they are not exact engine utilization.
- `ollama_benchmark.py`, `benchmark_ollama.py`: coordinated CPU/GPU comparisons
  and CLI client; JSON reports in `benchmark_results/`. Benchmarks reserve model
  access, verify placement, and restore automatic GPU selection.
- `benchmark_suites.py`, `benchmark_coding.py`: versioned quality fixtures,
  per-case checkpoints, live benchmark output, and text-only grading of coding
  responses. Benchmark code never executes model-generated snippets.
- `debug_log.py`: independent per-request diagnostic logs.
- `tests/`: Python unittest regression suite.
- `android/`: native Android WebView client, editable server/token settings,
  host-side URL checks and `build-apk.sh`. See `android/README.md` for building
  and installing. The PC still runs Ollama; the APK is a client only.

## Run and verify

Use the existing `.venv`; dependencies are in `requirements.txt`.

```bash
.venv/bin/python main.py --help
.venv/bin/python web_app.py --help
mkdir -p /tmp/ollama-agent-tests
OLLAMA_DEBUG_LOG=/tmp/ollama-agent-tests/debug.log .venv/bin/python -m unittest discover -s tests -q
node --check web/static/app.js
```

Verification for commit `c9664f3` ran 426 Python tests with 6 skipped. Android
URL/bootstrap host checks are separate. Treat that as
historical evidence, not a substitute for verifying new changes. Isolate tests
from real chats and diagnostic files. Mock inference/title/routing calls in unit
tests; do not accidentally run real model requests through test fixtures.

For stream, layout, image or navigation changes, check the real browser behavior
when browser tooling is available. Previous checks used headless Firefox with
geckodriver and an isolated fake-stream server on port 8081. Long CPU inference
is not necessary to verify UI behavior. Temporary scripts under `/tmp` are not
project dependencies or reliable handoff artifacts.

The repository has historically contained many untracked project/runtime files.
Inspect git status before work. Do not clean, reset, or commit unrelated files,
chat data, model files, the virtualenv, or diagnostic traces.

## Inspecting the latest chat

Use the history API or saved `updated_at` to identify the chat; an automatically
generated topic title is separate from its stable ID and filename. Inspect its
last turns and the matching recent traces, not just the `debug.log` symlink.

- `chats/*.json`: saved requests, normalized images, partial/final output,
  thinking, errors, success flags and context settings.
- `debug.log`: points to the latest per-request trace.
- `debug_traces/*.jsonl`: requests, actual tool schemas, raw streamed chunks,
  routing decisions, loop/recovery events, terminal outcomes and service logs.
- `history.log`: CLI history; it is not the only history source.

Check whether Ollama is processing images, streaming thinking/content, looping,
exhausting output/context, or failing. Distinguish observations from hypotheses.
RAM/swap occupancy alone does not establish active memory pressure. Service and
kernel logs can establish an OOM kill. Traces can contain complete prompts,
images, model reasoning and user-provided secrets; inspect selectively and avoid
unnecessarily exposing raw payloads in tool output or the final answer.

## Preserve these product decisions

- Refreshing or navigating away detaches the browser reader, not the worker.
  Past chats remain viewable during generation. Returning replays the same run.
- Streams carry sequential event IDs; reconnect from the last event without
  resending the request or duplicating output. Terminal errors are not transport
  retries. Keep Stop usable and Send hidden while the viewed chat generates.
- Accepted web requests/images are persisted before inference. Failed/cancelled
  attempts retain partial output, thinking, error and Retry, and are excluded
  from subsequent model context. Never label incomplete attempts as successful.
- Retry preserves original turns and reuses the saved request/images with the
  appropriate preceding context. Chat titles must not change IDs or image URLs.
- Display thinking actually returned, even if the model ignored Thinking Off.
  Expand it live, collapse on completion/stop, and allow reopening. Follow growing
  text only when the user is near the bottom; respect scrolling up.
- The user prefers detecting repeated reasoning to arbitrary thinking cutoffs.
  Keep loop checks conservative: repetition with little new information is not
  the same as long useful reasoning. Existing output/context limits still apply.
- Image loops get one focused recovery, even when Thinking was already Off.
  Reuse the image and bounded candidate readings as unverified hypotheses; ask
  for a direct answer with uncertainty marked. Stop on a second loop or cancel.
  Do not present candidate OCR text as verified or guarantee recognition accuracy.
- Tool selection should work across topics and ordinary wording/typos. Execute
  a routed call through the existing validation/evidence pipeline before answer
  speculation. Preserve entity identity and qualifiers; do not expand ambiguous
  names silently. Candidate lists are not retrieved article evidence. Missing
  evidence or unsupported tools should produce clarification/limitations.
- RAM estimates guard requests and context increases. An unsafe increase leaves
  the context choice pending. OOM kills should report memory exhaustion rather
  than a generic connection error. The host-only estimate is conservative, not
  a guarantee. Integrated GPU allocations share system RAM; do not bypass the
  guard because Ollama reports GPU offload.
- The car/context meter opens a translucent system dashboard. Poll only while
  open/visible; monitoring failures must not interrupt generation. Keep the
  response and Stop visible behind/around the dashboard.
- Medical-tool and experimental privacy-protection features were deliberately
  removed at the user's request. Do not reintroduce them without a request.

## Known limits and useful machine context

Previously observed host: i7-8650U, 4 physical cores / 8 logical threads, about
16 GiB RAM. Inference was initially CPU-only; the user subsequently enabled
`OLLAMA_IGPU_ENABLE=1` in the Ollama service. Logs confirmed Vulkan on Intel UHD
620 with full model offload. Its GPU memory is shared system RAM. Ollama used 4 inference threads; roughly 50%
aggregate CPU utilization does not by itself prove spare physical compute.
More threads require benchmarking, not assumption. Verify current hardware/load.

The user has used Qwen 0.8B, 2B, 4B and 8B variants and other installed models.
Inspect installed models/capabilities rather than assuming a fixed model list.
The 4B vision model has ignored Thinking Off and produced reasoning loops. Image
prefill and CPU generation are slow. Routing and title generation add separate
model work; preserve visibility and measure their overhead.

A recorded 65,536-token context caused an OOM kill: its estimated FP16 KV cache
alone was about 9 GiB. A later preflight allowed 16,384 and blocked 65,536 on the
then-current load. These are historical examples, not fixed universal limits.

Routing and loop detection remain heuristic/model-dependent. Structured routing
was tested on the installed 4B model and selected Wikipedia for the Russian
question that previously looped. This does not prove all intents, languages,
entity selections or downstream answers will be correct. Use regression cases
and real traces when improving it; avoid promising universal accuracy.

## Android client handoff

The Android client targets API 35, supports API 26+, and is intended for Android
12 / MIUI 14. It uses native WebView, image selection and connection controls;
server address/token remain editable. No server credentials are embedded in the
APK. Do not introduce a native JavaScript bridge for remote content or bypass
certificate failures. System/keyboard insets must keep the composer visible.

Use `android/build-apk.sh` with JDK 17+ and SDK platform 35 / build-tools 35.0.0.
Toolchain downloads are cached at `~/.cache/ollama-android-build/`. Keep the
existing signing key at `~/.local/share/ollama-chat-android/client.keystore`;
changing it prevents in-place APK updates. Increase versionCode for updates.
Build output is `android/build/ollama-chat.apk`; the installed download copy is
`web/static/downloads/ollama-chat.apk`. Native changes do not need a web-service
restart. Check the README for validation limits; physical MIUI testing requires
the user's phone.

Benchmarks should run with other Ollama clients idle. App API exclusion covers
this app's chat/title workers, not unrelated terminal clients. Use measured
generation rates for the same model/settings; “100% GPU” reports model placement,
not utilization or a guaranteed speedup. Do not run heavy UI tests concurrently
with measured inference if they would bias the comparison.

Recorded 2026-11-10 benchmark: `qwen3:8b`, context 4096, 64 output tokens,
3 trials per mode. Median CPU generation 2.889 tokens/s versus Intel UHD 620
Vulkan 1.952 tokens/s (GPU/CPU 0.676×); CPU was faster in every measured pair.
This does not benchmark images or other models. Report:
`benchmark_results/adbf0225f0c34d0b8aabdf1b92cab2f8.json`. Default GPU selection
was restored; no permanent service setting changed. Benchmark result reloads
from disk on app startup.
