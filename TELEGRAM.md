# Telegram bot

The local Ollama web service runs one Telegram bot. Configure it in the desktop sidebar or the mobile history drawer under **More → Telegram bot**. The bot handles text, photos, audio, and short videos in private Telegram conversations and uses its own model, instructions, access policy, and conversation memory.

## Set up the bot

1. Create a bot with Telegram’s BotFather and copy its token.
2. On the server PC, open `http://localhost:8080`. From another device, sign in with the web app token. If web authentication is off, set `OLLAMA_WEB_TOKEN` in the web service environment and restart the service when it is idle. The web token controls access to the app. The BotFather token connects the app to Telegram.
3. Open **More → Telegram bot**, paste the BotFather token, and select **Test connection**. Confirm the displayed username. If the test reports an existing webhook, remove it before using polling. Testing leaves the token in the form until you save it.
4. Under **Model static/dynamic**, choose **Static** for one model and a model-specific Thinking setting, or **Dynamic** to assign installed models to text, images, voice and audio, video, and task commands. You can reuse a model across routes. Dynamic uses automatic thinking. **Run on** applies to all routes. Auto prefers CPU and allows tested GPU combinations in **More → Settings → Processor mode**. Existing CPU and GPU selections stay pinned. Optionally add bot instructions. Under **Access**, enter numeric Telegram user IDs for **Allowed users only**, or choose **Anyone in a private chat** to accept messages from anyone who finds the bot.
5. Set the inactivity timeout and reply limit. Check **Enable bot**, select **Save**, and send the bot a private text message.

The worker polls Telegram over outbound HTTPS. The web app can stay on the local network.

## Camera alerts

Open **More → Settings → Notifications** to check whether the bot is enabled
and how many contacts are eligible. **Configure Telegram bot** opens the same
settings as **More → Telegram bot**.

Under **Camera alerts**, expand a saved camera, select individual Telegram
contacts and choose **Save recipients**. Each camera has its own list. For a
public bot, ask contacts to message the bot privately, then select **Refresh**.
For restricted access, check the allowed user IDs. Blocked users are excluded.
Use **Edit notification rules** to set conditions and cooldowns. Camera tests
and retests stay silent.

Thinking and transcription progress messages remain automatic. Reminders and
task results still go to the originating conversation.

## Conversations and replies

- The **Temperature** slider applies to bot replies in Static and Dynamic mode. Leave **Use model default** selected to keep the temperature configured by the selected Ollama model.

- Each private Telegram conversation has its own local memory. It keeps up to six recent successful exchanges and drops the oldest exchanges when the next request needs more context.
- Local memory clears after 30 minutes of inactivity by default. You can set the timeout from 1 to 1,440 minutes. Use `/reset` to clear the current conversation’s memory immediately. Previously delivered messages remain in Telegram.
- Use `/fast_mode` to use configured per-route fallback models for this conversation. Routes without a configured fallback continue using their default model. This mode expires with the conversation’s local memory; `/reset` also clears it. Use `/smart_mode` to return to the default models before then.
- `/start` and `/help` list the bot’s commands. The same commands are available in Telegram’s command menu in private chats. Regular web chat commands such as `/context` and `/compact` are outside the bot’s command set.
- Dynamic mode routes from the Telegram message type. An attachment and its caption go together to the corresponding media model. An ordinary text follow-up goes to the text model with recent conversation history, including earlier captions and answers. To have the bot inspect an attachment again, use Telegram’s **Reply** on the original attachment and type your question. The bot downloads it again and sends it to the configured media model.
- Use Telegram’s **Reply** on a text message in the same chat to give the model that text even after the bot’s conversation memory expires. If you select a quote, the model receives just that excerpt. The replied-to text is also saved with the turn in the bot’s expiring history so follow-up questions can refer to it.
- The reply setting ranges from 32 to 4,096 tokens and defaults to 512. **Auto** leaves the thinking mode at the model default. With Auto or an enabled mode, the bot adds 1,024 tokens to the combined Ollama generation budget and applies an estimated token cap to visible text. Ollama can still use the combined budget on thinking. With **Off**, the reply budget is the entire generation ceiling. The bot reduces the configured reply budget when the prompt and safety margin leave less room in the available context.
- If Ollama emits thinking, the bot sends one short status line such as “Let me think…”. This also happens when a model emits thinking despite **Off**. The status line contains a stock phrase. The reply is delivered as plain text, split across Telegram messages when needed.

## Photos, audio, and video

Send a photo to a vision-capable model, or a Telegram voice note or audio file
to an audio-capable model. A caption tells the model what to do. With no caption,
the bot describes the photo or listens and responds to the audio. If the clip
contains no request, the bot asks the model to transcribe it.

Regular Telegram videos and video circles work with vision-capable models.
The bot samples up to three frames in chronological order across a clip of
up to 30 seconds. With a model that also supports audio, it includes the
soundtrack when present. Actions between frames may be missed. Video decoding
uses `ffprobe` and `ffmpeg` on the server.

The bot checks model capabilities before downloading. Each file is capped at
8 MiB. Recordings up to three minutes are supported. Audio longer than 30 seconds
is transcribed in clips of at most 30 seconds, with cuts near quiet points when
possible. The bot updates one progress message (for example, “1:30 of 2:40 have
been transcribed”). If you ask about a sound in the caption, the model receives
the original audio and caption together for each clip. The reply uses the
combined speech and sound observations. Telegram audio requires `ffmpeg` on
the server to convert it to the 16 kHz mono PCM WAV used by Ollama. Attachment bytes
are passed to the model for that reply. The bot retains the caption, attachment
type, and answer in ordinary expiring conversation history.

## Telegram compared with the web chat

| Area | Telegram bot | Main web chat |
|---|---|---|
| Model selection | One installed model in Static, or installed models by message type in Dynamic. Configured fallback models can be selected for the current expiring conversation with `/fast_mode`; `/smart_mode` returns to defaults. Bot instructions apply to every route. | Model and settings per saved chat. |
| Thinking controls | Same model-specific options and validation. Telegram shows a stock status line when it receives thinking chunks. | Shows streamed thinking and answer text in the browser. |
| Repetition protection | Same streaming loop detector for thinking and answer text. A detected loop ends the run and the bot sends its generic failure message. | Shares that detector. The web flow can also save partial output and apply its existing targeted recovery paths. |
| Context and RAM | Context is sized to the request, up to 8,192 tokens for text and audio, 12,288 for video, or 16,384 for photos. Photo requests above 8,192 require verified model and RAM estimates. The bot drops old exchanges when needed and explains any remaining context or memory limit. | App context policy, context compaction, and interactive context expansion where available. |
| History | Separate, expiring memory per Telegram conversation. Bot conversations stay outside the browser’s saved chat history and app inference traces. | Persistent chats with saved attempts, titles, branches, and diagnostic traces. |
| Tools and input | Private text, photos, voice notes, audio files, and short videos or video circles with model capability checks. Models that support tool calling get calculator, date/time, ham-radio reference, and weather. | App tools, coding workspace, and model-supported photo, audio, and video attachments. |
| Reply delivery and recovery | Final plain-text replies, plus the optional thinking status. The worker deduplicates incoming Telegram updates and can retry a queued outgoing answer without running the model again. If a restart interrupts inference, the bot reports a failure and the user can resend. | Live answer streaming, cursor-based reconnect, saved attempts, Retry, Stop, prompt editing, and read-aloud. |

## Workload and local storage

Telegram uses a fixed server-side tool allowlist. Each reply can execute up to
three tool requests in one round. The bot validates calls against the tool
schemas and gives the results to Ollama for a final answer. Date/time defaults
to UTC when the request omits a time zone. File access, workspace actions,
Wikipedia, and browser checks are outside the Telegram tool set.

Telegram weather requires a city or coordinates. It uses Open-Meteo geocoding
without a server-country hint, then gets the forecast from Open-Meteo or MET
Norway. The bot skips configured server location and IP geolocation. The bot
allows one weather lookup per reply with a six-second provider request budget.
Weather providers see the server IP and the lookup location.

Static mode handles one generation at a time. In Dynamic, two distinct models
can serve different conversations through the shared [processor scheduler](README.md#cpu-and-gpu-selection).
The scheduler checks the actual routed model, including a fast or memory
fallback, and its context size. A busy CPU can be joined by a selected GPU
model when the workload pair has passed the overlap benchmark. Messages in
one conversation are processed and delivered in order. A separate poller
receives Telegram updates in batches of up to eight. The local inbox holds up
to 32 messages, with further updates held by Telegram until space opens.
Web requests can queue while Telegram is generating. The access list controls
who can use this capacity.

The bot token, queued updates, unsent replies, and conversation memory live in the private SQLite file `.telegram/bot.sqlite3`. Set `OLLAMA_TELEGRAM_DB` to use a different local path. **Remove saved token** disables the bot and clears its local conversation memory and queue. The browser never receives the stored token back from the settings API.

If the connection test succeeds but the bot stays silent, check **Enable bot**, the saved token indicator, the access list, and whether you are messaging it privately. If the bot says it could not finish, try a lower Thinking mode or **Off** where supported. That message also covers failures such as insufficient context or RAM, repeated output, or an unavailable Ollama response.

The browser settings endpoints are listed in the [OpenAPI spec](openapi.yaml).

## Usage counters

Open **Computer load → Telegram bot usage** to see messages waiting locally
for a generation slot, users active within the
configured idle timeout, plus total connections and unique users for all time,
this month, this week, today, and this hour. A connection starts when the bot
accepts a user’s first private text message or their first one after the idle
timeout. Follow-up messages within that session keep the user active. Unique
users count each sender once per period in which they started a connection.

Time windows follow the server’s local calendar and weeks start on Monday.
Counting begins when this feature is installed. The counters survive restarts
and conversation expiry. Usage records contain sender identifiers and timestamps,
and the dashboard exposes aggregate counts.

## Debugging

On the machine running the app, follow the Telegram worker’s structured logs:

```sh
journalctl --user -u ollama-chat.service -o cat --grep='^telegram_bot ' -f
```

Events for a message share the same `update_id`. Check `ollama_finished` for the
stop reason, output counts, and number of tool calls. A `tool_executed` event shows
which allowed tool ran and whether it succeeded. `generation_failed` records
errors such as an empty reply, repetition, or context rejection.
`reply_delivered` and `delivery_failed` show what happened after generation.
Logs contain metadata only. The bot token, Telegram account and chat IDs,
prompts, replies, thinking text, and tool arguments and results stay out of
the journal.

## Scheduled tasks

Send `/task` for the format, `/task list` to list pending tasks, or
`/task cancel ID` to cancel before a result is ready. The bot accepts one-shot
reminders and weather lookups triggered by a future time with a timezone offset,
a relative delay such as `/task in 20m | remind | Почистить зубы`, or the next
ordinary message. The delay starts when you send the command. Each sender has a separate quota and task list.
Send `/task` followed by natural language to authorize one task directly. The
bot parses common English and Russian requests directly and uses the task command
model in Dynamic mode or the single Static model as a fallback. It saves the task only after validating the action, time,
and details. If a recognized request is missing its time, reply with the time
alone within 15 minutes, or send `/task cancel draft` to discard it. A normal chat message can still produce a draft
for you to review and submit.
Scheduled results are separate from bot conversation memory, so `/reset`
clears conversation context and leaves schedules in place. A paused bot
retries delivery after it is enabled, provided the original bot credentials
and sender authorization still match.

To debug a task, follow the structured task and Telegram logs together:

```sh
journalctl --user -u ollama-chat.service -o cat --grep='^(scheduled_task|telegram_bot) ' -f
```

For a model draft, look for `task_draft_prepared` or `task_draft_rejected`
with the Telegram update ID. For a submitted command, the same update ID is
the task log's `trace_id` (web commands use the HTTP request ID). Follow
`task_id` from `task_created` through the execution and delivery events.
The task records include validation reason codes, argument types and lengths,
and action names from the allowlist. Reminder text, locations, expressions,
chat and sender IDs, and tokens are excluded from these task records.

For free-form commands, `task_interpretation_finished` records the model's
outcome. If its proposed task fails verification, `task_grounding_failed`
lists the specific action, timing, or details checks that failed. Correlate
these events with `command_rejected` using the same `trace_id`.
`task_model_output_invalid` identifies malformed structured responses without
logging their values or unexpected keys.
