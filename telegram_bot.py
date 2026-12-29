"""Local Telegram polling, isolated conversation storage, and reply delivery."""
import json
import logging
import os
import random
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import requests
from execution_device import gpu_layers

from telegram_media import TelegramMediaError, message_media
from task_language import common_task, standalone_trigger
from scheduled_tasks import bot_scope, is_command, is_free_form_command

MODEL_ROUTES = {'text': 'Text', 'vision': 'Image', 'audio': 'Voice and audio',
                'video': 'Video', 'task': 'Task commands'}
MEDIA_CAPABILITIES = {'vision': 'vision', 'audio': 'audio', 'video': 'vision'}
ROUTE_CAPABILITIES = {'text': 'completion', 'vision': 'vision', 'audio': 'audio',
                      'video': 'vision', 'task': 'completion'}
DEFAULTS = {
    'enabled': False, 'model': '', 'device': 'auto', 'thinking': 'auto', 'instructions': '', 'allow_all': False,
    'allowed_users': [], 'blocked_users': [], 'idle_minutes': 30, 'max_output_tokens': 512,
    'model_mode': 'static', 'models': {}, 'fallback_models': {}, 'temperature': None,
}
TOKEN_PATTERN = re.compile(r'[0-9]+:[A-Za-z0-9_-]{20,128}')
QUEUE_LIMIT = 8
INBOX_CAPACITY = 32
FAILURE_REPLY = 'The local model could not finish this reply. Try sending your message again.'
THINKING_REPLIES = (
    'Let me think…',
    'Give me a moment…',
    'Let me work through that…',
    'I’m thinking it through…',
)
COMMANDS = (
    ('start', 'Show the command list'),
    ('help', 'Show help and examples'),
    ('fast_mode', 'Use configured fallback models until the conversation expires'),
    ('smart_mode', 'Use the default models for this conversation'),
    ('reset', 'Clear conversation memory'),
)
FAST_MODE_COMMANDS = {'/fast_mode'}
SMART_MODE_COMMANDS = {'/smart_mode'}
TASK_COMMAND = ('task', 'Schedule, list, or cancel tasks')

LOGGER = logging.getLogger('ollama.telegram')


def log_telegram(event, **fields):
    LOGGER.info('telegram_bot %s', json.dumps({'event': event, **fields}, ensure_ascii=True))


class TelegramError(RuntimeError):
    def __init__(self, message, *, permanent=False, code=None, http_status=None):
        super().__init__(message)
        self.permanent = permanent
        self.code = code
        self.http_status = http_status


_HTTP_SESSIONS = threading.local()


def telegram_http():
    session = getattr(_HTTP_SESSIONS, 'session', None)
    if session is None:
        session = _HTTP_SESSIONS.session = requests.Session()
    return session


def telegram_call(token, method, *, request_timeout=(4, 25), **params):
    # Never propagate requests exceptions containing the credential-bearing URL.
    status = None
    try:
        response = telegram_http().post(f'https://api.telegram.org/bot{token}/{method}',
                                 json=params, timeout=request_timeout, allow_redirects=False)
        status = response.status_code
        data = response.json()
        if response.ok and isinstance(data, dict) and data.get('ok'):
            return data['result']
        if method == 'sendMessage' and response.status_code in (400, 403, 404):
            raise TelegramError('Telegram cannot deliver this reply.', permanent=True, http_status=status)
    except requests.Timeout:
        raise TelegramError('Telegram request timed out.', code='telegram_timeout') from None
    except (requests.RequestException, ValueError, KeyError):
        pass
    raise TelegramError('Telegram did not accept the request or could not be reached.', http_status=status)


def validate_settings(body, previous):
    if not isinstance(body, dict):
        raise ValueError('Supply Telegram settings as a JSON object.')
    settings = {key: body.get(key, previous[key]) for key in DEFAULTS}
    mode = settings['model_mode']
    if mode not in ('static', 'dynamic'):
        raise ValueError('Choose Static or Dynamic model selection.')
    updates = settings['models']
    if (not isinstance(updates, dict) or any(
            key not in MODEL_ROUTES or not isinstance(value, str) or len(value) > 200
            for key, value in updates.items())):
        raise ValueError('Supply model names for the supported Telegram routes.')
    settings['models'] = {**previous['models'], **updates}
    fallbacks = settings['fallback_models']
    if (not isinstance(fallbacks, dict) or any(
            key not in MODEL_ROUTES or not isinstance(value, str) or len(value) > 200
            for key, value in fallbacks.items())):
        raise ValueError('Supply fallback model names for supported Telegram routes.')
    settings['fallback_models'] = {**previous.get('fallback_models', {}), **fallbacks}
    if settings['device'] != 'auto':
        gpu_layers(settings['device'])
    if settings['model'] != previous['model'] and 'thinking' not in body:
        settings['thinking'] = 'auto'
    for key in ('enabled', 'allow_all'):
        if not isinstance(settings[key], bool):
            raise ValueError(f'{key} must be a boolean.')
    for key, maximum in (('model', 200), ('instructions', 4000)):
        if not isinstance(settings[key], str) or len(settings[key]) > maximum:
            raise ValueError(f'{key} must contain at most {maximum} characters.')
    for key, low, high in (('idle_minutes', 1, 1440), ('max_output_tokens', 32, 12288)):
        if type(settings[key]) is not int or not low <= settings[key] <= high:
            raise ValueError(f'{key} must be between {low} and {high}.')
    temperature = settings['temperature']
    if temperature is not None:
        if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
            raise ValueError('Temperature must be between 0 and 2, or null for the model default.')
        settings['temperature'] = float(temperature)
    for key in ('allowed_users', 'blocked_users'):
        users = settings[key]
        if (not isinstance(users, list) or len(users) > 100
                or any(type(user) is not int or not 0 < user < 2**52 for user in users)):
            raise ValueError('Supply up to 100 numeric Telegram user IDs.')
        settings[key] = sorted(set(users))
    token = body.get('token', previous['token'])
    if not isinstance(token, str) or (token and not TOKEN_PATTERN.fullmatch(token)):
        raise ValueError('Enter a valid Telegram bot token.')
    required = (settings['model'],) if mode == 'static' else (
        settings['models'].get(route) for route in MODEL_ROUTES)
    if settings['enabled'] and (not token or not all(required)):
        raise ValueError('Select a model and save a bot token before enabling.')
    if settings['enabled'] and not (settings['allow_all'] or settings['allowed_users']):
        raise ValueError('Add an allowed Telegram user ID or allow anyone.')
    return {**settings, 'token': token}


def split_reply(text):
    while text:
        # Count astral characters conservatively as two UTF-16 units.
        units = 0
        for end, character in enumerate(text):
            units += 2 if ord(character) > 0xFFFF else 1
            if units > 4096:
                break
        else:
            yield text
            return
        boundary = text.rfind('\n', end // 2, end)
        end = boundary + 1 if boundary >= 0 else end
        yield text[:end]
        text = text[end:]


class TelegramBot:
    def __init__(self, path: Path, generate, reserve, release, *, tasks=None, task_interpreter=None, on_generated=None):
        self.path = path
        self._schema_lock = threading.Lock()
        self._schema_ready = False
        self._claims_lock = threading.Lock()
        self._claimed_chats = set()
        self._command_token = None
        self._command_retry_at = 0
        self.generate = generate
        self.reserve = reserve
        self.release = release
        self.tasks = tasks
        self.task_interpreter = task_interpreter
        self.on_generated = on_generated
        self.wake = threading.Event()
        self.poll_wake = threading.Event()
        self.thread = None
        self.poll_error = False
        self.status = 'Stopped'

    @contextmanager
    def database(self, *, timeout=5):
        if not self._schema_ready or not self.path.is_file():
            if not self.path.is_file():
                self._schema_ready = False
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            descriptor = os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(descriptor)
        db = sqlite3.connect(self.path, timeout=timeout)
        db.row_factory = sqlite3.Row
        try:
            with db:
                if not self._schema_ready:
                    with self._schema_lock:
                        if not self._schema_ready:
                            db.executescript("""
                                CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, settings TEXT, cursor INTEGER);
                                CREATE TABLE IF NOT EXISTS sessions (
                                    chat INTEGER PRIMARY KEY, seen REAL, history TEXT,
                                    reply_mode TEXT NOT NULL DEFAULT 'default'
                                );
                                CREATE TABLE IF NOT EXISTS inbox (
                                    id INTEGER PRIMARY KEY, chat INTEGER, sender INTEGER, text TEXT, arrived REAL,
                                    state TEXT DEFAULT 'pending', reply TEXT, part INTEGER DEFAULT 0,
                                    media TEXT, reply_context TEXT
                                );
                                CREATE TABLE IF NOT EXISTS usage_activity (
                                    sender INTEGER PRIMARY KEY, last_seen REAL NOT NULL
                                );
                                CREATE TABLE IF NOT EXISTS usage_connections (
                                    sender INTEGER NOT NULL, connected_at REAL NOT NULL
                                );
                                CREATE TABLE IF NOT EXISTS notification_contacts (
                                    sender INTEGER PRIMARY KEY, name TEXT NOT NULL, username TEXT NOT NULL
                                );
                                CREATE INDEX IF NOT EXISTS usage_connections_time ON usage_connections(connected_at);
                            """)
                            db.execute('BEGIN IMMEDIATE')
                            columns = {column['name'] for column in db.execute('PRAGMA table_info(inbox)')}
                            if 'media' not in columns:
                                db.execute('ALTER TABLE inbox ADD COLUMN media TEXT')
                            if 'reply_context' not in columns:
                                db.execute('ALTER TABLE inbox ADD COLUMN reply_context TEXT')
                            session_columns = {column['name'] for column in db.execute('PRAGMA table_info(sessions)')}
                            if 'reply_mode' not in session_columns:
                                db.execute("ALTER TABLE sessions ADD COLUMN reply_mode TEXT NOT NULL DEFAULT 'default'")
                            db.commit()
                            self._schema_ready = True
                db.execute('PRAGMA secure_delete=ON')
                yield db
        finally:
            db.close()

    @staticmethod
    def config(db):
        row = db.execute('SELECT settings, cursor FROM config WHERE id=1').fetchone()
        return ({**DEFAULTS, **json.loads(row['settings'])}, row['cursor']) if row else ({**DEFAULTS, 'token': ''}, 0)

    def settings(self):
        with self.database() as db:
            return self.config(db)[0]

    def notification_targets(self):
        """Return eligible, individually selectable recipients for the current bot."""
        with self.database() as db:
            db.execute('BEGIN')
            settings, _ = self.config(db)
            rows = db.execute('SELECT a.sender, a.last_seen, c.name, c.username '
                              'FROM usage_activity a LEFT JOIN notification_contacts c ON c.sender=a.sender '
                              'ORDER BY a.last_seen DESC').fetchall()
            known = {row['sender']: row for row in rows if 0 < row['sender'] < 2**52}
            eligible = list(dict.fromkeys([*settings['allowed_users'],
                                           *(known if settings['allow_all'] else [])]))
            contacts = []
            for identifier in eligible:
                if not self.allowed(settings, identifier):
                    continue
                row = known.get(identifier)
                contacts.append({'id': identifier, 'name': (row['name'] or '') if row else '',
                                 'username': (row['username'] or '') if row else '',
                                 'known': row is not None})
            return settings, contacts

    def user_contacts(self):
        settings = self.settings()
        allowed, blocked = set(settings['allowed_users']), set(settings.get('blocked_users', []))
        with self.database() as db:
            rows = db.execute('SELECT sender, name, username FROM notification_contacts '
                              'ORDER BY name, username, sender').fetchall()
        return [{'id': row['sender'], 'name': row['name'], 'username': row['username'],
                 'allowed': row['sender'] in allowed, 'blocked': row['sender'] in blocked}
                for row in rows]

    @staticmethod
    def record_notification_contact(db, sender):
        name = ' '.join(str(sender.get(key) or '').strip() for key in ('first_name', 'last_name')).strip()[:160]
        username = str(sender.get('username') or '').strip()[:64]
        db.execute('INSERT OR REPLACE INTO notification_contacts VALUES (?, ?, ?)',
                   (sender['id'], name, username))

    def save(self, body, installed_models, *, validate_thinking, capabilities=None):
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            previous, cursor = self.config(db)
            settings = validate_settings(body, previous)
            if settings['model_mode'] == 'dynamic':
                settings['thinking'] = previous['thinking'] if settings['model'] == previous['model'] else 'auto'
                if settings['enabled']:
                    profiles = {}
                    for route, label in MODEL_ROUTES.items():
                        model = settings['models'][route]
                        if model not in installed_models:
                            raise ValueError(f'{label}: choose an installed model.')
                        required = ROUTE_CAPABILITIES[route]
                        if required and capabilities:
                            if model not in profiles:
                                profiles[model] = capabilities(model)
                            if required not in profiles[model]:
                                raise ValueError(f'{label}: {model} must support {required}.')
            elif settings['enabled'] and settings['model'] not in installed_models:
                raise ValueError('Choose an installed model.')
            elif 'thinking' in body:
                settings['thinking'] = validate_thinking(settings['model'], settings['thinking'])
            if settings['enabled'] and capabilities:
                models_to_check = [(route, settings['fallback_models'].get(route, ''))
                                   for route in MODEL_ROUTES]
                if settings['model_mode'] == 'static':
                    models_to_check.append(('text', settings['model']))
                profiles = {}
                for route, model in models_to_check:
                    if not model:
                        continue
                    if model not in installed_models:
                        raise ValueError(f'{MODEL_ROUTES[route]} fallback: choose an installed model.')
                    if model not in profiles:
                        profiles[model] = capabilities(model)
                    required = ROUTE_CAPABILITIES[route]
                    if required not in profiles[model]:
                        raise ValueError(f'{MODEL_ROUTES[route]} model {model} must support {required}.')
            if previous['token'] != settings['token']:
                cursor = 0
                db.execute('DELETE FROM sessions')
                db.execute('DELETE FROM inbox')
                db.execute('DELETE FROM usage_activity')
                db.execute('DELETE FROM notification_contacts')
            db.execute('INSERT OR REPLACE INTO config VALUES (1, ?, ?)', (json.dumps(settings), cursor))
        self.wake.set()
        self.poll_wake.set()
        return settings

    def public_settings(self):
        settings = self.settings()
        status = ('Telegram polling temporarily unavailable'
                  if self.status == 'Listening' and self.poll_error else self.status)
        return {**{key: settings[key] for key in DEFAULTS}, 'token_saved': bool(settings['token']),
                'status': status}

    def usage_metrics(self, now=None):
        now = time.time() if now is None else now
        local = datetime.fromtimestamp(now)
        day = local.replace(hour=0, minute=0, second=0, microsecond=0)
        starts = {
            'all_time': None,
            'month': day.replace(day=1),
            'week': day - timedelta(days=day.weekday()),
            'day': day,
            'hour': local.replace(minute=0, second=0, microsecond=0),
        }
        # One read snapshot keeps active and period counts consistent with the queue.
        with self.database(timeout=0.2) as db:
            db.execute('BEGIN')
            settings, _ = self.config(db)
            idle = settings['idle_minutes']
            active = db.execute('SELECT COUNT(*) FROM usage_activity WHERE last_seen > ?',
                                (now - idle * 60,)).fetchone()[0] if settings['enabled'] else 0
            queued = 0
            if settings['enabled']:
                waiting = db.execute("SELECT sender FROM inbox WHERE state='pending' AND arrived > ?",
                                     (now - idle * 60,))
                queued = sum(self.allowed(settings, row['sender']) for row in waiting)
            periods = {}
            for name, start in starts.items():
                base = 'SELECT COUNT(*), COUNT(DISTINCT sender) FROM usage_connections'
                counts = (db.execute(base).fetchone() if start is None else
                          db.execute(base + ' WHERE connected_at >= ?', (start.timestamp(),)).fetchone())
                periods[name] = {'connections': counts[0], 'unique_users': counts[1]}
        return {'active_users': active, 'queued_messages': queued,
                'idle_minutes': idle, 'periods': periods}

    @staticmethod
    def record_activity(db, sender, seen, idle_minutes):
        previous = db.execute('SELECT last_seen FROM usage_activity WHERE sender=?', (sender,)).fetchone()
        if previous is None or seen - previous['last_seen'] >= idle_minutes * 60:
            db.execute('INSERT INTO usage_connections VALUES (?, ?)', (sender, seen))
        db.execute('INSERT OR REPLACE INTO usage_activity VALUES (?, ?)', (sender, seen))

    @staticmethod
    def allowed(settings, sender):
        return (sender not in settings.get('blocked_users', [])
                and (settings['allow_all'] or sender in settings['allowed_users']))

    def receive(self, settings, cursor, limit=QUEUE_LIMIT):
        updates = telegram_call(settings['token'], 'getUpdates', offset=cursor, limit=limit,
                                timeout=15, allowed_updates=['message'])
        if not updates:
            return
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            current, cursor = self.config(db)
            if current['token'] != settings['token'] or not current['enabled']:
                return
            seen = time.time()
            for update in updates:
                identifier = update['update_id']
                if identifier < cursor:
                    continue
                message = update.get('message', {})
                chat, sender = message.get('chat', {}), message.get('from', {})
                text = message.get('text', '').strip()
                media = message_media(message)
                reply_context = None
                if media:
                    text = (message.get('caption') or '').strip()
                elif text and not text.startswith('/'):
                    original = message.get('reply_to_message') or {}
                    if original.get('chat', {}).get('id') == chat.get('id'):
                        if current['model_mode'] == 'dynamic':
                            media = message_media(original)
                        if original.get('text'):
                            quote = (message.get('quote') or {}).get('text')
                            reply_context = (quote or original['text']).strip()[:4096] or None
                if (chat.get('type') == 'private' and isinstance(chat.get('id'), int)
                        and isinstance(sender.get('id'), int) and not sender.get('is_bot') and (text or media)):
                    self.record_notification_contact(db, sender)
                    if self.allowed(current, sender['id']):
                        inserted = db.execute('INSERT OR IGNORE INTO inbox (id, chat, sender, text, arrived, media, reply_context) VALUES (?, ?, ?, ?, ?, ?, ?)',
                                   (identifier, chat['id'], sender['id'], text[:4096], message.get('date', time.time()),
                                    json.dumps(media) if media else None, reply_context))
                        if inserted.rowcount:
                            self.record_activity(db, sender['id'], seen, current['idle_minutes'])
                            if self.tasks is not None and (media or (not text.startswith('/') and not standalone_trigger(text))):
                                self.tasks.on_message('telegram', bot_scope(current['token'], sender['id']),
                                                      chat['id'], seen)
            db.execute('UPDATE config SET cursor=? WHERE id=1',
                       (max(cursor, max(update['update_id'] for update in updates) + 1),))
        self.wake.set()

    def next_item(self, excluded=()):
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            settings, cursor = self.config(db)
            cutoff = time.time() - settings['idle_minutes'] * 60
            db.execute('DELETE FROM sessions WHERE seen <= ?', (cutoff,))
            placeholders = ','.join('?' for _ in excluded)
            eligible = f'chat NOT IN ({placeholders})' if excluded else '1'
            db.execute(f'DELETE FROM inbox WHERE arrived <= ? AND {eligible}', (cutoff, *excluded))
            return settings, cursor, db.execute(
                f'SELECT * FROM inbox WHERE {eligible} ORDER BY id LIMIT 1', excluded).fetchone()

    def reply_mode(self, chat):
        with self.database() as db:
            row = db.execute('SELECT reply_mode FROM sessions WHERE chat=?', (chat,)).fetchone()
        return row['reply_mode'] if row and row['reply_mode'] in ('default', 'fast') else 'default'

    @staticmethod
    def mode_command(text):
        stripped = text.strip()
        command = stripped.split(maxsplit=1)[0].lower() if stripped else ''
        command = command.split('@', 1)[0]
        if command in FAST_MODE_COMMANDS:
            return 'fast'
        if command in SMART_MODE_COMMANDS:
            return 'default'
        return None

    def deliver(self, token, item):
        parts = item['part']
        for index, part in enumerate(split_reply(item['reply'])):
            if index < item['part']:
                continue
            current = self.settings()
            if current['token'] != token or not current['enabled'] or not self.allowed(current, item['sender']):
                return
            try:
                telegram_call(token, 'sendMessage', chat_id=item['chat'], text=part,
                              link_preview_options={'is_disabled': True})
            except TelegramError as exc:
                log_telegram('delivery_failed', update_id=item['id'], part=index + 1,
                             permanent=exc.permanent, http_status=exc.http_status, code=exc.code)
                if not exc.permanent:
                    raise
                self.discard(token, item['id'])
                return
            with self.database() as db:
                db.execute('BEGIN IMMEDIATE')
                if self.config(db)[0]['token'] == token:
                    db.execute('UPDATE inbox SET part=? WHERE id=?', (index + 1, item['id']))
            parts = index + 1
        self.discard(token, item['id'])
        log_telegram('reply_delivered', update_id=item['id'], parts=parts)

    def discard(self, token, identifier):
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            if self.config(db)[0]['token'] == token:
                db.execute('DELETE FROM inbox WHERE id=?', (identifier,))
        self.poll_wake.set()

    def task_input(self, token, item):
        if item['media']:
            return None
        text = item['text']
        if is_command(text):
            return text
        replay_source = str(item['id']) if item['state'] == 'running' else None
        if self.tasks and self.tasks.continuation('telegram', bot_scope(token, item['sender']),
                                                 item['chat'], text, replay_source=replay_source):
            return f'/task {text}'
        return None

    def task_needs_model(self, token, item, text):
        if not self.task_interpreter or not is_free_form_command(text):
            return False
        argument = text[5:].strip()
        parsed = common_task(argument)
        return not (parsed or self.tasks.continuation('telegram', bot_scope(token, item['sender']), item['chat'], argument,
                                               replay_source=str(item['id']) if item['state'] == 'running' else None))

    @staticmethod
    def model_route(item, task_input):
        if task_input is not None:
            return 'task'
        return json.loads(item['media'])['kind'] if item['media'] else 'text'

    def answer(self, settings, item, *, task_input=None, task_needs_model=False):
        token = settings['token']
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            current, _ = self.config(db)
            if current['token'] != token or not current['enabled'] or not self.allowed(current, item['sender']):
                return
            session = db.execute('SELECT history FROM sessions WHERE chat=?', (item['chat'],)).fetchone()
            history = json.loads(session['history']) if session else []
            db.execute("UPDATE inbox SET state='running' WHERE id=?", (item['id'],))
        # Use the same routing snapshot for admission and inference.
        current = settings
        text = item['text']
        media = json.loads(item['media']) if item['media'] else None
        reset = not media and text == '/reset'
        requested_mode = self.mode_command(text) if not media else None
        success = False
        if task_input is None and not media and self.tasks is not None and is_command(text):
            task_input = text
        if task_input is not None:
            scope = bot_scope(token, item['sender'])
            def interpret(mode, request):
                result = self.task_interpreter(mode, request, model=current['model'], device=current['device'])
                latest = self.settings()
                if latest['token'] != token or not latest['enabled'] or not self.allowed(latest, item['sender']):
                    raise RuntimeError('Telegram task authorization changed')
                return result

            reply = self.tasks.command('telegram', scope, item['chat'], task_input, source=str(item['id']),
                                       trace_id=item['id'], relative_base=item['arrived'],
                                       interpret=interpret if task_needs_model else None)
            if reply.startswith(('Task scheduled:', 'Task recorded:')):
                # A following message can already be in the same polled batch.
                with self.database() as db:
                    following = db.execute("""SELECT 1 FROM inbox WHERE id > ? AND sender=? AND chat=?
                                            AND state='pending' AND text NOT LIKE '/%' LIMIT 1""",
                                           (item['id'], item['sender'], item['chat'])).fetchone()
                if following:
                    self.tasks.on_message('telegram', scope, item['chat'], time.time())
        elif reset:
            reply = 'Conversation cleared.'
        elif requested_mode is not None:
            reply = ('Fast mode enabled for this conversation. I’ll use configured fallback models until the conversation expires or you reset it.'
                     if requested_mode == 'fast' else
                     'Default mode enabled for this conversation.')
        elif not media and text in ('/start', '/help'):
            commands = COMMANDS + (TASK_COMMAND,) if self.tasks is not None else COMMANDS
            command_list = '\n'.join(f'/{name} — {description}' for name, description in commands)
            reply = 'Send text, a photo, an audio clip, or a short video to chat.\n\n' + command_list
            if self.tasks is not None:
                reply += '\n\nUse /task list to see pending tasks or /task cancel ID to cancel one.'
        elif item['state'] == 'running':
            reply = FAILURE_REPLY
            log_telegram('generation_interrupted', update_id=item['id'])
        else:
            notified = False
            started = time.monotonic()

            def log_event(event, **fields):
                log_telegram(event, update_id=item['id'], **fields)

            log_event('generation_started', model=current['model'], thinking=current['thinking'],
                      device=current['device'],
                      input_chars=len(text), history_messages=len(history),
                      reply_budget=current['max_output_tokens'], media_kind=media['kind'] if media else None)

            def on_thinking(chunk):
                nonlocal notified
                if notified or not chunk.strip():
                    return
                notified = True
                try:
                    latest = self.settings()
                    if (latest['token'] == token and latest['enabled']
                            and self.allowed(latest, item['sender'])):
                        telegram_call(token, 'sendMessage', chat_id=item['chat'],
                                      text=random.choice(THINKING_REPLIES), request_timeout=(2, 3))
                except (TelegramError, sqlite3.Error, OSError) as exc:
                    log_event('thinking_notice_failed', error_type=type(exc).__name__,
                              http_status=getattr(exc, 'http_status', None))

            progress_message_id = None

            def on_audio_progress(completed, total):
                nonlocal progress_message_id
                def timestamp(seconds):
                    minutes, seconds = divmod(round(seconds), 60)
                    return f'{minutes}:{seconds:02d}'

                try:
                    latest = self.settings()
                    if (latest['token'] != token or not latest['enabled']
                            or not self.allowed(latest, item['sender'])):
                        return
                    progress = f'{timestamp(completed)} of {timestamp(total)} have been transcribed'
                    if progress_message_id is None:
                        message = telegram_call(token, 'sendMessage', chat_id=item['chat'], text=progress,
                                                request_timeout=(2, 3))
                        progress_message_id = message['message_id']
                    else:
                        telegram_call(token, 'editMessageText', chat_id=item['chat'], text=progress,
                                      message_id=progress_message_id, request_timeout=(2, 3))
                except (TelegramError, sqlite3.Error, OSError, KeyError, TypeError) as exc:
                    log_event('audio_progress_failed', error_type=type(exc).__name__,
                              http_status=getattr(exc, 'http_status', None))

            try:
                media_kwargs = {'media': media} if media else {}
                if media and media['kind'] == 'audio':
                    media_kwargs['on_audio_progress'] = on_audio_progress
                request = text
                if item['reply_context']:
                    quoted_text = json.dumps(item['reply_context'], ensure_ascii=False)
                    request = f'Telegram message being replied to (quoted context): {quoted_text}\n\nNew message:\n{text}'
                try:
                    reply = self.generate(current, history, request, on_thinking=on_thinking,
                                          log_event=log_event, **media_kwargs).strip()
                except TelegramError as exc:
                    fallback = current.get('fallback_model')
                    if exc.code not in ('context_memory', 'context_limit', 'context_unverified') or not fallback or fallback == current['model']:
                        raise
                    log_event('memory_fallback_started', primary_model=current['model'], fallback_model=fallback,
                              code=exc.code)
                    current = {**current, 'model': fallback, 'thinking': 'auto'}
                    reply = self.generate(current, history, request, on_thinking=on_thinking,
                                          log_event=log_event, **media_kwargs).strip()
                if not reply:
                    raise TelegramError('Empty model reply.', code='empty_reply')
            except TelegramMediaError as exc:
                reply = str(exc)
                log_event('media_rejected', media_kind=media['kind'], code=exc.code,
                          stage=exc.stage, error_type=exc.error_type, http_status=exc.http_status,
                          elapsed_ms=round((time.monotonic() - started) * 1000))
            except Exception as exc:
                code = getattr(exc, 'code', None)
                context_error = isinstance(exc, TelegramError) and code in (
                    'context_limit', 'context_memory', 'context_unverified')
                reply = str(exc) if context_error else FAILURE_REPLY
                log_event('generation_failed', error_type=type(exc).__name__, code=code,
                          elapsed_ms=round((time.monotonic() - started) * 1000))
            else:
                success = reply != FAILURE_REPLY
                log_event('generation_finished', reply_chars=len(reply),
                          elapsed_ms=round((time.monotonic() - started) * 1000))
            if success:
                description = {'audio': '[Audio attachment]', 'vision': '[Photo attachment]', 'video': '[Video attachment]'}
                user_text = f"{description[media['kind']]} {request}".strip() if media else request
                history = (history + [{'role': 'user', 'content': user_text},
                                      {'role': 'assistant', 'content': reply}])[-12:]
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            if self.config(db)[0]['token'] != token:
                return
            if reset:
                db.execute('DELETE FROM sessions WHERE chat=?', (item['chat'],))
            elif requested_mode is not None:
                db.execute('INSERT OR REPLACE INTO sessions (chat, seen, history, reply_mode) VALUES (?, ?, ?, ?)',
                           (item['chat'], time.time(), json.dumps(history), requested_mode))
            elif history:
                row = db.execute('SELECT reply_mode FROM sessions WHERE chat=?', (item['chat'],)).fetchone()
                reply_mode = row['reply_mode'] if row and row['reply_mode'] in ('default', 'fast') else 'default'
                db.execute('INSERT OR REPLACE INTO sessions (chat, seen, history, reply_mode) VALUES (?, ?, ?, ?)',
                           (item['chat'], time.time(), json.dumps(history), reply_mode))
            db.execute("UPDATE inbox SET state='reply', reply=?, text='', arrived=?, media=NULL, reply_context=NULL WHERE id=?",
                       (reply, time.time(), item['id']))
        if success and self.on_generated:
            self.on_generated(reply)
        if reset:
            log_telegram('conversation_reset', update_id=item['id'])
        elif requested_mode is not None:
            log_telegram('reply_mode_changed', update_id=item['id'], mode=requested_mode)

    def step(self):
        deferred = set()
        while True:
            with self._claims_lock:
                settings, _, item = self.next_item(tuple(self._claimed_chats | deferred))
                if item is not None:
                    self._claimed_chats.add(item['chat'])
            if item is None:
                return 1 if deferred else self.process_item(settings, None)
            try:
                delay = self.process_item(settings, item)
            finally:
                with self._claims_lock:
                    self._claimed_chats.remove(item['chat'])
            if delay != 1 or settings['model_mode'] == 'static':
                return delay
            deferred.add(item['chat'])

    def process_item(self, settings, item):
        if not settings['enabled']:
            self.status = 'Disabled'
            return 30
        if item is None:
            if not self._claimed_chats:
                self.status = 'Listening'
            return 2
        elif not self.allowed(settings, item['sender']):
            self.discard(settings['token'], item['id'])
        elif item['state'] == 'reply':
            self.status = 'Sending reply'
            self.deliver(settings['token'], item)
        else:
            task_input = self.task_input(settings['token'], item) if self.tasks is not None else None
            task_needs_model = self.task_needs_model(settings['token'], item, task_input) if task_input else False
            if self.tasks is not None and not item['media'] and not task_input and standalone_trigger(item['text']):
                # The preceding inbox item may have created a draft after this update arrived.
                self.tasks.on_message('telegram', bot_scope(settings['token'], item['sender']),
                                      item['chat'], item['arrived'] + 1)
            mode_command = self.mode_command(item['text']) if not item['media'] else None
            local_reply = (item['state'] == 'running' and not task_needs_model
                           or task_input and not task_needs_model
                           or not item['media'] and item['text'] in ('/start', '/help', '/reset')
                           or mode_command is not None)
            if local_reply:
                self.answer(settings, item, task_input=task_input)
                return 0
            dynamic = settings['model_mode'] == 'dynamic'
            route = self.model_route(item, task_input)
            base_model = settings['models'][route] if dynamic else settings['model']
            fallback_model = settings.get('fallback_models', {}).get(route, '')
            reply_mode = self.reply_mode(item['chat'])
            selected_model = fallback_model if reply_mode == 'fast' and fallback_model else base_model
            settings = {**settings, 'model': selected_model,
                        'fallback_model': fallback_model if fallback_model != selected_model else ''}
            if dynamic or (reply_mode == 'fast' and selected_model != base_model):
                settings = {**settings, 'thinking': 'auto'}
            if self.reserve(settings['model'], dynamic):
                self.status = 'Generating'
                try:
                    self.answer(settings, item, task_input=task_input, task_needs_model=task_needs_model)
                finally:
                    self.release(settings['model'])
            else:
                self.status = 'Waiting for Ollama to be free'
                return 1
        return 0

    def poll(self):
        with self.database() as db:
            settings, cursor = self.config(db)
            size = db.execute('SELECT COUNT(*) FROM inbox').fetchone()[0]
        if not settings['enabled']:
            self.poll_error = False
            return 30
        token = settings['token']
        if self._command_token != token and time.monotonic() >= self._command_retry_at:
            commands = COMMANDS + (TASK_COMMAND,) if self.tasks is not None else COMMANDS
            try:
                telegram_call(token, 'setMyCommands', scope={'type': 'all_private_chats'},
                              commands=[{'command': name, 'description': description}
                                        for name, description in commands], request_timeout=(2, 3))
            except TelegramError as exc:
                self._command_retry_at = time.monotonic() + 60
                log_telegram('command_registration_failed', code=exc.code, http_status=exc.http_status)
            else:
                self._command_token = token
                log_telegram('commands_registered')
        slots = INBOX_CAPACITY - size
        if slots <= 0:
            return 2
        self.receive(settings, cursor, min(QUEUE_LIMIT, slots))
        self.poll_error = False
        return 0

    def loop(self):
        while True:
            self.wake.clear()
            try:
                delay = self.step()
            except (TelegramError, sqlite3.Error, OSError, ValueError, KeyError, TypeError) as exc:
                self.status = 'Telegram or local storage temporarily unavailable'
                log_telegram('worker_error', error_type=type(exc).__name__,
                             http_status=getattr(exc, 'http_status', None),
                             code=getattr(exc, 'code', None))
                delay = 5
            self.wake.wait(delay)

    def polling_loop(self):
        while True:
            self.poll_wake.clear()
            try:
                delay = self.poll()
            except (TelegramError, sqlite3.Error, OSError, ValueError, KeyError, TypeError) as exc:
                self.poll_error = True
                log_telegram('polling_error', error_type=type(exc).__name__,
                             http_status=getattr(exc, 'http_status', None),
                             code=getattr(exc, 'code', None))
                delay = 5
            self.poll_wake.wait(delay)

    def start(self):
        if self.thread is None:
            if not LOGGER.handlers:
                LOGGER.addHandler(logging.StreamHandler())
                LOGGER.setLevel(logging.INFO)
                LOGGER.propagate = False
            log_telegram('worker_started')
            self.thread = threading.Thread(target=self.loop, name='telegram-replies', daemon=True)
            self.thread.start()
            threading.Thread(target=self.loop, name='telegram-replies-2', daemon=True).start()
            threading.Thread(target=self.polling_loop, name='telegram-polling', daemon=True).start()
