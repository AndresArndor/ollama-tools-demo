"""Persistent, one-shot tasks with a fixed set of deferred actions."""
import hashlib
import json
from copy import deepcopy
import logging
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime

from task_language import action_phrase, common_task, standalone_trigger, unique_trigger
from tools import calculator, weather_forecast

DRAFT_TTL = 15 * 60
DEFAULT_LIMIT = 5
MAX_LIMIT = 50
DELAY_UNITS = {'s': 1, 'm': 60, 'h': 3600, 'd': 86400}
MAX_DELAY_SECONDS = 365 * DELAY_UNITS['d']
DELAY_PATTERN = re.compile(r'in ([0-9]{1,8})([smhd])', re.I)
ACTIONS = {'web': ('remind', 'weather', 'calculate'), 'telegram': ('remind', 'weather')}

SCHEMA = {'type': 'function', 'function': {
    'name': 'schedule_task',
    'description': ('Draft a /task command for the user to review and send. '
                    'Use only for explicit scheduling requests. Ask for missing details. '
                    'For a delay, use a duration such as in 20m. For example, '
                    '“Напомни мне через 20 минут почистить зубы” uses when="in 20m", '
                    'action="remind", details="почистить зубы". Use an ISO time with an offset '
                    'for an absolute time, or next-message for the next ordinary message.'),
    'parameters': {
        'type': 'object',
        'properties': {
            'when': {'type': 'string', 'description':
                     'Relative delay like in 20m (s/m/h/d), ISO time with offset, or next-message.'},
            'action': {'type': 'string', 'enum': list(ACTIONS['web']),
                       'description': 'Use the exact enum value in every language. Use remind for reminders.'},
            'details': {'type': 'string', 'description': 'Reminder text, city, or expression'},
        },
        'required': ['when', 'action', 'details'],
    },
}}


LOGGER = logging.getLogger('ollama.tasks')


def log_task(event, **fields):
    LOGGER.info('scheduled_task %s', json.dumps({'event': event, **fields}, ensure_ascii=True))


class TaskValidationError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def draft_metadata(arguments):
    """Summarize model input without recording free-form text or extra keys."""
    if not isinstance(arguments, dict):
        return {'arguments_type': type(arguments).__name__}
    action = arguments.get('action')
    when = arguments.get('when')
    details = arguments.get('details')
    normalized = action.strip().lower() if isinstance(action, str) else None
    known_actions = ACTIONS['web']
    return {
        'action': normalized if normalized in known_actions else 'unrecognized',
        'action_type': type(action).__name__,
        'action_chars': len(action) if isinstance(action, str) else None,
        'when_type': type(when).__name__,
        'when_chars': len(when) if isinstance(when, str) else None,
        'trigger': trigger_kind(when),
        'details_type': type(details).__name__,
        'details_chars': len(details) if isinstance(details, str) else None,
        'extra_argument_count': len(set(arguments) - {'action', 'when', 'details'}),
    }


def telegram_schema():
    schema = deepcopy(SCHEMA)
    schema['function']['parameters']['properties']['action']['enum'] = list(ACTIONS['telegram'])
    return schema


def bot_scope(token, sender):
    return f'{hashlib.sha256(token.encode()).hexdigest()}:{sender}'


def is_command(text):
    return bool(re.match(r'^/task(?:\s|$)', text, re.I))


def is_free_form_command(text):
    argument = text[5:].strip()
    return (is_command(text) and bool(argument) and argument != 'list'
            and not argument.startswith('cancel ') and '|' not in argument)


def extraction_schema(mode):
    return {
        'type': 'object',
        'properties': {
            'when': {'type': 'string'},
            'action': {'type': 'string', 'enum': ['', *ACTIONS[mode]]},
            'details': {'type': 'string'},
            'question': {'type': 'string'},
            'outcome': {'type': 'string', 'enum': ['complete', 'clarify', 'unsupported']},
            'action_evidence': {'type': 'string'},
            'trigger_evidence': {'type': 'string'},
        },
        'required': ['when', 'action', 'details', 'question', 'outcome', 'action_evidence', 'trigger_evidence'],
        'additionalProperties': False,
    }


def trigger_kind(when):
    if not isinstance(when, str):
        return 'time_or_invalid'
    when = when.strip()
    if when == 'next-message':
        return 'next_message'
    if when.lower().startswith('in '):
        return 'relative_time'
    return 'time_or_invalid'


def parse(mode, when, action, details, *, relative_base=None):
    when, action, details = when.strip(), action.strip().lower(), details.strip()
    if action not in ACTIONS[mode]:
        raise TaskValidationError('unsupported_action', 'Available actions: ' + ', '.join(ACTIONS[mode]) + '.')
    if not 0 < len(details) <= 512 or '\n' in details or '\r' in details:
        raise TaskValidationError('invalid_details', 'Enter task details on one line (1–512 characters).')
    trigger = trigger_kind(when)
    if trigger == 'next_message':
        return None, action, details
    if trigger == 'relative_time':
        match = DELAY_PATTERN.fullmatch(when)
        delay = int(match[1]) * DELAY_UNITS[match[2].lower()] if match else 0
        if not 1 <= delay <= MAX_DELAY_SECONDS:
            raise TaskValidationError('invalid_delay', 'Use a delay from 1 second to 365 days, such as in 20m.')
        return (time.time() if relative_base is None else relative_base) + delay, action, details
    try:
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})', when):
            raise ValueError
        due = datetime.fromisoformat(when.replace('Z', '+00:00')).timestamp()
    except (ValueError, OverflowError, OSError):
        raise TaskValidationError('invalid_timestamp', 'Use a delay like in 20m, a date and time with an offset like YYYY-MM-DDT09:00+04:00, or next-message.') from None
    if due <= time.time():
        raise TaskValidationError('timestamp_not_future', 'Choose a time in the future.')
    return due, action, details


def draft(when, action, details, *, mode='web', log_event=log_task):
    fields = draft_metadata({'when': when, 'action': action, 'details': details})
    try:
        parse(mode, when, action, details)
    except TaskValidationError as exc:
        log_event('task_draft_rejected', mode=mode, reason=exc.code, **fields)
        return {'ok': False, 'message': str(exc)}
    log_event('task_draft_prepared', mode=mode, **fields)
    command = f'/task {when.strip()} | {action.strip().lower()} | {details.strip()}'
    return {'ok': True, 'command': command, 'scheduled': False,
            'message': 'Show the command verbatim and ask the user to send it to schedule the task.'}


def describe(task):
    # Event-triggered tasks retain their original trigger after they become due.
    when = ('next message' if task['event'] else
            datetime.fromtimestamp(task['due']).astimezone().isoformat(timespec='seconds'))
    return f"{task['id']} · {when} · {task['action']} · {task['details']}"


def perform(task):
    details = task['details']
    if task['action'] == 'remind':
        return f'Reminder: {details}'
    if task['action'] == 'calculate':
        result = calculator.execute(expression=details)
        return f"Calculation for {details}: {result.get('result', result.get('error', 'unavailable'))}"
    result = weather_forecast.execute_for_telegram(location=details, days=1)
    if not result['ok']:
        return result['message']
    forecast = result['forecast']
    place = ', '.join(part for part in result['location'].values() if part)
    current = forecast.get('current') or {}
    daily = (forecast.get('daily') or [{}])[0]
    snapshot = current or daily
    units = forecast.get('units') or {}
    fields = (
        ('condition', 'Conditions', ''),
        ('temperature_2m', 'Temperature', 'temperature'),
        ('temperature_2m_max', 'High', 'temperature'),
        ('temperature_2m_min', 'Low', 'temperature'),
        ('wind_speed_10m', 'Wind', 'wind'),
        ('precipitation', 'Precipitation', 'precipitation'),
        ('precipitation_sum', 'Total precipitation', 'precipitation'),
    )
    lines = [f"Weather for {place or details}"]
    if snapshot.get('time'):
        observation = snapshot['time'].replace('T', ' ')
        lines.append(f"{observation} {forecast.get('timezone') or ''}".strip())
    for field, label, unit in fields:
        if snapshot.get(field) is not None:
            lines.append(f"{label}: {snapshot[field]} {units.get(unit, '')}".rstrip())
    lines.append(f"Source: {forecast['provider']}")
    return '\n'.join(lines)



class TaskScheduler:
    def __init__(self, path):
        self.path = path
        self._schema_lock = threading.Lock()
        self._schema_ready = False

    @contextmanager
    def database(self):
        if not self._schema_ready or not self.path.is_file():
            if not self.path.is_file():
                self._schema_ready = False
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.path.touch(mode=0o600, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                if not self._schema_ready:
                    with self._schema_lock:
                        if not self._schema_ready:
                            db.executescript("""
                                CREATE TABLE IF NOT EXISTS task_settings (id INTEGER PRIMARY KEY, task_limit INTEGER);
                                CREATE TABLE IF NOT EXISTS tasks (
                                    id TEXT PRIMARY KEY, mode TEXT, scope TEXT, destination TEXT, event INTEGER,
                                    created REAL, due REAL, action TEXT, details TEXT, state TEXT DEFAULT 'waiting',
                                    result TEXT, retry_at REAL DEFAULT 0, source TEXT, finished REAL,
                                    UNIQUE(mode, scope, source)
                                );
                                CREATE TABLE IF NOT EXISTS task_drafts (
                                    mode TEXT, scope TEXT, destination TEXT, action TEXT, details TEXT,
                                    expires REAL, PRIMARY KEY(mode, scope, destination)
                                );
                                CREATE INDEX IF NOT EXISTS task_dispatch ON tasks(state, due, retry_at);
                            """)
                            self._schema_ready = True
                yield db
        finally:
            db.close()

    @staticmethod
    def read_limit(db):
        row = db.execute('SELECT task_limit FROM task_settings WHERE id=1').fetchone()
        return row[0] if row else DEFAULT_LIMIT

    def limit(self, value=None):
        with self.database() as db:
            if value is None:
                return self.read_limit(db)
            if type(value) is not int or not 0 <= value <= MAX_LIMIT:
                raise ValueError(f'Task limit must be a whole number between 0 and {MAX_LIMIT}.')
            db.execute('INSERT OR REPLACE INTO task_settings VALUES (1, ?)', (value,))
            return value

    @staticmethod
    def pending_draft(db, mode, scope, destination):
        return db.execute("""SELECT * FROM task_drafts WHERE mode=? AND scope=? AND destination=?
                             AND expires>?""", (mode, scope, str(destination), time.time())).fetchone()

    def continuation(self, mode, scope, destination, text, *, replay_source=None):
        if not standalone_trigger(text):
            return False
        with self.database() as db:
            return (self.pending_draft(db, mode, scope, destination) is not None
                    or (replay_source is not None
                        and self.previous_command(db, mode, scope, replay_source) is not None))

    def command(self, mode, scope, destination, text, *, source=None, trace_id=None, relative_base=None, interpret=None):
        def record(event, **fields):
            log_task(event, mode=mode, trace_id=trace_id, **fields)

        destination = str(destination)
        free_form = is_free_form_command(text)
        draft_to_finish = None
        try:
            if free_form:
                if source:
                    with self.database() as db:
                        previous = self.previous_command(db, mode, scope, source)
                    if previous:
                        record('command_replayed', task_id=previous['id'], state=previous['state'])
                        return 'Task recorded: ' + describe(previous)
                argument = text[5:].strip()
                trigger = standalone_trigger(argument)
                if trigger:
                    with self.database() as db:
                        draft_to_finish = self.pending_draft(db, mode, scope, destination)
                    if draft_to_finish:
                        text = f"/task {trigger} | {draft_to_finish['action']} | {draft_to_finish['details']}"
                if draft_to_finish is None:
                    parsed = common_task(argument)
                    if parsed:
                        action, when, details = parsed
                        if action not in ACTIONS[mode]:
                            raise TaskValidationError('unsupported_action',
                                                      'Available actions: ' + ', '.join(ACTIONS[mode]) + '.')
                        if not details:
                            question = {'remind': 'What should I remind you about?',
                                        'weather': 'Which city should I check?',
                                        'calculate': 'Which expression should I calculate?'}[action]
                            raise TaskValidationError('clarification_needed', question + ' Send an updated /task request.')
                        if not when:
                            return self.save_timing_draft(mode, scope, destination, action, details, argument, record)
                        record('task_parsed_directly', action=action)
                        text = f'/task {when} | {action} | {details}'
                    elif interpret is not None:
                        extracted = self.interpret_command(mode, argument, interpret, record)
                        if isinstance(extracted, tuple):
                            return self.save_timing_draft(mode, scope, destination, *extracted, argument, record)
                        text = extracted
                    else:
                        raise TaskValidationError('interpretation_unavailable', 'Please use /task WHEN | ACTION | DETAILS.')
            return self._command(mode, scope, destination, text, source, record, relative_base, draft_to_finish)
        except TaskValidationError as exc:
            record('command_rejected', reason=exc.code)
            message = str(exc)
            return f'Task not scheduled. {message}' if free_form and not message.startswith('Task not scheduled.') else message

    def save_timing_draft(self, mode, scope, destination, action, details, original, record):
        parse(mode, 'next-message', action, details)
        with self.database() as db:
            db.execute('INSERT OR REPLACE INTO task_drafts VALUES (?, ?, ?, ?, ?, ?)',
                       (mode, scope, destination, action, details, time.time() + DRAFT_TTL))
        record('task_draft_saved', action=action, missing='trigger')
        return ('Когда выполнить задачу? Например, через 20 минут.' if re.search('[А-Яа-яЁё]', original)
                else 'When should this task run? For example, reply “in 20 minutes”.')

    @staticmethod
    def previous_command(db, mode, scope, source):
        return db.execute('SELECT * FROM tasks WHERE mode=? AND scope=? AND source=?',
                          (mode, scope, source)).fetchone()

    @staticmethod
    def interpret_command(mode, text, interpret, record):
        if len(text) > 1200:
            raise TaskValidationError('request_too_long', 'Task not scheduled. Shorten the request to 1,200 characters.')
        started = time.monotonic()
        record('task_interpretation_started', request_chars=len(text))
        try:
            result = interpret(mode, text)
        except InterruptedError:
            raise
        except Exception as exc:
            record('task_interpretation_failed', error_type=type(exc).__name__)
            raise TaskValidationError('interpretation_failed',
                                      'Task not scheduled. The model could not interpret the request.') from None
        required = extraction_schema(mode)['required']
        if not isinstance(result, dict):
            record('task_model_output_invalid', output_type=type(result).__name__)
            raise TaskValidationError('invalid_model_output',
                                      'Task not scheduled. The model returned invalid task details.')
        missing = [key for key in required if key not in result]
        wrong_type = [key for key in required if key in result and not isinstance(result[key], str)]
        extra_count = len(set(result) - set(required))
        if missing or wrong_type or extra_count:
            record('task_model_output_invalid', missing_fields=missing, wrong_type_fields=wrong_type,
                   extra_field_count=extra_count)
            raise TaskValidationError('invalid_model_output',
                                      'Task not scheduled. The model returned invalid task details.')
        outcome = result['outcome']
        record('task_interpretation_finished', elapsed_ms=round((time.monotonic() - started) * 1000),
               outcome=outcome if outcome in ('complete', 'clarify', 'unsupported') else 'invalid',
               needs_clarification=outcome == 'clarify' or bool(result['question'].strip()), **draft_metadata({
                   key: result[key] for key in ('when', 'action', 'details')}))
        question = result['question'].strip()
        if question and not any(character.isalpha() for character in question):
            question = ''
        when, action, details = (result[key].strip() for key in ('when', 'action', 'details'))
        action_evidence, trigger_evidence = (result[key].strip() for key in ('action_evidence', 'trigger_evidence'))
        request = text.casefold()
        failures = []
        if action not in ACTIONS[mode]:
            failures.append('action_unsupported')
        elif not action_evidence:
            failures.append('action_evidence_missing')
        elif action_evidence.casefold() not in request:
            failures.append('action_evidence_not_in_request')
        elif not action_phrase(action_evidence, action):
            failures.append('action_evidence_unrecognized')
        if not any(character.isalnum() for character in details):
            failures.append('details_empty')
        elif details.casefold() not in request:
            failures.append('details_not_in_request')
        grounded_action = not failures
        if result['outcome'] == 'clarify' and grounded_action and not when and not trigger_evidence:
            return action, details
        if result['outcome'] != 'complete' or question:
            reason = ('clarification_needed' if result['outcome'] == 'clarify' else 'unsupported_request')
            raise TaskValidationError(reason, f"{question[:300] or 'Please specify one supported action and when it should run.'} "
                                      'Send an updated /task request.')
        if not trigger_evidence:
            failures.append('timing_evidence_missing')
        elif trigger_evidence.casefold() not in request:
            failures.append('timing_evidence_not_in_request')
        elif standalone_trigger(trigger_evidence) != when:
            failures.append('timing_evidence_mismatch')
        elif unique_trigger(text) != when or '|' in when:
            failures.append('timing_not_unique_or_mismatch')
        if failures:
            record('task_grounding_failed', checks=failures)
            raise TaskValidationError('ungrounded_model_output',
                                      'I could not verify the action, timing, or details. Please make them explicit.')
        return f'/task {when} | {action} | {details}'

    def _command(self, mode, scope, destination, text, source, record, relative_base, draft_to_finish):
        argument = text[5:].strip()
        if not argument:
            record('command_help')
            return ('Send the details in one message:\n'
                    '/task YYYY-MM-DDT09:00+04:00 | remind | Your reminder text\n'
                    '/task Remind me in 20 minutes to brush my teeth\n'
                    '/task in 20m | remind | Brush my teeth\n'
                    'Delays use s (seconds), m (minutes), h (hours), or d (days).\n'
                    '/task next-message | weather | Yerevan\n'
                    f'Actions: {", ".join(ACTIONS[mode])}.\n'
                    '/task list · /task cancel ID · /task cancel draft')
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            if argument == 'list':
                rows = db.execute("""SELECT * FROM tasks WHERE mode=? AND scope=? AND destination=?
                                     AND state IN ('waiting', 'ready') ORDER BY created""",
                                  (mode, scope, destination))
                rows = rows.fetchall()
                record('command_list', count=len(rows))
                return '\n'.join(describe(row) for row in rows) or 'No pending tasks here.'
            if argument == 'cancel draft':
                removed = db.execute('DELETE FROM task_drafts WHERE mode=? AND scope=? AND destination=?',
                                     (mode, scope, destination))
                record('task_draft_cancelled', matched=bool(removed.rowcount))
                return 'Task draft cancelled.' if removed.rowcount else 'No task draft here.'
            if argument.startswith('cancel '):
                cursor = db.execute("""UPDATE tasks SET state='cancelled', finished=? WHERE mode=? AND scope=?
                                       AND destination=? AND id=? AND state='waiting'""",
                                    (time.time(), mode, scope, destination, argument[7:].strip()))
                record('command_cancel', matched=bool(cursor.rowcount),
                       task_id=argument[7:].strip() if cursor.rowcount else None)
                return 'Task cancelled.' if cursor.rowcount else 'No cancellable task with that ID here.'
            if source:
                previous = self.previous_command(db, mode, scope, source)
                if previous:
                    record('command_replayed', task_id=previous['id'], state=previous['state'])
                    return 'Task recorded: ' + describe(previous)
            parts = argument.split('|', 2)
            if len(parts) != 3:
                raise TaskValidationError('invalid_command_format', 'Use /task WHEN | ACTION | DETAILS. Send /task for examples.')
            due, action, details = parse(mode, *parts, relative_base=relative_base)
            limit = self.read_limit(db)
            count = db.execute("""SELECT COUNT(*) FROM tasks WHERE mode=? AND scope=?
                                  AND state IN ('waiting', 'ready')""", (mode, scope)).fetchone()[0]
            if count >= limit:
                raise TaskValidationError('quota_reached', f'Pending task limit reached ({limit}).')
            identifier = uuid.uuid4().hex[:12]
            db.execute("""INSERT INTO tasks (id, mode, scope, destination, event, created, due,
                          action, details, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                       (identifier, mode, scope, destination, due is None, time.time(), due, action, details, source))
            row = db.execute('SELECT * FROM tasks WHERE id=?', (identifier,)).fetchone()
            if draft_to_finish:
                db.execute('DELETE FROM task_drafts WHERE mode=? AND scope=? AND destination=? AND expires=?',
                           (mode, scope, destination, draft_to_finish['expires']))
        trigger = trigger_kind(parts[0])
        record('task_created', task_id=identifier, action=action, due=due,
               trigger='time' if trigger == 'time_or_invalid' else trigger)
        return 'Task scheduled: ' + describe(row)

    def on_message(self, mode, scope, destination, received):
        with self.database() as db:
            rows = db.execute("""UPDATE tasks SET due=? WHERE mode=? AND scope=? AND destination=?
                          AND state='waiting' AND event=1 AND due IS NULL AND created <= ? RETURNING id""",
                       (time.time(), mode, scope, str(destination), received)).fetchall()
        for row in rows:
            log_task('task_triggered', mode=mode, task_id=row['id'], trigger='next_message')

    def results(self, destination):
        with self.database() as db:
            rows = db.execute("""SELECT id, result FROM tasks WHERE mode='web' AND destination=?
                                 AND state='done' ORDER BY finished DESC LIMIT 10""", (destination,))
            return [dict(row) for row in rows]

    def step(self, deliver, allowed):
        now = time.time()
        with self.database() as db:
            task = db.execute("""SELECT * FROM tasks WHERE state IN ('waiting', 'ready')
                                 AND due <= ? AND retry_at <= ? ORDER BY due LIMIT 1""",
                              (now, now)).fetchone()
        if task is None:
            return False
        fields = {'task_id': task['id'], 'mode': task['mode'], 'action': task['action']}
        if not allowed(task):
            with self.database() as db:
                db.execute("UPDATE tasks SET state='cancelled', finished=? WHERE id=?", (now, task['id']))
            log_task('task_cancelled', reason='destination_unavailable', **fields)
            return True
        result = task['result']
        if result is None:
            started = time.monotonic()
            log_task('task_execution_started', delay_ms=round((now - task['due']) * 1000), **fields)
            try:
                result = perform(task)
            except Exception as exc:
                log_task('task_execution_failed', error_type=type(exc).__name__, **fields)
                result = 'The scheduled action could not be completed.'
            with self.database() as db:
                updated = db.execute("""UPDATE tasks SET result=?, state='ready'
                                        WHERE id=? AND state='waiting'""", (result, task['id']))
                if not updated.rowcount:
                    return True
            log_task('task_result_ready', elapsed_ms=round((time.monotonic() - started) * 1000), **fields)
        log_task('task_delivery_started', **fields)
        delivered = deliver(task, f"Scheduled task {task['id']}\n{result}")
        with self.database() as db:
            if delivered is None:
                db.execute('UPDATE tasks SET retry_at=? WHERE id=?', (time.time() + 15, task['id']))
            else:
                db.execute("UPDATE tasks SET state=?, finished=? WHERE id=? AND state='ready'",
                           ('done' if delivered else 'cancelled', time.time(), task['id']))
        outcome = 'delivered' if delivered else 'retry' if delivered is None else 'abandoned'
        log_task('task_delivery_finished', outcome=outcome, **fields)
        return True

    def start(self, deliver, allowed):
        if not LOGGER.handlers:
            LOGGER.addHandler(logging.StreamHandler())
            LOGGER.setLevel(logging.INFO)
            LOGGER.propagate = False
        log_task('worker_started')

        def loop():
            next_cleanup = 0
            while True:
                try:
                    now = time.time()
                    if now >= next_cleanup:
                        with self.database() as db:
                            db.execute('DELETE FROM tasks WHERE finished < ?', (now - 30 * 86400,))
                            db.execute('DELETE FROM task_drafts WHERE expires <= ?', (now,))
                            targets = db.execute("""SELECT DISTINCT mode, scope, destination FROM tasks
                                                    WHERE state IN ('waiting', 'ready')""").fetchall()
                        for target in targets:
                            if not allowed(target):
                                with self.database() as db:
                                    db.execute("""UPDATE tasks SET state='cancelled', finished=?
                                                  WHERE mode=? AND scope=? AND destination=?
                                                  AND state IN ('waiting', 'ready') AND created < ?""",
                                               (now, target['mode'], target['scope'], target['destination'], now))
                        next_cleanup = now + 60
                    if self.step(deliver, allowed):
                        continue
                except Exception as exc:
                    log_task('worker_error', error_type=type(exc).__name__)
                time.sleep(2)

        threading.Thread(target=loop, name='scheduled-tasks', daemon=True).start()
