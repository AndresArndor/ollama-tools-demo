#!/usr/bin/env python3
"""Authenticated local-network web UI for the Ollama chat agent."""

import argparse
import base64
import hmac
import hashlib
import json
import os
import queue
import re
import threading
import uuid
import math
import time
from datetime import datetime
from functools import wraps
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from image_inputs import (ImageInputError, MAX_IMAGES, MAX_IMAGE_BYTES, prepare_attachment,
                          prepare_attachments, decode_image, saved_attachments, image_metadata)

import main
from system_metrics import METRICS
from chat_titles import fallback_title, generate_title
from execution_device import gpu_layers
from context_memory import check_context_memory
from ollama_benchmark import BenchmarkManager
from chat_store import (append_turn, chat_path, context_messages, delete_chat,
                        list_chats, load_chat, new_chat_id, save_chat,
                        selected_attempt_indexes, validate_chat_id)

WEB_DIR = Path(__file__).parent / "web"
_CHAT_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_ACTIVE_JOBS: dict[str, threading.Event] = {}
_CONTEXT_WAITS = {}
_GENERATIONS = {}
_TITLE_JOBS = set()
BENCHMARKS = BenchmarkManager()
DEFAULT_GENERATION_SETTINGS = {'temperature': 0.0, 'max_output_tokens': 2048,
                               'max_tool_iterations': 4, 'timeout': 600, 'keep_alive': '5m'}


def generation_settings(value, fallback=None):
    settings = {**DEFAULT_GENERATION_SETTINGS, **(fallback or {})}
    if value is None:
        return settings
    if not isinstance(value, dict):
        raise ValueError('generation_settings must be an object')
    unknown = set(value) - set(DEFAULT_GENERATION_SETTINGS)
    if unknown:
        raise ValueError('Unknown generation setting: ' + sorted(unknown)[0])
    settings.update(value)
    temperature = settings['temperature']
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError('Temperature must be between 0 and 2.')
    for key, low, high, label in (('max_output_tokens', 1, 8192, 'Maximum output tokens'),
                                  ('max_tool_iterations', 1, 12, 'Tool iterations'),
                                  ('timeout', 10, 3600, 'Timeout')):
        item = settings[key]
        if isinstance(item, bool) or not isinstance(item, int) or not low <= item <= high:
            raise ValueError(f'{label} must be an integer from {low} to {high}.')
    keep_alive = settings['keep_alive']
    if not isinstance(keep_alive, str) or not re.fullmatch(r'(?:-1|0|[1-9]\d*(?:ms|s|m|h))', keep_alive):
        raise ValueError('Keep alive must be -1, 0, or a duration such as 5m or 1h.')
    settings['temperature'] = float(temperature)
    return settings


class Generation:
    """Replayable stream owned by the worker, independent of browser connections."""
    def __init__(self, instruction, attachments, model, turn_count):
        self.id = uuid.uuid4().hex
        self.request = {"text": instruction, "previews": attachments, "model": model}
        self.turn_count = turn_count
        self.events = []
        self.partial = {"thinking": "", "content": ""}
        self.started = time.monotonic()
        self.token_times = []
        self.context_usage = None
        self.final_metrics = None
        self.condition = threading.Condition()
        self.finished = False
        self.updated = time.monotonic()

    def publish(self, kind, data):
        with self.condition:
            if kind in self.partial:
                self.partial[kind] += str(data)
                now = time.monotonic()
                self.token_times.append(now)
                self.token_times = self.token_times[-600:]
            elif kind == 'generation_restart':
                self.partial = {"thinking": "", "content": ""}
                self.token_times = []
            elif kind == 'context_usage' and isinstance(data, dict):
                self.context_usage = dict(data)
            elif kind == 'metrics' and isinstance(data, dict):
                self.final_metrics = dict(data)
            self.events.append({"id": len(self.events) + 1, "type": kind, "data": data})
            self.updated = time.monotonic()
            self.condition.notify_all()

    def token_snapshot(self, chat_id):
        """Return cheap live token telemetry; final model metrics replace estimates."""
        with self.condition:
            now = time.monotonic()
            recent = [stamp for stamp in self.token_times if now - stamp <= 5]
            rolling_rate = None
            if len(recent) >= 2 and recent[-1] > recent[0]:
                rolling_rate = round((len(recent) - 1) / (recent[-1] - recent[0]), 2)
            final = self.final_metrics or {}
            streamed = len(self.token_times)
            return {
                'chat_id': chat_id, 'generation_id': self.id,
                'model': final.get('model') or self.request.get('model'),
                'active': not self.finished,
                'phase': ('complete' if self.finished else 'generating' if streamed
                          else 'processing_prompt'),
                'elapsed_seconds': round(float(final.get('elapsed_seconds') or now - self.started), 1),
                'output_tokens': int(final.get('generated_tokens') or streamed),
                'output_tokens_estimated': not bool(final),
                'tokens_per_second': final.get('generation_tokens_per_second') if final else rolling_rate,
                'prompt_tokens': final.get('prompt_tokens'),
                'context_usage': dict(self.context_usage) if self.context_usage else None,
            }

    def stream(self, after=0):
        cursor = after
        while True:
            with self.condition:
                if cursor == len(self.events) and not self.finished:
                    self.condition.wait(timeout=15)
                batch = self.events[cursor:]
                cursor += len(batch)
                finished = self.finished
            for event in batch:
                yield json.dumps(event, ensure_ascii=False, default=str) + "\n"
            if finished:
                return
            if not batch:
                yield json.dumps({"type": "heartbeat", "data": {}}) + "\n"

_JOBS_GUARD = threading.Lock()


def _chat_lock(chat_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _CHAT_LOCKS.setdefault(chat_id, threading.Lock())


def delete_idle_chat(chat_id):
    """Do not wait on a generation or a context-expansion decision to delete a chat."""
    with _JOBS_GUARD:
        if chat_id in _ACTIVE_JOBS:
            return 'busy', 'Chat is generating. Stop it before deleting.'
        lock = _chat_lock(chat_id)
        if not lock.acquire(blocking=False):
            return 'busy', 'Chat is currently in use. Try again.'
        try:
            deleted = delete_chat(chat_id)
            _GENERATIONS.pop(chat_id, None)
            return ('deleted', None) if deleted else ('missing', None)
        except RuntimeError as exc:
            return 'failed', str(exc)
        finally:
            lock.release()


def finish_chat_title(chat_id, model, instruction, answer, fallback, run_id, device="cpu"):
    try:
        title = generate_title(model, instruction, answer, main.OLLAMA_URL, device)
        with _chat_lock(chat_id):
            if not chat_path(chat_id).exists():
                return
            chat = load_chat(chat_id, model)
            if (chat.get('title') == fallback and chat.get('title_source') == 'auto'
                    and chat.get('title_run_id') == run_id):
                chat['title'] = title
                save_chat(chat)
    finally:
        with _JOBS_GUARD:
            _TITLE_JOBS.discard(chat_id)


def retry_key(turn):
    """Identify a displayed turn without exposing or hashing image payloads."""
    data = {key: turn.get(key) for key in ('timestamp', 'instruction', 'answer')}
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _attempt_root(turns, index):
    seen = set()
    while index not in seen:
        seen.add(index)
        ref = turns[index].get('retry_of')
        parent = ref.get('turn_index') if isinstance(ref, dict) else None
        if not isinstance(parent, int) or parent < 0 or parent >= len(turns):
            break
        index = parent
    return index


def retry_inputs(chat, index, key):
    if index < 0 or index >= len(chat['turns']):
        raise ValueError('This answer no longer exists. Refresh the chat.')
    source = chat['turns'][index]
    if source.get("command"):
        raise ValueError("Commands cannot be retried or edited as model requests. Enter the command again.")
    if retry_key(source) != key:
        raise ValueError('This answer has changed. Refresh the chat before retrying.')
    # Every retry is an alternative answer to the same logical user turn. Build
    # its prompt from before the group's root so no sibling attempt can prime or
    # bias the replacement answer.
    root = _attempt_root(chat['turns'], index)
    earlier = {**chat, 'turns': chat['turns'][:root]}
    summary = earlier.get('summary')
    if isinstance(summary, dict) and int(summary.get('through_turn', -1)) >= root:
        earlier.pop('summary', None)  # A rolling summary must not leak this answer/later turns.
    prior, _ = context_messages(earlier)
    instruction = str(source.get('instruction') or '').strip()
    if not instruction:
        raise ValueError('The original request is unavailable.')
    return instruction, saved_attachments(source), prior


def create_app(access_token: str | None = None) -> Flask:
    app = Flask(__name__, template_folder=str(WEB_DIR), static_folder=str(WEB_DIR / "static"))
    # A 32 MiB image expands by roughly one third when JSON/base64 encoded.
    app.config['MAX_CONTENT_LENGTH'] = 48 * 1024 * 1024
    token = access_token or os.getenv("OLLAMA_WEB_TOKEN")

    @app.errorhandler(RequestEntityTooLarge)
    def oversized_request(error):
        return jsonify({'error': 'Request exceeds 48 MiB. Upload images individually with Attach images, or use smaller images.'}), 413


    def require_token(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not token:
                return view(*args, **kwargs)
            encoded = request.headers.get("X-Ollama-Token", "")
            if encoded:
                try:
                    supplied = base64.b64decode(encoded, validate=True).decode("utf-8")
                except (ValueError, UnicodeDecodeError):
                    supplied = ""
            else:
                supplied = request.headers.get("Authorization", "")
                supplied = supplied[7:] if supplied.startswith("Bearer ") else ""
            if not hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")):
                return jsonify({"error": "unauthorized"}), 401
            return view(*args, **kwargs)
        return wrapped

    @app.get("/")
    def index():
        asset_version = max((WEB_DIR / "static" / name).stat().st_mtime_ns
                            for name in ("app.css", "app.js"))
        return render_template("index.html", asset_version=asset_version)

    @app.get("/api/config")
    @require_token
    def config():
        try:
            models = main.get_installed_models()
        except RuntimeError:
            models = []
        return jsonify({"models": models, "default_model": main.MODEL_NAME,
                        "auth_required": bool(token), "coding_workspace": True,
                        "default_context_tokens": main.DEFAULT_CONTEXT_TOKENS})

    @app.get('/api/models/capabilities')
    @require_token
    def model_capabilities():
        model = request.args.get('model', '').strip()
        if not model or len(model) > 200:
            return jsonify({'error': 'Choose an installed model.'}), 400
        try:
            return jsonify({'model': model, 'capabilities': sorted(main.get_model_capabilities(model))})
        except main.OllamaError as exc:
            return jsonify({'error': str(exc)}), 400

    @app.post('/api/images')
    @require_token
    def prepare_image():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Expected an image upload or URL.'}), 400
        try:
            return jsonify({'image': prepare_attachment(body)})
        except ImageInputError as exc:
            return jsonify({'error': str(exc)}), 400

    @app.get('/api/system/metrics')
    @require_token
    def system_metrics():
        result = METRICS.sample(main.OLLAMA_URL, WEB_DIR.parent)
        with _JOBS_GUARD:
            result['active_requests'] = len(_ACTIVE_JOBS)
            result['waiting_for_context'] = len(_CONTEXT_WAITS)
            jobs = list(_GENERATIONS.items())
        snapshots = [job.token_snapshot(chat_id) for chat_id, job in jobs]
        active = [item for item in snapshots if item['active']]
        result['token_meters'] = active or sorted(snapshots,
            key=lambda item: next((job.updated for chat_id, job in jobs
                                   if chat_id == item['chat_id']), 0), reverse=True)[:1]
        result['benchmark'] = BENCHMARKS.snapshot()
        return jsonify(result), 200, {'Cache-Control': 'no-store'}

    @app.get('/api/benchmarks/current')
    @require_token
    def benchmark_status():
        return jsonify(BENCHMARKS.snapshot()), 200, {'Cache-Control': 'no-store'}

    @app.post('/api/benchmarks')
    @require_token
    def start_benchmark():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Expected benchmark settings.'}), 400
        model = body.get('model')
        config = {'model': model, 'context_tokens': body.get('context_tokens', 4096),
                  'tokens': body.get('tokens', 64), 'repeats': body.get('repeats', 3)}
        limits = {'context_tokens': (1024, 8192), 'tokens': (32, 256), 'repeats': (1, 5)}
        if not isinstance(model, str) or not model or len(model) > 200:
            return jsonify({'error': 'Choose an installed model.'}), 400
        if any(isinstance(config[k], bool) or not isinstance(config[k], int) or not lo <= config[k] <= hi
               for k, (lo, hi) in limits.items()):
            return jsonify({'error': 'Use context 1024–8192, tokens 32–256, and 1–5 trials.'}), 400
        try:
            if model not in main.get_installed_models():
                return jsonify({'error': 'Choose an installed model.'}), 400
            with _JOBS_GUARD:
                if _ACTIVE_JOBS or _TITLE_JOBS:
                    return jsonify({'error': 'Wait for all chat generations and title requests to finish.'}), 409
                if BENCHMARKS.running():
                    return jsonify({'error': 'A benchmark is already running.'}), 409
                return jsonify(BENCHMARKS.start(config, main.OLLAMA_URL)), 202
        except RuntimeError as exc:
            return jsonify({'error': str(exc)}), 400

    @app.post('/api/benchmarks/<identifier>/cancel')
    @require_token
    def cancel_benchmark(identifier):
        if not BENCHMARKS.stop(identifier):
            return jsonify({'error': 'No matching running benchmark.'}), 404
        return jsonify({'cancelled': True})

    @app.get("/api/chats")
    @require_token
    def chats():
        items = list_chats()
        with _JOBS_GUARD:
            for item in items:
                item['generating'] = item['id'] in _ACTIVE_JOBS
                item['title_pending'] = item['id'] in _TITLE_JOBS
        return jsonify({"chats": items}), 200, {'Cache-Control': 'no-store'}

    @app.post("/api/chats")
    @require_token
    def create_chat():
        body = request.get_json(silent=True) or {}
        chat_id = str(body.get("id") or new_chat_id()).strip()
        model = str(body.get("model") or main.MODEL_NAME).strip()
        thinking = body.get('thinking', 'auto')
        if thinking not in ('auto', 'on', 'off'):
            return jsonify({'error': 'Thinking must be auto, on, or off.'}), 400
        router_disabled = body.get('router_disabled', True)
        if not isinstance(router_disabled, bool):
            return jsonify({'error': 'router_disabled must be a boolean'}), 400
        try:
            settings = generation_settings(body.get('generation_settings'))
            validate_chat_id(chat_id)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if chat_path(chat_id).exists():
            return jsonify({"error": "chat already exists"}), 409
        chat = load_chat(chat_id, model)
        if 'tool_iterations_explicit' in body:
            if not isinstance(body['tool_iterations_explicit'], bool):
                return jsonify({'error': 'tool_iterations_explicit must be a boolean'}), 400
            chat['tool_iterations_explicit'] = body['tool_iterations_explicit']
        chat['thinking'] = thinking
        chat['router_disabled'] = router_disabled
        chat['generation_settings'] = settings
        save_chat(chat)
        return jsonify({"id": chat_id, "model": model, "thinking": thinking,
                        'router_disabled': router_disabled, 'generation_settings': settings}), 201

    @app.patch('/api/chats/<chat_id>/thinking')
    @require_token
    def change_chat_thinking(chat_id):
        body = request.get_json(silent=True)
        thinking = body.get('thinking') if isinstance(body, dict) else None
        if thinking not in ('auto', 'on', 'off'):
            return jsonify({'error': 'Thinking must be auto, on, or off.'}), 400
        try:
            validate_chat_id(chat_id)
            if not chat_path(chat_id).exists():
                return jsonify({'error': 'Chat not found.'}), 404
            with _JOBS_GUARD:
                if chat_id in _ACTIVE_JOBS:
                    return jsonify({'error': 'Wait for this chat to finish before changing Thinking.'}), 409
                lock = _chat_lock(chat_id)
                if not lock.acquire(blocking=False):
                    return jsonify({'error': 'Chat is currently in use. Try again.'}), 409
                try:
                    chat = load_chat(chat_id, main.MODEL_NAME)
                    chat['thinking'] = thinking
                    save_chat(chat)
                finally:
                    lock.release()
            return jsonify({'id': chat_id, 'thinking': thinking})
        except (ValueError, RuntimeError) as exc:
            return jsonify({'error': str(exc)}), 400

    @app.patch('/api/chats/<chat_id>/model')
    @require_token
    def change_chat_model(chat_id):
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get('model'), str):
            return jsonify({'error': 'Supply a model name.'}), 400
        model = body['model'].strip()
        if not model or len(model) > 200:
            return jsonify({'error': 'Choose an installed model.'}), 400
        try:
            validate_chat_id(chat_id)
            if not chat_path(chat_id).exists():
                return jsonify({'error': 'Chat not found.'}), 404
            with _JOBS_GUARD:
                if chat_id in _ACTIVE_JOBS:
                    return jsonify({'error': 'Wait for this chat to finish before changing its model.'}), 409
            if model not in main.get_installed_models():
                return jsonify({'error': 'Choose an installed model.'}), 400
            capabilities = main.get_model_capabilities(model)
            # Do not wait while holding the jobs guard: the generation worker
            # also needs that guard while holding its chat lock.
            with _JOBS_GUARD:
                if chat_id in _ACTIVE_JOBS:
                    return jsonify({'error': 'Wait for this chat to finish before changing its model.'}), 409
                lock = _chat_lock(chat_id)
                if not lock.acquire(blocking=False):
                    return jsonify({'error': 'Chat is currently in use. Try again.'}), 409
                try:
                    if not chat_path(chat_id).exists():
                        return jsonify({'error': 'Chat not found.'}), 404
                    chat = load_chat(chat_id, main.MODEL_NAME)
                    chat['model'] = model
                    chat['model_capabilities'] = sorted(capabilities)
                    save_chat(chat)
                finally:
                    lock.release()
            return jsonify({'id': chat_id, 'model': model, 'capabilities': sorted(capabilities)})
        except (ValueError, RuntimeError) as exc:
            return jsonify({'error': str(exc)}), 400

    @app.get("/api/chats/<chat_id>")
    @require_token
    def get_chat(chat_id: str):
        try:
            if not chat_path(chat_id).exists():
                return jsonify({"error": "chat not found"}), 404
            chat = load_chat(chat_id, main.MODEL_NAME)
        except (ValueError, RuntimeError) as exc:
            return jsonify({"error": str(exc)}), 400
        with _JOBS_GUARD:
            job = _GENERATIONS.get(chat_id)
            finished = job.finished if job else True
            if job and finished:
                chat = load_chat(chat_id, main.MODEL_NAME)
            if job and not finished:
                chat = {**chat, 'turns': [turn for turn in chat['turns']
                        if not (turn.get('run_id') == job.id and turn.get('stop_reason') == 'generating')]}
            generation = ({"id": job.id, **job.request} if job and not finished
                          and len(chat["turns"]) == job.turn_count else None)
        turns = [{key: turn.get(key) for key in (
            "timestamp", "instruction", "answer", "model", "device", "coding_mode", "router_disabled", "tools_used", "tool_trace",
            "elapsed_seconds", "prompt_tokens", "generated_tokens", "stop_reason", "success", "attachments", "retry_of", "error",
            "page_checks", "pending_site_checks", "workspace_status", "workspace_files_changed", "workspace_operations", "workspace_write_failures", "coding_recovery_used",
        )} for turn in chat.get("turns", [])]
        for view, stored in zip(turns, chat.get('turns', [])):
            if stored.get('stop_reason') == 'generating' and generation is None:
                view['stop_reason'] = 'interrupted'
                view['error'] = 'Server stopped before this request completed. Use Retry to resume with a new attempt.'
            view['retry_key'] = retry_key(stored)
            view['thinking'] = '\n\n'.join(message['thinking'] for message in stored.get('messages', [])
                                           if message.get('role') == 'assistant' and isinstance(message.get('thinking'), str)
                                           and message['thinking'])
        active_attempts = selected_attempt_indexes(chat)
        for index, view in enumerate(turns):
            view['active_branch'] = index in active_attempts
        limit = chat.get("context_tokens", main.DEFAULT_CONTEXT_TOKENS)
        prior, _ = context_messages(chat)
        schemas, _ = main.load_tools(diagnostics=False, coding_mode=bool(chat.get("coding_mode")))
        if chat.get("model_capabilities") is not None and "tools" not in chat["model_capabilities"]:
            schemas = []
        schema_names = [schema['function']['name'] for schema in schemas]
        usage = {"used_tokens": main.estimated_input_tokens({
                    "messages": [{"role": "system", "content": main.build_system_prompt(
                        available_tools=schema_names)}] + prior,
                    "tools": schemas}) if prior else 0,
                 "context_tokens": limit, "estimated": True}
        return jsonify({"id": chat["id"], "title": chat.get("title") or chat["id"], "model": chat.get("model"),
                        "created_at": chat.get("created_at"), "updated_at": chat.get("updated_at"),
                        "stats": chat.get("stats", {}), "turns": turns,
                        "context_tokens": chat.get("context_tokens", main.DEFAULT_CONTEXT_TOKENS),
                        "context_usage": usage, "generation": generation,
                        "thinking": chat.get("thinking", "auto"),
                        "tool_iterations_explicit": chat.get("tool_iterations_explicit"),
                        "coding_mode": bool(chat.get("coding_mode")),
                        "router_disabled": bool(chat.get("router_disabled")),
                        'generation_settings': generation_settings(chat.get('generation_settings'))})

    @app.get('/api/chats/<chat_id>/images/<int:turn_index>/<int:image_index>')
    @require_token
    def saved_image(chat_id, turn_index, image_index):
        try:
            if not chat_path(chat_id).exists():
                return jsonify({'error': 'Chat not found.'}), 404
            chat = load_chat(chat_id, main.MODEL_NAME)
            turn = chat['turns'][turn_index]
            user = next(m for m in turn.get('messages', []) if m.get('role') == 'user')
            encoded = user.get('images', [])[image_index]
            return Response(decode_image(encoded), mimetype='image/jpeg',
                            headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})
        except (IndexError, KeyError, StopIteration, ValueError):
            return jsonify({'error': 'Image not found.'}), 404
        except RuntimeError as exc:
            return jsonify({'error': str(exc)}), 400

    @app.post('/api/chats/delete')
    @require_token
    def remove_selected_chats():
        body = request.get_json(silent=True)
        ids = body.get('ids') if isinstance(body, dict) else None
        if not isinstance(ids, list) or not ids or len(ids) > 2000:
            return jsonify({'error': 'Supply 1–2000 chat IDs to delete.'}), 400
        try:
            # Validate the entire request before changing any files.
            for chat_id in ids:
                if not isinstance(chat_id, str):
                    raise ValueError('Every chat ID must be a string.')
                validate_chat_id(chat_id)
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        deleted, missing, failed = [], [], []
        for chat_id in dict.fromkeys(ids):
            status, error = delete_idle_chat(chat_id)
            if status == 'deleted':
                deleted.append(chat_id)
            elif status == 'missing':
                missing.append(chat_id)
            else:
                failed.append({'id': chat_id, 'reason': status, 'error': error})
        return jsonify({'deleted': deleted, 'missing': missing, 'failed': failed})

    @app.delete("/api/chats/<chat_id>")
    @require_token
    def remove_chat(chat_id: str):
        try:
            validate_chat_id(chat_id)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        status, error = delete_idle_chat(chat_id)
        if status == 'deleted':
            return jsonify({'deleted': True})
        if status == 'missing':
            return jsonify({'error': 'chat not found'}), 404
        return jsonify({'error': error}), 409 if status == 'busy' else 400

    @app.delete('/api/chats/<chat_id>/attempts/<int:turn_index>')
    @require_token
    def remove_attempt(chat_id, turn_index):
        body = request.get_json(silent=True) or {}
        key = body.get('retry_key')
        if not isinstance(key, str) or len(key) != 64:
            return jsonify({'error': 'Supply the displayed attempt retry_key.'}), 400
        try:
            validate_chat_id(chat_id)
            if not chat_path(chat_id).exists():
                return jsonify({'error': 'Chat not found.'}), 404
            with _JOBS_GUARD:
                if chat_id in _ACTIVE_JOBS:
                    return jsonify({'error': 'Wait for this chat to finish before deleting an attempt.'}), 409
                lock = _chat_lock(chat_id)
                if not lock.acquire(blocking=False):
                    return jsonify({'error': 'Chat is currently in use. Try again.'}), 409
            try:
                chat = load_chat(chat_id, main.MODEL_NAME)
                turns = chat['turns']
                if turn_index < 0 or turn_index >= len(turns) or retry_key(turns[turn_index]) != key:
                    return jsonify({'error': 'This attempt changed or no longer exists. Refresh the chat.'}), 409

                def root_of(index):
                    seen = set()
                    while index not in seen:
                        seen.add(index)
                        ref = turns[index].get('retry_of')
                        parent = ref.get('turn_index') if isinstance(ref, dict) else None
                        if not isinstance(parent, int) or parent < 0 or parent >= len(turns):
                            break
                        index = parent
                    return index

                root = root_of(turn_index)
                group = [index for index in range(len(turns)) if root_of(index) == root]
                if len(group) <= 1:
                    return jsonify({'error': 'The only attempt for a message cannot be deleted.'}), 409

                removed_parent = turns[turn_index].get('retry_of', {}).get('turn_index')
                if not isinstance(removed_parent, int) or removed_parent < 0 or removed_parent >= len(turns):
                    removed_parent = None
                direct_children = [index for index in group if index != turn_index
                                   and turns[index].get('retry_of', {}).get('turn_index') == turn_index]
                promoted = min(direct_children) if removed_parent is None and direct_children else None
                replacement = removed_parent if removed_parent is not None else promoted
                old_turns = turns
                old_to_new = {old: new for new, old in enumerate(i for i in range(len(old_turns)) if i != turn_index)}
                turns = [turn for index, turn in enumerate(old_turns) if index != turn_index]
                for old_index, turn in ((i, old_turns[i]) for i in range(len(old_turns)) if i != turn_index):
                    ref = turn.get('retry_of')
                    parent = ref.get('turn_index') if isinstance(ref, dict) else None
                    target = replacement if parent == turn_index else parent
                    if old_index == promoted or not isinstance(target, int) or target == turn_index or target not in old_to_new:
                        turn.pop('retry_of', None)
                    else:
                        new_parent = old_to_new[target]
                        turn['retry_of'] = {'turn_index': new_parent, 'retry_key': retry_key(turns[new_parent])}
                chat['turns'] = turns
                chat.pop('summary', None)  # Its through_turn and claims refer to the old attempt indexes.
                chat.pop('attempt_selections', None)  # Deleted indexes may invalidate any selected branch.
                chat['stats'] = {
                    'turns': len(turns),
                    'elapsed_seconds': round(sum(float(item.get('elapsed_seconds') or 0) for item in turns), 3),
                    'prompt_tokens': sum(int(item.get('prompt_tokens') or 0) for item in turns),
                    'generated_tokens': sum(int(item.get('generated_tokens') or 0) for item in turns),
                    'total_tokens': sum(int(item.get('total_tokens') or 0) for item in turns),
                }
                save_chat(chat)
                return jsonify({'deleted': True, 'remaining_attempts': len(group) - 1})
            finally:
                lock.release()
        except (ValueError, RuntimeError) as exc:
            return jsonify({'error': str(exc)}), 400

    @app.patch('/api/chats/<chat_id>/branch')
    @require_token
    def select_attempt_branch(chat_id):
        body = request.get_json(silent=True) or {}
        index, key = body.get('turn_index'), body.get('retry_key')
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            return jsonify({'error': 'Supply a valid turn_index.'}), 400
        if not isinstance(key, str) or len(key) != 64:
            return jsonify({'error': 'Supply the displayed attempt retry_key.'}), 400
        try:
            validate_chat_id(chat_id)
            if not chat_path(chat_id).exists():
                return jsonify({'error': 'Chat not found.'}), 404
            with _JOBS_GUARD:
                if chat_id in _ACTIVE_JOBS:
                    return jsonify({'error': 'Wait for this chat to finish before changing branches.'}), 409
                lock = _chat_lock(chat_id)
                if not lock.acquire(blocking=False):
                    return jsonify({'error': 'Chat is currently in use. Try again.'}), 409
            try:
                chat = load_chat(chat_id, main.MODEL_NAME)
                turns = chat['turns']
                if index >= len(turns) or retry_key(turns[index]) != key:
                    return jsonify({'error': 'This attempt changed or no longer exists. Refresh the chat.'}), 409
                root, seen = index, set()
                while root not in seen:
                    seen.add(root)
                    ref = turns[root].get('retry_of')
                    parent = ref.get('turn_index') if isinstance(ref, dict) else None
                    if not isinstance(parent, int) or parent < 0 or parent >= len(turns):
                        break
                    root = parent
                group = [candidate for candidate in range(len(turns)) if _attempt_root(turns, candidate) == root]
                if len(group) <= 1:
                    return jsonify({'error': 'This message has no alternative attempts.'}), 409
                chat.setdefault('attempt_selections', {})[str(root)] = index
                chat.pop('summary', None)
                save_chat(chat)
                return jsonify({'selected': index, 'root': root})
            finally:
                lock.release()
        except (ValueError, RuntimeError) as exc:
            return jsonify({'error': str(exc)}), 400

    @app.post("/api/chats/<chat_id>/messages")
    @require_token
    def send_message(chat_id: str):
        body = request.get_json(silent=True) or {}
        if not isinstance(body, dict):
            return jsonify({'error': 'Expected a JSON object.'}), 400
        if 'tool_iterations_explicit' in body and not isinstance(body['tool_iterations_explicit'], bool):
            return jsonify({'error': 'tool_iterations_explicit must be a boolean'}), 400
        if 'coding_mode' in body and not isinstance(body['coding_mode'], bool):
            return jsonify({'error': 'coding_mode must be a boolean'}), 400
        if 'router_disabled' in body and not isinstance(body['router_disabled'], bool):
            return jsonify({'error': 'router_disabled must be a boolean'}), 400
        if 'think' in body and not isinstance(body['think'], bool):
            return jsonify({'error': 'think must be a boolean'}), 400
        device = body.get('device', 'cpu')
        try:
            gpu_layers(device)
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        instruction = str(body.get("message") or "").strip()
        try:
            if not chat_path(chat_id).exists():
                return jsonify({'error': 'Chat not found.'}), 404
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        with _JOBS_GUARD:
            if BENCHMARKS.running():
                return jsonify({'error': 'A CPU/GPU benchmark is running. Wait for it to finish or cancel it in the dashboard.'}), 409
            if chat_id in _ACTIVE_JOBS:
                return jsonify({'error': 'this chat is already generating'}), 409
        is_retry = 'retry_turn' in body
        edited_message = None
        if is_retry:
            index = body['retry_turn']
            if (isinstance(index, bool) or not isinstance(index, int) or index < 0
                    or not isinstance(body.get('retry_key'), str) or len(body['retry_key']) != 64):
                return jsonify({'error': 'Supply a valid retry_turn index and retry_key from the displayed chat.'}), 400
            if body.get('message') or body.get('images'):
                return jsonify({'error': 'Retry reuses the saved request and images; do not supply replacements.'}), 400
            if 'edited_message' in body:
                edited_message = body.get('edited_message')
                if not isinstance(edited_message, str) or not edited_message.strip() or len(edited_message.strip()) > 20_000:
                    return jsonify({'error': 'edited_message must contain 1-20000 characters.'}), 400
                edited_message = edited_message.strip()
            attachments = []
        else:
            try:
                attachments = prepare_attachments(body.get('images', []))
            except ImageInputError as exc:
                return jsonify({'error': str(exc)}), 400
            if not instruction and attachments:
                instruction = 'Describe these images.'
            if not instruction or len(instruction) > 20_000:
                return jsonify({"error": "message must contain 1-20000 characters, or attach an image"}), 400
        source_chat = load_chat(chat_id, main.MODEL_NAME)
        try:
            settings = generation_settings(body.get('generation_settings'), source_chat.get('generation_settings'))
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        thinking_mode = ('on' if body.get('think') is True else 'off' if body.get('think') is False
                         else source_chat.get('thinking', 'auto'))
        if thinking_mode not in ('auto', 'on', 'off'):
            thinking_mode = 'auto'
        effective_think = None if thinking_mode == 'auto' else thinking_mode == 'on'
        if is_retry:
            try:
                instruction, attachments, _ = retry_inputs(source_chat, body['retry_turn'], body['retry_key'])
                if edited_message is not None:
                    instruction = edited_message
            except ValueError as exc:
                return jsonify({'error': str(exc)}), 400
        coding_mode = body.get('coding_mode', bool(source_chat.get('coding_mode', False)))
        router_disabled = body.get('router_disabled', bool(source_chat.get('router_disabled', False)))
        if is_retry:
            coding_mode = bool(source_chat['turns'][body['retry_turn']].get('coding_mode', False))
            router_disabled = body.get('router_disabled',
                bool(source_chat['turns'][body['retry_turn']].get('router_disabled', False)))
        if (coding_mode and settings['max_tool_iterations'] == 4
                and ('generation_settings' not in body or body.get('tool_iterations_explicit') is False)):
            settings['max_tool_iterations'] = 12
        job = Generation(instruction, attachments,
                         str(body.get('model') or source_chat.get('model') or main.MODEL_NAME),
                         len(source_chat['turns']))
        job.request['device'] = device
        job.request['coding_mode'] = coding_mode
        job.request['router_disabled'] = router_disabled
        job.request['thinking'] = thinking_mode
        job.request['generation_settings'] = settings
        cancel_event = threading.Event()
        with _JOBS_GUARD:
            if BENCHMARKS.running():
                return jsonify({'error': 'A CPU/GPU benchmark is running. Wait for it to finish or cancel it in the dashboard.'}), 409
            if chat_id in _ACTIVE_JOBS:
                return jsonify({"error": "this chat is already generating"}), 409
            _ACTIVE_JOBS[chat_id] = cancel_event
            # Expire completed replay buffers; active generations are never discarded.
            for key, old in list(_GENERATIONS.items()):
                if old.finished and time.monotonic() - old.updated > 3600:
                    _GENERATIONS.pop(key, None)
            _GENERATIONS[chat_id] = job

        def publish(kind: str, data):
            job.publish(kind, data)

        def choose_context(information):
            identifier = uuid.uuid4().hex
            choices = queue.Queue(maxsize=1)
            with _JOBS_GUARD:
                _CONTEXT_WAITS[chat_id] = {"id": identifier, "queue": choices,
                                          "limit": information['context_tokens'], "answered": False}
            publish('context_required', {**information, 'request_id': identifier})
            try:
                while not cancel_event.is_set():
                    try:
                        return choices.get(timeout=0.25)
                    except queue.Empty:
                        pass
                raise InterruptedError('generation cancelled')
            finally:
                with _JOBS_GUARD:
                    if _CONTEXT_WAITS.get(chat_id, {}).get('id') == identifier:
                        _CONTEXT_WAITS.pop(chat_id, None)
                publish('context_resolved', {})

        def worker():
            details = {}
            pending_index = None
            started = time.monotonic()
            try:
                with _chat_lock(chat_id):
                    if not chat_path(chat_id).exists():
                        raise RuntimeError("chat not found")
                    chat = load_chat(chat_id, main.MODEL_NAME)
                    if not is_retry and instruction.startswith('/'):
                        if attachments:
                            raise ValueError('Send commands without images; attachments were not consumed.')
                        from chat_commands import execute_command
                        answer = execute_command(chat, instruction, model=chat.get('model'),
                            device=device, settings=settings, cancel_event=cancel_event)
                        record = {'timestamp': datetime.now().astimezone().isoformat(timespec='seconds'),
                                  'instruction': instruction, 'answer': answer, 'command': True,
                                  'success': True, 'stop_reason': 'command', 'messages': [],
                                  'model': chat.get('model'), 'run_id': job.id}
                        index = len(chat['turns'])
                        append_turn(chat, record)
                        publish('content', answer)
                        publish('done', {'persisted': True, 'success': True, 'answer': answer,
                                         'turn_index': index, 'retry_key': retry_key(record)})
                        return
                    run_instruction, run_attachments = instruction, attachments
                    if is_retry:
                        run_instruction, run_attachments, prior = retry_inputs(chat, body['retry_turn'], body['retry_key'])
                        if edited_message is not None:
                            run_instruction = edited_message
                        retry_root = _attempt_root(chat['turns'], body['retry_turn'])
                        summary = chat.get('summary')
                        if (isinstance(summary, dict)
                                and int(summary.get('through_turn', -1)) >= retry_root):
                            # The selected branch may be quoted in rolling memory;
                            # discard it before saving the replacement attempt.
                            chat.pop('summary', None)
                    else:
                        prior, _ = context_messages(chat)
                    model = str(body.get("model") or chat.get("model") or main.MODEL_NAME)
                    pending = {
                        'timestamp': datetime.now().astimezone().isoformat(timespec='seconds'),
                        'run_id': job.id, 'device': device, 'coding_mode': coding_mode,
                        'router_disabled': router_disabled, 'instruction': run_instruction, 'answer': '',
                        'model': model, 'attachments': image_metadata(run_attachments),
                        'messages': [{'role': 'user', 'content': run_instruction,
                                      **({'images': [a['data'] for a in run_attachments]} if run_attachments else {})}],
                        'success': False, 'stop_reason': 'generating',
                    }
                    if is_retry:
                        pending['retry_of'] = {'turn_index': body['retry_turn'], 'retry_key': body['retry_key']}
                    pending_index = len(chat['turns'])
                    append_turn(chat, pending)  # Durable request/images before contacting the model.
                    kind, failure = 'done', None
                    capabilities = set()
                    try:
                        capabilities = main.get_model_capabilities(model)
                        requested_context = int(body.get('context_tokens') or chat.get('context_tokens') or main.DEFAULT_CONTEXT_TOKENS)
                        memory_check = check_context_memory(model, requested_context, main.OLLAMA_URL)
                        if not memory_check['allowed']:
                            smaller = memory_check.get('suggested_context_tokens')
                            if smaller:
                                chat['context_tokens'] = smaller
                                publish('context_usage', {'used_tokens': 0, 'context_tokens': smaller, 'estimated': True})
                                memory_check['reason'] += f' Context reset to {smaller:,} tokens; use Retry to try again.'
                            raise main.OllamaError(memory_check['reason'])
                        main.run(
                            run_instruction, model, think=effective_think, device=device, coding_mode=coding_mode,
                            router_disabled=router_disabled,
                            images=run_attachments, model_capabilities=capabilities,
                            keep_alive=settings['keep_alive'], timeout=settings['timeout'],
                            max_tool_iterations=settings['max_tool_iterations'],
                            temperature=settings['temperature'],
                            log_enabled=False, prior_messages=prior, run_details=details,
                            max_output_tokens=settings['max_output_tokens'],
                            context_tokens=int(body.get("context_tokens") or chat.get("context_tokens") or main.DEFAULT_CONTEXT_TOKENS),
                            context_handler=choose_context,
                            event_callback=publish, console_output=False,
                            cancel_event=cancel_event,
                        )
                    except InterruptedError:
                        kind, failure = 'cancelled', 'Generation interrupted. Request, images and partial output were saved.'
                    except Exception as exc:
                        kind, failure = 'error', str(exc)
                    success = bool(details.get('success')) and kind == 'done'
                    record = {**pending, **details, 'success': success}
                    record['run_id'] = job.id
                    if not success:
                        record.update(answer=job.partial['content'] or details.get('answer', ''),
                                      stop_reason=('cancelled' if kind == 'cancelled' else
                                                   'repetition' if isinstance(failure, str) and 'repetitive loop' in failure else
                                                   details.get('stop_reason') or 'failed'),
                                      elapsed_seconds=round(time.monotonic() - started, 3),
                                      messages=pending['messages'] + [{'role': 'assistant',
                                          'content': job.partial['content'], 'thinking': job.partial['thinking']}])
                        if failure:
                            record['error'] = failure
                    if is_retry:
                        record['retry_of'] = pending['retry_of']
                    chat['model'] = model
                    chat['thinking'] = thinking_mode
                    chat['coding_mode'] = coding_mode
                    chat['router_disabled'] = router_disabled
                    chat['generation_settings'] = settings
                    if 'tool_iterations_explicit' in body:
                        chat['tool_iterations_explicit'] = body['tool_iterations_explicit']
                    if capabilities:
                        chat['model_capabilities'] = sorted(capabilities)
                    if success:
                        chat['context_tokens'] = details.get('context_tokens', chat.get('context_tokens', main.DEFAULT_CONTEXT_TOKENS))
                    first_title = success and not chat.get('title')
                    if first_title:
                        chat['title'] = fallback_title(run_instruction)
                        chat['title_source'] = 'auto'
                        chat['title_run_id'] = job.id
                    chat['turns'].pop(pending_index)
                    if is_retry:
                        root = _attempt_root(chat['turns'], body['retry_turn'])
                        chat.setdefault('attempt_selections', {})[str(root)] = pending_index
                    append_turn(chat, record)
                    if first_title:
                        with _JOBS_GUARD:
                            _TITLE_JOBS.add(chat_id)
                        threading.Thread(target=finish_chat_title,
                            args=(chat_id, model, run_instruction, record.get('answer', ''), chat['title'], job.id, device),
                            daemon=True).start()
                    publish(kind, {'persisted': True, 'success': success,
                                   'answer': record.get('answer', ''),
                                   'message': failure or 'Incomplete attempt saved.',
                                   'turn_index': pending_index, 'retry_key': retry_key(record)})
            except Exception as exc:
                publish('error', {'message': str(exc)})
            finally:
                with _JOBS_GUARD:
                    _ACTIVE_JOBS.pop(chat_id, None)
                with job.condition:
                    job.finished = True
                    job.condition.notify_all()

        threading.Thread(target=worker, daemon=True).start()

        return Response(job.stream(), mimetype="application/x-ndjson",
                        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no", "X-Generation-ID": job.id})

    @app.get('/api/chats/<chat_id>/generation/<generation_id>')
    @require_token
    def resume_generation(chat_id, generation_id):
        with _JOBS_GUARD:
            job = _GENERATIONS.get(chat_id)
            if not job or job.id != generation_id:
                return jsonify({'error': 'Generation is no longer available. Reload the chat.'}), 404
        try:
            after = int(request.args.get('after', '0'))
            if after < 0 or after > len(job.events):
                raise ValueError
        except ValueError:
            return jsonify({'error': 'Invalid stream cursor.'}), 400
        return Response(job.stream(after), mimetype='application/x-ndjson',
                        headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no', 'X-Generation-ID': job.id})

    @app.post("/api/chats/<chat_id>/context")
    @require_token
    def increase_context(chat_id):
        body = request.get_json(silent=True) or {}
        factor = body.get('factor')
        if isinstance(factor, bool) or factor not in (1.5, 2):
            return jsonify({'error': 'factor must be 1.5 or 2'}), 400
        with _JOBS_GUARD:
            pending = _CONTEXT_WAITS.get(chat_id)
            if not pending or pending['id'] != body.get('request_id') or pending['answered']:
                return jsonify({'error': 'no matching context decision is pending'}), 409
            limit = math.ceil(pending['limit'] * factor)
            job = _GENERATIONS.get(chat_id)
            model = job.request['model'] if job else main.MODEL_NAME
        memory_check = check_context_memory(model, limit, main.OLLAMA_URL)
        if not memory_check['allowed']:
            return jsonify({'error': memory_check['reason'], 'memory_check': memory_check}), 409
        with _JOBS_GUARD:
            if _CONTEXT_WAITS.get(chat_id) is not pending or pending['answered']:
                return jsonify({'error': 'Context decision is no longer pending.'}), 409
            pending['answered'] = True
            pending['queue'].put_nowait(limit)
        return jsonify({'context_tokens': limit})

    @app.post("/api/chats/<chat_id>/cancel")
    @require_token
    def cancel_message(chat_id: str):
        try:
            validate_chat_id(chat_id)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        with _JOBS_GUARD:
            cancel_event = _ACTIVE_JOBS.get(chat_id)
            if cancel_event is None:
                return jsonify({"cancelled": False, "message": "no active generation"}), 404
            cancel_event.set()
        return jsonify({"cancelled": True})

    @app.get('/api/sites')
    @require_token
    def sites_list():
        from site_preview import list_sites, PREVIEW_PORT
        return jsonify({'sites': [{'name': name, 'path': f'/sites/{name}/'} for name in list_sites()],
                        'preview_port': PREVIEW_PORT})

    return app


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Serve the Ollama chat UI on a local network.")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind address; use 0.0.0.0 for LAN access")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--token", default=os.getenv("OLLAMA_WEB_TOKEN"))
    return parser.parse_args(argv)


def cli(argv=None) -> int:
    args = parse_args(argv)
    app = create_app(args.token)
    print(f"Web UI: http://{args.host}:{args.port}", flush=True)
    print("Authentication: " + ("token required" if args.token else "disabled"), flush=True)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        warning = ("Anyone who can reach this port can run tools and read chat history."
                   if not args.token else
                   "Anyone with this token can run tools and read chat history.")
        print(f"LAN mode enabled. {warning}", flush=True)
    from site_preview import start_preview
    start_preview(args.host, args.port)
    from waitress import serve
    serve(app, host=args.host, port=args.port, threads=8)
    return 0


app = create_app(os.getenv("OLLAMA_WEB_TOKEN"))


if __name__ == "__main__":
    raise SystemExit(cli())
