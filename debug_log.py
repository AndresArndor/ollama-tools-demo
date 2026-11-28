"""Per-request diagnostic logging for the Ollama agent.

This log is intentionally exhaustive and may contain prompts, private model
thinking, credentials mentioned in prompts, and complete tool results.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import threading
import time
import uuid
from datetime import datetime
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any


DEBUG_LOG_FILE = Path(os.getenv(
    "OLLAMA_DEBUG_LOG", Path(__file__).parent / "debug.log"
))
_WRITE_LOCK = threading.Lock()
_HOST_STATE_LOCK = threading.Lock()
_HOST_STATE_CACHE = None
_ACTIVE_LOG = ContextVar("active_diagnostic", default=None)


def record_attempt(function):
    """Retain a terminal outcome even when a request fails before producing an answer."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        token = _ACTIVE_LOG.set(None)
        try:
            return function(*args, **kwargs)
        except BaseException as exc:
            diagnostic = _ACTIVE_LOG.get()
            if diagnostic is not None:
                diagnostic.event("attempt_cancelled" if isinstance(exc, (InterruptedError, KeyboardInterrupt))
                                 else "attempt_failed", exception=repr(exc), success=False)
                diagnostic.capture_ollama_service_log("attempt_ended")
                details = kwargs.get('run_details')
                if details is not None:
                    details.update(diagnostic_id=diagnostic.dialog_id,
                                   diagnostic_path=str(diagnostic.path))
            raise
        finally:
            active = _ACTIVE_LOG.get()
            if active is not None:
                active.flush()
            _ACTIVE_LOG.reset(token)
    return wrapped


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _json_default(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return repr(value)


class DiagnosticLog:
    """An independent flushed JSONL trace; debug.log points to the latest request."""

    def __init__(self, instruction: str, model: str, configuration: dict[str, Any]) -> None:
        self.dialog_id = uuid.uuid4().hex
        trace_dir = DEBUG_LOG_FILE.parent / (DEBUG_LOG_FILE.stem + "_traces")
        self.path = trace_dir / (self.dialog_id + ".jsonl")
        _ACTIVE_LOG.set(self)
        self.started_at = _now()
        self._pending = []
        self._pending_chars = 0
        self._last_flush = time.monotonic()
        self._lock = threading.Lock()
        header = {
            "timestamp": self.started_at,
            "event": "dialog_start",
            "dialog_id": self.dialog_id,
            "warning": (
                "EXHAUSTIVE DIAGNOSTIC LOG: contains full prompts, private thinking, "
                "tool arguments/results, and Ollama service output. Do not share blindly."
            ),
            "instruction": instruction,
            "model": model,
            "configuration": configuration,
            "process": {"pid": os.getpid(), "cwd": os.getcwd()},
            "platform": platform.platform(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _WRITE_LOCK:
            self.path.write_text(
                json.dumps(header, ensure_ascii=False, default=_json_default) + "\n",
                encoding="utf-8",
            )
            # Preserve an existing legacy trace before replacing the latest pointer.
            if DEBUG_LOG_FILE.exists() and not DEBUG_LOG_FILE.is_symlink():
                DEBUG_LOG_FILE.replace(trace_dir / ("legacy-" + self.dialog_id + ".jsonl"))
            pointer = DEBUG_LOG_FILE.with_name(DEBUG_LOG_FILE.name + "." + self.dialog_id + ".tmp")
            pointer.symlink_to(self.path.resolve())
            os.replace(pointer, DEBUG_LOG_FILE)
        self.capture_host_state("dialog_start")

    def event(self, kind: str, data: Any = None, **fields: Any) -> None:
        record = {
            "timestamp": _now(), "event": kind, "dialog_id": self.dialog_id,
            **fields,
        }
        if data is not None:
            record["data"] = data
        encoded = json.dumps(record, ensure_ascii=False, default=_json_default) + "\n"
        with self._lock:
            self._pending.append(encoded)
            self._pending_chars += len(encoded)
            if (kind != 'ollama_stream_line' or self._pending_chars >= 64 * 1024
                    or time.monotonic() - self._last_flush >= 0.25):
                self._flush_locked()

    def _flush_locked(self):
        if not self._pending:
            return
        try:
            # The trace path is unique. A replaced file must still be ignored.
            with self.path.open('r+', encoding='utf-8') as handle:
                if self.dialog_id in handle.readline():
                    handle.seek(0, os.SEEK_END)
                    handle.writelines(self._pending)
                    handle.flush()
        except OSError:
            pass
        finally:
            self._pending.clear()
            self._pending_chars = 0
            self._last_flush = time.monotonic()

    def flush(self):
        with self._lock:
            self._flush_locked()

    def capture_host_state(self, reason: str) -> None:
        global _HOST_STATE_CACHE
        if reason == 'dialog_start':
            with _HOST_STATE_LOCK:
                cached = _HOST_STATE_CACHE
            if cached and time.monotonic() - cached[0] < 3:
                self.event('host_state', cached[1], reason=reason, cached=True)
                return
        commands = {
            "memory": ["free", "-h"],
            "swap": ["swapon", "--show"],
            "ollama_processes": ["ollama", "ps"],
            "ollama_models": ["ollama", "list"],
        }
        output = {}
        for name, command in commands.items():
            try:
                result = subprocess.run(command, capture_output=True, text=True,
                                        timeout=10, check=False)
                output[name] = {
                    "command": command, "returncode": result.returncode,
                    "stdout": result.stdout, "stderr": result.stderr,
                }
            except Exception as exc:
                output[name] = {"command": command, "error": repr(exc)}
        if reason == 'dialog_start':
            with _HOST_STATE_LOCK:
                _HOST_STATE_CACHE = time.monotonic(), output
        self.event("host_state", output, reason=reason)

    def capture_ollama_service_log(self, reason: str) -> str:
        """Capture service output since this turn began, including runner/OOM errors."""
        command = [
            "journalctl", "-u", "ollama", "--since", self.started_at,
            "--no-pager", "-o", "short-iso",
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=15, check=False)
            data = {
                "command": command, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr,
            }
        except Exception as exc:
            data = {"command": command, "error": repr(exc)}
        self.event("ollama_service_log", data, reason=reason)
        return data.get("stdout", "")
