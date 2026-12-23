"""Per-request context progress and user-controlled context expansion."""
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import time

ACTIVE_CONTEXT = ContextVar('active_context', default=None)


def memory_usage():
    try:
        values = {}
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, value, *_ = line.split()
            values[key.rstrip(':')] = int(value) * 1024
        total = values['MemTotal']
        available = values['MemAvailable']
        return {'total_bytes': total, 'used_bytes': total - available,
                'free_bytes': available, 'free_label': 'available RAM'}
    except (OSError, KeyError, ValueError):
        return {'total_bytes': None, 'used_bytes': None, 'free_bytes': None}


class ContextControl:
    def __init__(self, limit, emit=None, choose=None, cancel=None):
        self.limit = limit
        self.emit = emit or (lambda *args: None)
        self.choose = choose
        self.cancel = cancel
        self.last_usage = None
        self.last_sent = 0.0

    def progress(self, used, estimated=True, force=False):
        self.last_usage = {'used_tokens': max(0, int(used)), 'context_tokens': self.limit,
                           'estimated': estimated}
        now = time.monotonic()
        if force or now - self.last_sent >= 0.15:
            self.emit('context_usage', self.last_usage)
            self.last_sent = now

    def expand(self, used, estimated, required=0):
        if not self.choose:
            return False
        information = {'used_tokens': int(used), 'context_tokens': self.limit,
                       'estimated': estimated, 'required_tokens': int(required),
                       'memory': memory_usage()}
        new_limit = self.choose(information)
        if new_limit is False:
            return False
        if self.cancel and self.cancel.is_set():
            raise InterruptedError('generation cancelled')
        if new_limit is None:
            raise InterruptedError('generation cancelled')
        new_limit = int(new_limit)
        if new_limit <= self.limit or new_limit > self.limit * 2:
            raise ValueError('Context increase must be larger and no more than ×2.')
        self.limit = new_limit
        self.progress(used, estimated, force=True)
        return True


def context_session(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        control = ContextControl(kwargs.get('context_tokens', 16384), kwargs.get('event_callback'),
                                 kwargs.pop('context_handler', None), kwargs.get('cancel_event'))
        token = ACTIVE_CONTEXT.set(control)
        try:
            return function(*args, **kwargs)
        finally:
            ACTIVE_CONTEXT.reset(token)
    return wrapped
