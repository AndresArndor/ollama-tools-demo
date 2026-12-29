"""Dedicated SSH transport. Never accepts a destination, identity or SSH option from a tool."""
from dataclasses import dataclass
import ipaddress
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import threading
import time

CONFIG = Path.home() / '.config' / 'ollama-chat'
TASK_SECONDS = 1800
LOST = 'Remote connection lost. The last outcome is unknown. Check the workspace before retrying.'


class RemoteError(RuntimeError):
    """Safe, fixed text for the web client."""


@dataclass(frozen=True)
class Profile:
    alias: str
    address: str
    user: str
    port: int = 22


def profile():
    if os.environ.get('OLLAMA_REMOTE_AGENT') != '1':
        return None
    try:
        for path in (CONFIG, CONFIG/'remote.json', CONFIG/'remote.pub', CONFIG/'known_hosts'):
            info = path.lstat()
            if (info.st_uid != os.getuid() or info.st_mode & 0o022
                    or not (stat.S_ISDIR if path == CONFIG else stat.S_ISREG)(info.st_mode)):
                return None
        if not (CONFIG/'remote.pub').read_text().startswith('ssh-ed25519 '):
            return None
        p = Profile(**json.loads((CONFIG/'remote.json').read_text()))
        ip = ipaddress.ip_address(p.address)
        if (not isinstance(p.address, str) or ip.is_loopback or ip.is_unspecified or ip.is_multicast
                or '%' in p.address or (getattr(ip, 'ipv4_mapped', None) or ip).is_loopback
                or not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9._-]{0,47}', p.alias)
                or not re.fullmatch('[a-z_][a-z0-9_-]{0,31}', p.user) or p.user == 'root'
                or type(p.port) is not int or not 1 <= p.port <= 65535):
            return None
        return p
    except (ValueError, TypeError, OSError):
        return None


def ssh_args(p):
    socket = f'/run/user/{os.getuid()}/ollama-remote.sock'
    args = ['/usr/bin/ssh', '-F', '/dev/null', '-T', '-a', '-x', '-i', str(CONFIG/'remote.pub')]
    for option in ('BatchMode=yes', 'IdentitiesOnly=yes', f'IdentityAgent={socket}',
                   'PreferredAuthentications=publickey', 'ClearAllForwardings=yes',
                   'StrictHostKeyChecking=yes', 'UpdateHostKeys=no', 'GlobalKnownHostsFile=/dev/null',
                   f'UserKnownHostsFile={CONFIG}/known_hosts', 'ConnectTimeout=8',
                   'ServerAliveInterval=5', 'ServerAliveCountMax=2'):
        args.extend(['-o', option])
    # Without ForceCommand the remote command simply fails. Wait for the
    # runner's protocol greeting before writing any task data.
    return args + ['-p', str(p.port), '-l', p.user, '--', p.address, 'false']


class Session:
    def __init__(self, target, cancel, publish, action='open', snapshot=None):
        self.target, self.cancel, self.publish = target, cancel, publish
        self.request = {'action': action, 'snapshot': snapshot}
        self.cv = threading.Condition()
        self.done = threading.Event()
        self.ready = self.failure = self.job = None
        self.step = 0
        self.trace = []
        self.closed = False
        self.close_lock = threading.Lock()

    def __enter__(self):
        try:
            self.proc = subprocess.Popen(ssh_args(self.target), env={'PATH': '/usr/bin:/bin', 'LANG': 'C'},
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL)
        except OSError:
            raise RemoteError('Could not start the OpenSSH client.') from None
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.watch = threading.Thread(target=self._watch, daemon=True)
        self.watch.start()
        try:
            with self.cv:
                self._wait(lambda: self.ready, 180)
                if not self.ready:
                    raise RemoteError('Remote preparation timed out.')
            return self
        except BaseException:
            self.shutdown()
            raise

    def _watch(self):
        # Also works while the model is thinking or waiting for context.
        while not self.done.wait(.1):
            if self.cancel.is_set():
                try:
                    self._request_close()
                except RemoteError:
                    pass
                finally:
                    if not self.done.is_set():
                        self.proc.kill()
                return

    def _send(self, **fields):
        raw = json.dumps(fields, ensure_ascii=False).encode() + b'\n'
        if len(raw) > 65536:
            raise ValueError('Split this request into smaller steps.')
        try:
            self.proc.stdin.write(raw)
            self.proc.stdin.flush()
        except OSError:
            raise RemoteError(LOST) from None

    def _line(self):
        line = self.proc.stdout.readline(65537)
        if not line or len(line) > 65536:
            raise ValueError()
        event = json.loads(line)
        if event.get('error') == 'busy':
            raise RemoteError('Remote workspace is busy.')
        if event.get('error'):
            raise RemoteError('Remote runner failed. Check isolation, disk space and snapshots on the host.')
        return event

    def _read(self):
        try:
            if self._line() != {'protocol': 1}:
                raise ValueError()
            self._send(**self.request)
            ready = self._line()
            names = ready['snapshots']
            if (ready['ready'] is not True or not isinstance(names, list) or len(names) > 5
                    or any(not re.fullmatch('[0-9]{20}', n) for n in names)
                    or (self.request['action'] == 'open' and ready['saved'] not in names)):
                raise ValueError()
            with self.cv:
                self.ready = {'snapshots': names, 'saved': ready.get('saved')}
                self.cv.notify_all()
            if self.request['action'] != 'open':
                return
            while True:
                event = self._line()
                with self.cv:
                    if event == {'closed': True} and self.closed:
                        return
                    self._update(event)
                    self.cv.notify_all()
        except Exception as exc:
            error = ('SSH connection failed. Check the pinned host key, dedicated agent and forced command.'
                     if not self.ready else LOST)
            with self.cv:
                self.failure = str(exc) if isinstance(exc, RemoteError) else error
                self.cv.notify_all()
        finally:
            self.done.set()

    def _update(self, event):
        job = self.job
        if not self.running or event['step'] != self.step:
            raise ValueError()
        if 'stream' in event:
            channel, text = event['stream'], event['text']
            if channel not in ('stdout', 'stderr') or not isinstance(text, str) or not text:
                raise ValueError()
            if len(text) + job['length'] > 65536:
                raise ValueError()
            job['length'] += len(text)
            job[channel].append(text)
            self.publish('remote_output', {'step': self.step, 'stream': channel, 'text': text})
        else:
            state, code = event['state'], event['code']
            if state not in ('exited', 'stopped', 'timeout') or type(code) is not int:
                raise ValueError()
            job['status'] = state
            job['code'] = code
            job['truncated'] = event['truncated'] is True
            self.trace[-1].update(status=state, code=code, truncated=job['truncated'],
                                  seconds=round(time.monotonic()-job['start'], 2))
            self.publish('remote_result', dict(self.trace[-1]))

    @property
    def running(self):
        return bool(self.job and self.job['status'] == 'running')

    def _wait(self, predicate, seconds):
        until = time.monotonic() + seconds
        while not predicate() and not self.failure and not self.cancel.is_set():
            left = until - time.monotonic()
            if left <= 0:
                break
            self.cv.wait(min(.2, left))
        self.check()

    def check(self):
        if self.cancel.is_set():
            raise InterruptedError()
        if self.failure:
            raise RemoteError(self.failure)

    def call(self, name, args, round_number, limit):
        with self.cv:
            self.check()
            if name in ('remote_status', 'remote_stop'):
                if not self.job:
                    raise ValueError('No previous command.')
                if self.running and name == 'remote_stop':
                    self._send(action='stop', step=self.step)
                wait = 20
            else:
                if self.running:
                    raise ValueError('A command is running. Use remote_status or remote_stop.')
                self._send(action=name, step=self.step+1, **args)
                self.step += 1
                self.job = dict(status='running', stdout=[], stderr=[], length=0, start=time.monotonic(),
                                cursor={'stdout': 0, 'stderr': 0})
                self.trace.append(dict(step=self.step, tool=name, status='running'))
                self.publish('remote_start', {**self.trace[-1], 'round': round_number, 'limit': limit,
                                             'description': args.get('command', args.get('path'))})
                wait = 5 if name == 'remote_exec' else 25
            self._wait(lambda: not self.running, wait)
            job = self.job
            result = {**self.trace[-1], 'elapsed': round(time.monotonic()-job['start'], 1)}
            for key in ('stdout', 'stderr'):
                text = ''.join(job[key][job['cursor'][key]:])
                job['cursor'][key] = len(job[key])
                if len(text) > 3000:
                    text = text[:1400] + '\n… omitted …\n' + text[-1500:]
                    result['truncated'] = True
                result[key] = text
            return result

    def _request_close(self):
        with self.close_lock:
            if self.ready and not self.done.is_set() and self.request['action'] == 'open':
                if not self.closed:
                    self.closed = True
                    self._send(action='close')
                if not self.done.wait(8):
                    self.failure = LOST

    def shutdown(self):
        try:
            self._request_close()
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
            self.reader.join(timeout=2)
            self.proc.stdin.close()
            self.proc.stdout.close()
            if self.running:
                self.trace[-1]['status'] = 'unconfirmed'
            self.done.set()

    def __exit__(self, kind, *_):
        try:
            self.shutdown()
        except (OSError, RemoteError):
            if not kind:
                raise RemoteError(LOST) from None
        if not kind:
            self.check()
