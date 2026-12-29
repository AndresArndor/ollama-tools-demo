"""Installed by the remote administrator. Only this process speaks the SSH protocol."""
import codecs
import fcntl
import json
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path('/srv/ollama-agent')
WORK = ROOT / 'work' / 'data'
BACKUPS = ROOT / 'backups' / 'data'
IMAGE = Path('/etc/ollama-agent-image')
PODMAN = '/usr/bin/podman'
COMMAND_LIMIT = 300
TASK_LIMIT = 1800
MAX_STEPS = 12
MAX_OUTPUT = 65536
GIB = 1024 ** 3
NAME = 'ollama-isolated-job'

# Only runs inside the container. No workspace path is interpreted by the host.
FILE_PROGRAM = r"""
import json, os, pathlib, shutil, sys
a = json.load(sys.stdin)
op = a['action']
p = pathlib.Path(a['path'])
base = pathlib.Path('/workspace')
if p.is_absolute() or '..' in p.parts or not (base / p).resolve().is_relative_to(base):
    sys.exit('Use a path relative to /workspace')
if op == 'remote_list':
    for item in p.iterdir():
        print(item.name, flush=True)
elif op == 'remote_read':
    with p.open('rb') as src:
        sys.stdout.buffer.write(src.read(65537))
elif op == 'remote_write':
    if p == pathlib.Path('.'):
        sys.exit('File path required')
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(a['content'], encoding='utf8')
elif op == 'remote_delete':
    if p == pathlib.Path('.'):
        sys.exit('Cannot delete the workspace root')
    if p.is_symlink() or not p.is_dir():
        p.unlink()
    else:
        shutil.rmtree(p)
else:
    sys.exit('Unknown operation')
"""

# Refuse hosts where the runtime silently ignores resource options.
PROBE = """
import os, pathlib, sys
def read(name):
    return pathlib.Path('/sys/fs/cgroup',name).read_text().strip()
quota,period = map(int, read('cpu.max').split())
assert 0 < quota <= 2*period
assert int(read('memory.max')) <= 2147483648 and int(read('memory.swap.max')) == 0
assert int(read('pids.max')) <= 128
assert os.getuid() != 0 and os.access('/workspace',os.W_OK)
assert os.statvfs('/').f_flag & os.ST_RDONLY
assert set(os.listdir('/sys/class/net')) <= {'lo'}
assert not os.path.exists('/run/secrets')
status = dict(line.split(':',1) for line in open('/proc/self/status') if ':' in line)
assert int(status['NoNewPrivs']) == 1 and int(status['CapEff'],16) == 0
assert int(status['Seccomp']) == 2
assert os.access('/bin/sh',os.X_OK)
"""


def send(**fields):
    print(json.dumps(fields, ensure_ascii=True, separators=(',', ':')), flush=True)


def sandbox(image, seconds, entrypoint, *args):
    return [PODMAN, 'run', '--name', NAME, '--rm', '--pull=never', '--interactive',
            '--timeout', str(seconds), '--stop-timeout=1', '--network=none',
            '--read-only', '--read-only-tmpfs=false', '--tmpfs=/tmp:rw,nosuid,nodev,size=128m',
            '--cap-drop=ALL', '--security-opt=no-new-privileges', '--userns=keep-id',
            '--user', f'{os.getuid()}:{os.getgid()}', '--cgroupns=private',
            '--pids-limit=128', '--cpus=2', '--memory=2g', '--memory-swap=2g',
            '--log-driver=none', '--http-proxy=false', '--image-volume=ignore',
            '--volume', f'{WORK}:/workspace:rw,nosuid,nodev', '--workdir=/workspace',
            '--entrypoint', entrypoint, image, *args]


def quiet(args, timeout=30):
    subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=True, timeout=timeout)


def cleanup():
    quiet([PODMAN, 'rm', '--ignore', '--force', '--time=0', NAME], 15)


def preflight():
    if os.getuid() == 0:
        raise ValueError()
    for directory, limit in ((WORK, 5), (BACKUPS, 32)):
        fs = os.statvfs(directory)
        if (directory.resolve() != directory or not directory.parent.is_mount()
                or directory.stat().st_dev != directory.parent.stat().st_dev
                or directory.parent.stat().st_uid != 0 or directory.stat().st_uid != os.getuid()
                or not 0 < fs.f_blocks * fs.f_frsize <= limit * GIB):
            raise ValueError()
    if WORK.stat().st_dev == BACKUPS.stat().st_dev:
        raise ValueError()
    image = IMAGE.read_text().strip()
    if not re.fullmatch(r'(sha256:)?[a-f0-9]{64}', image):
        raise ValueError()
    cleanup()
    WORK.chmod(0o700)
    quiet(sandbox(image, 20, '/usr/local/bin/python3', '-I', '-S', '-c', PROBE))
    return image


def snapshots():
    return sorted((p.name for p in BACKUPS.iterdir() if re.fullmatch(r'[0-9]{20}', p.name)
                   and p.is_dir() and not p.is_symlink()), reverse=True)


def remove_tree(path):
    # An untrusted task may have made a directory read-only. GNU chmod -R
    # skips symlinks below the root, which is never a symlink here.
    quiet(['/usr/bin/chmod', '-R', 'u+rwX', '--', str(path)], 30)
    shutil.rmtree(path)


def snapshot():
    # A failed copy never replaces a good snapshot. Backup storage is a different
    # filesystem and is never mounted into a container.
    names = snapshots()
    identifier = f'{max(time.time_ns(), int(names[0])+1 if names else 0):020d}'
    staging = BACKUPS / '.pending'
    if staging.exists():
        remove_tree(staging)
    quiet(['/usr/bin/cp', '-a', '--', str(WORK), str(staging)], 120)
    staging.rename(BACKUPS / identifier)
    for old in names[4:]:
        remove_tree(BACKUPS / old)
    return identifier


def restore(identifier):
    names = snapshots()
    if identifier not in names:
        raise ValueError()
    # Retain the selected snapshot even when it is the oldest.
    source = BACKUPS / identifier
    for item in WORK.iterdir():
        if item.is_symlink() or not item.is_dir():
            item.unlink()
        else:
            remove_tree(item)
    quiet(['/usr/bin/cp', '-a', '--', str(source) + '/.', str(WORK)], 120)


def command(image, seconds, request):
    action = request['action']
    if action == 'remote_exec':
        data = request['command'].encode('utf8')
        args = sandbox(image, seconds, '/bin/sh', '-s')
    elif action in ('remote_read', 'remote_list', 'remote_write', 'remote_delete'):
        data = json.dumps(request).encode()
        args = sandbox(image, seconds, '/usr/local/bin/python3', '-I', '-S', '-c', FILE_PROGRAM)
    else:
        raise ValueError()
    # SSH stdin always belongs to the controller, never to the workload.
    with tempfile.TemporaryFile() as script:
        script.write(data)
        script.seek(0)
        return subprocess.Popen(args, stdin=script, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, start_new_session=True)


def serve():
    send(protocol=1)
    deadline = time.monotonic() + TASK_LIMIT
    image = proc = None
    buffer = bytearray()
    step = 0
    with selectors.DefaultSelector() as selector:
        selector.register(0, selectors.EVENT_READ, 'input')

        def flush_output(final=False):
            nonlocal next_flush
            for channel, pending in chunks.items():
                text = decoders[channel].decode(pending, final)
                pending.clear()
                for i in range(0, len(text), 4096):
                    send(step=step, stream=channel, text=text[i:i+4096])
            next_flush = time.monotonic() + .2

        def finish(reason):
            nonlocal proc
            if reason != 'exited':
                cleanup()
            try:
                code = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                cleanup()
                raise
            for pipe in (proc.stdout, proc.stderr):
                if not pipe.closed:
                    selector.unregister(pipe)
                    pipe.close()
            proc = None
            flush_output(True)
            send(step=step, state=reason, code=code, truncated=truncated)

        try:
            while True:
                now = time.monotonic()
                if now >= deadline:
                    return
                if proc and now >= next_flush:
                    flush_output()
                if proc and now >= end:
                    finish('timeout')
                if proc and len(selector.get_map()) == 1 and proc.poll() is not None:
                    finish('exited')
                for key, _ in selector.select(.15):
                    if key.data != 'input':
                        if key.fileobj.closed:
                            continue
                        data = os.read(key.fd, 8192)
                        if not data:
                            selector.unregister(key.fileobj)
                            key.fileobj.close()
                            continue
                        if remaining:
                            chunks[key.data].extend(data[:remaining])
                            if len(chunks[key.data]) >= 4096:
                                flush_output()
                        truncated |= len(data) > remaining
                        remaining = max(0, remaining - len(data))
                        continue
                    chunk = os.read(0, 65536)
                    if not chunk:
                        return
                    buffer.extend(chunk)
                    if len(buffer) > 131072:
                        raise ValueError()
                    while b'\n' in buffer:
                        line, _, buffer = buffer.partition(b'\n')
                        request = json.loads(line)
                        action = request['action']
                        if image is None:
                            if action not in ('check', 'restore', 'open'):
                                raise ValueError()
                            image = preflight()
                            if action == 'restore':
                                restore(request['snapshot'])
                            saved = snapshot() if action == 'open' else None
                            send(ready=True, snapshots=snapshots()[:5], saved=saved)
                            if action != 'open':
                                return
                        elif action == 'stop':
                            if proc and request['step'] == step:
                                finish('stopped')
                        elif action == 'close':
                            if proc:
                                finish('stopped')
                            send(closed=True)
                            return
                        else:
                            if proc or step >= MAX_STEPS or request['step'] != step+1:
                                raise ValueError()
                            step += 1
                            start = time.monotonic()
                            seconds = min(COMMAND_LIMIT, math.floor(deadline-start))
                            if seconds < 1:
                                return
                            end = start + seconds
                            remaining, truncated = MAX_OUTPUT, False
                            chunks = {'stdout': bytearray(), 'stderr': bytearray()}
                            decoders = {c: codecs.getincrementaldecoder('utf-8')('replace') for c in chunks}
                            next_flush = start
                            proc = command(image, seconds, request)
                            selector.register(proc.stdout, selectors.EVENT_READ, 'stdout')
                            selector.register(proc.stderr, selectors.EVENT_READ, 'stderr')
        finally:
            if proc:
                finish('stopped')


def main():
    if os.getenv('SSH_ORIGINAL_COMMAND') != 'false':
        return 1
    os.umask(0o077)
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(1))
    signal.alarm(TASK_LIMIT + 20)
    with (BACKUPS / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            send(error='busy')
            return 1
        try:
            serve()
        except (BrokenPipeError, ConnectionResetError):
            return 1
        except Exception:
            send(error='runner')
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
