"""Bounded local-site browser inspection; no arbitrary URL, shell or JS input."""
import json
import os
import signal
import shutil
from pathlib import Path
import subprocess
import sys
import threading
import time

from site_preview import site_name, asset_path, snapshot, PREVIEW_PORT

_LOCK = threading.Lock()
WALL_SECONDS = 30


def _worker_command(worker):
    command = [sys.executable, worker]
    # Ubuntu's installed Chrome profile permits creating the browser's own
    # user-namespace sandbox. Keep that sandbox enabled; never use --no-sandbox.
    restriction = Path('/proc/sys/kernel/apparmor_restrict_unprivileged_userns')
    if restriction.exists() and restriction.read_text().strip() == '1' and shutil.which('aa-exec'):
        command = [shutil.which('aa-exec'), '-p', 'chrome', '--'] + command
    return command


def _kill_worker(process):
    # Chromium may create a separate process group. Collect descendants before
    # terminating its driver so a cancelled check does not orphan browsers.
    parents = {}
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            try:
                status = (entry / 'status').read_text()
                ppid = int(next(line.split()[1] for line in status.splitlines() if line.startswith('PPid:')))
                parents.setdefault(ppid, []).append(int(entry.name))
            except (OSError, ValueError, StopIteration):
                pass
    def kill_children(pid):
        for child in parents.get(pid, []):
            kill_children(child)
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
    kill_children(process.pid)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass

SCHEMA = {'type': 'function', 'function': {
    'name': 'page_check',
    'description': ('FIRST create or read sites/<site>/index.html using workspace_files. Then inspect that existing site in a real isolated browser. '
                    'Returns rendered text, controls, JS errors, missing assets, accessibility basics, overflow and '
                    'interaction results. External network is blocked. After edits, check again. '
                    'Try width 390 for mobile and 1024 for desktop. No arbitrary URL or code execution.'),
    'parameters': {'type': 'object', 'properties': {
        'site': {'type': 'string', 'description': 'Site basename; may be omitted when path is sites/<name>/<page>.html. Keep the requested name.'},
        'path': {'type': 'string', 'default': 'index.html', 'description': 'HTML path within site, or full relative workspace path sites/<name>/<page>.html.'},
        'width': {'type': 'integer', 'default': 1024},
        'screenshot': {'type': 'boolean', 'default': False, 'description': 'Request a viewport screenshot for visual review. Vision models only; image processing can be slow on CPU. DOM/layout/interaction checks do not need this.'},
        'actions': {'type': 'array', 'maxItems': 5, 'items': {'type': 'object', 'properties': {
            'action': {'type': 'string', 'enum': ['click', 'fill', 'assert_text']},
            'selector': {'type': 'string', 'description': 'CSS selector.'},
            'value': {'type': 'string'}}, 'required': ['action', 'selector'], 'additionalProperties': False}},
    }, 'anyOf': [{'required': ['site']}, {'required': ['path']}], 'additionalProperties': False}}}


def execute(site='', path='index.html', width=1024, actions=None, screenshot=False, *, _cancel_event=None, _screenshot=None):
    try:
        if isinstance(site, str) and site.startswith('sites/') and site.count('/') == 1:
            site = site[len('sites/'):]
        if isinstance(path, str) and path.startswith('sites/'):
            parts = path.split('/', 2)
            if len(parts) != 3:
                raise ValueError('Use a complete HTML path sites/<name>/<page>.html.')
            if site and site != parts[1]:
                raise ValueError('site and path refer to different sites; keep the requested site identity.')
            site, path = parts[1], parts[2]
        site_name(site)
        asset_path(path)
        if not path.endswith('.html') or isinstance(width, bool) or not isinstance(width, int) or not 320 <= width <= 1440:
            raise ValueError('Use an HTML path and viewport width 320–1440.')
        if not isinstance(screenshot, bool):
            raise ValueError('screenshot must be a boolean.')
        actions = [] if actions is None else actions
        if not isinstance(actions, list) or len(actions) > 5:
            raise ValueError('Use at most five interactions per check.')
        for action in actions:
            if (not isinstance(action, dict) or set(action) - {'action', 'selector', 'value'}
                    or action.get('action') not in ('click', 'fill', 'assert_text')
                    or not isinstance(action.get('selector'), str) or not 1 <= len(action['selector']) <= 200
                    or not isinstance(action.get('value', ''), str) or len(action.get('value', '')) > 1000):
                raise ValueError('Invalid page interaction.')
        files, digest = snapshot(site)
        if path not in files:
            raise FileNotFoundError('HTML page not found in site.')
    except FileNotFoundError:
        return {'ok': False, 'error_code': 'site_not_found', 'site': site, 'path': path,
                'message': f'No page exists at sites/{site}/{path}. Nothing was tested. '
                           'Use workspace_files list/read to inspect the requested directory, then create the requested HTML before checking. '
                           'Do not switch to another site name.',
                'next_tool': 'workspace_files', 'workspace_path': f'sites/{site}/{path}'}
    except (OSError, ValueError, UnicodeError) as exc:
        return {'ok': False, 'error_code': 'invalid_site', 'message': str(exc)[:300]}
    base = {'site': site, 'path': path, 'snapshot_sha256': digest, 'page_exists': True}
    from context_runtime import memory_usage
    available = memory_usage().get('free_bytes')
    if available is not None and available < 512 * 1024 * 1024:
        return {**base, 'ok': False, 'error_code': 'browser_memory',
                'message': 'Less than 512 MiB available RAM; close other applications before checking a page.'}
    if not _LOCK.acquire(blocking=False):
        return {**base, 'ok': False, 'error_code': 'browser_busy', 'message': 'Another page check is active. Try again.'}
    try:
        payload = dict(site=site, files=files, path=path, width=width, actions=actions, screenshot=(screenshot if _screenshot is None else _screenshot))
        worker = str(Path(__file__).resolve().parent.parent / 'site_browser.py')
        with subprocess.Popen(_worker_command(worker), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, start_new_session=True,
                              env={key: os.environ[key] for key in ('HOME', 'PATH', 'LANG', 'LC_ALL',
                                   'TMPDIR', 'XDG_CACHE_HOME', 'PLAYWRIGHT_BROWSERS_PATH') if key in os.environ}) as process:
            started = time.monotonic()
            pending = json.dumps(payload)
            while True:
                try:
                    output, error = process.communicate(pending, timeout=.2)
                    break
                except subprocess.TimeoutExpired:
                    pending = None
                    if (_cancel_event and _cancel_event.is_set()) or time.monotonic() - started > WALL_SECONDS:
                        _kill_worker(process)
                        process.communicate()
                        if _cancel_event and _cancel_event.is_set():
                            raise InterruptedError('Page check cancelled.')
                        return {**base, 'ok': False, 'error_code': 'browser_timeout', 'message': 'Page check exceeded 30 seconds.'}
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if process.returncode:
                return {**base, 'ok': False, 'error_code': 'browser_unavailable',
                        'message': 'Browser worker failed. Install Playwright and its Chromium browser.'}
            result = json.loads(output)
        if result.get('error_code'):
            return {**base, **result}
        _, current_digest = snapshot(site)
        result.update(ok=True, site=site, path=path, snapshot_sha256=digest,
                      screenshot_captured=bool(result.get('_page_image')),
                      stale=current_digest != digest, preview_path=f'/sites/{site}/{path}',
                      preview_port=PREVIEW_PORT,
                      limitation='Automated checks are partial evidence, not proof of visual quality or complete correctness.')
        if result['stale']:
            result['checks_passed'] = False
        return result
    except InterruptedError:
        raise
    except (OSError, ValueError) as exc:
        return {**base, 'ok': False, 'error_code': 'browser_unavailable', 'message': str(exc)[:300]}
    finally:
        _LOCK.release()
