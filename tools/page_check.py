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

MAX_ACTIONS = 5
AUDIO_ASSERTIONS = ('assert_audio', 'assert_audio_replaced')
ACTION_TYPES = ('click', 'fill', 'assert_text', 'wait', *AUDIO_ASSERTIONS)


def normalize_actions(actions):
    if actions is None:
        return []
    if not isinstance(actions, list):
        raise ValueError('actions must be an array.')
    errors = []
    if len(actions) > MAX_ACTIONS:
        errors.append(f'Use at most {MAX_ACTIONS} actions per check')
    normalized = []
    total_wait = 0
    for index, action in enumerate(actions[:MAX_ACTIONS + 3], 1):
        label = f'actions[{index - 1}]'
        if not isinstance(action, dict):
            errors.append(f'{label} must be an object')
            continue
        kind = action.get('action', action.get('type'))
        if kind not in ACTION_TYPES or ('action' in action and 'type' in action and action['action'] != action['type']):
            errors.append(f'{label} needs one supported action name')
            continue
        allowed = {'action', 'type'}
        if kind in ('click', 'fill', 'assert_text'):
            allowed.add('selector')
            selector = action.get('selector')
            if not isinstance(selector, str) or not 1 <= len(selector) <= 200:
                errors.append(f'{label} needs a CSS selector (1–200 characters)')
        if kind in ('fill', 'assert_text'):
            allowed.add('value')
            value = action.get('value', '')
            if not isinstance(value, str) or len(value) > 1000:
                errors.append(f'{label}.value must be text of at most 1000 characters')
            elif kind == 'assert_text' and not value.strip():
                errors.append(f'{label} assert_text requires nonempty expected text in value')
        if kind == 'wait':
            allowed.add('ms')
            ms = action.get('ms', 0)
            if type(ms) is not int or not 0 <= ms <= 2000:
                errors.append(f'{label}.ms must be an integer from 0 to 2000')
            else:
                total_wait += ms
        unknown = set(action) - allowed
        if unknown:
            errors.append(f'{label} unsupported fields: {", ".join(sorted(unknown))}')
        normalized.append({**{k: v for k, v in action.items() if k not in ('action', 'type')},
                           'action': kind})
    if total_wait > 5000:
        errors.append('Total page interaction wait must not exceed 5000 ms')
    if errors:
        raise ValueError('. '.join(errors) + '.')
    return normalized


SCHEMA = {'type': 'function', 'function': {
    'name': 'page_check',
    'description': ('FIRST create or read sites/<site>/index.html using workspace_files. Then inspect that existing site in a real isolated browser. '
                    'Returns rendered text, controls, JS errors, missing assets, accessibility basics, overflow and '
                    'interaction results. External network is blocked. After edits, check again. '
                    'Widths through 720 use mobile viewport and touch emulation. Try 390 for mobile and 1024 for desktop. '
                    'No arbitrary URL or code execution.'),
    'parameters': {'type': 'object', 'properties': {
        'site': {'type': 'string', 'description': 'Site basename; may be omitted when path is sites/<name>/<page>.html. Keep the requested name.'},
        'path': {'type': 'string', 'default': 'index.html', 'description': 'HTML path within site, or full relative workspace path sites/<name>/<page>.html.'},
        'width': {'type': 'integer', 'default': 1024},
        'screenshot': {'type': 'boolean', 'default': False, 'description': 'Request a viewport screenshot for visual review. Vision models only; image processing can be slow on CPU. DOM/layout/interaction checks do not need this.'},
        'actions': {'type': 'array', 'maxItems': MAX_ACTIONS, 'items': {'type': 'object', 'properties': {
            'action': {'type': 'string', 'enum': list(ACTION_TYPES),
                       'description': 'assert_audio checks for a Web Audio source start. assert_audio_replaced checks that active audio before the last click stopped and new audio started. Both take only the action name.'},
            'type': {'type': 'string', 'enum': list(ACTION_TYPES), 'description': 'Alias for action.'},
            'selector': {'type': 'string', 'description': 'CSS selector.'},
            'value': {'type': 'string'},
            'ms': {'type': 'integer', 'description': 'For wait only, 0-2000 milliseconds.'}},
            'additionalProperties': False}},
    }, 'anyOf': [{'required': ['site']}, {'required': ['path']}], 'additionalProperties': False}}}


def execute(site='', path='index.html', width=1024, actions=None, screenshot=False, *,
            _cancel_event=None, _screenshot=None, _seen_checks=None):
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
        actions = normalize_actions(actions)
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
        return {'ok': False, 'error_code': 'invalid_site', 'site': site, 'path': path,
                'message': str(exc)[:300]}
    base = {'site': site, 'path': path, 'snapshot_sha256': digest, 'page_exists': True,
            'viewport_width': width}
    capture = screenshot if _screenshot is None else _screenshot
    key = (site, path, digest, width, capture, json.dumps(actions, sort_keys=True))
    if _seen_checks is not None and key in _seen_checks:
        return {**base, 'ok': False, 'error_code': 'duplicate_page_check',
                'message': 'This exact browser check already ran on the current snapshot. '
                           'Reuse its result, use a different viewport or action sequence, or fix the page before retrying.'}
    from context_runtime import memory_usage
    available = memory_usage().get('free_bytes')
    if available is not None and available < 512 * 1024 * 1024:
        return {**base, 'ok': False, 'error_code': 'browser_memory',
                'message': 'Less than 512 MiB available RAM; close other applications before checking a page.'}
    if not _LOCK.acquire(blocking=False):
        return {**base, 'ok': False, 'error_code': 'browser_busy', 'message': 'Another page check is active. Try again.'}
    try:
        payload = dict(site=site, files=files, path=path, width=width, actions=actions, screenshot=capture)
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
        elif _seen_checks is not None:
            _seen_checks.add(key)
        return result
    except InterruptedError:
        raise
    except (OSError, ValueError) as exc:
        return {**base, 'ok': False, 'error_code': 'browser_unavailable', 'message': str(exc)[:300]}
    finally:
        _LOCK.release()
