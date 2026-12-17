"""Disposable browser worker. stdin/stdout JSON; no model-selected URLs or code evaluation."""
import base64
import json
import os
import sys
from urllib.parse import unquote, urlsplit


AUDIO_PROBE = """(() => {
    let starts = 0;
    let overflow = false;
    const sources = new Map();
    const sourceRecords = new WeakMap();
    const pending = item => !item.ended && item.context.state !== 'closed'
        && item.context.currentTime < item.stop;
    for (const source of [OscillatorNode, AudioBufferSourceNode, ConstantSourceNode]) {
        const start = source.prototype.start;
        const stop = source.prototype.stop;
        source.prototype.start = function (...args) {
            const result = Reflect.apply(start, this, args);
            if (this.context instanceof AudioContext) {
                const id = ++starts;
                if (sources.size >= 1024) overflow = true;
                else {
                    const item = {context: this.context, start: Number(args[0] ?? 0), stop: Infinity, ended: false};
                    sources.set(id, item);
                    sourceRecords.set(this, item);
                    this.addEventListener('ended', () => { item.ended = true; }, {once: true});
                }
            }
            return result;
        };
        source.prototype.stop = function (...args) {
            const result = Reflect.apply(stop, this, args);
            const item = sourceRecords.get(this);
            if (item) item.stop = Math.max(Number(args[0] ?? 0), item.context.currentTime);
            return result;
        };
    }
    Object.defineProperty(window, '__ollamaPageCheckAudio', {value: () => ({
        starts, overflow,
        sources: Array.from(sources, ([id, item]) => ({
            id, pending: pending(item), running: item.context.state === 'running',
            closed: item.context.state === 'closed', stop: item.stop,
            active: pending(item) && item.context.state === 'running' && item.start <= item.context.currentTime
        }))
    })});
})()"""

AUDIO_STATE = 'window.__ollamaPageCheckAudio()'
AUDIO_REPLACED = """previous => {
    const current = window.__ollamaPageCheckAudio();
    if (previous.overflow || current.overflow) return false;
    const sources = new Map(current.sources.map(item => [item.id, item]));
    const old = previous.sources.filter(item => item.pending);
    return old.every(item => !sources.get(item.id).pending)
        && old.some(item => item.active && (sources.get(item.id).closed || sources.get(item.id).stop < item.stop))
        && current.sources.some(item => item.id > previous.starts && item.pending && item.running);
}"""


def inspect(data):
    from playwright.sync_api import Error as PlaywrightError, TimeoutError as playwright_timeout
    from playwright.sync_api import sync_playwright
    from site_preview import TYPES, CSP, MOBILE_VIEWPORT_MAX_WIDTH
    files, name = data['files'], data['site']
    origin = 'http://preview.invalid'
    prefix = '/sites/' + name + '/'
    errors, failed, blocked = [], [], []
    requests = 0
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=True, channel="chromium", chromium_sandbox=True)
        except PlaywrightError as exc:
            return {'ok': False, 'error_code': 'browser_startup_failed',
                    'message': str(exc)[:1000]}
        mobile = data['width'] <= MOBILE_VIEWPORT_MAX_WIDTH
        context = browser.new_context(viewport={'width': data['width'], 'height': 768},
                                      is_mobile=mobile, has_touch=mobile,
                                      service_workers='block', accept_downloads=False)
        page = context.new_page()
        context.on('page', lambda popup: popup.close() if popup != page else None)
        page.on('dialog', lambda dialog: dialog.dismiss())
        page.set_default_timeout(2000)
        page.on('pageerror', lambda err: errors.append(str(err)[:200]) if len(errors) < 5 else None)
        page.on('console', lambda msg: errors.append(msg.text[:200])
                if msg.type == 'error' and len(errors) < 5 else None)
        check_replacement = any(action['action'] == 'assert_audio_replaced' for action in data['actions'])
        check_audio = check_replacement or any(action['action'] == 'assert_audio' for action in data['actions'])
        if check_audio:
            page.add_init_script(AUDIO_PROBE)
        def route(request_route):
            nonlocal requests
            request = request_route.request
            url = urlsplit(request.url)
            requests += 1
            path = unquote(url.path)
            if (url.scheme != 'http' or url.netloc != 'preview.invalid' or not path.startswith(prefix)
                    or request.method != 'GET' or requests > 100):
                if len(blocked) < 10:
                    blocked.append(request.url[:200])
                request_route.abort()
                return
            asset = path[len(prefix):] or 'index.html'
            if asset not in files:
                if len(failed) < 10:
                    failed.append(asset[:200])
                request_route.fulfill(status=404, body='Not found')
                return
            request_route.fulfill(status=200, body=files[asset], headers={
                'Content-Type': TYPES[os.path.splitext(asset)[1].lower()] + '; charset=utf-8',
                'Content-Security-Policy': CSP, 'X-Content-Type-Options': 'nosniff'})
        context.route('**/*', route)
        page.goto(origin + prefix + data['path'], wait_until='load', timeout=8000)
        page.wait_for_timeout(250)
        audio_baseline = page.evaluate(AUDIO_STATE)['starts'] if check_audio else 0
        before_click = None
        actions = []
        for action in data['actions']:
            target = None
            try:
                if 'selector' in action:
                    target = page.locator(action['selector'])
                if action['action'] == 'wait':
                    page.wait_for_timeout(action.get('ms', 0))
                elif action['action'] == 'assert_audio':
                    try:
                        page.wait_for_function(
                            'baseline => window.__ollamaPageCheckAudio().sources.some(item => item.id > baseline && item.running)',
                            arg=audio_baseline, timeout=1500)
                    except playwright_timeout as exc:
                        raise ValueError('No Web Audio source started on a running context after page load.') from exc
                    audio_baseline = page.evaluate(AUDIO_STATE)['starts']
                elif action['action'] == 'assert_audio_replaced':
                    if not before_click or not any(item['active'] for item in before_click['sources']):
                        raise ValueError('No Web Audio source was active immediately before the last click.')
                    try:
                        page.wait_for_function(AUDIO_REPLACED, arg=before_click, timeout=1500)
                    except playwright_timeout as exc:
                        raise ValueError('The last click did not demonstrate that old Web Audio stopped and new audio started.') from exc
                elif action['action'] == 'click':
                    if check_replacement:
                        before_click = page.evaluate(AUDIO_STATE)
                    if mobile:
                        target.tap(timeout=1500)
                    else:
                        target.click(timeout=1500, no_wait_after=True)
                elif action['action'] == 'fill':
                    target.fill(action.get('value', ''), timeout=1500)
                else:
                    text = target.inner_text(timeout=1500)
                    if action.get('value', '') not in text:
                        raise ValueError(f'Expected {action["value"][:80]!r}, observed {text[:80]!r}.')
                page.wait_for_timeout(100)
                actions.append({'action': action['action'],
                                **({'selector': action['selector']} if 'selector' in action else {}),
                                **({'ms': action.get('ms', 0)} if action['action'] == 'wait' else {}),
                                **({'evidence': 'Web Audio source started on a running context'}
                                   if action['action'] == 'assert_audio' else
                                   {'evidence': 'Active Web Audio stopped and a new source started after the last click'}
                                   if action['action'] == 'assert_audio_replaced' else {}),
                                'passed': True})
            except Exception as exc:
                failure = {'action': action['action'], 'passed': False, 'error': str(exc)[:220]}
                if 'selector' in action:
                    failure['selector'] = action['selector']
                if target is not None and action['action'] == 'click':
                    try:
                        failure['target'] = target.evaluate('''element => {
                            const r = element.getBoundingClientRect();
                            const x = r.left + r.width / 2, y = r.top + r.height / 2;
                            const centerInViewport = x >= 0 && y >= 0 && x < innerWidth && y < innerHeight;
                            const hit = centerInViewport ? document.elementFromPoint(x, y) : null;
                            return {center_in_viewport: centerInViewport,
                                center_hits_target: !!hit && element.contains(hit),
                                center_hit: hit ? (hit.id ? '#' + hit.id : hit.localName).slice(0, 80) : null};
                        }''', timeout=250)
                    except Exception:
                        pass
                actions.append(failure)
        report = page.evaluate('''configuredWidth => ({
            title: document.title.slice(0,200), text: document.body.innerText.slice(0,3000),
            layout_width: innerWidth,
            viewport_meta: !!document.querySelector('meta[name="viewport" i]'),
            horizontal_overflow: Math.max(innerWidth, document.documentElement.scrollWidth) > configuredWidth + 1,
            headings: Array.from(document.querySelectorAll('h1,h2,h3')).slice(0,20).map(e=>e.innerText.slice(0,100)),
            controls: Array.from(document.querySelectorAll('button,input,select,textarea,a')).slice(0,20).map(e=>({
                tag:e.tagName, text:(e.innerText||e.getAttribute('aria-label')||e.getAttribute('placeholder')||'').slice(0,100),
                id:e.id.slice(0,80), type:(e.type||'').slice(0,40), name:(e.name||'').slice(0,80)})),
            accessibility_issues: Array.from(document.querySelectorAll('input:not([type=hidden]),select,textarea')).filter(e=>
                !e.labels?.length && !e.getAttribute('aria-label') && !e.getAttribute('aria-labelledby')).slice(0,8).map(e=>({
                    selector: e.id ? '#'+CSS.escape(e.id) : e.tagName.toLowerCase(),
                    issue:'Missing accessible label: add an associated <label> or an aria-label. A placeholder is not a label.'})),
            missing_image_alt: document.querySelectorAll('img:not([alt])').length,
            unlabeled_inputs: Array.from(document.querySelectorAll('input:not([type=hidden]),select,textarea')).filter(e=>
                !e.labels?.length && !e.getAttribute('aria-label') && !e.getAttribute('aria-labelledby')).length
        })''', data['width'])
        report.update(errors=errors, missing_resources=failed, blocked_requests=blocked, actions=actions,
                      viewport_width=data['width'], mobile_emulation=mobile)
        report['checks_passed'] = not (errors or failed or blocked or report['horizontal_overflow']
            or report['missing_image_alt'] or report['unlabeled_inputs'] or any(not a['passed'] for a in actions))
        if len(json.dumps(report)) > 10500:
            report['text'] = report['text'][:1500]
            report['controls'] = report['controls'][:10]
            report['headings'] = report['headings'][:10]
            report['errors'] = report['errors'][:3]
            report['missing_resources'] = report['missing_resources'][:5]
            report['blocked_requests'] = report['blocked_requests'][:5]
            report['report_truncated'] = True
        if data['screenshot']:
            report['_page_image'] = base64.b64encode(page.screenshot(type='jpeg', quality=40, timeout=3000)).decode()
        browser.close()
        return report


if __name__ == '__main__':
    try:
        result = inspect(json.load(sys.stdin))
        print(json.dumps(result))
    except Exception as exc:
        print(json.dumps({'ok': False, 'error_code': 'browser_failed', 'message': str(exc)[:1000]}))
