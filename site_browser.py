"""Disposable browser worker. stdin/stdout JSON; no model-selected URLs or code evaluation."""
import base64
import json
import os
import sys
from urllib.parse import unquote, urlsplit


def inspect(data):
    from playwright.sync_api import sync_playwright
    from site_preview import TYPES, CSP
    files, name = data['files'], data['site']
    origin = 'http://preview.invalid'
    prefix = '/sites/' + name + '/'
    errors, failed, blocked = [], [], []
    requests = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel="chromium", chromium_sandbox=True)
        context = browser.new_context(viewport={'width': data['width'], 'height': 768},
                                      service_workers='block', accept_downloads=False)
        page = context.new_page()
        context.on('page', lambda popup: popup.close() if popup != page else None)
        page.on('dialog', lambda dialog: dialog.dismiss())
        page.set_default_timeout(2000)
        page.on('pageerror', lambda err: errors.append(str(err)[:200]) if len(errors) < 5 else None)
        page.on('console', lambda msg: errors.append(msg.text[:200])
                if msg.type == 'error' and len(errors) < 5 else None)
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
        actions = []
        for action in data['actions']:
            try:
                target = page.locator(action['selector'])
                if action['action'] == 'click':
                    target.click(timeout=1500, no_wait_after=True)
                elif action['action'] == 'fill':
                    target.fill(action.get('value', ''), timeout=1500)
                else:
                    text = target.inner_text(timeout=1500)
                    if action.get('value', '') not in text:
                        raise ValueError('Expected text was not found.')
                page.wait_for_timeout(100)
                actions.append({'action': action['action'], 'selector': action['selector'], 'passed': True})
            except Exception as exc:
                actions.append({'action': action['action'], 'selector': action['selector'],
                                'passed': False, 'error': str(exc)[:300]})
        report = page.evaluate('''() => ({
            title: document.title.slice(0,200), text: document.body.innerText.slice(0,3000),
            horizontal_overflow: document.documentElement.scrollWidth > innerWidth + 1,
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
        })''')
        report.update(errors=errors, missing_resources=failed, blocked_requests=blocked, actions=actions,
                      viewport_width=data['width'])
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
