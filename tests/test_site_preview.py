import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import main
import site_preview
import tool_loader
import workspace_filesystem as workspace
from tools import page_check
from tools.workspace_files import SCHEMA as FILE_SCHEMA


class SiteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name)
        setting = patch.object(workspace, 'PROJECT_PARENT', self.parent)
        setting.start(); self.addCleanup(setting.stop)
        self.root = self.parent / 'coding_workspace'
        self.client = site_preview.create_preview_app().test_client()

    def create(self, path='sites/demo/index.html', text='<h1>Demo</h1>'):
        result = workspace.execute('create', path, content=text)
        self.assertTrue(result['ok'], result)
        return result

    def test_static_routes_and_origin_policy(self):
        self.create()
        self.create('sites/demo/style.css', 'body {color: red}')
        response = self.client.get('/sites/demo/')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data, b'<h1>Demo</h1>')
        self.assertIn("sandbox allow-scripts;", response.headers['Content-Security-Policy'])
        self.assertNotIn('allow-same-origin', response.headers['Content-Security-Policy'])
        self.assertIn("connect-src 'none'", response.headers['Content-Security-Policy'])
        self.assertEqual(self.client.get('/sites/demo/style.css').mimetype, 'text/css')
        self.assertEqual(self.client.get('/sites/demo/', headers={'Authorization': 'Bearer secret'}).status_code, 403)
        self.assertEqual(self.client.get('/api/chats').status_code, 404)
        self.assertEqual(self.client.get('/sites/demo').status_code, 302)
        for path in ('../index.html', '%2e%2e/index.html', '.history/x.json', '.hidden.html', 'file.py'):
            self.assertEqual(self.client.get('/sites/demo/' + path).status_code, 404, path)

    def test_snapshot_no_links_and_hidden_files(self):
        self.create()
        self.create('sites/demo/.hidden.html', 'private')
        first, digest = site_preview.snapshot('demo')
        self.assertEqual(set(first), {'index.html'})
        self.assertEqual(site_preview.list_sites(), ['demo'])
        self.create('sites/demo/style.css', 'body {}')
        self.assertNotEqual(digest, site_preview.snapshot('demo')[1])
        (self.root / 'sites/demo/link.html').symlink_to('/etc/passwd')
        self.assertEqual(self.client.get('/sites/demo/link.html').status_code, 404)
        with self.assertRaises((OSError, ValueError)):
            site_preview.snapshot('demo')

    def test_reject_hardlinks_and_snapshot_quota(self):
        self.create()
        os.link(self.root / 'sites/demo/index.html', self.root / 'sites/demo/alias.html')
        self.assertEqual(self.client.get('/sites/demo/index.html').status_code, 404)
        with self.assertRaises(ValueError):
            site_preview.snapshot('demo')
        (self.root / 'sites/demo/alias.html').unlink()
        with patch.object(site_preview, 'MAX_SITE_BYTES', 1), self.assertRaises(ValueError):
            site_preview.snapshot('demo')

    def test_invalid_check_arguments_and_missing_browser(self):
        for kwargs in ({'site': '../bad'}, {'site': 'demo', 'width': 1},
                       {'site': 'demo', 'path': '../x.html'},
                       {'site': 'demo', 'actions': [{'action': 'evaluate', 'selector': 'body'}]}):
            self.assertFalse(page_check.execute(**kwargs)['ok'])
        self.create()
        with patch.object(page_check.subprocess, 'Popen', side_effect=FileNotFoundError('missing')):
            self.assertEqual(page_check.execute('demo')['error_code'], 'browser_unavailable')

    def test_check_cancellation_terminates_worker(self):
        import subprocess
        import sys
        import threading
        self.create()
        event = threading.Event()
        event.set()
        processes = []
        original = subprocess.Popen
        def sleeper(command, **kwargs):
            process = original([sys.executable, '-c', 'import time; time.sleep(60)'], **kwargs)
            processes.append(process)
            return process
        with patch.object(page_check.subprocess, 'Popen', side_effect=sleeper):
            with self.assertRaises(InterruptedError):
                page_check.execute('demo', _cancel_event=event)
        self.assertIsNotNone(processes[0].poll())
        self.assertFalse(page_check._LOCK.locked())

    def test_desktop_pass_does_not_erase_mobile_failure(self):
        def check(site, width=1024, **kwargs):
            return {'ok': True, 'site': site, 'path': 'index.html', 'viewport_width': width,
                    'snapshot_sha256': site_preview.snapshot(site)[1], 'checks_passed': width == 1024}
        final = {'message': {'role': 'assistant', 'content': 'Done.'}}
        result = self.model_run([self.call('workspace_files', operation='create', path='sites/demo/index.html',
            content='<h1>Demo</h1>'), self.call('page_check', site='demo', width=390),
            self.call('page_check', site='demo', width=1024), final, final, final, final], check)
        self.assertFalse(result['success'])
        self.assertIn('demo', result['pending_site_checks'])

    def test_missing_site_returns_actionable_creation_receipt(self):
        result = page_check.execute('sites/counter')
        self.assertEqual(result['error_code'], 'site_not_found')
        self.assertEqual(result['site'], 'counter')
        self.assertEqual(result['workspace_path'], 'sites/counter/index.html')
        self.assertEqual(result['next_tool'], 'workspace_files')
        self.assertFalse(page_check.execute('sites/../counter')['ok'])

    def test_checker_is_not_available_until_html_is_inspected(self):
        seen = []
        replies = [self.call('page_check', site='demo'),
                   self.call('workspace_files', operation='create', path='sites/counter/index.html', content='<h1>Counter</h1>'),
                   self.call('page_check', site='counter'),
                   {'message': {'role': 'assistant', 'content': 'Checked.'}}]
        def model(session, payload, *args, **kwargs):
            seen.append({s['function']['name'] for s in payload['tools']})
            return replies[len(seen)-1]
        def checker(site, **kwargs):
            return {'ok': True, 'site': site, 'checks_passed': True,
                    'snapshot_sha256': site_preview.snapshot(site)[1]}
        result = self.model_run(model, checker)
        self.assertEqual(seen[:2], [{'workspace_files'}, {'workspace_files'}])
        self.assertIn('page_check', seen[2])
        self.assertEqual(result['pending_site_checks'], [])
        self.assertTrue(result['success'])

    def test_full_relative_page_path_infers_site_safely(self):
        missing = page_check.execute(path='sites/counter/index.html', width=390)
        self.assertEqual(missing['error_code'], 'site_not_found')
        self.assertEqual(missing['site'], 'counter')
        self.assertEqual(missing['path'], 'index.html')
        self.assertFalse(page_check.execute(site='other', path='sites/counter/index.html')['ok'])
        self.assertFalse(page_check.execute(path='sites/counter/../index.html')['ok'])

    def test_tool_is_coding_only(self):
        self.assertIn('page_check', tool_loader.load_tools(coding_mode=True, diagnostics=False)[1])
        self.assertNotIn('page_check', tool_loader.load_tools(diagnostics=False)[1])

    def model_run(self, replies, checker):
        details = {}
        dispatch = {'workspace_files': workspace.execute, 'page_check': checker}
        with patch.object(main, 'load_tools', return_value=([FILE_SCHEMA, page_check.SCHEMA], dispatch)), \
             patch.object(main, '_ollama_chat', side_effect=replies):
            main.run('Create and improve a static site', 'test', coding_mode=True,
                model_capabilities={'tools', 'completion'}, max_tool_iterations=12,
                console_output=False, log_enabled=False, run_details=details)
        return details

    @staticmethod
    def call(name, **arguments):
        return {'message': {'role': 'assistant', 'content': '', 'tool_calls': [
            {'function': {'name': name, 'arguments': arguments}}]}}

    def test_model_creates_checks_improves_rechecks(self):
        def check(site, **kwargs):
            files, digest = site_preview.snapshot(site)
            return {'ok': True, 'site': site, 'path': 'index.html', 'snapshot_sha256': digest,
                    'checks_passed': 'fixed' in files['index.html'], 'stale': False}
        expected = workspace._sha('<h1>bad</h1>')
        final = {'message': {'role': 'assistant', 'content': 'Saved and checked.'}}
        replies = [self.call('workspace_files', operation='create', path='sites/demo/index.html', content='<h1>bad</h1>'),
                   self.call('page_check', site='demo'),
                   self.call('workspace_files', operation='read', path='sites/demo/index.html'),
                   self.call('workspace_files', operation='edit', path='sites/demo/index.html',
                             old_text='bad', new_text='fixed', expected_sha256=expected),
                   self.call('page_check', site='demo'), final]
        result = self.model_run(replies, check)
        self.assertTrue(result['success'], result)
        self.assertEqual(len(result['page_checks']), 2)
        self.assertFalse(result['page_checks'][0]['checks_passed'])
        self.assertTrue(result['page_checks'][1]['checks_passed'])
        self.assertEqual(result['pending_site_checks'], [])
        self.assertIn('fixed', (self.root / 'sites/demo/index.html').read_text())

    def test_repeated_failed_checks_get_bounded_actionable_recovery(self):
        html = '<input type="number">'
        def check(site, **kwargs):
            content = workspace.execute('read', 'sites/demo/index.html')['content']
            return {'ok': True, 'site': site, 'path': 'index.html',
                    'snapshot_sha256': site_preview.snapshot(site)[1],
                    'checks_passed': 'aria-label' in content,
                    'unlabeled_inputs': 0 if 'aria-label' in content else 1}
        final = {'message': {'role': 'assistant', 'content': 'Done.'}}
        replies = [self.call('workspace_files', operation='create', path='sites/demo/index.html', content=html),
                   self.call('page_check', site='demo'), self.call('page_check', site='demo'),
                   self.call('workspace_files', operation='read', path='sites/demo/index.html'),
                   self.call('workspace_files', operation='edit', path='sites/demo/index.html',
                             old_text=html, new_text='<input type="number" aria-label="Count">',
                             expected_sha256=workspace._sha(html)),
                   self.call('page_check', site='demo'), final]
        result = self.model_run(replies, check)
        self.assertTrue(result['success'], result)
        self.assertTrue(any(t.get('status') == 'site_check_recovery' for t in result['tool_trace']))

    def test_unchecked_site_cannot_be_reported_complete(self):
        final = {'message': {'role': 'assistant', 'content': 'All done!'}}
        result = self.model_run([self.call('workspace_files', operation='create', path='sites/demo/index.html',
                                          content='<h1>Demo</h1>'), final, final], lambda **kwargs: {})
        self.assertFalse(result['success'])
        self.assertEqual(result['stop_reason'], 'page_check_failed')
        self.assertEqual(result['pending_site_checks'], ['demo'])


@unittest.skipUnless(os.getenv('OLLAMA_BROWSER_TESTS') == '1', 'Opt-in real browser checks')
class BrowserTests(unittest.TestCase):
    setUp = SiteTests.setUp
    create = SiteTests.create
    def test_browser_interaction_errors_mobile_and_screenshot(self):
        self.create(text='''<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
            <h1>Counter</h1><button id="add" onclick="n.textContent=Number(n.textContent)+1">Add</button>
            <p id="n">0</p>''')
        result = page_check.execute('demo', width=390, actions=[{'action': 'click', 'selector': '#add'},
                                   {'action': 'assert_text', 'selector': '#n', 'value': '1'}], _screenshot=True)
        self.assertTrue(result.get('checks_passed'), result)
        self.assertTrue(result['_page_image'].startswith('/9j/'))
        self.assertTrue(result['screenshot_captured'])
        self.assertEqual(result['viewport_width'], 390)
        current = workspace.execute('read', 'sites/demo/index.html')
        workspace.execute('edit', 'sites/demo/index.html', old_text='<h1>Counter</h1>',
            new_text='<h1 style="width:2000px">Counter</h1><script>throw Error("broken")</script><script src="missing.js"></script>',
            expected_sha256=current['sha256'])
        bad = page_check.execute('demo', width=390)
        self.assertFalse(bad['checks_passed'], bad)
        self.assertFalse(bad['screenshot_captured'])
        self.assertNotIn('_page_image', bad)
        self.assertTrue(bad['horizontal_overflow'])
        self.assertTrue(bad['errors'])
        self.assertIn('missing.js', bad['missing_resources'])

    model_run = SiteTests.model_run
    call = staticmethod(SiteTests.call)

    def test_real_browser_with_model_tool_loop(self):
        html = '<h1 style="width:2000px">Experiment</h1>'
        final = {'message': {'role': 'assistant', 'content': 'Checked mobile and desktop.'}}
        replies = [self.call('workspace_files', operation='create', path='sites/demo/index.html', content=html),
                   self.call('page_check', site='demo', width=390),
                   self.call('workspace_files', operation='read', path='sites/demo/index.html'),
                   self.call('workspace_files', operation='edit', path='sites/demo/index.html',
                             old_text='2000px', new_text='100%', expected_sha256=workspace._sha(html)),
                   self.call('page_check', site='demo', width=390),
                   self.call('page_check', site='demo', width=1024), final]
        result = self.model_run(replies, page_check.execute)
        self.assertTrue(result['success'], result)
        self.assertEqual([c['checks_passed'] for c in result['page_checks']], [False, True, True])
        self.assertEqual(result['pending_site_checks'], [])

    def test_external_navigation_is_blocked(self):
        self.create(text='<h1>Offline</h1><a id="remote" href="http://127.0.0.1:8080/api/chats">remote</a>')
        result = page_check.execute('demo', actions=[{'action': 'click', 'selector': '#remote'}])
        self.assertFalse(result.get('checks_passed'), result)
        self.assertTrue(result.get('blocked_requests') or result.get('error_code'), result)
