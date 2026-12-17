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

    def test_page_action_type_alias_is_accepted(self):
        self.create()
        captured = {}
        class Worker:
            returncode = 0
            pid = 99999999
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def communicate(self, pending=None, timeout=None):
                if pending:
                    captured.update(json.loads(pending))
                return json.dumps({'checks_passed': True, 'viewport_width': 1024}), ''
        with patch.object(page_check.subprocess, 'Popen', return_value=Worker()):
            result = page_check.execute('demo', actions=[{'type': 'click', 'selector': 'button'},
                                                         {'type': 'wait', 'ms': 500}])
        self.assertTrue(result['ok'], result)
        self.assertEqual(captured['actions'], [{'action': 'click', 'selector': 'button'},
                                               {'action': 'wait', 'ms': 500}])
        too_much = page_check.execute('demo', actions=[{'type': 'wait', 'ms': 2000}] * 3)
        self.assertEqual(too_much['error_code'], 'invalid_site')
        empty_assertion = page_check.execute('demo', actions=[
            {'action': 'assert_text', 'selector': 'button', 'value': ' '},
        ])
        self.assertEqual(empty_assertion['error_code'], 'invalid_site')
        self.assertIn('nonempty expected text', empty_assertion['message'])

    def test_page_check_reports_outer_and_action_errors_together(self):
        arguments = {'site': 'demo', 'assertions': [], 'actions': [
            *[{'action': 'click', 'selector': 'button'}] * 5,
            {'action': 'assert_audio_replaced', 'source': 'osc'},
        ]}
        with self.assertRaisesRegex(ValueError, r'unknown arguments: assertions.*at most 5.*unsupported fields: source'):
            main._validate_arguments(page_check.SCHEMA, arguments)

    def test_repeat_is_scoped_to_snapshot_viewport_and_actions(self):
        original = self.create(text='<button>Start</button>')
        seen = set()
        with patch.object(page_check.subprocess, 'Popen') as launch:
            worker = launch.return_value.__enter__.return_value
            worker.pid = 99999999
            worker.returncode = 0
            worker.communicate.return_value = ('{"checks_passed": false}', '')
            actions = [{'action': 'click', 'selector': 'button'}]
            self.assertTrue(page_check.execute('demo', actions=actions, _seen_checks=seen)['ok'])
            repeat = page_check.execute(path='sites/demo/index.html', width=1024,
                actions=[{'type': 'click', 'selector': 'button'}], _seen_checks=seen)
            self.assertEqual(repeat['error_code'], 'duplicate_page_check')
            self.assertTrue(page_check.execute('demo', width=390, actions=actions, _seen_checks=seen)['ok'])
            self.assertTrue(page_check.execute('demo', _seen_checks=seen)['ok'])
            edited = workspace.execute('edit', 'sites/demo/index.html', old_text='Start',
                                       new_text='Play', expected_sha256=original['sha256'])
            self.assertTrue(edited['ok'], edited)
            self.assertTrue(page_check.execute('demo', actions=actions, _seen_checks=seen)['ok'])
        self.assertEqual(launch.call_count, 4)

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

    def test_checker_schema_is_stable_but_calls_are_blocked_until_html_is_inspected(self):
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
        self.assertTrue(all(names == {'workspace_files', 'page_check'} for names in seen))
        self.assertEqual(result['tool_trace'][0]['status'], 'invalid_tool_call')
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

    def model_run(self, replies, checker, instruction='Create and improve a static site'):
        details = {}
        dispatch = {'workspace_files': workspace.execute, 'page_check': checker}
        with patch.object(main, 'load_tools', return_value=([FILE_SCHEMA, page_check.SCHEMA], dispatch)), \
             patch.object(main, '_ollama_chat', side_effect=replies):
            main.run(instruction, 'test', coding_mode=True,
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

    def test_html_followup_exposes_browser_schema_and_preserves_correction_prefix(self):
        original = self.create(text='<h1>Old</h1>')
        details = {}
        payloads = []
        replies = iter([
            self.call('workspace_files', operation='read', path='sites/demo/index.html'),
            self.call('page_check', site='demo', width=390),
            self.call('workspace_files', operation='edit', path='sites/demo/index.html',
                      old_text='Old', new_text='New', expected_sha256=original['sha256']),
            self.call('page_check', site='demo', width=390),
            {'message': {'role': 'assistant', 'content': 'Fixed and checked.'}},
        ])

        def chat(session, payload, *args, **kwargs):
            payloads.append(json.loads(json.dumps(payload)))
            reply = next(replies)
            if reply['message'].get('tool_calls'):
                reply['message']['thinking'] = f'Planning action {len(payloads)}.'
            return reply

        def check(site, width, **kwargs):
            files, digest = site_preview.snapshot(site)
            passed = 'New' in files['index.html']
            return {'ok': True, 'site': site, 'path': 'index.html',
                    'snapshot_sha256': digest, 'viewport_width': width,
                    'checks_passed': passed, 'horizontal_overflow': not passed}

        dispatch = {'workspace_files': workspace.execute, 'page_check': check}
        with patch.object(main, 'load_tools', return_value=([FILE_SCHEMA, page_check.SCHEMA], dispatch)), \
             patch.object(main, '_ollama_chat', side_effect=chat):
            main.run('Fix the controls on mobile.', 'test', coding_mode=True,
                     model_capabilities={'tools', 'completion', 'thinking'}, think=True,
                     max_tool_iterations=12, console_output=False, log_enabled=False, run_details=details)

        self.assertTrue(details['success'], details)
        names = [{tool['function']['name'] for tool in p['tools']} for p in payloads]
        self.assertEqual(names, [{'workspace_files'}] + [{'workspace_files', 'page_check'}] * 4)
        before, correction = payloads[1:3]
        self.assertEqual(correction['messages'][:len(before['messages'])], before['messages'])
        self.assertEqual(correction['messages'][-3]['thinking'], 'Planning action 2.')
        self.assertIn('Browser verification found', correction['messages'][-1]['content'])
        self.assertTrue(correction['think'])

    def test_first_passing_check_leaves_room_for_explicit_desktop_check(self):
        replies = [
            self.call('workspace_files', operation='create', path='sites/demo/index.html',
                      content='<h1>Done</h1>'),
            self.call('page_check', site='demo'),
            self.call('page_check', site='demo', width=1024),
            {'message': {'role': 'assistant', 'content': 'Checked both widths.'}},
        ]

        def check(site, width=1024, **kwargs):
            return {'ok': True, 'site': site, 'path': 'index.html', 'viewport_width': width,
                    'snapshot_sha256': site_preview.snapshot(site)[1],
                    'checks_passed': True, 'stale': False}

        result = self.model_run(replies, check, 'Create a site and check mobile and desktop.')
        self.assertTrue(result['success'], result)
        self.assertEqual([check['viewport_width'] for check in result['page_checks']], [390, 1024])
        self.assertIn('Checked both widths.', result['answer'])

    def test_mobile_and_desktop_passes_must_cover_the_final_version(self):
        original = self.create(text='<h1>Old</h1>')
        final = {'message': {'role': 'assistant', 'content': 'Done.'}}
        def check(site, width=1024, **kwargs):
            return {'ok': True, 'site': site, 'path': 'index.html', 'viewport_width': width,
                    'snapshot_sha256': site_preview.snapshot(site)[1], 'checks_passed': True}
        result = self.model_run([
            self.call('workspace_files', operation='read', path='sites/demo/index.html'),
            self.call('page_check', site='demo', width=390),
            self.call('workspace_files', operation='edit', path='sites/demo/index.html',
                      old_text='Old', new_text='New', expected_sha256=original['sha256']),
            self.call('page_check', site='demo', width=1024), final, final, final,
        ], check, 'Update the site layout for mobile and desktop.')
        self.assertFalse(result['success'], result)
        self.assertIn('still needs 390px', result['error'])
        self.assertTrue(any(item['status'] == 'viewport_check_recovery' for item in result['tool_trace']))

    def test_failed_interaction_cannot_be_cleared_by_page_load(self):
        self.create(text='<button>Start</button>')
        final = {'message': {'role': 'assistant', 'content': 'Checked.'}}
        def check(site, width=1024, actions=None, **kwargs):
            return {'ok': True, 'site': site, 'path': 'index.html', 'viewport_width': width,
                    'snapshot_sha256': site_preview.snapshot(site)[1], 'checks_passed': not actions,
                    'actions': [{**action, 'passed': False, 'error': 'Blocked by an overlay'} for action in actions or []]}
        result = self.model_run([
            self.call('workspace_files', operation='read', path='sites/demo/index.html'),
            self.call('page_check', site='demo', width=1024,
                      actions=[{'action': 'click', 'selector': 'button'}]),
            self.call('page_check', site='demo', width=390),
            self.call('page_check', site='demo', width=1024),
            final, final,
        ], check, "Check the site on mobile and desktop. The game doesn't seem to work.")
        self.assertEqual(result['stop_reason'], 'browser_behavior_unverified', result)
        self.assertEqual([item['viewport_width'] for item in result['page_checks']], [1024, 390, 1024])
        self.assertEqual(result['unverified_behavior_sites'], ['demo'])

    def test_site_discovery_alone_does_not_verify_either_viewport(self):
        self.create()
        final = {'message': {'role': 'assistant', 'content': 'Both browsers work.'}}
        result = self.model_run([
            self.call('workspace_files', operation='find', path='sites'), final, final,
        ], lambda **kwargs: {}, 'Check the site on mobile and desktop.')
        self.assertFalse(result['success'], result)
        self.assertEqual(result['stop_reason'], 'page_check_failed')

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

    def test_browser_startup_failure_stops_without_another_model_call(self):
        def check(site, **kwargs):
            return {'ok': False, 'site': site, 'path': 'index.html', 'page_exists': True,
                    'error_code': 'browser_startup_failed', 'message': 'Sandboxing failed'}

        result = self.model_run([
            self.call('workspace_files', operation='create', path='sites/demo/index.html',
                      content='<h1>Demo</h1>'),
            self.call('page_check', site='demo'),
        ], check)
        self.assertFalse(result['success'])
        self.assertEqual(result['stop_reason'], 'browser_verification_blocked')
        self.assertIn('Browser verification blocked', result['error'])
        self.assertEqual(result['workspace_files_changed'], ['sites/demo/index.html'])

    def test_behavior_change_needs_interaction_and_assertion(self):
        def check(site, path='index.html', actions=None, **kwargs):
            return {'ok': True, 'site': site, 'path': path, 'viewport_width': 1024,
                    'snapshot_sha256': site_preview.snapshot(site)[1], 'checks_passed': True,
                    'actions': [{**action, 'passed': True} for action in actions or []]}

        final = {'message': {'role': 'assistant', 'content': 'Updated the counter.'}}
        for run_interaction in (False, True):
            with self.subTest(run_interaction=run_interaction):
                site = 'other' if run_interaction else 'demo'
                write = self.call(
                    'workspace_files', operation='create', path=f'sites/{site}/counter.html',
                    content='<button onclick="this.textContent=1">0</button>')
                replies = [write, self.call('page_check', site=site, path='counter.html'), final]
                if run_interaction:
                    replies.append(self.call('page_check', site=site, path='counter.html', actions=[
                        {'action': 'click', 'selector': 'button'},
                        {'action': 'assert_text', 'selector': 'button', 'value': '1'},
                    ]))
                result = self.model_run([*replies, final], check, 'Create an interactive counter site.')
                self.assertEqual(result['success'], run_interaction, result)
                self.assertEqual(result['unverified_behavior_sites'], [] if run_interaction else [site])
                self.assertEqual(sum(item['status'] == 'interaction_check_recovery'
                                     for item in result['tool_trace']), 1)
                if not run_interaction:
                    self.assertEqual(result['stop_reason'], 'browser_behavior_unverified')

    def test_layout_edit_preserving_inline_script_can_pass_page_load_check(self):
        html = '<button style="width:90px" onclick="this.textContent=1">0</button>'
        created = self.create(text=html)

        def check(site, **kwargs):
            return {'ok': True, 'site': site, 'path': 'index.html', 'viewport_width': 1024,
                    'snapshot_sha256': site_preview.snapshot(site)[1], 'checks_passed': True}

        result = self.model_run([
            self.call('workspace_files', operation='read', path='sites/demo/index.html'),
            self.call('workspace_files', operation='edit', path='sites/demo/index.html',
                      old_text='width:90px', new_text='width:100px', expected_sha256=created['sha256']),
            self.call('page_check', site='demo'),
            {'message': {'role': 'assistant', 'content': 'Changed the button width.'}},
        ], check, 'Update the layout on sites/demo/index.html.')
        self.assertTrue(result['success'], result)
        self.assertEqual(result['unverified_behavior_sites'], [])


@unittest.skipUnless(os.getenv('OLLAMA_BROWSER_TESTS') == '1', 'Opt-in real browser checks')
class BrowserTests(unittest.TestCase):
    setUp = SiteTests.setUp
    create = SiteTests.create

    def test_phone_emulation_catches_missing_viewport_and_reports_click_obstruction(self):
        html = ('<!doctype html><button id="start">Start</button>'
                '<div id="cover" style="position:fixed;inset:0;background:#000"></div>')
        created = self.create(text=html)
        mobile = page_check.execute('demo', width=390)
        self.assertTrue(mobile['mobile_emulation'], mobile)
        self.assertFalse(mobile['viewport_meta'], mobile)
        self.assertGreater(mobile['layout_width'], 390)
        self.assertFalse(mobile['checks_passed'], mobile)
        edited = workspace.execute('edit', 'sites/demo/index.html', old_text='<!doctype html>',
            new_text='<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">',
            expected_sha256=created['sha256'])
        self.assertTrue(edited['ok'], edited)
        mobile = page_check.execute('demo', width=390, actions=[{'action': 'click', 'selector': '#start'}])
        self.assertEqual(mobile['layout_width'], 390, mobile)
        self.assertFalse(mobile['horizontal_overflow'], mobile)
        self.assertEqual(mobile['actions'][0]['target']['center_hit'], '#cover', mobile)
        self.assertFalse(mobile['checks_passed'], mobile)

    def test_audio_assertion_observes_source_start_after_click(self):
        self.create(text="""<!doctype html>
            <button id="play">Play</button><button id="silent">Silent</button>
            <script>
              document.querySelector('#play').onclick = async () => {
                const context = new AudioContext();
                await context.resume();
                const oscillator = context.createOscillator();
                oscillator.connect(context.destination);
                oscillator.start();
                oscillator.stop(context.currentTime + 0.05);
              };
            </script>""")
        for selector, expected in (('#play', True), ('#silent', False)):
            with self.subTest(selector=selector):
                result = page_check.execute('demo', actions=[
                    {'action': 'click', 'selector': selector}, {'action': 'assert_audio'},
                ])
                self.assertTrue(result['ok'], result)
                self.assertEqual(result['actions'][-1]['passed'], expected, result)
                self.assertEqual(result['checks_passed'], expected, result)

    def test_audio_replacement_requires_previous_sources_to_stop(self):
        self.create(text="""<!doctype html>
            <button id="replace">Replace</button><button id="overlap">Overlap</button>
            <script>
            let previous;
            async function play(replace) {
                if (replace && previous) await previous.close();
                const context = new AudioContext();
                await context.resume();
                const oscillator = context.createOscillator();
                oscillator.connect(context.destination);
                oscillator.start();
                oscillator.stop(context.currentTime + 10);
                previous = context;
            }
            document.querySelector('#replace').onclick = () => play(true);
            document.querySelector('#overlap').onclick = () => play(false);
            </script>""")
        for selector, expected in (('#replace', True), ('#overlap', False)):
            with self.subTest(selector=selector):
                result = page_check.execute('demo', actions=[
                    {'action': 'click', 'selector': '#replace'},
                    {'action': 'click', 'selector': selector},
                    {'action': 'assert_audio_replaced'},
                ])
                self.assertTrue(result['ok'], result)
                self.assertEqual(result['actions'][-1]['passed'], expected, result)
                self.assertEqual(result['checks_passed'], expected, result)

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
        html = '<meta name="viewport" content="width=device-width,initial-scale=1"><h1 style="width:2000px">Experiment</h1>'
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
