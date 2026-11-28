import json
import threading
import unittest
from unittest.mock import patch

import main
from tests import test_coding_workspace as workspace_tests


def response(content='', thinking='', call=None, count=1):
    message = {'role': 'assistant', 'content': content, 'thinking': thinking}
    if call:
        message['tool_calls'] = [{'function': {'name': 'workspace_files', 'arguments': call}}]
    return {'message': message, 'eval_count': count, 'prompt_eval_count': 20, 'done_reason': 'stop'}


class CodingRecoveryTests(unittest.TestCase):
    setUp = workspace_tests.WorkspaceTests.setUp
    create = workspace_tests.WorkspaceTests.create

    def run_coding(self, chat, instruction='Build a small terminal game', **kwargs):
        details = {}
        events = []
        with patch.object(main, '_ollama_chat', side_effect=chat) as model:
            answer = main.run(instruction, 'test', coding_mode=True,
                              model_capabilities={'tools', 'thinking', 'completion', 'vision'},
                              think=True, console_output=False, log_enabled=False, run_details=details,
                              event_callback=lambda kind, data: events.append((kind, data)), **kwargs)
        return answer, details, events, model.call_count

    def test_trace_sequence_recovers_with_tools_and_saves_a_real_file(self):
        payloads = []
        def chat(session, payload, timeout, on_thinking=None, on_content=None, *args, **kwargs):
            payloads.append(json.loads(json.dumps(payload)))
            self.assertEqual({t['function']['name'] for t in payload['tools']}, {'workspace_files'})
            if len(payloads) == 1:
                self.assertTrue(payload['think'])
                if on_thinking: on_thinking('Planning the code.')
                return response(thinking='Planning the code.', count=1005)
            self.assertFalse(payload['think'])
            self.assertFalse(any(m.get('thinking') for m in payload['messages']))
            if len(payloads) == 2:
                self.assertIn('Coding recovery:', payload['messages'][-1]['content'])
                return response(call={'operation': 'create', 'path': 'game.py', 'content': 'print("game")\n'}, count=5)
            self.assertIn('Post-write verification:', payload['messages'][-1]['content'])
            receipt = json.loads(next(m['content'] for m in reversed(payload['messages'])
                                      if m.get('role') == 'tool'))
            self.assertTrue(receipt['change_confirmed'])
            self.assertNotIn('diff', receipt)
            if on_content: on_content('Saved game.py; code not executed.')
            return response('Saved game.py; code not executed.', count=9)
        answer, details, events, count = self.run_coding(chat)
        self.assertEqual(count, 3)
        self.assertEqual((self.root / 'game.py').read_text(), 'print("game")\n')
        self.assertTrue(details['success'])
        self.assertTrue(details['coding_recovery_used'])
        self.assertEqual(details['workspace_files_changed'], ['game.py'])
        self.assertEqual(details['workspace_status'], 'changed')
        self.assertEqual(details['generated_tokens'], 1019)
        self.assertIn('Saved game.py', answer)
        self.assertIn(('thinking', 'Planning the code.'), events)
        self.assertEqual(sum(kind == 'status' and data.get('message') == 'coding_recovery'
                             for kind, data in events if isinstance(data, dict)), 1)
        recovery = next(data for kind, data in events
                        if kind == 'status' and data.get('message') == 'coding_recovery')
        self.assertEqual(recovery['reason'], 'empty_response')
        self.assertEqual((recovery['round'], recovery['next_round'], recovery['max_rounds']), (1, 2, 12))
        corrective_call = next(data for kind, data in events
                               if kind == 'status' and data.get('message') == 'model_round'
                               and data.get('round') == 2)
        self.assertTrue(corrective_call['recovery'])
        self.assertEqual(corrective_call['recovery_kind'], 'workspace_action')
        tool_start = next(data for kind, data in events
                          if kind == 'status' and data.get('message') == 'tool_start')
        self.assertEqual((tool_start['tool'], tool_start['operation'], tool_start['path']),
                         ('workspace_files', 'create', 'game.py'))
        self.assertTrue(any(m.get('thinking') == 'Planning the code.' for m in details['messages']))
        self.assertFalse(any('Coding recovery:' in m.get('content', '') for m in details['messages']))

    def test_root_list_is_upgraded_to_recursive_find(self):
        self.create('sites/demo/index.html', '<h1>Demo</h1>')
        payloads=[]
        replies=iter([
            response(call={'operation':'list','path':'.','offset':0,'limit':100}),
            response('Found the existing site.'),
        ])
        def chat(session,payload,*args,**kwargs):
            payloads.append(payload)
            return next(replies)
        _,details,events,count=self.run_coding(chat,instruction='Inspect the coding workspace')
        self.assertEqual(count,2)
        self.assertTrue(details['success'],details)
        first=next(item for item in details['tool_trace'] if item.get('tool')=='workspace_files')
        self.assertEqual(first['arguments']['operation'],'find')
        receipt=json.loads(next(m['content'] for m in payloads[1]['messages'] if m.get('role')=='tool'))
        self.assertIn('sites/demo/index.html',{item['path'] for item in receipt['entries']})
        self.assertTrue(any(kind=='status' and data.get('message')=='workspace_recursive_discovery'
                            for kind,data in events if isinstance(data,dict)))

    def test_site_discovery_is_scoped_and_tool_schema_stays_stable(self):
        self.create('sites/snake/index.html','<h1>Snake</h1>')
        self.create('snake_game.py','print("terminal snake")\n')
        payloads=[]
        replies=iter([response(call={'operation':'list','path':'.','limit':100}),
                      response('Inspected the site tree.')])
        def chat(session,payload,*args,**kwargs):
            payloads.append(payload)
            return next(replies)
        _,details,_,_=self.run_coding(chat,instruction='Inspect the Snake website')
        self.assertTrue(details['success'],details)
        self.assertEqual([[tool['function']['name'] for tool in payload['tools']] for payload in payloads],
                         [['page_check','workspace_files'],['page_check','workspace_files']])
        first=next(item for item in details['tool_trace'] if item.get('tool')=='workspace_files')
        self.assertEqual((first['arguments']['operation'],first['arguments']['path']),('find','sites'))
        receipt=json.loads(next(m['content'] for m in payloads[1]['messages'] if m.get('role')=='tool'))
        paths={item['path'] for item in receipt['entries']}
        self.assertIn('sites/snake/index.html',paths)
        self.assertNotIn('snake_game.py',paths)

    def test_small_sequential_reads_suggest_the_bounded_default(self):
        source = 'value = 1\n' * 350
        self.create('app.py', source)
        payloads = []
        replies = iter([
            response(call={'operation': 'read', 'path': 'app.py', 'limit': 200}),
            response(call={'operation': 'read', 'path': 'app.py', 'offset': 200, 'limit': 200}),
            response(call={'operation': 'read', 'path': 'app.py', 'offset': 400}),
            response('Reviewed the file.'),
        ])

        def chat(session, payload, *args, **kwargs):
            payloads.append(json.loads(json.dumps(payload)))
            return next(replies)

        _, details, _, _ = self.run_coding(chat, instruction='Inspect app.py')
        self.assertTrue(details['success'], details)
        first, second, last = [json.loads(p['messages'][-1]['content']) for p in payloads[1:]]
        self.assertEqual(first['content'], source[:200])
        self.assertNotIn('read_hint', first)
        self.assertEqual(second['content'], source[200:400])
        self.assertIn('offset 400', second['read_hint'])
        self.assertEqual(last['content'], source[400:])
        self.assertIsNone(last['next_offset'])

    def test_exact_duplicate_read_gets_one_focused_edit_recovery(self):
        created=self.create('app.py','value = 1\n')
        read = response(call={'operation':'read','path':'app.py','offset':0,'limit':4000})
        replies=iter([
            read,
            read,
            response(call={'operation':'edit','path':'app.py','old_text':'value = 1',
                           'new_text':'value = 2','expected_sha256':created['sha256']}),
            response('Updated app.py; code not executed.'),
        ])
        _,details,events,count=self.run_coding(lambda *args,**kwargs:next(replies),
                                               instruction='Update app.py value to 2')
        self.assertEqual(count,4)
        self.assertTrue(details['success'],details)
        self.assertEqual((self.root/'app.py').read_text(),'value = 2\n')
        self.assertEqual(sum(item.get('status')=='duplicate_read' for item in details['tool_trace']),1)
        self.assertTrue(any(item.get('status')=='tool_loop_recovery' for item in details['tool_trace']))
        self.assertTrue(any(kind=='status' and data.get('message')=='tool_loop_recovery'
                            for kind,data in events if isinstance(data,dict)))

    def test_duplicate_read_after_focused_recovery_stops(self):
        self.create('app.py', 'value = 1\n')
        replies = iter([
            response(call={'operation': 'read', 'path': 'app.py', 'offset': offset, 'limit': limit})
            for offset, limit in ((0, 4000), (1, 3), (2, 3))
        ])
        _, details, _, count = self.run_coding(lambda *args, **kwargs: next(replies),
                                               instruction='Update app.py value to 2')
        self.assertEqual(count, 3)
        self.assertFalse(details['success'])
        self.assertEqual(details['stop_reason'], 'no_progress')
        self.assertEqual(sum(item.get('status') == 'tool_loop_recovery'
                             for item in details['tool_trace']), 1)

    def test_exact_json_tool_envelope_is_recovered_and_executed(self):
        self.create('sites/example/index.html', '<h1>Example</h1>')
        calls = [
            response(json.dumps({'name': 'workspace_files', 'arguments': {
                'operation': 'list', 'path': 'sites'}})),
            response('You have the example site.'),
        ]
        answer, details, events, count = self.run_coding(calls, 'Check and describe which sites I have')
        self.assertEqual(count, 2)
        self.assertTrue(details['success'])
        self.assertEqual(details['tools_used'], ['workspace_files'])
        self.assertIn('example', answer)
        self.assertFalse(details['coding_recovery_used'])
        self.assertTrue(any(item['status'] == 'text_tool_call_recovered'
                            for item in details['tool_trace']))
        self.assertIn(('status', {'message': 'text_tool_call_recovered', 'tool': 'workspace_files'}), events)

    def test_recovered_tool_call_keeps_workspace_path_security(self):
        self.create('sites/example/index.html', '<h1>Example</h1>')
        envelope = lambda arguments: response(json.dumps({
            'name': 'workspace_files', 'arguments': arguments}))
        calls = [
            envelope({'operation': 'read', 'path': '../outside.txt'}),
            envelope({'operation': 'list', 'path': 'sites'}),
            response('Only the example site is available.'),
        ]
        answer, details, _, count = self.run_coding(calls, 'Check which sites I have')
        self.assertEqual(count, 3)
        self.assertTrue(details['success'])
        self.assertIn('example', answer)
        rejected = next(item for item in details['tool_trace']
                        if item.get('arguments', {}).get('path') == '../outside.txt')
        self.assertNotEqual(rejected['status'], 'ok')
        self.assertEqual(details['tools_used'], ['workspace_files', 'workspace_files'])

    def test_repeated_thinking_only_stops_after_one_recovery_without_forced_answer(self):
        calls = []
        def chat(session, payload, *args, **kwargs):
            calls.append(payload)
            self.assertIn('tools', payload)
            return response(thinking='Planning, without an action.')
        answer, details, _, count = self.run_coding(chat)
        self.assertEqual(count, 2)
        self.assertFalse(details['success'])
        self.assertEqual(details['stop_reason'], 'workspace_not_changed')
        self.assertEqual(details['workspace_files_changed'], [])
        self.assertEqual(details['workspace_status'], 'incomplete')
        self.assertIn('No files were created or modified', answer)
        self.assertIn('Retry', answer)
        self.assertFalse((self.root / 'game.py').exists())
        self.assertTrue(calls[0]['think'])
        self.assertFalse(calls[1]['think'])

    def test_initial_false_refusal_is_not_streamed_or_reused_as_context(self):
        index = 0
        def chat(session, payload, timeout, on_thinking=None, on_content=None, *args, **kwargs):
            nonlocal index
            index += 1
            if index == 1:
                self.assertIsNone(on_content)
                return response('I cannot access files or create code.')
            self.assertNotIn('I cannot access files', json.dumps(payload['messages']))
            if index == 2:
                return response(call={'operation': 'create', 'path': 'file.py', 'content': 'value = 1\n'})
            return response('Created file.py. Code not executed.')
        _, details, events, _ = self.run_coding(chat)
        self.assertTrue(details['success'])
        self.assertNotIn('I cannot access files', json.dumps(details['messages']))
        self.assertFalse(any('I cannot access files' in str(data) for kind, data in events if kind == 'content'))

    def test_recovery_after_a_write_keeps_evidence_and_images_without_repeating_write(self):
        index = 0
        def chat(session, payload, *args, **kwargs):
            nonlocal index
            index += 1
            if index == 1:
                return response(call={'operation': 'create', 'path': 'file.py', 'content': 'value = 1\n'})
            if index == 2:
                return response(thinking='Only planning the final answer.')
            self.assertFalse(payload['think'])
            self.assertTrue(any(m.get('images') == ['fake-image'] for m in payload['messages']))
            evidence = [json.loads(m['content']) for m in payload['messages'] if m['role'] == 'tool']
            self.assertEqual(evidence[-1]['operation'], 'create')
            self.assertEqual(evidence[-1]['path'], 'file.py')
            return response('Created file.py. Code not executed.')
        _, details, _, count = self.run_coding(chat, images=[{'data': 'fake-image'}])
        self.assertTrue(details['success'])
        self.assertEqual(count, 3)
        self.assertEqual(details['workspace_operations'], 1)
        self.assertEqual((self.root / 'file.py').read_text(), 'value = 1\n')
        self.assertFalse((self.root / '.history').exists())

    def test_no_action_refusal_is_incomplete_and_cannot_be_reported_as_success(self):
        answer, details, _, count = self.run_coding(lambda *args, **kwargs: response('I cannot create files.'))
        self.assertEqual(count, 2)
        self.assertFalse(details['success'])
        self.assertFalse(details['evidence_sufficient'])
        self.assertTrue(answer.startswith('The model did not finish the coding task.'))
        self.assertIn('Model response (unverified):', answer)
        self.assertIn('before performing the requested file change', details['error'])

    def test_failed_write_cannot_be_hidden_by_a_success_claim(self):
        self.create('file.py', 'before')
        index = 0
        def chat(*args, **kwargs):
            nonlocal index
            index += 1
            if index == 1:
                return response(call={'operation': 'edit', 'path': 'file.py', 'old_text': 'before',
                                      'new_text': 'after', 'expected_sha256': '0' * 64})
            return response('Saved all requested changes.')
        answer, details, _, count = self.run_coding(chat)
        self.assertEqual(count, 3)
        self.assertFalse(details['success'])
        self.assertEqual(details['stop_reason'], 'workspace_write_failed')
        self.assertEqual(details['workspace_write_failures'], {'file.py': 'stale_file'})
        self.assertEqual((self.root / 'file.py').read_text(), 'before')
        self.assertIn('No file changes were confirmed', answer)

    def test_corrected_write_can_complete_after_failed_write(self):
        created = self.create('file.py', 'before')
        index = 0
        def chat(*args, **kwargs):
            nonlocal index
            index += 1
            if index == 1:
                return response(call={'operation': 'edit', 'path': 'file.py', 'old_text': 'before',
                                      'new_text': 'after', 'expected_sha256': '0' * 64})
            if index == 2:
                return response('I have finished.')
            if index == 3:
                return response(call={'operation': 'read', 'path': 'file.py'})
            if index == 4:
                return response(call={'operation': 'edit', 'path': 'file.py', 'old_text': 'before',
                                      'new_text': 'after', 'expected_sha256': created['sha256']})
            return response('Updated file.py; code not executed.')
        _, details, _, _ = self.run_coding(chat)
        self.assertTrue(details['success'])
        self.assertEqual(details['workspace_write_failures'], {})
        self.assertEqual((self.root / 'file.py').read_text(), 'after')

    def test_rejected_edit_keeps_correction_quiet_and_reuses_exact_source(self):
        created = self.create('file.py', 'before')
        edit = {'operation': 'edit', 'path': 'file.py', 'old_text': 'before',
                'expected_sha256': created['sha256']}
        replies = iter([
            response(call={'operation': 'read', 'path': 'file.py'}),
            response(call={**edit, 'new_text': 'before'}),
            response(call={**edit, 'old_text': 'invented', 'new_text': 'after'}),
            response(call={**edit, 'new_text': 'after'}),
            response('Updated file.py.'),
        ])
        payloads = []

        def chat(session, payload, *args, **kwargs):
            payloads.append({**payload, 'messages': list(payload['messages'])})
            return next(replies)

        _, details, _, _ = self.run_coding(chat, instruction='Edit file.py')
        self.assertTrue(details['success'], details)
        self.assertEqual([payload['think'] for payload in payloads], [True, True, False, False, True])
        read = json.loads(payloads[1]['messages'][-1]['content'])
        self.assertEqual(read['content'], 'before')
        self.assertEqual(read['sha256'], created['sha256'])
        self.assertNotIn('numbered_preview', read)
        missing = json.loads(payloads[3]['messages'][-1]['content'])
        self.assertEqual(missing['error_code'], 'anchor_not_found')
        self.assertEqual(missing['matches'], 0)

    def test_missing_hash_read_triggers_a_separate_bounded_write_recovery(self):
        created = self.create('file.py', 'before')
        payloads = []
        replies = iter([
            response('I will fix the file.'),
            response(call={'operation': 'edit', 'path': 'file.py',
                           'new_text': 'after'}),
            response(call={'operation': 'read', 'path': 'file.py'}),
            response(call={'operation': 'edit', 'path': 'file.py',
                           'new_text': 'after', 'expected_sha256': created['sha256']}),
            response('Updated file.py; code not executed.'),
        ])
        def chat(session, payload, *args, **kwargs):
            payloads.append(json.loads(json.dumps(payload)))
            return next(replies)

        answer, details, events, count = self.run_coding(chat, instruction='Fix file.py')

        self.assertEqual(count, 5)
        self.assertTrue(details['success'])
        self.assertTrue(details['coding_recovery_used'])
        self.assertTrue(details['missing_hash_recovery_used'])
        self.assertEqual(details['workspace_write_failures'], {})
        self.assertEqual((self.root / 'file.py').read_text(), 'after')
        self.assertIn('Updated file.py', answer)
        self.assertIn('Missing-hash recovery:', payloads[3]['messages'][-1]['content'])
        recoveries = [data for kind, data in events
                      if kind == 'status' and data.get('message') == 'missing_hash_write_recovery']
        self.assertEqual(len(recoveries), 1)
        self.assertEqual(recoveries[0]['path'], 'file.py')
        round_four = next(data for kind, data in events
                          if kind == 'status' and data.get('message') == 'model_round'
                          and data.get('round') == 4)
        self.assertEqual(round_four['recovery_kind'], 'missing_file_hash')

    def test_tool_limit_never_sends_coding_to_tool_free_fallback(self):
        answer, details, _, count = self.run_coding(lambda *args, **kwargs: response(call={
            'operation': 'create', 'path': 'file.py', 'content': 'value = 1\n'}), max_tool_iterations=1)
        self.assertEqual(count, 1)
        self.assertFalse(details['success'])
        self.assertEqual(details['stop_reason'], 'tool_limit')
        self.assertEqual(details['workspace_files_changed'], ['file.py'])
        self.assertTrue((self.root / 'file.py').exists())
        self.assertIn('Files already changed remain saved: file.py', answer)

    def test_read_only_workspace_work_can_complete_without_writing(self):
        self.create('file.py', 'value = 1\n')
        replies = iter([response(call={'operation': 'read', 'path': 'file.py'}), response('The file assigns value to 1.')])
        _, details, _, _ = self.run_coding(lambda *args, **kwargs: next(replies),
                                           instruction='Explain what file.py does')
        self.assertTrue(details['success'])
        self.assertEqual(details['workspace_status'], 'inspected')
        self.assertEqual(details['workspace_files_changed'], [])
        self.assertFalse(details['coding_recovery_used'])

    def test_reported_runtime_error_requires_a_confirmed_edit(self):
        created = self.create('snake_game.py', 'key = sys.stdin.read(1)\n')
        payloads = []
        replies = iter([
            response('The sys module is missing. I will update the file.'),
            response(call={'operation': 'read', 'path': 'snake_game.py'}),
            response(call={'operation': 'edit', 'path': 'snake_game.py',
                           'old_text': 'key = sys.stdin.read(1)\n',
                           'new_text': 'import sys\nkey = sys.stdin.read(1)\n',
                           'expected_sha256': created['sha256']}),
            response('Updated snake_game.py; code not executed.'),
        ])
        def chat(session, payload, *args, **kwargs):
            payloads.append(payload)
            return next(replies)
        answer, details, _, count = self.run_coding(
            chat,
            instruction=('Check snake_game.py; there is an error when running it: '
                         "NameError: name 'sys' is not defined"))
        self.assertEqual(count, 4)
        self.assertTrue(details['success'])
        self.assertTrue(details['workspace_write_required'])
        self.assertEqual(details['workspace_files_changed'], ['snake_game.py'])
        self.assertIn('import sys', (self.root / 'snake_game.py').read_text())
        self.assertIn('NEXT response must be a workspace_files tool call',
                      payloads[1]['messages'][-1]['content'])
        self.assertIn('Updated snake_game.py', answer)

    def test_edit_request_cannot_succeed_after_read_only_inspection(self):
        self.create('file.py', 'value = 1\n')
        replies = iter([
            response(call={'operation': 'read', 'path': 'file.py'}),
            response('I would change the value.'),
            response('I still did not change the value.'),
        ])
        _, details, _, _ = self.run_coding(
            lambda *args, **kwargs: next(replies), instruction='Update file.py')
        self.assertFalse(details['success'])
        self.assertEqual(details['stop_reason'], 'workspace_not_changed')
        self.assertEqual(details['workspace_status'], 'incomplete')
        self.assertEqual(details['workspace_files_changed'], [])

    def test_read_then_repeated_empty_response_does_not_claim_file_changes(self):
        self.create('file.py', 'value = 1\n')
        replies = iter([response(call={'operation': 'read', 'path': 'file.py'}),
                        response(thinking='Planning an answer.'), response(thinking='Still no answer.')])
        answer, details, _, count = self.run_coding(lambda *args, **kwargs: next(replies),
                                                    instruction='Inspect file.py and explain it')
        self.assertEqual(count, 3)
        self.assertFalse(details['success'])
        self.assertEqual(details['stop_reason'], 'coding_incomplete')
        self.assertEqual(details['workspace_files_changed'], [])
        self.assertNotIn('confirmed file changes remain saved', details['error'])
        self.assertIn('No files were created or modified', answer)

    def test_cancel_prevents_recovery_request(self):
        cancel = threading.Event()
        def event(kind, data):
            if kind == 'status' and data.get('message') == 'coding_recovery': cancel.set()
        with patch.object(main, '_ollama_chat', return_value=response(thinking='Planning.')) as model:
            with self.assertRaises(InterruptedError):
                main.run('Create code', 'test', coding_mode=True, think=True,
                         model_capabilities={'tools', 'thinking'}, console_output=False,
                         log_enabled=False, event_callback=event, cancel_event=cancel)
        self.assertEqual(model.call_count, 1)
        self.assertFalse((self.root / 'file.py').exists())


class CodingRecoveryApiTests(unittest.TestCase):
    from tests import test_web as web_tests
    setUp = web_tests.WebApiTests.setUp
    tearDown = web_tests.WebApiTests.tearDown

    def test_failed_recovery_is_persisted_and_retry_can_create_file(self):
        from pathlib import Path
        import chat_store
        import workspace_filesystem
        self.client.post('/api/chats', headers=self.headers, json={'id': 'recover', 'model': 'test'})
        index = 0
        def empty_chat(session, payload, timeout, on_thinking=None, *args, **kwargs):
            nonlocal index
            index += 1
            if on_thinking: on_thinking(f'Planning {index}.')
            return response(thinking=f'Planning {index}.')
        with patch.object(workspace_filesystem, 'PROJECT_PARENT', Path(self.directory.name)), \
             patch.object(main, '_ollama_chat', side_effect=empty_chat) as model:
            result = self.client.post('/api/chats/recover/messages', headers=self.headers,
                                      json={'message': 'Create a terminal game', 'coding_mode': True})
            result.get_data()
            self.assertEqual(model.call_count, 2)
        failed = chat_store.load_chat('recover', 'test')['turns'][0]
        self.assertFalse(failed['success'])
        self.assertEqual(failed['workspace_files_changed'], [])
        self.assertEqual(failed['workspace_status'], 'incomplete')
        self.assertIn('Planning 1.', failed['messages'][-1]['thinking'])
        self.assertIn('Planning 2.', failed['messages'][-1]['thinking'])
        self.assertEqual(chat_store.context_messages({'turns': [failed]}), ([], 0))
        view = self.client.get('/api/chats/recover', headers=self.headers).get_json()['turns'][0]
        self.assertTrue(view['coding_recovery_used'])
        self.assertEqual(view['workspace_status'], 'incomplete')
        self.assertIn('retry_key', view)
        replies = iter([response(call={'operation': 'create', 'path': 'game.py', 'content': 'print("game")\n'}),
                        response('Created game.py. Code not executed.')])
        with patch.object(workspace_filesystem, 'PROJECT_PARENT', Path(self.directory.name)), \
             patch.object(main, '_ollama_chat', side_effect=lambda *args, **kwargs: next(replies)):
            result = self.client.post('/api/chats/recover/messages', headers=self.headers,
                                      json={'retry_turn': 0, 'retry_key': view['retry_key']})
            result.get_data()
        stored = chat_store.load_chat('recover', 'test')
        self.assertEqual(stored['turns'][0], failed)
        self.assertTrue(stored['turns'][1]['success'])
        self.assertEqual(stored['turns'][1]['workspace_files_changed'], ['game.py'])
        self.assertEqual(stored['turns'][1]['retry_of']['turn_index'], 0)
        self.assertEqual((Path(self.directory.name) / 'coding_workspace/game.py').read_text(), 'print("game")\n')
