import hashlib
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

import workspace_filesystem as workspace
import main
import tool_loader
import chat_store
from tests import test_web


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.parent = Path(self.directory.name)
        self.root = self.parent / workspace.ROOT_NAME
        self.patch = patch.object(workspace, 'PROJECT_PARENT', self.parent)
        self.patch.start()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(self.patch.stop)

    def create(self, path='experiment/hello.py', content='print("hello")\n'):
        result = workspace.execute('create', path, content=content)
        self.assertTrue(result['ok'], result)
        return result

    def test_create_read_edit_and_recover_revision(self):
        created = self.create()
        self.assertIn('+print("hello")', created['diff'])
        read = workspace.execute('read', 'experiment/hello.py')
        self.assertEqual(read['sha256'], created['sha256'])
        self.assertIn('1: print', read['numbered_preview'])
        edit = workspace.execute('edit', 'experiment/hello.py', old_text='hello', new_text='world',
                                 expected_sha256=read['sha256'])
        self.assertTrue(edit['ok'], edit)
        self.assertEqual(workspace.execute('read', 'experiment/hello.py')['content'], 'print("world")\n')
        history = workspace.execute('history', 'experiment/hello.py')
        self.assertEqual(history['revisions'][0]['revision'], edit['revision'])
        old = workspace.execute('history', 'experiment/hello.py', revision=edit['revision'])
        self.assertEqual(old['content'], read['content'])
        restored = workspace.execute('edit', 'experiment/hello.py', old_text='world', new_text='hello',
                                     expected_sha256=edit['sha256'])
        self.assertTrue(restored['ok'], restored)
        self.assertEqual(restored['sha256'], read['sha256'])
        wrong = workspace.execute('history', 'other.py', revision=edit['revision'])
        self.assertFalse(wrong['ok'])

    def test_hash_guarded_whole_file_replacement_is_recoverable(self):
        created = self.create('whole.py', 'before\n')
        replaced = workspace.execute('edit', 'whole.py', new_text='after\n',
                                     expected_sha256=created['sha256'])
        self.assertTrue(replaced['ok'], replaced)
        self.assertIn('Whole-file replacement', replaced['input_note'])
        self.assertEqual(workspace.execute('read', 'whole.py')['content'], 'after\n')
        history = workspace.execute('history', 'whole.py', revision=replaced['revision'])
        self.assertEqual(history['content'], 'before\n')
        stale = workspace.execute('edit', 'whole.py', new_text='unsafe\n',
                                  expected_sha256=created['sha256'])
        self.assertEqual(stale['error_code'], 'stale_file')
        self.assertEqual(workspace.execute('read', 'whole.py')['content'], 'after\n')

    def test_find_returns_bounded_recursive_paths_without_internal_history(self):
        self.create('sites/snake/index.html', '<h1>Snake</h1>')
        self.create('sites/demo/app.js', 'start()')
        first = workspace.execute('find', '.', limit=2)
        self.assertTrue(first['ok'], first)
        self.assertEqual(len(first['entries']), 2)
        self.assertIsNotNone(first['next_offset'])
        rest = workspace.execute('find', '.', offset=first['next_offset'], limit=200)
        paths = {item['path'] for item in first['entries'] + rest['entries']}
        self.assertIn('sites/snake/index.html', paths)
        self.assertIn('sites/demo/app.js', paths)
        self.assertFalse(any('.history' in path for path in paths))

    def test_create_accepts_complete_new_text_without_overwrite(self):
        result = workspace.execute('create', 'site/index.html', new_text='<h1>New</h1>', expected_sha256='invented')
        self.assertTrue(result['ok'], result)
        self.assertIn('new_text', result['input_note'])
        self.assertEqual(workspace.execute('read', 'site/index.html')['content'], '<h1>New</h1>')
        self.assertEqual(workspace.execute('create', 'site/index.html', new_text='replace')['error_code'], 'already_exists')
        self.assertEqual(workspace.execute('create', 'missing.txt')['error_code'], 'missing_content')
        self.assertFalse(workspace.execute('create', 'anchor.txt', old_text='old', new_text='new')['ok'])

    def test_create_never_overwrites_and_duplicate_edits_are_stale(self):
        first = self.create()
        self.assertEqual(workspace.execute('create', 'experiment/hello.py', content='bad')['error_code'], 'already_exists')
        arguments = dict(old_text='hello', new_text='world', expected_sha256=first['sha256'])
        self.assertTrue(workspace.execute('edit', 'experiment/hello.py', **arguments)['ok'])
        self.assertEqual(workspace.execute('edit', 'experiment/hello.py', **arguments)['error_code'], 'stale_file')
        self.assertEqual((self.root / 'experiment/hello.py').read_text(), 'print("world")\n')

    def test_rejects_invalid_paths_for_all_operations(self):
        paths = ('../outside', '/tmp/outside', 'a/../outside', './a', 'a//b', 'C:/x', 'a\\b',
                 '.history/a', 'x/.history/a', '.git/config', '.tmp-reserved', 'a\0b', 'a\nb', '',
                 '/'.join(['deep'] * 9))
        for operation in ('list', 'read', 'create', 'edit', 'history'):
            for path in paths:
                with self.subTest(operation=operation, path=path):
                    result = workspace.execute(operation, path, content='text')
                    self.assertFalse(result['ok'], result)
        self.assertFalse((self.parent / 'outside').exists())

    def test_rejects_symlink_root_parent_file_and_history(self):
        outside = self.parent / 'outside'
        outside.mkdir()
        (outside / 'secret').write_text('secret')
        self.root.symlink_to(outside, target_is_directory=True)
        self.assertFalse(workspace.execute('create', 'new', content='bad')['ok'])
        self.root.unlink(); self.root.mkdir()
        (self.root / 'link').symlink_to(outside, target_is_directory=True)
        (self.root / 'file').symlink_to(outside / 'secret')
        for operation, path in [('create', 'link/new'), ('read', 'link/secret'), ('edit', 'file'), ('read', 'file')]:
            self.assertFalse(workspace.execute(operation, path, content='bad', old_text='secret', new_text='bad',
                                               expected_sha256=hashlib.sha256(b'secret').hexdigest())['ok'])
        self.assertFalse((outside / 'new').exists())
        self.assertEqual((outside / 'secret').read_text(), 'secret')
        self.create('normal', 'before')
        (self.root / '.history').symlink_to(outside, target_is_directory=True)
        result = workspace.execute('edit', 'normal', old_text='before', new_text='after',
                                   expected_sha256=hashlib.sha256(b'before').hexdigest())
        self.assertFalse(result['ok'])
        self.assertEqual((self.root / 'normal').read_text(), 'before')

    def test_directory_symlink_swap_during_open_is_rejected(self):
        self.create('sub/file', 'inside')
        outside = self.parent / 'outside'; outside.mkdir()
        (outside / 'file').write_text('outside')
        original_open = workspace.os.open
        swapped = False
        def racing_open(path, flags, *args, **kwargs):
            nonlocal swapped
            if path == 'sub' and not swapped:
                swapped = True
                (self.root / 'sub').rename(self.root / 'saved')
                (self.root / 'sub').symlink_to(outside, target_is_directory=True)
            return original_open(path, flags, *args, **kwargs)
        with patch.object(workspace.os, 'open', side_effect=racing_open):
            self.assertFalse(workspace.execute('create', 'sub/new', content='bad')['ok'])
        self.assertTrue(swapped)
        self.assertFalse((outside / 'new').exists())
        self.assertEqual((outside / 'file').read_text(), 'outside')

    def test_directory_lock_serializes_separate_processes(self):
        script = ("import sys; from pathlib import Path; import workspace_filesystem as w; "
                  "w.PROJECT_PARENT=Path(sys.argv[1]); print('ready',flush=True); "
                  "print(w.execute('create','child',content='text'),flush=True)")
        # Use a fresh interpreter so it cannot inherit this process's lock descriptor.
        child = None
        try:
            with workspace._root():
                child = subprocess.Popen([sys.executable, '-c', script, str(self.parent)],
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                self.assertEqual(child.stdout.readline().strip(), 'ready')
                with self.assertRaises(subprocess.TimeoutExpired):
                    child.wait(timeout=.1)
            output, error = child.communicate(timeout=5)
            self.assertEqual(child.returncode, 0, error)
            self.assertIn("'ok': True", output)
            self.assertEqual((self.root / 'child').read_text(), 'text')
        finally:
            if child and child.poll() is None:
                child.kill(); child.communicate()

    def test_hardlinks_and_special_files_are_never_read_or_modified(self):
        self.root.mkdir()
        outside = self.parent / 'secret'; outside.write_text('secret')
        os.link(outside, self.root / 'hardlink')
        os.mkfifo(self.root / 'pipe')
        for path in ('hardlink', 'pipe'):
            self.assertFalse(workspace.execute('read', path)['ok'])
            self.assertFalse(workspace.execute('edit', path, old_text='secret', new_text='bad',
                                expected_sha256=hashlib.sha256(b'secret').hexdigest())['ok'])
        entries = workspace.execute('list')['entries']
        self.assertTrue(all(e['type'] == 'excluded' for e in entries))
        self.assertEqual(outside.read_text(), 'secret')

    def test_file_and_storage_quotas_include_revisions(self):
        self.assertFalse(workspace.execute('create', 'big', content='x' * (workspace.MAX_FILE_BYTES + 1))['ok'])
        self.assertFalse(workspace.execute('create', 'binary', content='a\0b')['ok'])
        created = self.create('small', 'abc')
        with patch.object(workspace, 'MAX_TOTAL_BYTES', 4):
            self.assertEqual(workspace.execute('create', 'extra', content='xx')['error_code'], 'quota_exceeded')
            self.assertEqual(workspace.execute('edit', 'small', old_text='abc', new_text='xyz',
                             expected_sha256=created['sha256'])['error_code'], 'quota_exceeded')
        self.assertEqual((self.root / 'small').read_text(), 'abc')
        with patch.object(workspace, 'MAX_FILES', 1):
            self.assertEqual(workspace.execute('create', 'extra', content='x')['error_code'], 'quota_exceeded')

    def test_ambiguous_missing_or_stale_edits_leave_file_unchanged(self):
        created = self.create('file', 'same same')
        for old, expected in [('same', created['sha256']), ('missing', created['sha256']), ('', created['sha256']),
                              ('same same', '0' * 64), ('same same', None)]:
            result = workspace.execute('edit', 'file', old_text=old, new_text='changed', expected_sha256=expected)
            self.assertFalse(result['ok'], result)
            self.assertEqual((self.root / 'file').read_text(), 'same same')

    def test_failed_publish_keeps_original_and_a_readable_backup(self):
        created = self.create('file', 'before')
        with patch.object(workspace.os, 'replace', side_effect=OSError('simulated failure')):
            result = workspace.execute('edit', 'file', old_text='before', new_text='after',
                                       expected_sha256=created['sha256'])
        self.assertFalse(result['ok'])
        self.assertEqual((self.root / 'file').read_text(), 'before')
        self.assertEqual(len(workspace.execute('history', 'file')['revisions']), 1)
        self.assertFalse(list(self.root.glob('.tmp-*')))

    def test_concurrent_edits_cannot_both_use_same_version(self):
        created = self.create('file', 'before')
        results = []
        def edit(replacement):
            results.append(workspace.execute('edit', 'file', old_text='before', new_text=replacement,
                                            expected_sha256=created['sha256']))
        threads = [threading.Thread(target=edit, args=(value,)) for value in ('one', 'two')]
        for thread in threads: thread.start()
        for thread in threads: thread.join(2)
        self.assertEqual(sum(r['ok'] for r in results), 1)
        self.assertEqual(len(workspace.execute('history', 'file')['revisions']), 1)

    def test_bounded_reads_continue_without_missing_text(self):
        original = ('\x01' * 2000) + '\n' + ('я' * 6000)
        self.create('file', original)
        offset = 0; chunks = []
        while True:
            result = workspace.execute('read', 'file', offset=offset, limit=4000)
            self.assertTrue(result['ok'], result)
            self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 11000)
            chunks.append(result['content'])
            if result['next_offset'] is None: break
            self.assertGreater(result['next_offset'], offset)
            offset = result['next_offset']
        self.assertEqual(''.join(chunks), original)
        self.assertFalse(workspace.execute('read', 'file', offset=-1)['ok'])

    def test_listing_paginates_and_hides_internal_history(self):
        for index in range(55): self.create(str(index), 'old')
        result = workspace.execute('edit', '0', old_text='old', new_text='new',
                                   expected_sha256=hashlib.sha256(b'old').hexdigest())
        self.assertTrue(result['ok'])
        first = workspace.execute('list')
        second = workspace.execute('list', offset=first['next_offset'])
        self.assertEqual(len(first['entries']) + len(second['entries']), 55)
        self.assertNotIn('.history', [e['name'] for e in first['entries'] + second['entries']])

    def test_generated_package_file_cannot_shadow_filesystem_implementation(self):
        self.create('__init__.py', 'raise RuntimeError("generated code must never run")')
        self.assertEqual(workspace.__name__, 'workspace_filesystem')
        self.assertNotEqual(Path(workspace.__file__).stem, workspace.ROOT_NAME)
        self.assertTrue(workspace.execute('read', '__init__.py')['ok'])

    def test_tool_mode_isolation(self):
        schemas, dispatch = tool_loader.load_tools(coding_mode=True, diagnostics=False)
        self.assertEqual(set(dispatch), {'workspace_files', 'page_check'})
        self.assertEqual({s['function']['name'] for s in schemas}, {'workspace_files', 'page_check'})
        _, normal = tool_loader.load_tools(diagnostics=False)
        self.assertNotIn('workspace_files', normal)
        self.assertIn('read_file', normal)

    def test_native_coding_loop_reads_new_content_after_edit(self):
        created = self.create('file.py', 'before')
        step = 0
        def answer(session, payload, *args, **kwargs):
            nonlocal step
            self.assertEqual({s['function']['name'] for s in payload['tools']}, {'workspace_files'})
            commands = [dict(operation='read', path='file.py'),
                        dict(operation='edit', path='file.py', old_text='before', new_text='after', expected_sha256=created['sha256']),
                        dict(operation='read', path='file.py')]
            if step < 3:
                command = commands[step]; step += 1
                return {'message': {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'function': {'name': 'workspace_files', 'arguments': command}}]}}
            evidence = [json.loads(m['content']) for m in payload['messages'] if m['role'] == 'tool']
            self.assertEqual(evidence[-1]['content'], 'after')
            return {'message': {'role': 'assistant', 'content': 'Updated file.py. Code not executed.'}}
        with patch.object(main, 'plan_tool_route') as router, patch.object(main, '_ollama_chat', side_effect=answer):
            details = {}
            main.run('Edit file.py', 'test', coding_mode=True, log_enabled=False, console_output=False,
                     model_capabilities={'completion', 'tools'}, run_details=details)
            router.assert_not_called()
        self.assertTrue(details['success'])
        self.assertTrue(details['coding_mode'])
        self.assertEqual((self.root / 'file.py').read_text(), 'after')

    def test_missing_guessed_path_triggers_root_discovery_then_requires_read(self):
        self.create('snake_game.py', 'print("snake")\n')
        model_calls = []
        def answer(session, payload, *args, **kwargs):
            model_calls.append(payload)
            if len(model_calls) == 1:
                return {'message': {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'function': {'name': 'workspace_files', 'arguments': {
                        'operation': 'read', 'path': 'snake_game/snake.py'}}}]}}
            if len(model_calls) == 2:
                root_lists = [json.loads(message['content']) for message in payload['messages']
                              if message.get('role') == 'tool'
                              and isinstance(json.loads(message['content']).get('entries'), list)]
                self.assertIn('snake_game.py', {entry['name'] for entry in root_lists[-1]['entries']})
                return {'message': {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'function': {'name': 'workspace_files', 'arguments': {
                        'operation': 'read', 'path': 'snake_game.py'}}}]}}
            return {'message': {'role': 'assistant', 'content': 'Reviewed snake_game.py.'}}
        with patch.object(main, '_ollama_chat', side_effect=answer):
            details = {}
            result = main.run('Review the snake app', 'test', coding_mode=True,
                              router_disabled=True, log_enabled=False, console_output=False,
                              model_capabilities={'completion', 'tools'}, run_details=details)
        self.assertEqual(result, 'Reviewed snake_game.py.')
        self.assertTrue(details['success'])
        self.assertEqual(len(model_calls), 3)
        self.assertTrue(any(item['status'] == 'workspace_discovery_recovery'
                            for item in details['tool_trace']))

    def test_stop_prevents_later_writes_in_same_tool_batch(self):
        cancel = threading.Event()
        def chat(*args, **kwargs):
            return {'message': {'role': 'assistant', 'content': '', 'tool_calls': [
                {'function': {'name': 'workspace_files', 'arguments': {
                    'operation': 'create', 'path': name, 'content': 'text'}}}
                for name in ('first.py', 'second.py')]}}
        def event(kind, data):
            if kind == 'tool': cancel.set()
        with patch.object(main, '_ollama_chat', side_effect=chat):
            with self.assertRaises(InterruptedError):
                main.run('Create two files', 'test', coding_mode=True, log_enabled=False,
                         console_output=False, event_callback=event, cancel_event=cancel,
                         model_capabilities={'tools', 'completion'})
        self.assertTrue((self.root / 'first.py').exists())
        self.assertFalse((self.root / 'second.py').exists())

    def test_coding_requires_tool_support(self):
        with self.assertRaises(main.OllamaError):
            main.run('Create a file', 'test', coding_mode=True, model_capabilities={'completion'},
                     log_enabled=False, console_output=False)


class CodingApiTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def test_mode_is_persisted_before_inference_and_retry_cannot_broaden_it(self):
        self.client.post('/api/chats', headers=self.headers, json={'id': 'coding', 'model': 'test'})
        def run(instruction, model, **kwargs):
            pending = chat_store.load_chat('coding', 'test')['turns'][-1]
            self.assertTrue(pending['coding_mode'])
            self.assertTrue(kwargs['coding_mode'])
            self.assertEqual(kwargs['max_tool_iterations'], 12)
            kwargs['run_details'].update(success=False, answer='Incomplete', messages=[])
        with patch.object(main, 'run', side_effect=run):
            response = self.client.post('/api/chats/coding/messages', headers=self.headers,
                                        json={'message': 'Create file.py', 'coding_mode': True})
            response.get_data()
            chat = self.client.get('/api/chats/coding', headers=self.headers).get_json()
            self.assertTrue(chat['coding_mode'])
            turn = chat['turns'][-1]
            self.assertTrue(turn['coding_mode'])
            response = self.client.post('/api/chats/coding/messages', headers=self.headers,
                                        json={'retry_turn': 0, 'retry_key': turn['retry_key'], 'coding_mode': False})
            response.get_data()
            self.assertEqual(response.status_code, 200)
        for invalid in (None, 1, 'yes', []):
            response = self.client.post('/api/chats/coding/messages', headers=self.headers,
                                        json={'message': 'Create file.py', 'coding_mode': invalid})
            self.assertEqual(response.status_code, 400)
