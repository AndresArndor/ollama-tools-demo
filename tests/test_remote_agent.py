import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import chat_store
import main
import remote_agent
import remote_ssh
from remote_host import runner
import web_app

HOST = remote_ssh.Profile('lab', '192.0.2.10', 'ollamaagent')

# Exercise the real subprocess protocol and runner event loop without SSH,
# container dependencies or ever executing a supplied shell command.
FIXTURE = """
import sys, subprocess, pathlib
sys.path.insert(0, sys.argv[1])
from remote_host import runner
runner.preflight = lambda: 'image'
runner.WORK = pathlib.Path(sys.argv[2])/'work'
runner.BACKUPS = pathlib.Path(sys.argv[2])/'backups'
runner.COMMAND_LIMIT = 2
def command(image, seconds, request):
    if request.get('command') == 'lost':
        sys.exit(1)
    global child
    code = {'bad': 1, 'wait': 2, 'big': 3}.get(request.get('command'), 0)
    child = subprocess.Popen([sys.executable, '-I', '-c',
        'import sys,time; n=int(sys.argv[1]); print("sample-output",flush=True); '
        'print("err",file=sys.stderr); time.sleep(4 if n==2 else 0); '
        'print("x"*90000 if n==3 else "ok"); sys.exit(int(n==1))',str(code)],
        stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    return child
runner.command = command
runner.cleanup = lambda: child.kill()
runner.serve()
"""


def fake_args(folder):
    return [sys.executable, '-I', '-c', FIXTURE, str(Path(main.__file__).parent), str(folder)]


def reply(tool=None, **args):
    message = {'role': 'assistant', 'content': '' if tool else 'Task complete'}
    if tool:
        message['tool_calls'] = [{'function': {'name': tool, 'arguments': args}}]
    return {'done': True, 'message': message}


class RemoteTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        for name in ('work', 'backups', 'chats'):
            (self.path/name).mkdir()
        self.events = []
        self.cancel = threading.Event()
        self.start_patch(patch.object(remote_ssh, 'ssh_args', return_value=fake_args(self.path)))

    def start_patch(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def connect(self):
        return remote_ssh.Session(HOST, self.cancel, lambda k, v: self.events.append((k, v)))

    def test_round_trip_limits_and_error(self):
        with self.connect() as conn:
            self.assertIn(conn.ready['saved'], conn.ready['snapshots'])
            failed = conn.call('remote_exec', {'command': 'bad'}, 1, 12)
            self.assertEqual(failed['code'], 1)
            self.assertIn('err', failed['stderr'])
            result = conn.call('remote_exec', {'command': 'big'}, 2, 12)
            self.assertTrue(result['truncated'])
            self.assertLessEqual(len(result['stdout']), 3000)
            self.assertEqual(sum(len(v['text']) for k, v in self.events
                                 if k == 'remote_output' and v['step'] == 2), 65536)
            self.assertEqual(conn.call('remote_exec', {'command': 'wait'}, 3, 12)['status'], 'timeout')

    def test_status_and_stop(self):
        with self.connect() as conn:
            wait = conn._wait
            with patch.object(conn, '_wait', side_effect=lambda fn, sec: wait(fn, .45)):
                first = conn.call('remote_exec', {'command': 'wait'}, 1, 12)
                self.assertEqual(first['status'], 'running')
                more = conn.call('remote_status', {}, 2, 12)
                self.assertEqual((first['stdout'] + more['stdout']).count('sample-output'), 1)
                with self.assertRaises(ValueError):
                    conn.call('remote_exec', {'command': 'bad'}, 3, 12)
            self.assertEqual(conn.call('remote_stop', {}, 4, 12)['status'], 'stopped')
            self.assertEqual(conn.call('remote_list', {'path': '.'}, 5, 12)['code'], 0)

    def test_lost_connection_is_terminal(self):
        with self.assertRaisesRegex(remote_ssh.RemoteError, 'unknown'):
            with self.connect() as conn:
                conn.call('remote_exec', {'command': 'lost'}, 1, 12)
        self.assertEqual(conn.trace[0]['status'], 'unconfirmed')

    def test_unexpected_ssh_endpoint_never_receives_commands(self):
        with patch.object(remote_ssh, 'ssh_args', return_value=[sys.executable, '-I', '-c',
                'print("shell login is disabled")']), self.assertRaisesRegex(remote_ssh.RemoteError, 'SSH'):
            with self.connect():
                self.fail('A valid runner greeting is required')

    def test_cancel_during_wait(self):
        with self.assertRaises(InterruptedError):
            with self.connect() as conn:
                threading.Timer(.15, self.cancel.set).start()
                conn.call('remote_exec', {'command': 'wait'}, 1, 12)
        self.assertIsNotNone(conn.proc.poll())

    def test_snapshot_retention_restore_and_symlink(self):
        work = self.path/'work'
        (work/'link').symlink_to(self.path/'never-follow')
        with patch.object(runner, 'WORK', work), patch.object(runner, 'BACKUPS', self.path/'backups'):
            for i in range(7):
                (work/'example').write_text(str(i))
                runner.snapshot()
            self.assertEqual(len(runner.snapshots()), 5)
            with self.assertRaises(ValueError):
                runner.restore('..')
            runner.restore(runner.snapshots()[-1])
            self.assertEqual((work/'example').read_text(), '2')
            self.assertTrue((work/'link').is_symlink())
            self.assertFalse((self.path/'never-follow').exists())

    def test_file_program(self):
        work = self.path/'work'
        code = runner.FILE_PROGRAM.replace("'/workspace'", repr(str(work)))
        def run(action, path, **extra):
            return subprocess.run([sys.executable, '-I', '-S', '-c', code], cwd=work, text=True,
                input=json.dumps(dict(action='remote_'+action, path=path, **extra)), capture_output=True)
        self.assertFalse(run('write', 'a/b', content='привет').returncode)
        self.assertIn('b', run('list', 'a').stdout)
        self.assertEqual(run('read', 'a/b').stdout, 'привет')
        self.assertFalse(run('delete', 'a').returncode)
        self.assertFalse((work/'a').exists())
        (work/'link').symlink_to(self.path)
        for path in ('../outside', 'link/outside', '/outside'):
            self.assertNotEqual(run('write', path, content='x').returncode, 0)
        self.assertFalse((self.path/'outside').exists())


class PolicyTests(unittest.TestCase):
    def test_profile_and_key_only_transport(self):
        with tempfile.TemporaryDirectory() as d, patch.object(remote_ssh, 'CONFIG', Path(d)), \
                patch.dict(os.environ, {'OLLAMA_REMOTE_AGENT': '1'}):
            cfg = Path(d)/'remote.json'
            (Path(d)/'known_hosts').touch()
            (Path(d)/'remote.pub').write_text('ssh-ed25519 fixture')
            cfg.write_text(json.dumps(vars(HOST)))
            for path in Path(d).iterdir():
                path.chmod(0o600)
            self.assertEqual(remote_ssh.profile(), HOST)
            for change in ({'address':'127.0.0.1'}, {'user':'root'}, {'port':False},
                           {'address':'example.com'}, {'password':'bad'}, {'alias':'-F file'}):
                cfg.write_text(json.dumps({**vars(HOST), **change}))
                self.assertIsNone(remote_ssh.profile())
            cfg.write_text(json.dumps(vars(HOST)))
            cfg.chmod(0o666)
            self.assertIsNone(remote_ssh.profile())
            args = remote_ssh.ssh_args(HOST)
            for option in ('StrictHostKeyChecking=yes','IdentitiesOnly=yes','ClearAllForwardings=yes',
                           'BatchMode=yes','PreferredAuthentications=publickey','/dev/null'):
                self.assertIn(option, args)
            self.assertEqual(args[-2:], [HOST.address, 'false'])

    def test_container_isolation(self):
        args = runner.sandbox('image', 300, '/bin/sh', '-s')
        for option in ('--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges',
                       '--pids-limit=128','--memory=2g','--memory-swap=2g','--cpus=2','--pull=never',
                       '--http-proxy=false','--timeout','--userns=keep-id','--image-volume=ignore'):
            self.assertIn(option, args)
        self.assertEqual(args.count('--volume'), 1)
        self.assertNotIn(str(runner.BACKUPS), ' '.join(args))
        with patch.object(runner, 'WORK', Path('/not-a-workspace')), self.assertRaises((OSError, ValueError)):
            runner.preflight()

    def test_no_auto_discovery_or_destination_injection(self):
        for coding in (False, True):
            _, dispatch = main.load_tools(coding_mode=coding)
            self.assertFalse(set(dispatch) & set(remote_agent.BY_NAME))
        for name, args in [('remote_exec', {'command':'ls','host':'bad'}),
                           ('remote_write', {'path':'x'}), ('read_file', {'path':'x'}),
                           ('remote_stop', {'step':1}), ('remote_exec',{'command':'\0'})]:
            with self.assertRaises(ValueError):
                remote_agent.validate({'function': {'name':name, 'arguments':args}})


class WebTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        for name in ('work','backups','chats'):
            (self.path/name).mkdir()
        for mock in (
            patch.dict(os.environ, {'OLLAMA_WEB_TOKEN':'','OLLAMA_DEVICE_DB':str(self.path/'device.sqlite3'),
                'OLLAMA_TELEGRAM_DB':str(self.path/'bot.sqlite3'), 'OLLAMA_TASK_DB':str(self.path/'task.sqlite3')}),
            patch.object(chat_store, 'CHAT_DIR', self.path/'chats'),
            patch.object(remote_ssh, 'profile', return_value=HOST),
            patch.object(remote_ssh, 'ssh_args', return_value=fake_args(self.path)),
            patch.object(main, 'get_model_capabilities', return_value={'tools'}),
            patch.object(main, 'get_model_thinking', return_value=None),
            patch.object(web_app, 'check_context_memory', return_value={'allowed':True})):
            mock.start()
            self.addCleanup(mock.stop)
        self.client = web_app.create_app('unit-test').test_client()
        self.headers = {'Authorization':'Bearer unit-test', 'Idempotency-Key':self.path.name}
        self.chat = 'remote-'+self.path.name
        self.url = '/api/chats/'+self.chat
        self.assertEqual(self.client.post('/api/chats',headers=self.headers,
                                          json={'id':self.chat,'model':'mock'}).status_code,201)
        self.body = dict(message='Run a test', remote_host='lab', remote_approved=True, device='cpu')

    def submit(self, **changes):
        return self.client.post(self.url+'/messages', headers=self.headers, json={**self.body, **changes})

    def test_authorization_and_admin(self):
        for extra in ({'REMOTE_ADDR':'192.0.2.1'}, {'HTTP_HOST':'lab'},
                      {'HTTP_X_FORWARDED_FOR':'127.0.0.1'}, {'HTTP_ORIGIN':'https://other.example'}):
            self.assertEqual(self.client.post(self.url+'/messages', headers=self.headers,
                json=self.body, environ_overrides=extra).status_code, 403)
        self.assertEqual(web_app.create_app().test_client().post(self.url+'/messages',headers=self.headers,
                                                                 json=self.body).status_code, 403)
        for changes in ({'remote_host':'other'}, {'remote_approved':False}, {'tools_disabled':True},
                        {'coding_mode':True}, {'raw_mode':True}, {'message':'/task list'}, {'images':[{}]}):
            self.assertIn(self.submit(**changes).status_code, (400,403))
        response = self.client.post('/api/remote/check',headers=self.headers,json={'host':'lab'})
        self.assertEqual(response.json['snapshots'], [])
        self.assertEqual(self.client.post('/api/remote/restore',headers=self.headers,
                                          json={'host':'lab','snapshot':'../x'}).status_code, 400)

    def test_agent_loop_persistence_replay_retry(self):
        replies = [reply('remote_exec', command='bad'),reply('remote_exec', command='repair'),reply()]
        with patch.object(main, '_ollama_chat_once', side_effect=replies) as model, \
                patch.object(main, 'DiagnosticLog', side_effect=AssertionError()):
            response = self.submit()
            events = [json.loads(line) for line in response.data.splitlines()]
            self.assertEqual(events[-1]['type'], 'done', events[-1])
            self.assertTrue(events[-1]['data']['success'])
            self.assertEqual([e['data']['code'] for e in events if e['type']=='remote_result'], [1,0])
            self.assertEqual(self.submit().data, response.data)
            self.assertEqual(model.call_count, 3)
            self.assertEqual(model.call_args.args[1]['tools'], remote_agent.TOOLS)
            replay = self.url+'/generation/'+response.headers['X-Generation-ID']
            self.assertEqual(self.client.get(replay, headers=self.headers,
                environ_overrides={'REMOTE_ADDR':'192.0.2.2'}).status_code,403)
            self.assertEqual(len(self.client.get(replay+'?after=2', headers=self.headers).data.splitlines()),
                             len(events)-2)
        record = chat_store.chat_path(self.chat).read_text()
        self.assertNotIn('sample-output', record)
        self.assertNotIn('repair', record)
        meta = self.client.get(self.url,headers=self.headers).json['turns'][0]
        self.assertEqual(meta['remote_host'], 'lab')
        self.headers['Idempotency-Key'] += '-retry'
        retry = dict(retry_turn=0, retry_key=meta['retry_key'])
        self.assertEqual(self.client.post(self.url+'/messages',headers=self.headers,json=retry).status_code,403)
        with patch.object(main,'_ollama_chat_once',side_effect=[reply('remote_list',path='.'),reply()]):
            self.assertTrue(json.loads(self.submit(message='',**retry).data.splitlines()[-1])['data']['success'])

    def test_approval_and_action_budget(self):
        self.assertEqual(self.client.post(self.url+'/messages',json=self.body,headers={
            'Authorization':self.headers['Authorization']}).status_code,403)
        with patch.object(main, '_ollama_chat_once', side_effect=[
                reply('remote_exec',command='one'),reply('remote_exec',command='two')]) as model:
            result = self.submit(generation_settings={'max_tool_iterations':1},tool_iterations_explicit=True)
            events = [json.loads(line) for line in result.data.splitlines()]
            self.assertEqual(events[-1]['type'],'error')
            self.assertNotIn('tools',model.call_args.args[1])
            self.assertEqual(sum(ev['type']=='remote_start' for ev in events),1)

    def test_remote_failure_does_not_store_terminal_output(self):
        with patch.object(main,'_ollama_chat_once',side_effect=[reply('remote_exec',command='bad'),reply()]):
            events = [json.loads(line) for line in self.submit().data.splitlines()]
        self.assertEqual(events[-1]['type'],'error')
        self.assertIn('remote_output', [event['type'] for event in events])
        record = json.loads(chat_store.chat_path(self.chat).read_text())['turns'][-1]
        self.assertFalse(record['success'])
        self.assertEqual(record['tool_trace'][0]['code'],1)
        self.assertNotIn('sample-output',json.dumps(record))

    def test_incomplete_and_repeated_calls_fail(self):
        request = reply('remote_exec', command='x')
        for i, replies in enumerate(([reply()], [request,request], [dict(request,done=False)],
                                     [reply('read_file',path='main.py')])):
            self.headers['Idempotency-Key'] += str(i)
            with patch.object(main,'_ollama_chat_once',side_effect=replies):
                events = [json.loads(line) for line in self.submit().data.splitlines()]
            self.assertEqual(events[-1]['type'], 'error')
            self.assertLessEqual(sum(e['type']=='remote_start' for e in events),1)
