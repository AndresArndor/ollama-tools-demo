import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import web_app
from camera_monitor import CameraMonitor, analysis_settings, validate_camera
from device_registry import DeviceRegistry
from notification_channels import NotificationChannels
from pager_notifications import PagerNotifications, radio_text
from pager_transport import COMMAND, PagerTransport, scan_host

TX = dict(
    name='Bench',
    host='station.invalid',
    username='operator',
    port=22,
    callsign='N0CALL',
    frequency_hz=433500000,
    enabled=True,
)
PAGER = dict(name='Kitchen', ric=123456, completion_alerts=False, enabled=True, type='alphanumeric')
MODEM = dict(open=True, description='MMDVM demo', modes=['POCSAG', 'DMR'])


class PagerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.enterContext(
            patch.dict(
                os.environ,
                OLLAMA_DEVICE_DB=str(self.path / 'devices.sqlite3'),
                OLLAMA_TELEGRAM_DB=str(self.path / 'bot.sqlite3'),
                OLLAMA_BIP_ADDRESS='',
            )
        )
        self.app = web_app.create_app('pager-test-token')
        self.client = self.app.test_client()
        self.client.environ_base['HTTP_AUTHORIZATION'] = 'Bearer pager-test-token'
        self.pages = self.app.extensions['pager_notifications']
        self.db = self.pages.registry
        self.transport = self.pages.transport = PagerTransport(self.path / 'keys')
        self.exchange = self.enterContext(
            patch.object(self.transport, 'exchange', return_value=('accepted', {'connected': True}))
        )

    def add(self, **overrides):
        response = self.client.post('/api/pagers', json={**PAGER, **overrides})
        self.assertEqual(response.status_code, 201)
        return response.json['id']

    def test_persistence_recipients_and_removal(self):
        self.client.put('/api/pagers/transmitter', json=TX)
        self.client.put('/api/pagers/transmitter', json=dict(enabled=False))
        self.assertEqual(len(DeviceRegistry().list('transmitter')), 1)
        self.assertFalse(self.pages.transmitter()['enabled'])
        first = self.add()
        second = self.add(name='Desk', ric=234567)
        self.assertEqual(self.client.post('/api/pagers', json=PAGER).status_code, 400)
        url = '/api/pagers/' + first
        self.assertEqual(self.client.put(url, json=dict(ric=234567)).status_code, 400)
        self.assertEqual(self.client.put(url, json=dict(name='West', enabled=False)).json['name'], 'West')
        self.assertFalse(DeviceRegistry().get('pager', first)['enabled'])
        watch = self.db.save('watch', dict(name='W'))['id']
        targets = [dict(channel='pager', recipient=i) for i in (first, second)]
        targets.append(dict(channel='watch', recipient=watch))
        camera = self.client.post(
            '/api/cameras', json=dict(name='Door', host='192.168.1.5', destinations=targets)
        ).json
        self.assertEqual(camera['destinations'], targets)
        self.assertEqual(self.client.delete(url, json={}).status_code, 200)
        self.assertEqual(self.db.get('camera', camera['id'])['destinations'], targets[1:])
        self.assertEqual(self.client.delete(url, json={}).status_code, 404)
        self.assertEqual(len(self.client.get('/api/cameras').json['targets']['pagers']), 1)

    def test_provision_once_even_after_deletion(self):
        self.assertTrue(self.db.provision_pagers(TX, PAGER))
        self.db.delete('pager', self.db.list('pager')[0]['id'])
        self.assertFalse(DeviceRegistry().provision_pagers(TX, PAGER))
        self.assertEqual(self.db.list('pager'), [])

    def test_local_only_and_input_validation(self):
        for headers in (
            {'Host': 'untrusted.test'},
            {'Origin': 'https://foreign.invalid'},
            {'X-Forwarded-For': '127.0.0.1'},
            {'Forwarded': 'localhost'},
        ):
            self.assertEqual(self.client.get('/api/pagers', headers=headers).status_code, 403)
        remote = dict(REMOTE_ADDR='192.168.1.9')
        self.assertEqual(self.client.post('/api/pagers', json=PAGER, environ_overrides=remote).status_code, 403)
        self.assertEqual(self.client.get('/api/watches', environ_overrides=remote).status_code, 200)
        self.assertEqual(self.app.test_client().get('/api/pagers').status_code, 401)
        for invalid in [0, True, '123', 2097152, -1]:
            self.assertEqual(self.client.post('/api/pagers', json=dict(PAGER, ric=invalid)).status_code, 400)
        for override in [
            dict(host='-oProxyCommand=evil'),
            dict(username='user;exit'),
            dict(host_key='wrong\nkey'),
            dict(port=True),
            dict(callsign='BAD CALL'),
        ]:
            self.assertEqual(self.client.put('/api/pagers/transmitter', json={**TX, **override}).status_code, 400)

    def test_ssh_key_isolation(self):
        url = '/api/pagers/transmitter/key'
        public = self.client.post(url, json={}).json['public_key']
        self.assertTrue(public.startswith('ssh-ed25519 '))
        self.assertEqual(self.client.post(url, json={}).json['public_key'], public)
        self.assertEqual(self.transport.key.stat().st_mode & 0o777, 0o600)
        self.client.put('/api/pagers/transmitter', json=dict(TX, private_key='not-stored'))
        response = self.client.get('/api/pagers').data
        for data in (response, self.db.path.read_bytes()):
            self.assertNotIn(b'PRIVATE KEY', data)
            self.assertNotIn(b'not-stored', data)
            self.assertNotIn(str(self.transport.key).encode(), data)
        with patch(
            'pager_transport.subprocess.run',
            side_effect=[
                Mock(stdout='192.0.2.1 STREAM station.invalid'),
                Mock(stdout='# banner\n192.0.2.1 ' + public),
            ],
        ):
            self.assertTrue(scan_host(TX['host'], 22)['fingerprint'].startswith('SHA256:'))

    def test_manual_test_consent_and_disabled_devices(self):
        self.db.save('transmitter', TX)
        identifier = self.add()
        path = '/api/pagers/' + identifier
        test = path + '/test'
        body = dict(message='Test', confirm=True)
        self.assertEqual(self.client.post(test, json={'message': 'Test'}).status_code, 400)
        self.assertEqual(self.client.post(test, json=dict(body, ric=3)).status_code, 409)
        self.assertEqual(
            self.client.post(test, json=body, environ_overrides={'REMOTE_ADDR': '10.1.1.1'}).status_code, 403
        )
        self.client.put(path, json={'enabled': False})
        self.assertEqual(self.client.post(test, json=body).status_code, 409)
        self.client.put(path, json={'enabled': True})
        self.client.put('/api/pagers/transmitter', json={'enabled': False})
        self.assertEqual(self.client.post(test, json=body).status_code, 409)
        self.exchange.assert_not_called()
        self.client.put('/api/pagers/transmitter', json={'enabled': True})
        self.assertEqual(self.client.post(test, json=body).status_code, 202)
        self.pages.queue.join()
        self.exchange.assert_called_once()
        self.assertEqual(self.db.recent_pages()[0]['status'], 'accepted')

    def test_mixed_destinations_and_public_labels_only(self):
        self.db.save('transmitter', TX)
        first, second = self.add(), self.add(ric=987654)
        self.exchange.side_effect = [('failed', {'error': 'Offline'}), ('accepted', {})]
        channels = NotificationChannels(self.db, Mock(), self.pages)
        channels.handlers.update(telegram=Mock(side_effect=RuntimeError), watch=Mock(return_value='sent'))
        result = channels.send(
            [
                dict(channel=kind, recipient=recipient)
                for kind, recipient in [('telegram', 1), ('pager', first), ('watch', 'a'), ('pager', second)]
            ],
            'secret reasoning',
            b'private',
            video=b'video',
            camera_name='Дверь',
        )
        self.pages.queue.join()
        self.assertEqual([r['status'] for r in result], ['failed or unavailable', 'queued', 'sent', 'queued'])
        self.assertEqual([r['status'] for r in self.db.recent_pages()], ['accepted', 'failed'])
        self.assertEqual(
            [c.args[1] for c in self.exchange.call_args_list],
            ['page 123456 N0CALL CAMERA ALERT - Dver', 'page 987654 N0CALL CAMERA ALERT - Dver'],
        )

    def test_camera_tests_silent_and_history_updates(self):
        self.db.save('transmitter', TX)
        target = dict(channel='pager', recipient=self.add())
        channels = NotificationChannels(
            self.db, Mock(notification_targets=lambda: ({'enabled': False}, [])), self.pages
        )
        camera = self.db.save(
            'camera',
            validate_camera(
                dict(
                    name='Front',
                    host='192.168.1.2',
                    enabled=True,
                    destinations=[target],
                    model='vision',
                    prompt='Observe',
                ),
                {},
                channels,
            ),
        )
        rule = camera['rules'][0]
        monitor = CameraMonitor(self.db, channels, Mock(return_value=dict(notify=True, message='secret')), Mock())
        for test in (True, False):
            monitor.enqueue_frame(
                (camera['id'], rule['id'], test), analysis_settings(camera, rule), b'jpeg', [], 1
            )
            self.assertTrue(monitor.process_next())
            self.pages.queue.join()
            self.assertEqual(self.exchange.call_count, int(not test))
        events = self.db.events(camera['id'])
        self.assertEqual(events[0]['delivery'][0]['status'], 'accepted')
        self.assertEqual(events[1]['delivery'], [])

    def test_completion_preferences(self):
        self.db.save('transmitter', TX)
        self.add()
        self.add(ric=222222, completion_alerts=True)
        self.add(ric=333333, enabled=False, completion_alerts=True)
        with patch.object(web_app.WatchNotifications, 'send'):
            self.app.extensions['telegram_bot'].on_generated('A private answer')
        self.pages.completion('web')
        self.pages.completion('dialogue')
        self.pages.queue.join()
        self.assertEqual(
            [call.args[1] for call in self.exchange.call_args_list],
            [
                'page 222222 N0CALL ' + s
                for s in ('TELEGRAM REPLY READY', 'OLLAMA REPLY READY', 'DIALOGUE FINISHED')
            ],
        )

    def test_reply_text_per_pager_and_legacy_default(self):
        self.db.save('transmitter', TX)
        self.db.save('pager', dict(PAGER, completion_alerts=True))
        identifier = self.add(ric=234567, completion_alerts=True)
        path = '/api/pagers/' + identifier
        self.assertEqual(
            [p['completion_mode'] for p in self.client.get('/api/pagers').json['pagers']], ['notice', 'notice']
        )
        self.assertEqual(self.client.put(path, json={'completion_mode': 'invalid'}).status_code, 400)
        self.assertEqual(self.client.put(path, json={'completion_mode': 'reply'}).status_code, 200)
        self.client.put(path, json={'name': 'Renamed'})
        self.assertEqual(DeviceRegistry().get('pager', identifier)['completion_mode'], 'reply')
        self.pages.completion('web', 'Привет!\n  The result is four.')
        with patch.object(web_app.WatchNotifications, 'send') as watch:
            self.app.extensions['telegram_bot'].on_generated('Telegram answer')
            watch.assert_called_once_with('Telegram reply ready')
        self.pages.completion('dialogue', 'Last speaker')
        self.pages.queue.join()
        self.assertEqual(
            [call.args[1] for call in self.exchange.call_args_list],
            [
                'page 123456 N0CALL OLLAMA REPLY READY',
                'page 234567 N0CALL Privet! The result is four.',
                'page 123456 N0CALL TELEGRAM REPLY READY',
                'page 234567 N0CALL Telegram answer',
                'page 123456 N0CALL DIALOGUE FINISHED',
                'page 234567 N0CALL Last speaker',
            ],
        )
        self.assertNotIn(b'The result is four', self.db.path.read_bytes())
        self.assertNotIn(b'Telegram answer', self.client.get('/api/pagers').data)

    def test_reply_text_truncates_after_transliteration_and_falls_back(self):
        self.db.save('transmitter', TX)
        self.add(completion_alerts=True, completion_mode='reply')
        for answer in (
            'a' * 153,
            'щ' * 5000,
            '',
            '😄',
            '<think>reasoning</think>answer',
            'Password: example',
            'https://user:pass@example.invalid/',
            'data:image/png;base64,AAAA',
        ):
            self.pages.completion('web', answer)
        self.pages.queue.join()
        payloads = [call.args[1].removeprefix('page 123456 ') for call in self.exchange.call_args_list]
        self.assertEqual(payloads[0], 'N0CALL ' + 'a' * 153)
        self.assertEqual(payloads[1], 'N0CALL ' + ('shch' * 38)[:150] + '...')
        self.assertEqual(payloads[2:], ['N0CALL OLLAMA REPLY READY'] * 6)

    def test_switch_to_notice_cancels_pending_reply(self):
        self.db.save('transmitter', TX)
        identifier = self.add(completion_alerts=True, completion_mode='reply')
        with self.pages.radio:
            self.pages.completion('web', 'Do not broadcast')
            self.client.put('/api/pagers/' + identifier, json={'completion_mode': 'notice'})
        self.pages.queue.join()
        self.exchange.assert_not_called()
        self.assertEqual(self.db.recent_pages()[0]['status'], 'failed')

    def test_queue_bound_disable_and_recovery(self):
        self.db.save('transmitter', TX)
        identifier = self.add()
        started, release = threading.Event(), threading.Event()

        def slow(*args):
            started.set()
            release.wait(3)
            return 'unconfirmed', {}

        self.exchange.side_effect = slow
        service = PagerNotifications(self.db, self.transport, capacity=1)
        service.enqueue(identifier, 'Test')
        self.assertTrue(started.wait(2))
        self.assertEqual(service.enqueue(identifier, 'Two')['status'], 'queued')
        self.assertEqual(service.enqueue(identifier, 'Three')['status'], 'failed')
        self.db.delete('pager', identifier)
        release.set()
        service.queue.join()
        self.exchange.assert_called_once()
        self.db.page_result('lost', identifier, 'queued')
        service.recover()
        self.assertEqual(self.db.recent_pages()[0]['status'], 'unconfirmed')
        self.exchange.assert_called_once()


class TransportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.transport = PagerTransport(self.path / 'keys')
        public = self.transport.public_key(generate=True)
        self.tx = dict(TX, host_key=' '.join(public.split()[:2]))

    def simulate(self, station='N0CALL 1 433500000', modem=MODEM, reply='OK', page='page 123456 N0CALL TEST'):
        ssh = Mock(stdout=io.BytesIO(f'{station}\n{json.dumps(modem)}\n{reply}\n'.encode()), stdin=io.BytesIO())
        with patch('pager_transport.subprocess.Popen') as popen:
            popen.return_value.__enter__.return_value = ssh
            status, info = self.transport.exchange(self.tx, page)
            args = popen.call_args.args[0]
            self.assertIn('-oBatchMode=yes', args)
            self.assertIn('-oStrictHostKeyChecking=yes', args)
            self.assertIn('-oIdentityAgent=none', args)
            self.assertIn('-oIdentitiesOnly=yes', args)
            self.assertIn('-oConnectTimeout=5', args)
            self.assertEqual(args[-1], COMMAND)
            self.assertNotIn('123456', str(args))
            self.assertFalse(Path(next(a.split('=', 1)[1] for a in args if 'UserKnownHostsFile' in a)).exists())
        return status, info, ssh.stdin.getvalue()

    def test_preflight_is_fail_closed(self):
        for args in [
            dict(station='OTHER 1 433500000'),
            dict(station='N0CALL 0 433500000'),
            dict(station='N0CALL 1 433000000'),
            dict(modem={**MODEM, 'open': False}),
            dict(modem={**MODEM, 'modes': ['DMR']}),
            dict(station=''),
        ]:
            status, info, data = self.simulate(**args)
            self.assertEqual(status, 'failed')
            self.assertTrue(info['error'])
            self.assertEqual(data, b'')
        self.assertEqual(self.simulate(page=None)[2], b'')
        with patch('pager_transport.subprocess.Popen') as popen:
            self.assertEqual(self.transport.exchange(dict(self.tx, host_key=''))[0], 'failed')
            popen.assert_not_called()

    def test_response_status_and_character_limit(self):
        for reply, status in [('OK', 'accepted'), ('KO', 'failed'), ('', 'unconfirmed'), ('other', 'unconfirmed')]:
            actual, _, payload = self.simulate(reply=reply)
            self.assertEqual(actual, status)
            self.assertEqual(payload, b'page 123456 N0CALL TEST\n')
        body = radio_text('N0CALL', 'Привет\n\0 ' + ('A' * 300))
        self.assertTrue(body.startswith('N0CALL Privet '))
        self.assertTrue(body.isprintable() and body.isascii())
        self.assertEqual(len(body), 160)

    def test_ssh_diagnostics_are_redacted(self):
        for diagnostic, label in [
            (b'Permission denied (publickey)', 'authentication'),
            (b'Host key verification failed.', 'identity'),
        ]:
            ssh = Mock(stdout=io.BytesIO(), stderr=io.BytesIO(diagnostic + b' sensitive'), stdin=io.BytesIO())
            with patch('pager_transport.subprocess.Popen') as popen:
                popen.return_value.__enter__.return_value = ssh
                status, info = self.transport.exchange(self.tx, 'page 123456 N0CALL TEST')
                self.assertEqual(status, 'failed')
                self.assertIn(label, info['error'])
                self.assertNotIn('sensitive', str(info))
                self.assertEqual(ssh.stdin.getvalue(), b'')

    def test_timeout_before_and_after_submission(self):
        fake = self.path / 'ssh'
        with patch.dict(os.environ, PATH=f'{self.path}:/usr/bin:/bin'), patch('pager_transport.SSH_TIMEOUT', 0.3):
            for after, status in [(False, 'failed'), (True, 'unconfirmed')]:
                probe = f"echo 'N0CALL 1 433500000'\necho '{json.dumps(MODEM)}'\nread -r page\n" if after else ''
                fake.write_text('#!/bin/sh\n' + probe + 'exec sleep 10\n')
                fake.chmod(0o700)
                actual, info = self.transport.exchange(self.tx, 'page 123456 N0CALL TEST')
                self.assertEqual(actual, status)
                self.assertTrue(info['error'])

    def test_fixed_shell_with_mock_mqtt(self):
        cfg = self.path / 'config'
        cfg.write_text(
            '[General]\nCallsign=N0CALL\nPassword=never-read\n[POCSAG]\nEnable=1\nFrequency=433500000\n'
        )
        # Use the same /proc layout as Pi-Star, including an unrelated companion.
        for pid, name in [('7169', 'MMDVM-Host'), ('7174', 'MMDVM-Info')]:
            proc = self.path / 'proc' / pid
            proc.mkdir(parents=True)
            (proc / 'comm').write_text(name + '\n')
            (proc / 'cmdline').write_bytes(f'/usr/bin/{name}\0{cfg}\0'.encode())
        command = COMMAND.replace('/proc/', './proc/')
        binary = self.path / 'mosquitto_rr'
        binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        binary.chmod(0o700)
        page = """page 123456 N0CALL '"; $(touch BAD) `touch BAD` $HOME & |"""
        result = subprocess.run(
            ['sh', '-c', command],
            input=page + '\n',
            text=True,
            capture_output=True,
            check=True,
            cwd=self.path,
            env=dict(PATH=f'{self.path}:/usr/bin:/bin'),
            timeout=4,
        )
        expected = ['-h', '127.0.0.1', '-W', '4', '-t', 'host/command', '-e', 'host/response', '-m']
        self.assertEqual(result.stdout.splitlines(), ['N0CALL 1 433500000', *expected, 'modem', *expected, page])
        self.assertFalse((self.path / 'BAD').exists())
