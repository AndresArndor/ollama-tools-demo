import base64
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from concurrent.futures import Future
from unittest.mock import Mock, patch

from PIL import Image

from camera_monitor import CameraBusy, CameraMonitor, analysis_settings, checked_stream, motion_image, motion_zones, record_motion_video, validate_camera
from device_registry import DeviceRegistry
from notification_channels import NotificationChannels
import web_app
from watch_notifications import bip_chunks, bip_notification_payload


class CameraModuleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.env = patch.dict(os.environ, {'OLLAMA_DEVICE_DB': str(self.path / 'devices.sqlite3'),
                                           'OLLAMA_TELEGRAM_DB': str(self.path / 'bot.sqlite3'),
                                           'OLLAMA_BIP_ADDRESS': '', 'OLLAMA_BIP_KEY_FILE': ''})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.app = web_app.create_app('test-token')
        self.client = self.app.test_client()
        self.auth = {'Authorization': 'Bearer test-token'}
        self.registry = DeviceRegistry()

    def test_camera_crud_and_secret_redaction(self):
        response = self.client.post('/api/cameras', headers=self.auth, json={
            'name': 'Litter boxes', 'host': '192.168.0.155', 'password': 'temporary-test-secret'})
        self.assertEqual(response.status_code, 201)
        camera = response.json
        self.assertTrue(camera['password_saved'])
        self.assertNotIn('password', camera)
        identifier = camera['id']
        edited = self.client.put(f'/api/cameras/{identifier}', headers=self.auth,
                                 json={'name': 'Cats', 'password': ''})
        self.assertEqual(edited.status_code, 200)
        self.assertEqual(self.registry.get('camera', identifier)['password'], 'temporary-test-secret')
        self.assertNotIn('temporary-test-secret', self.client.get('/api/cameras', headers=self.auth).get_data(as_text=True))
        event = self.registry.add_event(identifier, {'message': 'test'}, b'jpeg')
        self.assertEqual(self.client.get(f'/api/cameras/{identifier}/events/{event}/image', headers=self.auth).status_code, 200)
        self.assertEqual(self.client.delete(f'/api/cameras/{identifier}', headers=self.auth, json={}).status_code, 200)
        self.assertEqual(self.registry.events(identifier), [])
        self.assertEqual(self.client.get('/api/cameras').status_code, 401)

    def test_camera_event_thumbnail_and_bulk_deletion(self):
        cameras = [self.client.post('/api/cameras', headers=self.auth, json={
            'name': name, 'host': '192.168.1.100'}).json['id'] for name in ('One', 'Two')]
        source = io.BytesIO()
        Image.new('RGB', (1024, 768), 'teal').save(source, 'JPEG')
        first = self.registry.add_event(cameras[0], {'message': 'first'}, source.getvalue())
        second = self.registry.add_event(cameras[0], {'message': 'second'}, source.getvalue())
        other = self.registry.add_event(cameras[1], {'message': 'other'}, source.getvalue())
        path = f'/api/cameras/{cameras[0]}/events'
        thumbnail = self.client.get(f'{path}/{first}/image?thumbnail=1', headers=self.auth)
        self.assertEqual(thumbnail.status_code, 200)
        image = Image.open(io.BytesIO(base64.b64decode(thumbnail.json['image'].split(',')[1])))
        self.assertEqual(image.size, (256, 192))
        self.assertEqual(self.client.get(f'{path}/{first}/image?thumbnail=1').status_code, 401)
        self.assertEqual(self.client.delete(path, json={'all': True}).status_code, 401)
        self.assertEqual(self.client.delete(path, headers=self.auth, json={'ids': [True]}).status_code, 400)
        result = self.client.delete(path, headers=self.auth, json={'ids': [first, other]})
        self.assertEqual(result.json['deleted'], [first])
        self.assertEqual(self.client.get(f'{path}/{first}/image', headers=self.auth).status_code, 404)
        self.assertEqual([event['id'] for event in self.registry.events(cameras[0])], [second])
        self.assertEqual([event['id'] for event in self.registry.events(cameras[1])], [other])
        self.assertEqual(self.client.delete(path, headers=self.auth, json={'all': True}).json['deleted'], [second])
        self.assertEqual(self.client.delete(f'/api/cameras/{cameras[1]}/events', headers=self.auth,
                                            json={'all': True}).json['deleted'], [other])
        new = self.registry.add_event(cameras[0], {'message': 'new'}, source.getvalue())
        self.assertGreater(new, other)
        self.assertEqual(self.client.delete(path, headers=self.auth, json={'ids': [other]}).json['deleted'], [])
        self.assertEqual([event['id'] for event in self.registry.events(cameras[0])], [new])

    def test_saved_video_access_and_event_deletion(self):
        camera = self.client.post('/api/cameras', headers=self.auth,
                                  json={'name': 'Video', 'host': '192.168.1.100'}).json
        identifier = camera['id']
        clip = b'camera video data'
        event = self.registry.add_event(identifier, {'message': 'Matched', 'notify': True}, b'jpeg', video=clip)
        path = f'/api/cameras/{identifier}/events/{event}/video'
        self.assertTrue(self.registry.events(identifier)[0]['has_video'])
        self.assertEqual(self.client.get(path).status_code, 401)
        response = self.client.get(path, headers=self.auth)
        self.assertEqual(response.mimetype, 'video/mp4')
        self.assertEqual(response.data, clip)
        ranged = self.client.get(path, headers={**self.auth, 'Range': 'bytes=0-5'})
        self.assertEqual(ranged.status_code, 206)
        self.assertEqual(ranged.data, clip[:6])
        self.assertEqual(self.client.delete(f'/api/cameras/{identifier}/events', headers=self.auth,
                                            json={'ids': [event]}).status_code, 200)
        self.assertIsNone(self.registry.event_video(identifier, event))
        self.assertEqual(self.client.get(path, headers=self.auth).status_code, 404)

    def test_motion_video_duration_options_and_recording_limits(self):
        channels = Mock()
        channels.validate.return_value = []
        body = {'name': 'Camera', 'host': '192.168.1.100', 'model': 'vision:test',
                'rules': [{'id': 'motion', 'prompt': 'Observe', 'trigger': 'motion', 'record_video': True}]}
        legacy = validate_camera(body, {}, channels)
        self.assertEqual(legacy['rules'][0]['video_duration'], 15)
        for duration in (5, 15, 60):
            body['rules'][0]['video_duration'] = duration
            saved = validate_camera(body, legacy, channels)
            self.assertEqual(saved['rules'][0]['video_duration'], duration)
            settings = analysis_settings(saved, saved['rules'][0])
            def fake_record(command, **kwargs):
                self.assertEqual(command[command.index('-t') + 1], str(duration))
                self.assertGreaterEqual(kwargs['timeout'], duration + 20)
                self.assertGreater(int(command[command.index('-fs') + 1]), duration * 250_000)
                os.write(kwargs['pass_fds'][0], b'x' * 2048)
            with patch('camera_monitor.camera_stream', return_value='rtsp://test'), \
                    patch('camera_monitor.subprocess.run', side_effect=fake_record):
                self.assertEqual(len(record_motion_video(settings)), 2048)
        for duration in (0, 30, 120, True, '60'):
            body['rules'][0]['video_duration'] = duration
            with self.assertRaises(ValueError):
                validate_camera(body, legacy, channels)

    def test_optional_motion_audio_and_separate_recordings(self):
        channels = Mock()
        channels.validate.return_value = []
        body = {'name': 'Camera', 'host': '192.168.1.100', 'model': 'vision:test', 'enabled': True,
                'rules': [{'id': 'silent', 'prompt': 'Observe', 'record_video': True, 'interval': 5},
                          {'id': 'sound', 'prompt': 'Observe', 'record_video': True, 'record_audio': True, 'interval': 5},
                          {'id': 'periodic', 'prompt': 'Observe', 'trigger': 'periodic',
                           'record_video': True, 'record_audio': True}]}
        settings = validate_camera(body, {}, channels)
        self.assertFalse(settings['rules'][0]['record_audio'])
        self.assertTrue(settings['rules'][1]['record_audio'])
        self.assertFalse(settings['rules'][2]['record_audio'])
        with self.assertRaises(ValueError):
            validate_camera({**body, 'rules': [{**body['rules'][1], 'record_audio': 'true'}]}, {}, channels)
        for audio in (False, True):
            def fake_record(command, **kwargs):
                self.assertEqual('0:a:0?' in command, audio)
                self.assertEqual('-an' in command, not audio)
                if audio:
                    self.assertEqual(command[command.index('-c:a') + 1], 'aac')
                os.write(kwargs['pass_fds'][0], b'x' * 2048)
            with patch('camera_monitor.camera_stream', return_value='rtsp://test'), \
                    patch('camera_monitor.subprocess.run', side_effect=fake_record):
                self.assertEqual(len(record_motion_video({'record_audio': audio})), 2048)
        camera = self.registry.save('camera', settings)
        monitor = CameraMonitor(self.registry, channels,
                                Mock(return_value={'notify': True, 'message': 'matched'}), Mock())
        def jpeg(color, object_rect=None):
            buf = io.BytesIO()
            image = Image.new('RGB', (160, 90), color)
            if object_rect:
                image.paste('white', object_rect)
            image.save(buf, 'JPEG')
            return buf.getvalue()
        channels.send.return_value = []
        with patch('camera_monitor.capture', side_effect=[jpeg('black'), jpeg('black', (30, 20, 45, 70))]), \
                patch('camera_monitor.time.monotonic', return_value=100) as clock, \
                patch('camera_monitor.record_motion_video', side_effect=lambda rule: b'audio' if rule['record_audio'] else b'silent') as record:
            monitor.sample_once()
            self.assertTrue(monitor.process_next())  # Initial periodic event.
            clock.return_value = 110
            monitor.sample_once()
            for _ in range(2):
                self.assertTrue(monitor.process_next())
            self.assertEqual(record.call_count, 2)
        events = {event['rule_id']: event for event in self.registry.events(camera['id'])}
        self.assertEqual(self.registry.event_video(camera['id'], events['silent']['id']), b'silent')
        self.assertEqual(self.registry.event_video(camera['id'], events['sound']['id']), b'audio')
        self.assertFalse(events['silent']['video_audio_requested'])
        self.assertTrue(events['sound']['video_audio_requested'])

    def test_distinct_motion_video_durations_record_separately(self):
        channels = Mock()
        channels.validate.return_value = []
        channels.send.return_value = []
        camera = self.registry.save('camera', validate_camera({
            'name': 'Camera', 'host': '192.168.1.100', 'model': 'vision:test', 'enabled': True,
            'rules': [{'id': f'rule-{duration}', 'prompt': 'Observe', 'record_video': True,
                       'video_duration': duration, 'interval': 5, 'cooldown': 5}
                      for duration in (5, 15, 60)]}, {}, channels))
        monitor = CameraMonitor(self.registry, channels,
                                Mock(return_value={'notify': True, 'message': 'matched'}), Mock())
        def jpeg(color, object_rect=None):
            buf = io.BytesIO()
            image = Image.new('RGB', (160, 90), color)
            if object_rect:
                image.paste('white', object_rect)
            image.save(buf, 'JPEG')
            return buf.getvalue()
        with patch('camera_monitor.capture', side_effect=[jpeg('black'), jpeg('black', (30, 20, 45, 70))]), \
                patch('camera_monitor.time.monotonic', return_value=100) as clock, \
                patch('camera_monitor.record_motion_video', side_effect=lambda settings: str(settings['video_duration']).encode()):
            monitor.sample_once()
            clock.return_value = 110
            monitor.sample_once()
            for _ in range(3):
                self.assertTrue(monitor.process_next())
        for event in self.registry.events(camera['id']):
            self.assertEqual(self.registry.event_video(camera['id'], event['id']), str(event['video_duration']).encode())

    def test_motion_recordings_shared_and_retained_only_when_matched(self):
        channels = Mock()
        channels.validate.return_value = []
        settings = validate_camera({'name': 'Camera', 'host': '192.168.1.100', 'model': 'vision:test', 'enabled': True,
            'rules': [
                {'id': 'first', 'prompt': 'Find person', 'trigger': 'motion', 'record_video': True},
                {'id': 'second', 'prompt': 'Find cat', 'trigger': 'motion', 'record_video': True},
                {'id': 'periodic', 'prompt': 'Describe', 'trigger': 'periodic', 'record_video': True}]}, {}, channels)
        camera = self.registry.save('camera', settings)
        self.assertFalse(camera['rules'][2]['record_video'])
        ready = threading.Event()
        finish = threading.Event()
        def record(_camera):
            ready.set()
            if not finish.wait(3):
                raise RuntimeError('test clip not released')
            return b'mp4'
        def analyze(settings, *_):
            self.assertTrue(ready.is_set())
            finish.set()
            return {'notify': settings['rule_id'] == 'second', 'message': 'description'}
        channels.send.return_value = []
        monitor = CameraMonitor(self.registry, channels, analyze, Mock())
        clip = Future()
        with patch('camera_monitor.record_motion_video', side_effect=record) as recorder:
            for rule in camera['rules'][:2]:
                self.assertTrue(monitor.enqueue_frame((camera['id'], rule['id'], False),
                                analysis_settings(camera, rule), b'jpeg', ['Door'], 1, clip))
            self.assertTrue(ready.wait(2))
            self.assertTrue(monitor.status(camera['id'])['recording'])
            self.assertTrue(monitor.process_next())
            self.assertTrue(monitor.process_next())
            recorder.assert_called_once()
        events = {event['rule_id']: event for event in self.registry.events(camera['id'])}
        self.assertFalse(events['first']['has_video'])
        self.assertTrue(events['second']['has_video'])
        self.assertEqual(self.registry.event_video(camera['id'], events['second']['id']), b'mp4')
        channels.send.assert_called_once()
        self.assertEqual(channels.send.call_args.kwargs['video'], b'mp4')

    def test_recording_failure_preserves_matched_photo_notification(self):
        channels = Mock()
        channels.validate.return_value = []
        channels.send.return_value = []
        settings = validate_camera({'name': 'Camera', 'host': '192.168.1.100', 'model': 'vision:test',
            'enabled': True, 'rules': [{'id': 'motion', 'prompt': 'Find cat', 'record_video': True}]}, {}, channels)
        camera = self.registry.save('camera', settings)
        monitor = CameraMonitor(self.registry, channels, Mock(return_value={'notify': True, 'message': 'cat'}), Mock())
        with patch('camera_monitor.record_motion_video', side_effect=RuntimeError('camera offline')):
            monitor.enqueue_frame((camera['id'], 'motion', False), analysis_settings(camera, camera['rules'][0]),
                                  b'jpeg', [], 1)
            self.assertTrue(monitor.process_next())
        event = self.registry.events(camera['id'])[0]
        self.assertTrue(event['notify'])
        self.assertFalse(event['has_video'])
        self.assertIn('Could not record', event['video_error'])
        channels.send.assert_called_once()
        self.assertNotIn('video', channels.send.call_args.kwargs)

    def test_camera_monitor_toggle_preserves_configuration(self):
        with patch.object(web_app.main, 'get_model_capabilities', return_value={'vision'}):
            camera = self.client.post('/api/cameras', headers=self.auth, json={
                'name': 'Toggle', 'host': '192.168.1.100', 'model': 'vision:test', 'prompt': 'Observe'}).json
            path = '/api/cameras/' + camera['id']
            self.assertFalse(camera['enabled'])
            enabled = self.client.put(path, headers=self.auth, json={'enabled': True})
            self.assertEqual(enabled.status_code, 200)
            self.assertTrue(enabled.json['enabled'])
            edited = self.client.put(path, headers=self.auth, json={'name': 'Renamed'}).json
            self.assertTrue(edited['enabled'])
            disabled = self.client.put(path, headers=self.auth, json={'enabled': False})
            self.assertFalse(disabled.json['enabled'])
            self.assertEqual(disabled.json['rules'], camera['rules'])

    def test_recipient_only_update_preserves_camera_and_device_settings(self):
        watch = self.registry.save('watch', dict(name='Bip', key_path='private.key', completion_alerts=True))
        pager = self.registry.save('pager', dict(name='Desk', ric=123456, enabled=True,
                                                 completion_alerts=True, completion_mode='reply'))
        radio = {'channel': 'pager', 'recipient': pager['id']}
        targets = [radio, {'channel': 'watch', 'recipient': watch['id']},
                   {'channel': 'telegram', 'recipient': 23}, {'channel': 'telegram', 'recipient': 24}]
        with patch.object(web_app.main, 'get_model_capabilities', return_value={'vision'}):
            camera = self.client.post('/api/cameras', headers=self.auth, json={
                'name': 'Door', 'host': '192.168.0.155', 'type': 'rtsp', 'stream_path': '/private',
                'password': 'test-secret', 'enabled': True, 'model': 'vision', 'motion_sensitivity': 3,
                'zones': [{'name': 'Entry', 'rect': [1, 2, 30, 40]}],
                'rules': [{'name': 'Arrival', 'prompt': 'Observe', 'cooldown': 345, 'record_video': True,
                           'notification_mode': 'conditions', 'conditions': [{'operator': 'present', 'prompt': 'Person'}]},
                          {'name': 'Other', 'prompt': 'Check', 'enabled': False}]}).json
        other = self.client.post('/api/cameras', headers=self.auth, json={
            'name': 'Yard', 'host': '192.168.0.156'}).json
        identifier = camera['id']
        path = '/api/cameras/' + identifier
        previous = self.registry.get('camera', identifier)
        remote = {'environ_overrides': {'REMOTE_ADDR': '192.168.0.100'}}
        bot = self.app.extensions['telegram_bot']
        with patch.object(bot, 'notification_targets', return_value=({'enabled': True}, [{'id': 23}, {'id': 24}])):
            self.assertEqual(self.client.put(path, json={'destinations': targets}).status_code, 401)
            self.assertEqual(self.client.put(path, headers=self.auth, json={'destinations': targets},
                                             **remote).status_code, 403)
            response = self.client.put(path, headers=self.auth, json={'destinations': targets})
            self.assertEqual(response.status_code, 200)
            self.assertNotIn('password', response.json)
            self.assertEqual(self.registry.get('camera', identifier), {**previous, 'destinations': targets})
            self.assertEqual(self.registry.get('camera', other['id'])['destinations'], [])
            self.assertEqual(self.registry.get('watch', watch['id']), watch)
            self.assertEqual(self.registry.get('pager', pager['id']), pager)
            self.assertEqual(self.client.put(path, headers=self.auth, json={'destinations': []},
                                             **remote).status_code, 403)
            self.assertEqual(self.client.put(path, headers=self.auth, json={'destinations': targets[:-1]},
                                             **remote).status_code, 200)
            saved = self.client.put(path, headers=self.auth, json={'rules': camera['rules']})
            self.assertEqual(saved.json['destinations'], targets[:-1])
            self.assertEqual(self.client.put(path, headers=self.auth, json={
                'destinations': [{'channel': 'telegram', 'recipient': 99}]}).status_code, 400)
            self.assertEqual(self.registry.get('camera', identifier)['destinations'], targets[:-1])

    def test_device_management_uses_web_access_policy_on_lan(self):
        with patch.dict(os.environ, {'OLLAMA_WEB_TOKEN': ''}):
            client = web_app.create_app().test_client()
        lan = {'base_url': 'http://192.168.0.232:8080',
               'environ_overrides': {'REMOTE_ADDR': '192.168.0.100'}}
        self.assertEqual(client.get('/api/cameras', **lan).status_code, 200)
        self.assertEqual(client.get('/api/watches', **lan).status_code, 200)
        response = client.post('/api/cameras', json={'name': 'Phone camera', 'host': '192.168.0.155'}, **lan)
        self.assertEqual(response.status_code, 201)
        self.assertEqual(client.delete('/api/cameras/' + response.json['id'], **lan).status_code, 400)
        self.assertEqual(client.delete('/api/cameras/' + response.json['id'], json={}, **lan).status_code, 200)
        self.assertEqual(self.client.get('/api/cameras', **lan).status_code, 401)

    def test_saved_prompts_are_independent_of_camera_settings(self):
        path = '/api/camera-prompts'
        self.assertEqual(self.client.get(path).status_code, 401)
        self.assertEqual(self.client.post(path, headers=self.auth, json={'name': 'Empty', 'prompt': ' '}).status_code, 400)
        response = self.client.post(path, headers=self.auth, json={'name': 'Cat visits', 'prompt': 'Observe litter boxes.'})
        self.assertEqual(response.status_code, 201)
        saved = response.json
        self.assertEqual(self.client.get(path, headers=self.auth).json['prompts'], [saved])
        camera = self.client.post('/api/cameras', headers=self.auth, json={
            'name': 'Camera', 'host': '192.168.1.100', 'prompt': saved['prompt']}).json
        edited = self.client.put(path + '/' + saved['id'], headers=self.auth,
                                 json={'name': 'Cats', 'prompt': 'Look for cat visits.'})
        self.assertEqual(edited.status_code, 200)
        self.assertEqual(edited.json['prompt'], 'Look for cat visits.')
        self.assertEqual(self.registry.get('camera', camera['id'])['prompt'], 'Observe litter boxes.')
        self.assertEqual(self.client.delete(path + '/' + saved['id'], headers=self.auth, json={}).status_code, 200)
        self.assertEqual(self.client.get(path, headers=self.auth).json['prompts'], [])
        self.assertEqual(self.registry.get('camera', camera['id'])['prompt'], 'Observe litter boxes.')
        self.assertEqual(self.client.put(path + '/' + saved['id'], headers=self.auth, json={'name': 'Gone'}).status_code, 404)

    def test_camera_rules_keep_legacy_settings_and_allow_independent_tests(self):
        with patch.object(web_app.main, 'get_model_capabilities', return_value={'vision'}):
            camera = self.client.post('/api/cameras', headers=self.auth, json={
                'name': 'Camera', 'host': '192.168.1.100', 'model': 'vision:test',
                'prompt': 'First prompt', 'interval': 30}).json
            self.assertEqual(camera['rules'][0]['prompt'], 'First prompt')
            self.assertEqual(camera['rules'][0]['interval'], 30)
            self.assertEqual(camera['rules'][0]['output_tokens'], 256)
            rules = [camera['rules'][0], {'id': 'periodic', 'name': 'Periodic', 'prompt': 'Second prompt',
                                        'trigger': 'periodic', 'interval': 60, 'cooldown': 5, 'enabled': True, 'output_tokens': 1024}]
            path = '/api/cameras/' + camera['id']
            response = self.client.put(path, headers=self.auth, json={'rules': rules, 'enabled': True})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(len(response.json['rules']), 2)
            self.assertEqual([rule['output_tokens'] for rule in response.json['rules']], [256, 1024])
            self.assertEqual(self.client.put(path, headers=self.auth, json={'rules': [{**rules[0], 'output_tokens': 0}]}).status_code, 400)
            self.assertEqual(self.client.put(path, headers=self.auth, json={'rules': [rules[0], rules[0]]}).status_code, 400)
            for rule in rules:
                self.assertEqual(self.client.post(path + '/analyze', headers=self.auth,
                    json={'rule_id': rule['id']}).status_code, 202)
            self.assertEqual(self.client.post(path + '/analyze', headers=self.auth,
                json={'rule_id': 'periodic'}).status_code, 409)
            self.assertEqual(self.client.get(path + '/events', headers=self.auth).json['queued'], 2)

    def test_coincident_motion_and_periodic_rules_share_capture_and_queue_in_order(self):
        channels = Mock()
        channels.validate.return_value = []
        settings = validate_camera({'name': 'Camera', 'host': '192.168.1.100', 'model': 'vision:test',
            'enabled': True, 'rules': [
                {'id': 'periodic', 'name': 'Periodic', 'prompt': 'Periodic prompt', 'trigger': 'periodic', 'interval': 5, 'cooldown': 5},
                {'id': 'motion', 'name': 'Motion', 'prompt': 'Motion prompt', 'trigger': 'motion', 'interval': 5, 'cooldown': 5, 'output_tokens': 1024}]}, {}, channels)
        camera = self.registry.save('camera', settings)
        analyze = Mock(return_value={'notify': False, 'message': 'Observed scene'})
        monitor = CameraMonitor(self.registry, channels, analyze, Mock())
        def jpeg(color, object_rect=None):
            buf = io.BytesIO(); image = Image.new('RGB', (160, 90), color)
            if object_rect:
                image.paste('white', object_rect)
            image.save(buf, 'JPEG'); return buf.getvalue()
        with patch('camera_monitor.capture', side_effect=[jpeg('black'), jpeg('black', (30, 20, 45, 70))]) as capture, \
                patch('camera_monitor.time.monotonic', return_value=100) as clock:
            monitor.sample_once()
            self.assertEqual(monitor.status(camera['id'])['queued'], 1)
            self.assertTrue(monitor.process_next())
            clock.return_value = 110
            monitor.sample_once()
            self.assertEqual(capture.call_count, 2)
            self.assertEqual(monitor.status(camera['id'])['queued'], 2)
            analyze.side_effect = CameraBusy('Ollama is busy')
            self.assertFalse(monitor.process_next())
            self.assertEqual(monitor.status(camera['id'])['active_rule'], 'periodic')
            analyze.side_effect = None
            self.assertTrue(monitor.process_next())
            self.assertTrue(monitor.process_next())
        calls = analyze.call_args_list
        self.assertEqual([call.args[0]['rule_id'] for call in calls], ['periodic', 'periodic', 'periodic', 'motion'])
        self.assertEqual(calls[-2].args[1], calls[-1].args[1])
        self.assertEqual([call.args[0]['output_tokens'] for call in calls[-2:]], [256, 1024])
        events = self.registry.events(camera['id'])
        self.assertEqual([event['rule_id'] for event in events], ['motion', 'periodic', 'periodic'])
        self.assertEqual(monitor.status(camera['id'])['queued'], 0)

    def test_validation_and_notifications(self):
        channels = NotificationChannels(self.registry, Mock(notification_targets=lambda: ({'enabled': True}, [{'id': 23}])))
        with self.assertRaises(ValueError):
            validate_camera({'name': 'bad', 'host': '127.0.0.1'}, {}, channels)
        with self.assertRaises(ValueError):
            channels.validate([{'channel': 'telegram', 'recipient': 24}])
        self.assertEqual(channels.validate([{'channel': 'telegram', 'recipient': 23}]),
                         [{'channel': 'telegram', 'recipient': 23}])
        with self.assertRaises(RuntimeError):
            checked_stream({'host': '192.168.0.155'}, 'rtsp://192.168.0.156/live')

    def test_public_telegram_bot_sends_only_to_selected_camera_recipient(self):
        settings = {'token': 'test-token', 'enabled': True, 'allow_all': True, 'allowed_users': []}
        contacts = [{'id': 23, 'name': 'First'}, {'id': 24, 'name': 'Second'}]
        bot = Mock(notification_targets=lambda: (settings, contacts))
        channels = NotificationChannels(self.registry, bot)
        self.assertEqual(channels.targets()['telegram'], [23, 24])
        selected = channels.validate([{'channel': 'telegram', 'recipient': 23}])
        with self.assertRaises(ValueError):
            channels.validate([{'channel': 'telegram', 'recipient': 25}])
        with patch('notification_channels.telegram_http') as http:
            response = http.return_value.post.return_value
            response.ok = True
            response.json.return_value = {'ok': True}
            self.assertEqual(channels.send([], 'camera', b'jpeg'), [])
            http.assert_not_called()
            self.assertEqual(channels.send(selected, 'camera', b'jpeg')[0]['status'], 'sent')
            http.return_value.post.assert_called_once()
            self.assertEqual(http.return_value.post.call_args.kwargs['data']['chat_id'], 23)
            contacts.pop(0)
            self.assertEqual(channels.send(selected, 'camera', b'jpeg')[0]['status'], 'failed or unavailable')
            http.return_value.post.assert_called_once()

    def test_telegram_photo_video_album_targets_selected_recipient(self):
        settings = {'token': 'test-token', 'enabled': True}
        bot = Mock(notification_targets=lambda: (settings, [{'id': 23}, {'id': 24}]))
        channels = NotificationChannels(self.registry, bot)
        with patch('notification_channels.telegram_http') as http, \
                patch('notification_channels.telegram_call') as call:
            response = http.return_value.post.return_value
            response.ok = True
            response.json.return_value = {'ok': True}
            result = channels.send([{'channel': 'telegram', 'recipient': 23}], 'A cat', b'jpeg', video=b'mp4')
            self.assertEqual(result[0]['status'], 'sent')
            http.return_value.post.assert_called_once()
            args, kwargs = http.return_value.post.call_args
            self.assertTrue(args[0].endswith('/sendMediaGroup'))
            self.assertEqual(kwargs['data']['chat_id'], 23)
            media = json.loads(kwargs['data']['media'])
            self.assertEqual([item['type'] for item in media], ['photo', 'video'])
            self.assertEqual(media[0]['caption'], 'A cat')
            self.assertEqual(kwargs['files']['video'][1], b'mp4')
            call.assert_not_called()

    def test_motion_zones(self):
        def sample(changed):
            image = Image.new('RGB', (160, 90), 'black')
            if changed:
                image.paste('white', (0, 0, 80, 90))
            buffer = io.BytesIO()
            image.save(buffer, format='JPEG')
            return motion_image(buffer.getvalue())
        zones = [{'name': 'Left', 'rect': [0, 0, 50, 100]}, {'name': 'Right', 'rect': [50, 0, 100, 100]}]
        self.assertEqual(motion_zones(sample(False), sample(True), zones), ['Left'])

    def test_motion_zones_suppress_broad_light_change_and_keep_local_object(self):
        before = Image.new('L', (160, 90))
        before.putdata([70 if (x // 8 + y // 8) % 2 else 100
                        for y in range(90) for x in range(160)])
        lit = Image.eval(before, lambda pixel: pixel + 30)
        zones = [{'name': 'Left', 'rect': [0, 0, 50, 100]},
                 {'name': 'Right', 'rect': [50, 0, 100, 100]}]
        self.assertEqual(motion_zones(before, lit, zones), [])
        gradient = Image.new('L', before.size)
        gradient.putdata([min(255, pixel + (index % 160) // 10)
                          for index, pixel in enumerate(before.get_flattened_data())])
        self.assertEqual(motion_zones(before, gradient, zones, sensitivity=10), [])

        with_object = lit.copy()
        with_object.paste(220, (30, 20, 45, 70))
        self.assertEqual(motion_zones(before, with_object, zones), ['Left'])

    def test_bip_text_notification_frames(self):
        message = 'Камера: человек'
        payload = bip_notification_payload(message)
        self.assertEqual(payload, b'\xfa\x01\x0bOllama\x00' + message.encode('utf-8') + b'\x00Ollama\x00')
        chunks = list(bip_chunks(payload, kind=0))
        self.assertEqual([chunk[1] for chunk in chunks], [0, 0x40, 0x80])
        self.assertEqual(b''.join(chunk[3:] for chunk in chunks), payload)
        self.assertEqual(list(bip_chunks(b'weather', kind=1)), [b'\x00\xc1\x00weather'])
        long_payload = bip_notification_payload('я' * 120)
        self.assertLessEqual(len(long_payload), 230)
        self.assertTrue(long_payload[10:-8].decode('utf-8').startswith('я'))

    def test_watch_default_and_migration(self):
        key = self.path / 'pair.key'
        key.write_bytes(b'0' * 16)
        with patch.dict(os.environ, {'OLLAMA_BIP_ADDRESS': 'AA:BB:CC:DD:EE:FF', 'OLLAMA_BIP_KEY_FILE': str(key)}):
            watches = self.registry.list('watch')
            self.assertEqual(len(watches), 1)
            self.assertTrue(watches[0]['default'])
            new = self.client.post('/api/watches', headers=self.auth, json={
                'name': 'Another', 'address': 'AA:BB:CC:DD:EE:00', 'key_path': str(key), 'default': True})
            self.assertEqual(new.status_code, 201)
            self.assertNotIn('key_path', new.json)
            self.assertFalse(self.registry.get('watch', watches[0]['id'])['default'])
            self.registry.delete('watch', watches[0]['id'])
            self.registry.delete('watch', new.json['id'])
            self.assertEqual(self.registry.list('watch'), [])

    def test_inference_reservation(self):
        camera = {'model': 'test', 'prompt': 'detect a cat'}
        with patch.object(web_app, '_TELEGRAM_ACTIVE', True):
            with self.assertRaises(web_app.CameraBusy):
                web_app.analyze_camera(camera, b'jpeg', [])
        with patch.object(web_app.main, 'get_model_capabilities', return_value={'vision'}), \
                patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
                patch.object(web_app, 'normalize_image', return_value={'data':'encoded'}), \
                patch.object(web_app.main, '_ollama_chat_once', return_value={
                    'done': True, 'message': {'content': '{"notify": true, "message":"cat"}'}}):
            self.assertEqual(web_app.analyze_camera(camera, b'jpeg', []), {'notify': True, 'message': 'cat'})
        self.assertFalse(web_app._CAMERA_ACTIVE)

    def test_notification_conditions_validation_and_legacy_rules(self):
        with patch.object(web_app.main, 'get_model_capabilities', return_value={'vision'}):
            camera = self.client.post('/api/cameras', headers=self.auth, json={
                'name': 'Conditions', 'host': '192.168.1.100', 'model': 'vision:test', 'prompt': 'Describe scene'}).json
            self.assertEqual(camera['rules'][0]['notification_mode'], 'prompt')
            rule = {**camera['rules'][0], 'notification_mode': 'conditions', 'condition_join': 'any',
                    'conditions': [{'operator': 'present', 'prompt': 'a person'},
                                   {'operator': 'absent', 'prompt': 'a car'}]}
            path = '/api/cameras/' + camera['id']
            saved = self.client.put(path, headers=self.auth, json={'rules': [rule], 'enabled': True})
            self.assertEqual(saved.status_code, 200)
            self.assertEqual(saved.json['rules'][0]['conditions'], rule['conditions'])
            for bad in ([], [{'operator': 'invalid', 'prompt': 'person'}], [{'operator': 'present', 'prompt': ' '}]):
                self.assertEqual(self.client.put(path, headers=self.auth,
                    json={'rules': [{**rule, 'conditions': bad}]}).status_code, 400)
            old_client = {k: v for k, v in rule.items() if k not in ('notification_mode', 'condition_join', 'conditions')}
            saved = self.client.put(path, headers=self.auth, json={'rules': [old_client]})
            self.assertEqual(saved.json['rules'][0]['conditions'], rule['conditions'])

    def test_structured_conditions_and_or_absence_unknown_and_change(self):
        camera = {'conditions': [{'operator': 'present', 'prompt': 'a person'},
                                 {'operator': 'absent', 'prompt': 'a dog'},
                                 {'operator': 'changed', 'prompt': 'door position'}],
                  'condition_join': 'all'}
        states = {'condition_1': {'state': 'PRESENT', 'observation': 'Person visible at the door.'},
                  'condition_2': {'state': 'ABSENT', 'observation': 'No dog visible.'},
                  'condition_3': {'state': 'UNCHANGED', 'observation': 'The door is open.'}}
        result = web_app.evaluate_camera_conditions(camera, states, 'A person at the door.')
        self.assertFalse(result['notify'])
        self.assertEqual([item['state'] for item in result['condition_results']],
                         ['PRESENT', 'ABSENT', 'UNCHANGED'])
        self.assertTrue(web_app.evaluate_camera_conditions({**camera, 'condition_join': 'any'}, states,
                                                           'A person at the door.')['notify'])
        states['condition_3']['state'] = 'CHANGED'
        self.assertTrue(web_app.evaluate_camera_conditions(camera, states, 'A person at the door.')['notify'])
        states['condition_2']['state'] = 'UNKNOWN'
        result = web_app.evaluate_camera_conditions(camera, states, 'A person at the door.')
        self.assertFalse(result['notify'])
        self.assertFalse(result['condition_results'][1]['matched'])

    def test_change_condition_uses_previous_monitoring_event_not_test(self):
        channels = Mock()
        channels.validate.return_value = []
        conditions = [{'operator': 'changed', 'prompt': 'Door position'}]
        camera = self.registry.save('camera', validate_camera({
            'name': 'Door', 'host': '192.168.1.100', 'model': 'vision:test', 'enabled': True,
            'rules': [{'id': 'door', 'prompt': 'Describe the entrance', 'notification_mode': 'conditions',
                       'conditions': conditions}]}, {}, channels))
        self.registry.add_event(camera['id'], {'rule_id': 'door', 'test': False,
            'notification_conditions': conditions, 'condition_results': [{'observation': 'Open'}]})
        self.registry.add_event(camera['id'], {'rule_id': 'door', 'test': True,
            'notification_conditions': conditions, 'condition_results': [{'observation': 'Closed'}]})
        analyze = Mock(return_value={'notify': False, 'message': 'Door state'})
        monitor = CameraMonitor(self.registry, channels, analyze, Mock())
        settings = analysis_settings(camera, camera['rules'][0])
        monitor.enqueue_frame((camera['id'], 'door', False), settings, b'jpeg', [], 1)
        self.assertTrue(monitor.process_next())
        self.assertEqual(analyze.call_args.args[0]['previous_condition_results'], [{'observation': 'Open'}])
        self.assertNotIn('previous_condition_results', settings)

    def test_structured_camera_analysis_and_always_policy(self):
        camera = {'model': 'test', 'prompt': 'Describe clothing', 'notification_mode': 'conditions',
                  'conditions': [{'operator': 'present', 'prompt': 'a person'}], 'condition_join': 'all'}
        vision = {'done': True, 'message': {'content':
            '{"message":"Grey hoodie.","condition_results":{"condition_1":'
            '{"state":"PRESENT","observation":"A person is visible."}}}'}}
        with patch.object(web_app.main, 'get_model_capabilities', return_value={'vision'}), \
                patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
                patch.object(web_app, 'normalize_image', return_value={'data': 'encoded'}), \
                patch.object(web_app.main, '_ollama_chat_once', return_value=vision) as run, \
                patch.object(web_app.requests, 'post') as check:
            result = web_app.analyze_camera(camera, b'jpeg', [])
            self.assertTrue(result['notify'])
            self.assertEqual(result['message'], 'Grey hoodie.')
            self.assertEqual(result['condition_results'][0]['observation'], 'A person is visible.')
            self.assertNotIn('notify', run.call_args.args[1]['format']['properties'])
            self.assertIn('condition_results', run.call_args.args[1]['format']['properties'])
            self.assertEqual(check.call_count, 0)
            run.return_value = {'done': True, 'message': {'content': '{"message":"Empty room."}'}}
            result = web_app.analyze_camera({**camera, 'notification_mode': 'always'}, b'jpeg', [])
            self.assertTrue(result['notify'])
            self.assertEqual(check.call_count, 0)

    def test_camera_notification_decision_checked_against_description(self):
        camera = {'model': 'test', 'prompt': 'Notify if a person or dog is visible.'}
        response = {'done': True, 'message': {'content':
                    '{"notify":false,"message":"A person is sitting at a desk. No dog is visible."}'}}
        with patch.object(web_app.main, 'get_model_capabilities', return_value={'vision'}), \
                patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
                patch.object(web_app, 'normalize_image', return_value={'data': 'encoded'}), \
                patch.object(web_app.main, '_ollama_chat_once', return_value=response), \
                patch.object(web_app, 'confirm_camera_match', return_value=True) as check:
            result = web_app.analyze_camera(camera, b'jpeg', [])
            self.assertTrue(result['notify'])
            self.assertIn('person is sitting', check.call_args.args[2])
            self.assertEqual(check.call_args.args[1], camera['prompt'])

    def test_empty_camera_description_is_retried(self):
        camera = {'model': 'test', 'prompt': 'detect a cat', 'output_tokens': 1024}
        empty = {'done': True, 'message': {'content': '{"notify":false,"message":"  "}'}}
        fallback = {'done': True, 'message': {'content': 'NO\nTwo litter boxes are visible, with no cat.'}}
        with patch.object(web_app.main, 'get_model_capabilities', return_value={'vision'}), \
                patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
                patch.object(web_app, 'normalize_image', return_value={'data': 'encoded'}), \
                patch.object(web_app, 'confirm_camera_match', return_value=False), \
                patch.object(web_app.main, '_ollama_chat_once', side_effect=[empty, fallback]) as run:
            self.assertEqual(web_app.analyze_camera(camera, b'jpeg', []),
                             {'notify': False, 'message': 'Two litter boxes are visible, with no cat.'})
            self.assertEqual(run.call_count, 2)
            self.assertNotIn('format', run.call_args.args[1])
            for call in run.call_args_list:
                payload = call.args[1]
                self.assertEqual(payload['options']['num_predict'], 1024)
                self.assertIn('1024 tokens', payload['messages'][0]['content'])
        with patch.object(web_app.main, 'get_model_capabilities', return_value={'vision'}), \
                patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
                patch.object(web_app, 'normalize_image', return_value={'data': 'encoded'}), \
                patch.object(web_app.main, '_ollama_chat_once', return_value=empty):
            with self.assertRaisesRegex(RuntimeError, 'valid camera analysis'):
                web_app.analyze_camera(camera, b'jpeg', [])
        self.assertFalse(web_app._CAMERA_ACTIVE)
