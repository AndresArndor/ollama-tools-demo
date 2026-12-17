import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from camera_monitor import checked_stream, motion_image, motion_zones, validate_camera
from device_registry import DeviceRegistry
from notification_channels import NotificationChannels
import web_app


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

    def test_validation_and_notifications(self):
        channels = NotificationChannels(self.registry, Mock(settings=lambda: {'allowed_users': [23], 'enabled': True}))
        with self.assertRaises(ValueError):
            validate_camera({'name': 'bad', 'host': '127.0.0.1'}, {}, channels)
        with self.assertRaises(ValueError):
            channels.validate([{'channel': 'telegram', 'recipient': 24}])
        self.assertEqual(channels.validate([{'channel': 'telegram', 'recipient': 23}]),
                         [{'channel': 'telegram', 'recipient': 23}])
        with self.assertRaises(RuntimeError):
            checked_stream({'host': '192.168.0.155'}, 'rtsp://192.168.0.156/live')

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
