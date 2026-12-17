import base64
import io
import json
import socket
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

import chat_store
import image_inputs as images
import main
from response_context import estimated_input_tokens, budget_payload
import test_web


def png(size=(64, 32), color='blue'):
    buffer = io.BytesIO()
    Image.new('RGB', size, color).save(buffer, format='PNG')
    return buffer.getvalue()


def raw_image():
    return {'name': 'sample.png', 'data': base64.b64encode(png()).decode()}


class ImageValidationTests(unittest.TestCase):
    def test_normalizes_and_resizes_with_thumbnail(self):
        result = images.normalize_image(png((2000, 1000)), 'large.png')
        self.assertEqual((result['width'], result['height']), (1536, 768))
        self.assertEqual(result['mime_type'], 'image/jpeg')
        self.assertTrue(result['thumbnail'].startswith('data:image/jpeg;base64,'))
        with Image.open(io.BytesIO(base64.b64decode(result['data']))) as image:
            self.assertEqual(image.format, 'JPEG')

    def test_rejects_invalid_empty_and_truncated_files(self):
        for data in (b'', b'<svg>unsafe</svg>', b'<html>not an image</html>', png()[:30]):
            with self.subTest(data=data[:10]), self.assertRaises(images.ImageInputError):
                images.normalize_image(data)
        for value in ('%%%invalid', 'data:image/png;not-base64,abc', None):
            with self.assertRaises(images.ImageInputError):
                images.decode_image(value)

    def test_enforces_byte_pixel_and_image_count_limits(self):
        with patch.object(images, 'MAX_IMAGE_BYTES', 10):
            with self.assertRaisesRegex(images.ImageInputError, '32 MiB'):
                images.normalize_image(png())
        with patch.object(images, 'MAX_IMAGE_PIXELS', 10):
            with self.assertRaisesRegex(images.ImageInputError, 'megapixel'):
                images.normalize_image(png())
        with self.assertRaisesRegex(images.ImageInputError, 'four'):
            images.prepare_attachments([raw_image()] * 5)

    def test_audio_validation_and_exact_retry(self):
        output = io.BytesIO()
        with wave.open(output, 'wb') as audio:
            audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            audio.writeframes(b'\0' * 32000)
        uploaded = images.prepare_attachment({'data': base64.b64encode(output.getvalue()).decode(),
                                              'name': 'clip.wav'})
        self.assertEqual(uploaded['mime_type'], 'audio/wav')
        self.assertEqual(uploaded['duration_seconds'], 1)
        self.assertEqual(images.attachment_capability(uploaded['data']), 'audio')
        turn = {'attachments': images.image_metadata([uploaded]),
                'messages': [{'role': 'user', 'images': [uploaded['data']]}]}
        self.assertEqual(images.saved_attachments(turn), [uploaded])
        with self.assertRaisesRegex(images.ImageInputError, 'incomplete'):
            images.prepare_audio(output.getvalue()[:-2], 'truncated.wav')
        with self.assertRaisesRegex(main.OllamaError, 'does not support audio'):
            main.run('Transcribe', 'vision-only', images=[uploaded],
                     model_capabilities={'vision'}, console_output=False)

    def test_animated_webp_is_rejected(self):
        output = io.BytesIO()
        Image.new('RGB', (10, 10), 'red').save(output, format='WEBP', save_all=True,
                                              append_images=[Image.new('RGB', (10, 10), 'blue')], duration=100)
        with self.assertRaisesRegex(images.ImageInputError, 'Animated'):
            images.normalize_image(output.getvalue())

    def test_image_budget_depends_on_dimensions_not_encoded_bytes(self):
        data = png((512, 512))
        jpeg = io.BytesIO()
        Image.open(io.BytesIO(data)).save(jpeg, format='JPEG')
        a, b = (base64.b64encode(value).decode() for value in (data, jpeg.getvalue()))
        self.assertNotEqual(len(a), len(b))
        self.assertEqual(estimated_input_tokens({'messages': [{'images': [a]}]}),
                         estimated_input_tokens({'messages': [{'images': [b]}]}))

    def test_budget_never_silently_drops_an_image_to_fit(self):
        attachment = images.prepare_attachment(raw_image())
        payload = {'messages': [{'role': 'user', 'content': 'Describe', 'images': [attachment['data']]}],
                   'options': {'num_ctx': 1024, 'num_predict': 512}}
        with self.assertRaisesRegex(ValueError, 'context budget'):
            budget_payload(payload)
        self.assertEqual(payload['messages'][0]['images'], [attachment['data']])

    def test_recent_images_survive_history_character_budget(self):
        attachment = images.prepare_attachment(raw_image())
        chat = {'turns': [{'success': True, 'messages': [
            {'role': 'user', 'content': 'Look here', 'images': [attachment['data']]},
            {'role': 'assistant', 'content': 'A blue rectangle'}]}]}
        with patch.object(chat_store, 'MAX_CHAT_CONTEXT_CHARS', 100):
            prior, turns = chat_store.context_messages(chat)
        self.assertEqual(turns, 1)
        self.assertEqual(prior[0]['images'], [attachment['data']])


class DownloadTests(unittest.TestCase):
    def public_dns(self, host, port, **kwargs):
        ip = '127.0.0.1' if host in ('localhost', '127.0.0.1') else '93.184.216.34'
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', (ip, port))]

    def connection(self, *, status=200, kind='image/png', length=None, data=None, location=None):
        connection = Mock()
        response = connection.getresponse.return_value
        response.status = status
        headers = {'Content-Type': kind, 'Content-Length': length, 'Location': location}
        response.getheader.side_effect = lambda key, default=None: headers.get(key, default)
        response.read1.side_effect = [png() if data is None else data, b'']
        return connection

    def test_public_download_connects_to_checked_ip_without_resolving_again(self):
        connection = self.connection()
        with patch.object(images.socket, 'getaddrinfo', side_effect=self.public_dns) as dns, \
             patch.object(images.socket, 'create_connection') as connect, \
             patch.object(images.http.client, 'HTTPConnection', return_value=connection):
            result = images.download_image('http://example.org/image.png')
        self.assertEqual(dns.call_count, 1)
        self.assertEqual(connect.call_args.args[0], ('93.184.216.34', 80))
        self.assertEqual(result['source_url'], 'http://example.org/image.png')
        connection.close.assert_called_once()

    def test_private_addresses_credentials_and_non_http_urls_are_rejected(self):
        for url in ('http://localhost/a.png', 'http://127.0.0.1/a.png',
                    'file:///etc/passwd', 'https://user:password@example.org/image.png'):
            with self.subTest(url=url), patch.object(images.socket, 'getaddrinfo', side_effect=self.public_dns), \
                 self.assertRaises(images.ImageInputError):
                images.public_image_target(url)

    def test_mixed_public_and_private_dns_answers_are_rejected(self):
        answers = self.public_dns('example.org', 80) + self.public_dns('localhost', 80)
        with patch.object(images.socket, 'getaddrinfo', return_value=answers), \
             self.assertRaisesRegex(images.ImageInputError, 'public internet'):
            images.public_image_target('http://example.org/image.png')

    def test_redirect_to_private_address_is_rejected(self):
        connection = self.connection(status=302, location='http://127.0.0.1/private')
        with patch.object(images.socket, 'getaddrinfo', side_effect=self.public_dns), \
             patch.object(images.socket, 'create_connection'), \
             patch.object(images.http.client, 'HTTPConnection', return_value=connection), \
             self.assertRaisesRegex(images.ImageInputError, 'public internet'):
            images.download_image('http://example.org/image')

    def test_webpages_errors_and_incomplete_downloads_are_reported(self):
        for arguments, expected in (({'kind': 'text/html'}, 'direct image URL'),
                                    ({'status': 404}, 'HTTP 404'),
                                    ({'length': '999999999'}, '32 MiB'),
                                    ({'length': '1'}, 'incomplete')):
            with self.subTest(arguments=arguments), \
                 patch.object(images.socket, 'getaddrinfo', side_effect=self.public_dns), \
                 patch.object(images.socket, 'create_connection'), \
                 patch.object(images.http.client, 'HTTPConnection', return_value=self.connection(**arguments)), \
                 self.assertRaisesRegex(images.ImageInputError, expected):
                images.download_image('http://example.org/image')

    def test_timeouts_and_redirect_loops_have_clear_errors(self):
        with patch.object(images.socket, 'getaddrinfo', side_effect=self.public_dns), \
             patch.object(images.socket, 'create_connection', side_effect=socket.timeout()), \
             self.assertRaisesRegex(images.ImageInputError, 'timed out'):
            images.download_image('http://example.org/image')
        with patch.object(images, '_download_once', return_value=(None, 'https://example.org/again')), \
             self.assertRaisesRegex(images.ImageInputError, 'too many'):
            images.download_image('https://example.org/image')


class VisionEngineTests(unittest.TestCase):
    def setUp(self):
        router = patch.object(main, 'plan_tool_route', return_value={'mode': 'reasoning'})
        router.start(); self.addCleanup(router.stop)

    def test_images_reach_model_and_models_without_tools_or_thinking_are_supported(self):
        attachment = images.prepare_attachment(raw_image())
        details = {}
        with patch.object(main, 'DiagnosticLog'), \
             patch.object(main, '_ollama_chat', return_value={'message': {'role': 'assistant', 'content': 'Blue rectangle'}}) as model:
            main.run('Describe the image', 'vision-test', images=[attachment],
                     model_capabilities={'completion', 'vision'}, think=True,
                     run_details=details, log_enabled=False, console_output=False)
        payload = model.call_args.args[1]
        self.assertNotIn('tools', payload)
        self.assertNotIn('think', payload)
        self.assertEqual(next(m for m in payload['messages'] if m['role'] == 'user')['images'], [attachment['data']])
        self.assertEqual(details['messages'][0]['images'], [attachment['data']])
        self.assertNotIn('data', details['attachments'][0])

    def test_text_model_cannot_silently_ignore_current_or_historical_images(self):
        attachment = images.prepare_attachment(raw_image())
        for kwargs in ({'images': [attachment]}, {'prior_messages': [
                {'role': 'user', 'content': 'Earlier photo', 'images': [attachment['data']]}]}):
            with patch.object(main, 'DiagnosticLog'), patch.object(main, '_ollama_chat') as model, \
                 self.assertRaisesRegex(main.OllamaError, 'does not support images'):
                main.run('Describe', 'text-only', model_capabilities={'completion'},
                         log_enabled=False, console_output=False, **kwargs)
            model.assert_not_called()

    def test_direct_image_question_omits_unrelated_tools_on_tool_capable_model(self):
        attachment = images.prepare_attachment(raw_image())
        with patch.object(main, 'DiagnosticLog'), \
             patch.object(main, '_ollama_chat', return_value={'message': {'role': 'assistant', 'content': 'Blue'}}) as model:
            main.run('What color is the object?', 'vision-test', images=[attachment],
                     model_capabilities={'completion', 'vision', 'tools', 'thinking'},
                     log_enabled=False, console_output=False)
        self.assertNotIn('tools', model.call_args.args[1])

    def test_attachments_get_direct_grounding_with_router_off(self):
        audio_bytes = io.BytesIO()
        with wave.open(audio_bytes, 'wb') as recording:
            recording.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            recording.writeframes(b'\0' * 3200)
        attachments = [
            ('vision', images.prepare_attachment(raw_image())),
            ('audio', images.prepare_audio(audio_bytes.getvalue(), 'test.wav')),
        ]
        for capability, attachment in attachments:
            with self.subTest(capability=capability), patch.object(main, 'DiagnosticLog'), \
                    patch.object(main, 'plan_tool_route') as router, \
                    patch.object(main, '_ollama_chat', return_value={
                        'message': {'role': 'assistant', 'content': 'An observation.'}}) as model:
                main.run('Describe the attachment.', 'test', images=[attachment], router_disabled=True,
                         model_capabilities={'completion', capability, 'tools'}, log_enabled=False,
                         console_output=False)
            router.assert_not_called()
            payload = model.call_args.args[1]
            self.assertNotIn('tools', payload)
            self.assertIn('inspect it directly', payload['messages'][0]['content'])
            message = next(item for item in payload['messages'] if item['role'] == 'user')
            self.assertEqual(message['images'], [attachment['data']])

    def test_router_failure_falls_back_to_vision_instead_of_ending_request(self):
        attachment = images.prepare_attachment(raw_image())
        details = {}
        failed_route = {'mode': 'clarify', 'question': 'Router failed.', 'routing_failed': True}
        with patch.object(main, 'DiagnosticLog'), \
             patch.object(main, 'plan_tool_route', return_value=failed_route), \
             patch.object(main, '_ollama_chat', return_value={
                 'message': {'role': 'assistant', 'content': 'The image shows a blue rectangle.'}}) as model:
            answer = main.run('What is this on the photo?', 'vision-test', images=[attachment],
                              model_capabilities={'completion', 'vision', 'tools', 'thinking'},
                              run_details=details, log_enabled=False, console_output=False)
        self.assertEqual(answer, 'The image shows a blue rectangle.')
        self.assertTrue(details['success'])
        self.assertEqual(details['model_calls'], 1)
        self.assertNotIn('tools', model.call_args.args[1])

    def test_cli_image_input_and_read_errors(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.png'
            path.write_bytes(png())
            prepared = main.load_cli_images([str(path)])
            self.assertEqual(prepared[0]['width'], 64)
            self.assertEqual(main.parse_args(['--image', str(path)]).instruction, 'Describe these images.')
            with self.assertRaisesRegex(RuntimeError, 'Unable to attach'):
                main.load_cli_images([str(path.with_name('missing.png'))])



class ImageApiTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def test_face_comparison_auth_and_result_without_saving_a_chat(self):
        endpoint = '/api/images/compare-faces'
        body = {'photos': [raw_image()['data']] * 2}
        with patch('face_compare.FaceComparison.available', return_value=True), \
             patch('face_compare.subprocess.run', return_value=Mock(stdout='{"similarity": 0.75}')) as worker:
            self.assertEqual(self.client.post(endpoint, json=body).status_code, 401)
            worker.assert_not_called()
            response = self.client.post(endpoint, headers=self.headers, json=body)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json(), {'similarity': 0.75})
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
            worker.assert_called_once()
            self.assertEqual(list(Path(self.directory.name).glob('*.json')), [])

    def test_face_comparison_reports_invalid_images_and_face_counts(self):
        endpoint = '/api/images/compare-faces'
        with patch('face_compare.FaceComparison.available', return_value=True), \
             patch('face_compare.subprocess.run', return_value=Mock(stdout='{"photo": 2, "faces": "multiple"}')) as worker:
            for photos in ([], [raw_image()['data'], 'bad']):
                self.assertEqual(self.client.post(endpoint, headers=self.headers, json={'photos': photos}).status_code, 400)
            worker.assert_not_called()
            photos = [raw_image()['data']] * 2
            response = self.client.post(endpoint, headers=self.headers, json={'photos': photos})
            self.assertEqual(response.status_code, 422)
            self.assertIn('Photo 2: More than one face', response.get_json()['error'])

    def test_upload_auth_validation_and_oversized_requests(self):
        self.assertEqual(self.client.post('/api/images', json=raw_image()).status_code, 401)
        self.assertEqual(self.client.post('/api/images', headers=self.headers, json={'data': 'bad'}).status_code, 400)
        response = self.client.post('/api/images', headers=self.headers, json=raw_image())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['image']['width'], 64)
        self.app.config['MAX_CONTENT_LENGTH'] = 32
        response = self.client.post('/api/images', headers=self.headers, json=raw_image())
        self.assertEqual(response.status_code, 413)
        self.assertIn('48 MiB', response.get_json()['error'])

    def test_online_image_download_error_is_json(self):
        with patch('web_app.prepare_attachment', side_effect=images.ImageInputError('Image download timed out.')):
            response = self.client.post('/api/images', headers=self.headers, json={'url': 'https://example.org/img'})
        self.assertEqual(response.status_code, 400)
        self.assertIn('timed out', response.get_json()['error'])

    def test_image_only_message_persists_and_image_can_be_reopened(self):
        self.client.post('/api/chats', headers=self.headers, json={'id': 'image-chat', 'model': 'vision-test'})
        def fake_run(instruction, model, **kwargs):
            attachment = kwargs['images'][0]
            kwargs['run_details'].update(success=True, answer='Blue', instruction=instruction,
                attachments=images.image_metadata(kwargs['images']), messages=[
                    {'role': 'user', 'content': instruction, 'images': [attachment['data']]}])
        with patch.object(main, 'run', side_effect=fake_run):
            response = self.client.post('/api/chats/image-chat/messages', headers=self.headers,
                                        json={'images': [raw_image()]})
            events = [json.loads(line) for line in response.get_data(as_text=True).splitlines()]
        self.assertTrue(next(e['data']['persisted'] for e in events if e['type'] == 'done'))
        chat = self.client.get('/api/chats/image-chat', headers=self.headers).get_json()
        self.assertEqual(chat['turns'][0]['instruction'], 'Describe these images.')
        self.assertIn('thumbnail', chat['turns'][0]['attachments'][0])
        self.assertEqual(self.client.get('/api/chats/image-chat/images/0/0').status_code, 401)
        picture = self.client.get('/api/chats/image-chat/images/0/0', headers=self.headers)
        self.assertEqual(picture.status_code, 200)
        self.assertEqual(picture.mimetype, 'image/jpeg')
        self.assertEqual(self.client.get('/api/chats/image-chat/images/0/9', headers=self.headers).status_code, 404)

    def test_invalid_images_are_rejected_before_starting_generation(self):
        self.client.post('/api/chats', headers=self.headers, json={'id': 'image-chat'})
        with patch.object(main, 'run') as run:
            response = self.client.post('/api/chats/image-chat/messages', headers=self.headers,
                                        json={'message': 'Describe', 'images': [{'data': 'broken'}]})
        self.assertEqual(response.status_code, 400)
        run.assert_not_called()
