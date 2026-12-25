import json
import unittest
from unittest.mock import Mock, patch

import main
import chat_titles
import tool_routing
from execution_device import gpu_layers
from tests import test_web


class DeviceTests(unittest.TestCase):
    def test_device_validation(self):
        self.assertEqual(gpu_layers('cpu'), 0)
        self.assertEqual(gpu_layers('gpu'), 999)
        for invalid in ('auto', '', None, [], {}):
            with self.assertRaises(ValueError):
                gpu_layers(invalid)

    def test_routing_answer_and_title_use_requested_device(self):
        for device, layers in [('cpu', 0), ('gpu', 999)]:
            with self.subTest(device=device):
                response = Mock()
                response.json.return_value = {'response': json.dumps({
                    'mode': 'reasoning', 'tool': '', 'arguments': {}, 'question': ''})}
                with patch.object(tool_routing.requests, 'post', return_value=response) as post:
                    tool_routing.plan_tool_route('test', 'Explain', [], [], False,
                                                'http://local/api/chat', 4096, '5m', device=device)
                    self.assertEqual(post.call_args.kwargs['json']['options']['num_gpu'], layers)
                with patch.object(main, 'plan_tool_route', return_value={'mode': 'reasoning'}) as route, \
                     patch.object(main, '_ollama_chat', return_value={'message': {'role': 'assistant', 'content': 'Answer'}}) as answer:
                    main.run('Explain', 'test', device=device, console_output=False, log_enabled=False)
                    self.assertEqual(route.call_args.kwargs['device'], device)
                    self.assertEqual(answer.call_args.args[1]['options']['num_gpu'], layers)
                response.json.return_value = {'message': {'content': 'A title'}}
                status = Mock()
                status.json.return_value = {'models': [
                    {'name': 'test', 'context_length': 4096, 'size_vram': layers}]}
                with patch.object(chat_titles.requests, 'get', return_value=status), \
                     patch.object(chat_titles.requests, 'post', return_value=response) as post:
                    chat_titles.generate_title('test', 'Explain', 'Answer', 'url', device,
                                               context_tokens=4096, keep_alive='5m')
                    self.assertEqual(post.call_args.kwargs['json']['options']['num_gpu'], layers)

    def test_defaults_request_cpu(self):
        with patch.object(main, 'plan_tool_route', return_value={'mode': 'reasoning'}) as route, \
             patch.object(main, '_ollama_chat', return_value={'message': {'role': 'assistant', 'content': 'Answer'}}) as answer:
            main.run('Explain', 'test', console_output=False, log_enabled=False)
            self.assertEqual(route.call_args.kwargs['device'], 'cpu')
            self.assertEqual(answer.call_args.args[1]['options']['num_gpu'], 0)


class DeviceApiTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def test_api_defaults_to_cpu_and_accepts_gpu(self):
        self.client.post('/api/chats', headers=self.headers, json={'id': 'device', 'model': 'test'})
        for selected in (None, 'auto', 'cpu', 'gpu'):
            body = {'message': 'Explain'}
            if selected:
                body['device'] = selected
            def run(instruction, model, **kwargs):
                kwargs['run_details'].update(success=False, answer='Incomplete', messages=[])
            with patch.object(main, 'run', side_effect=run) as call:
                response = self.client.post('/api/chats/device/messages', headers=self.headers, json=body)
                response.get_data()
                self.assertEqual(call.call_args.kwargs['device'], 'gpu' if selected == 'gpu' else 'cpu')
            chat = self.client.get('/api/chats/device', headers=self.headers).get_json()
            self.assertEqual(chat['turns'][-1]['device'], 'gpu' if selected == 'gpu' else 'cpu')
        for invalid in ('npu', None, []):
            response = self.client.post('/api/chats/device/messages', headers=self.headers,
                                        json={'message': 'Explain', 'device': invalid})
            self.assertEqual(response.status_code, 400)
