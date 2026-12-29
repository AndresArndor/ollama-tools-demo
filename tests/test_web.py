import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import chat_store
import web_app


class WebApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        device_env = patch.dict(os.environ, {'OLLAMA_DEVICE_DB': str(Path(self.directory.name) / 'devices.sqlite3'),
                                            'OLLAMA_BIP_ADDRESS': '', 'OLLAMA_BIP_KEY_FILE': ''})
        device_env.start()
        self.addCleanup(device_env.stop)
        self.chat_dir_patch = patch.object(chat_store, "CHAT_DIR", Path(self.directory.name))
        self.chat_dir_patch.start()
        self.capabilities_patch = patch.object(web_app.main, 'get_model_capabilities',
                                               return_value={'completion', 'tools', 'thinking', 'vision'})
        self.capabilities_patch.start()
        self.thinking_patch = patch.object(web_app.main, 'get_model_thinking',
                                           return_value={'values': [False, True], 'default': True})
        self.thinking_patch.start()
        self.title_patch = patch.object(web_app, 'generate_title', side_effect=lambda model, instruction, *args, **kwargs: web_app.fallback_title(instruction))
        self.title_patch.start()
        self.memory_patch = patch.object(web_app, 'check_context_memory', return_value={'allowed': True})
        self.memory_patch.start()
        self.addCleanup(self.memory_patch.stop)
        self.addCleanup(self.title_patch.stop)
        self.addCleanup(self.capabilities_patch.stop)
        self.addCleanup(self.thinking_patch.stop)
        self.app = web_app.create_app("test-token")
        self.client = self.app.test_client()
        self.headers = {"Authorization": "Bearer test-token"}

    def tearDown(self):
        import time
        for _ in range(100):
            if not web_app._TITLE_JOBS:
                break
            time.sleep(.01)
        self.chat_dir_patch.stop()
        web_app._MODEL_LOAD_ACTIVE = False
        web_app._PRELOADED_MODEL = None
        web_app._PRELOADED_DEVICE = None
        self.directory.cleanup()

    def test_health_reports_ollama_status_and_requires_configured_token(self):
        with patch.object(web_app.main, 'OLLAMA_URL', 'http://ollama.test:11434/api/chat'), \
             patch.object(web_app.requests, 'get') as probe:
            self.assertEqual(self.client.get('/health').status_code, 401)
            probe.assert_not_called()
            probe.return_value.status_code = 200
            probe.return_value.json.return_value = {'version': '1.0.0'}
            response = self.client.get('/health', headers=self.headers)
            probe.assert_called_once_with('http://ollama.test:11434/api/version',
                                          timeout=2, allow_redirects=False)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
            self.assertEqual(response.get_json(), {
                'status': 'ok', 'checks': {'web': 'ok', 'ollama': 'ok'},
            })
            probe.return_value.json.return_value = {'version': ''}
            self.assertEqual(self.client.get('/health', headers=self.headers).status_code, 503)
            probe.side_effect = web_app.requests.Timeout
            response = self.client.get('/health', headers=self.headers)
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.get_json(), {
                'status': 'unavailable', 'checks': {'web': 'ok', 'ollama': 'unavailable'},
            })

    def test_repetition_failure_keeps_trace_and_partial_answer(self):
        import debug_log

        self.client.post('/api/chats', headers=self.headers,
                         json={'id': 'loop-trace', 'model': 'test'})
        partial = 'The answer started here.'
        error = web_app.main.RepetitionError('The model repeated its answer.',
                                             {'content': partial}, channel='content')
        with patch.object(debug_log, 'DEBUG_LOG_FILE', Path(self.directory.name) / 'debug.log'), \
             patch.object(web_app, 'context_memory_plan', return_value={'useful_context_tokens': 16384}), \
             patch.object(web_app.main, '_ollama_chat', side_effect=error):
            response = self.client.post('/api/chats/loop-trace/messages', headers=self.headers,
                                        json={'message': 'Tell a story.', 'raw_mode': True})
            events = [json.loads(line) for line in response.get_data(as_text=True).splitlines()]
        terminal = next(e['data'] for e in events if e['type'] == 'error')
        turn = self.client.get('/api/chats/loop-trace', headers=self.headers).get_json()['turns'][0]
        self.assertFalse(turn['success'])
        self.assertEqual(turn['answer'], partial)
        self.assertEqual((turn['stop_reason'], turn['repetition_channel']), ('repetition', 'content'))
        self.assertEqual(turn['diagnostic_id'], terminal['diagnostic_id'])
        trace = Path(self.directory.name) / 'debug_traces' / (turn['diagnostic_id'] + '.jsonl')
        self.assertIn('attempt_failed', [json.loads(line)['event'] for line in trace.read_text().splitlines()])

    def test_preload_replaces_only_the_previously_pinned_model(self):
        responses = []
        class Reply:
            def __init__(self, data=None): self.data = data or {}
            def raise_for_status(self):
                return None
            def json(self): return self.data
        def post(_url, **kwargs):
            responses.append(kwargs['json'])
            return Reply()
        with patch.object(web_app.main, 'get_installed_models', return_value=['small', 'large']), \
             patch.object(web_app.requests, 'get', side_effect=[Reply({'models': []}),
                                                               Reply({'models': [{'name': 'small'}]}),
                                                               Reply({'models': [{'name': 'large'}]})]), \
             patch.object(web_app.requests, 'post', side_effect=post):
            first = self.client.post('/api/models/preload', headers=self.headers,
                                     json={'model': 'small', 'device': 'cpu'})
            second = self.client.post('/api/models/preload', headers=self.headers,
                                      json={'model': 'large', 'device': 'cpu'})
            status = self.client.get('/api/models/preload', headers=self.headers).get_json()
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(responses, [
            {'model': 'small', 'keep_alive': -1, 'options': {'num_gpu': 0}},
            {'model': 'small', 'keep_alive': 0},
            {'model': 'large', 'keep_alive': -1, 'options': {'num_gpu': 0}},
        ])
        self.assertEqual((status['model'], status['device']), ('large', 'cpu'))
        self.assertEqual(status['resident_models'], ['large'])

    def test_preload_status_clears_stale_loaded_state(self):
        web_app._PRELOADED_MODEL = 'expired'
        web_app._PRELOADED_DEVICE = 'cpu'
        class Reply:
            def raise_for_status(self): return None
            def json(self): return {'models': []}
        with patch.object(web_app.requests, 'get', return_value=Reply()):
            status = self.client.get('/api/models/preload', headers=self.headers).get_json()
        self.assertEqual(status['resident_models'], [])
        self.assertIsNone(status['model'])
        self.assertIsNone(status['device'])

    def test_preload_is_rejected_while_a_chat_is_active(self):
        with web_app._JOBS_GUARD:
            web_app._ACTIVE_JOBS['busy'] = threading.Event()
        self.addCleanup(lambda: web_app._ACTIVE_JOBS.pop('busy', None))
        with patch.object(web_app.main, 'get_installed_models', return_value=['test']):
            response = self.client.post('/api/models/preload', headers=self.headers,
                                        json={'model': 'test', 'device': 'cpu'})
        self.assertEqual(response.status_code, 409)
        self.assertIn('finish', response.get_json()['error'])

    def test_unload_releases_and_verifies_all_resident_models(self):
        web_app._PRELOADED_MODEL = 'first'
        web_app._PRELOADED_DEVICE = 'cpu'
        with patch.object(web_app, '_resident_model_names', side_effect=[['first', 'second'], []]), \
             patch.object(web_app.requests, 'post') as post:
            response = self.client.post('/api/models/unload', headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {'unloaded': ['first', 'second'], 'resident_models': []})
        self.assertEqual([call.kwargs['json'] for call in post.call_args_list],
                         [{'model': 'first', 'keep_alive': 0}, {'model': 'second', 'keep_alive': 0}])
        self.assertIsNone(web_app._PRELOADED_MODEL)
        self.assertFalse(web_app._MODEL_LOAD_ACTIVE)

    def test_unload_is_rejected_while_telegram_is_generating(self):
        with patch.object(web_app, '_TELEGRAM_ACTIVE', True), \
             patch.object(web_app, '_resident_model_names') as resident:
            response = self.client.post('/api/models/unload', headers=self.headers)
        resident.assert_not_called()
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json['code'], 'ollama_busy')

    def test_coding_default_rounds_and_explicit_limits(self):
        for index, (extra, expected) in enumerate((({}, 12),
                ({'generation_settings': {'max_tool_iterations': 4}, 'tool_iterations_explicit': False}, 12),
                ({'generation_settings': {'max_tool_iterations': 4}, 'tool_iterations_explicit': True}, 4),
                ({'generation_settings': {'max_tool_iterations': 4}}, 4),
                ({'generation_settings': {'max_tool_iterations': 6}, 'tool_iterations_explicit': True}, 6))):
            name = f'coding-rounds-{index}'
            self.client.post('/api/chats', headers=self.headers, json={'id': name, 'model': 'test'})
            def fake_run(instruction, model, **kwargs):
                self.assertEqual(kwargs['max_tool_iterations'], expected)
                kwargs['run_details'].update(success=True, instruction=instruction, answer='Done.', messages=[])
            with patch.object(web_app.main, 'run', side_effect=fake_run):
                response = self.client.post(f'/api/chats/{name}/messages', headers=self.headers,
                    json={'message': 'Create a page', 'coding_mode': True, **extra})
                events = [json.loads(line) for line in response.data.splitlines()]
                self.assertTrue(any(e['type'] == 'done' and e['data']['success'] for e in events), events)
            chat = self.client.get(f'/api/chats/{name}', headers=self.headers).get_json()
            self.assertEqual(chat['generation_settings']['max_tool_iterations'], expected)

    def test_api_requires_token(self):
        self.assertEqual(self.client.get("/api/chats").status_code, 401)

    def test_speech_picks_voice_and_sends_only_answer_prose(self):
        answer = '# Привет!\n[Подробнее](https://example.org)\n```python\nprint(123)\n```'
        def synthesize(command, **kwargs):
            self.assertEqual(kwargs['input'], 'Привет!\nПодробнее')
            Path(command[-1]).write_bytes(b'RIFF-test-audio')
        with patch.object(web_app, 'speech_voices', return_value={'en': 'English', 'ru': 'Russian'}), \
             patch.object(web_app.subprocess, 'run', side_effect=synthesize) as run:
            for selection, voice in [('auto', 'ru_RU-irina-medium'), ('en', 'en_US-lessac-medium')]:
                result = self.client.post('/api/speech', headers=self.headers,
                                          json={'text': answer, 'voice': selection})
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.mimetype, 'audio/wav')
                self.assertEqual(result.headers['Cache-Control'], 'no-store')
                self.assertEqual(run.call_args.args[0][-3], str(web_app._PIPER_DIR / 'voices' / f'{voice}.onnx'))

    def test_speech_requires_auth_and_rejects_unavailable_voices(self):
        self.assertEqual(self.client.post('/api/speech', json={'text': 'Hello'}).status_code, 401)
        with patch.object(web_app, 'speech_voices', return_value={}):
            self.assertEqual(self.client.post('/api/speech', headers=self.headers,
                                              json={'text': 'Hello'}).status_code, 503)
        self.assertEqual(self.client.post('/api/speech', headers=self.headers,
                                          json={'text': 'Hello', 'voice': '../unknown'}).status_code, 400)

    def test_api_allows_access_when_authentication_is_disabled(self):
        app = web_app.create_app()
        client = app.test_client()
        response = client.get("/api/config")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.get_json()["auth_required"])

    def test_unicode_token_header_is_supported(self):
        app = web_app.create_app("пароль-🔐")
        client = app.test_client()
        import base64
        encoded = base64.b64encode("пароль-🔐".encode("utf-8")).decode("ascii")
        self.assertEqual(client.get("/api/chats", headers={
            "X-Ollama-Token": encoded}).status_code, 200)

    def test_create_open_and_delete_chat(self):
        created = self.client.post("/api/chats", headers=self.headers,
                                   json={"id": "web-test", "model": "qwen3:8b"})
        self.assertEqual(created.status_code, 201)
        opened = self.client.get("/api/chats/web-test", headers=self.headers)
        self.assertEqual(opened.get_json()["model"], "qwen3:8b")
        deleted = self.client.delete("/api/chats/web-test", headers=self.headers)
        self.assertTrue(deleted.get_json()["deleted"])
        self.assertEqual(self.client.get("/api/chats/web-test", headers=self.headers).status_code, 404)

    def test_inference_availability_waits_for_camera_analysis(self):
        with patch.object(web_app, '_CAMERA_ACTIVE', True), \
                patch.object(web_app, '_TELEGRAM_ACTIVE', False), \
                patch.object(web_app, '_ACTIVE_JOBS', {}), \
                patch.object(web_app, '_TITLE_JOBS', set()), \
                patch.object(web_app, '_MODEL_LOAD_ACTIVE', False), \
                patch.object(web_app.BENCHMARKS, 'running', return_value=False):
            response = self.client.get('/api/inference/availability', headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.get_json()['available'])
        self.assertTrue(response.get_json()['camera_generating'])

    def test_thinking_setting_is_kept_per_chat_and_used_by_messages(self):
        created = self.client.post('/api/chats', headers=self.headers,
                                   json={'id':'think-chat','model':'test','thinking':'off'})
        self.assertEqual(created.get_json()['thinking'], 'off')
        self.assertEqual(self.client.get('/api/chats/think-chat', headers=self.headers).get_json()['thinking'], 'off')
        changed = self.client.patch('/api/chats/think-chat/thinking', headers=self.headers,
                                    json={'thinking':'on'})
        self.assertEqual(changed.get_json()['thinking'], 'on')
        def fake_run(instruction, model, **kwargs):
            self.assertTrue(kwargs['think'])
            kwargs['run_details'].update(success=True, answer='ok', model=model,
                messages=[{'role':'user','content':instruction},{'role':'assistant','content':'ok'}])
        with patch.object(web_app.main,'run',side_effect=fake_run):
            response=self.client.post('/api/chats/think-chat/messages',headers=self.headers,
                                      json={'message':'Continue'})
            response.get_data()
        self.assertEqual(chat_store.load_chat('think-chat','unused')['thinking'],'on')

    def test_thinking_setting_validation(self):
        response=self.client.post('/api/chats',headers=self.headers,
                                  json={'id':'bad-thinking','model':'test','thinking':'sometimes'})
        self.assertEqual(response.status_code,400)
        self.client.post('/api/chats',headers=self.headers,
                         json={'id':'valid-thinking','model':'test'})
        self.assertEqual(self.client.patch('/api/chats/valid-thinking/thinking',headers=self.headers,
                                           json={'thinking':'sometimes'}).status_code,400)

    def test_model_reported_thinking_levels_are_exposed_stored_and_sent_exactly(self):
        with patch.object(web_app.main, 'get_model_thinking',
                          return_value={'values': ['low', 'medium', 'high'], 'default': 'medium'}):
            profile = self.client.get('/api/models/capabilities?model=test', headers=self.headers).get_json()
            self.assertEqual(profile['thinking'], {
                'values': ['low', 'medium', 'high'], 'default': 'medium', 'metadata': True})
            created = self.client.post('/api/chats', headers=self.headers,
                                       json={'id': 'levels', 'model': 'test', 'thinking': 'low'})
            self.assertEqual(created.status_code, 201)
            self.assertEqual(created.get_json()['thinking'], 'low')
            rejected = self.client.patch('/api/chats/levels/thinking', headers=self.headers,
                                         json={'thinking': 'off'})
            self.assertEqual(rejected.status_code, 400)
            def fake_run(instruction, model, **kwargs):
                self.assertEqual(kwargs['think'], 'low')
                kwargs['run_details'].update(success=True, answer='ok', model=model,
                    messages=[{'role':'user','content':instruction},{'role':'assistant','content':'ok'}])
            with patch.object(web_app.main, 'run', side_effect=fake_run):
                response = self.client.post('/api/chats/levels/messages', headers=self.headers,
                                            json={'message': 'Continue', 'think': 'low'})
                response.get_data()

    def test_router_disabled_is_kept_per_chat_and_used_by_messages(self):
        created = self.client.post('/api/chats', headers=self.headers,
                                   json={'id':'no-router','model':'test'})
        self.assertTrue(created.get_json()['router_disabled'])
        self.assertTrue(self.client.get('/api/chats/no-router', headers=self.headers).get_json()['router_disabled'])
        def fake_run(instruction, model, **kwargs):
            self.assertTrue(kwargs['router_disabled'])
            kwargs['run_details'].update(success=True, answer='ok', model=model,
                messages=[{'role':'user','content':instruction},{'role':'assistant','content':'ok'}])
        with patch.object(web_app.main,'run',side_effect=fake_run):
            response=self.client.post('/api/chats/no-router/messages',headers=self.headers,
                                      json={'message':'Continue','router_disabled':True})
            response.get_data()
        opened=self.client.get('/api/chats/no-router',headers=self.headers).get_json()
        self.assertTrue(opened['router_disabled'])
        self.assertTrue(opened['turns'][0]['router_disabled'])
        self.assertEqual(self.client.post('/api/chats/no-router/messages',headers=self.headers,
                                          json={'message':'Bad','router_disabled':'yes'}).status_code,400)

    def test_disable_tools_is_saved_and_sent_to_generation(self):
        self.client.post('/api/chats', headers=self.headers, json={'id': 'tools-off', 'model': 'test'})
        with patch.object(web_app.main, 'run') as run:
            def answer(instruction, model, **kwargs):
                self.assertTrue(kwargs['tools_disabled'])
                self.assertFalse(kwargs['router_disabled'])
                kwargs['run_details'].update(success=True, answer='ok', model=model,
                    messages=[{'role': 'user', 'content': instruction}, {'role': 'assistant', 'content': 'ok'}])
            run.side_effect = answer
            for body in ({'message': 'First', 'tools_disabled': True, 'router_disabled': False},
                         {'message': 'Second'}):
                response = self.client.post('/api/chats/tools-off/messages', headers=self.headers, json=body)
                self.assertEqual(response.status_code, 200)
                response.get_data()
            self.assertEqual(run.call_count, 2)
        opened = self.client.get('/api/chats/tools-off', headers=self.headers).get_json()
        self.assertTrue(opened['tools_disabled'])
        self.assertTrue(all(turn['tools_disabled'] and turn['success'] for turn in opened['turns']))
        bad = self.client.post('/api/chats/tools-off/messages', headers=self.headers,
                               json={'message': 'Bad', 'tools_disabled': 'yes'})
        self.assertEqual(bad.status_code, 400)

    def test_raw_mode_saves_settings_and_reuses_plain_chat_history(self):
        self.client.post('/api/chats', headers=self.headers, json={'id': 'raw-chat', 'model': 'test'})
        chat = chat_store.load_chat('raw-chat', 'test')
        chat['instructions'] = 'Hidden instructions'
        chat['summary'] = {'through_turn': 0, 'data': {'note': 'Hidden summary'}}
        chat_store.append_turn(chat, {
            'instruction': 'Earlier question', 'answer': 'Earlier answer', 'success': True,
            'messages': [{'role': 'user', 'content': 'Earlier question'},
                         {'role': 'tool', 'content': 'Tool evidence'},
                         {'role': 'user', 'content': 'Hidden correction'},
                         {'role': 'assistant', 'content': 'Earlier answer'}],
        })
        with patch.object(web_app.main, 'run') as run, patch.object(web_app, 'generate_title') as title:
            def answer(instruction, model, **kwargs):
                self.assertTrue(kwargs['raw_mode'])
                self.assertTrue(kwargs['tools_disabled'])
                self.assertEqual(kwargs['prior_messages'][:2], [
                    {'role': 'user', 'content': 'Earlier question'},
                    {'role': 'assistant', 'content': 'Earlier answer'},
                ])
                kwargs['run_details'].update(success=True, answer='ok', model=model,
                    messages=[{'role': 'user', 'content': instruction}, {'role': 'assistant', 'content': 'ok'}])
            run.side_effect = answer
            endpoint = '/api/chats/raw-chat'
            for body in ({'message': '/compact', 'raw_mode': True, 'tools_disabled': False},
                         {'message': 'Follow-up'}):
                response = self.client.post(endpoint + '/messages', headers=self.headers, json=body)
                self.assertEqual(response.status_code, 200)
                self.assertIn(b'"type":"done"', response.get_data().replace(b' ', b''))
            opened = self.client.get(endpoint, headers=self.headers).get_json()
            retry = self.client.post(endpoint + '/messages', headers=self.headers,
                json={'retry_turn': 1, 'retry_key': opened['turns'][1]['retry_key']})
            self.assertIn(b'"type":"done"', retry.get_data().replace(b' ', b''))
            self.assertEqual(run.call_count, 3)
            self.assertEqual(run.call_args.args[0], '/compact')
            title.assert_not_called()
        self.assertTrue(opened['raw_mode'])
        self.assertTrue(opened['tools_disabled'])
        self.assertTrue(all(turn['raw_mode'] for turn in opened['turns'][1:]))
        self.assertEqual(self.client.post(endpoint + '/messages', headers=self.headers,
                                         json={'message': 'Bad', 'raw_mode': 'yes'}).status_code, 400)

    def test_generation_settings_are_validated_saved_and_used(self):
        self.assertEqual(web_app.generation_settings(None)['keep_alive'], '15m')
        settings={'temperature':0.7,'max_output_tokens':777,'max_tool_iterations':6,
                  'timeout':90,'keep_alive':'10m','include_previous_thinking':False}
        created=self.client.post('/api/chats',headers=self.headers,
                                 json={'id':'settings','model':'test','generation_settings':settings})
        self.assertEqual(created.status_code,201)
        def fake_run(_instruction,_model,**kwargs):
            for key,value in settings.items(): self.assertEqual(kwargs[key],value)
            kwargs['run_details'].update(success=True,answer='ok',messages=[])
        with patch.object(web_app.main,'run',side_effect=fake_run):
            self.client.post('/api/chats/settings/messages',headers=self.headers,
                             json={'message':'Use settings','generation_settings':settings}).get_data()
        opened=self.client.get('/api/chats/settings',headers=self.headers).get_json()
        self.assertEqual(opened['generation_settings'],settings)
        bad={**settings,'temperature':3}
        self.assertEqual(self.client.post('/api/chats/settings/messages',headers=self.headers,
                                          json={'message':'Bad','generation_settings':bad}).status_code,400)

    def test_message_endpoint_streams_and_persists(self):
        self.client.post("/api/chats", headers=self.headers,
                         json={"id": "stream-test", "model": "test-model"})

        def fake_run(instruction, model, **kwargs):
            callback = kwargs["event_callback"]
            callback("thinking", "checking")
            callback("content", "four")
            details = kwargs["run_details"]
            details.update({
                "timestamp": "2026-08-28T00:00:00+04:00", "instruction": instruction,
                "answer": "four", "model": model, "tools_used": ["calculator"],
                "tool_trace": [], "elapsed_seconds": 1, "prompt_tokens": 10,
                "generated_tokens": 2, "total_tokens": 12, "stop_reason": "completed",
                "success": True, "messages": [{"role": "user", "content": instruction},
                                                {"role": "assistant", "content": "four"}],
            })
            callback("metrics", details.copy())
            return "four"

        with patch.object(web_app.main, "run", side_effect=fake_run), \
             patch.object(self.app.extensions['pager_notifications'], 'completion') as complete:
            response = self.client.post("/api/chats/stream-test/messages", headers=self.headers,
                                        json={"message": "2+2", "think": True})
            events = [json.loads(line) for line in response.get_data(as_text=True).splitlines()]
        self.assertEqual(response.status_code, 200)
        complete.assert_called_once_with('web', 'four')
        self.assertIn("thinking", [event["type"] for event in events])
        self.assertIn("done", [event["type"] for event in events])
        stored = chat_store.load_chat("stream-test", "unused")
        self.assertEqual(stored["turns"][0]["answer"], "four")

    def test_cancel_endpoint_signals_active_generation(self):
        signal = threading.Event()
        web_app._ACTIVE_JOBS["cancel-test"] = signal
        try:
            response = self.client.post("/api/chats/cancel-test/cancel", headers=self.headers,
                                        json={})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(signal.is_set())
        finally:
            web_app._ACTIVE_JOBS.pop("cancel-test", None)


if __name__ == "__main__":
    unittest.main()


class IncompleteForecastPersistenceTests(unittest.TestCase):
    setUp = WebApiTests.setUp
    tearDown = WebApiTests.tearDown
    def test_incomplete_forecast_is_not_saved_as_a_successful_turn(self):
        self.client.post('/api/chats', headers=self.headers,
                         json={'id': 'incomplete', 'model': 'test'})

        def fake_run(instruction, model, **kwargs):
            kwargs['run_details'].update(success=False, completed=True,
                                         evidence_sufficient=False, answer_validated=False,
                                         stop_reason='missing_forecast_date', answer='Forecast unavailable')

        with patch.object(web_app.main, 'run', side_effect=fake_run):
            response = self.client.post('/api/chats/incomplete/messages', headers=self.headers,
                                        json={'message': 'Compare weather tomorrow'})
            events = [json.loads(line) for line in response.get_data(as_text=True).splitlines()]
        done = next(e['data'] for e in events if e['type'] == 'done')
        self.assertTrue(done['persisted'])
        self.assertFalse(done['success'])
        stored = chat_store.load_chat('incomplete', 'test')
        self.assertFalse(stored['turns'][0]['success'])
        self.assertEqual(chat_store.context_messages(stored)[0], [])

class ContentPersistenceTests(unittest.TestCase):
    setUp = WebApiTests.setUp
    tearDown = WebApiTests.tearDown

    def test_successful_turn_is_saved_without_content_based_opt_in(self):
        self.client.post('/api/chats', headers=self.headers,
                         json={'id': 'ordinary-persistence', 'model': 'test'})
        instruction = 'My password is a test token; discuss pregnancy medication.'

        def fake_run(instruction, model, **kwargs):
            kwargs['run_details'].update(success=True, instruction=instruction,
                                         answer='Test response', model=model, messages=[])

        with patch.object(web_app.main, 'run', side_effect=fake_run):
            response = self.client.post('/api/chats/ordinary-persistence/messages',
                                        headers=self.headers, json={'message': instruction})
            events = [json.loads(line) for line in response.get_data(as_text=True).splitlines()]
        done = next(e['data'] for e in events if e['type'] == 'done')
        self.assertTrue(done['persisted'])
        self.assertNotIn('sensitive', done)
        self.assertEqual(chat_store.load_chat('ordinary-persistence', 'test')['turns'][0]['instruction'],
                         instruction)
