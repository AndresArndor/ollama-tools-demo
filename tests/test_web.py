import json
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
        self.chat_dir_patch = patch.object(chat_store, "CHAT_DIR", Path(self.directory.name))
        self.chat_dir_patch.start()
        self.capabilities_patch = patch.object(web_app.main, 'get_model_capabilities',
                                               return_value={'completion', 'tools', 'thinking', 'vision'})
        self.capabilities_patch.start()
        self.title_patch = patch.object(web_app, 'generate_title', side_effect=lambda model, instruction, answer, url, device="cpu": web_app.fallback_title(instruction))
        self.title_patch.start()
        self.memory_patch = patch.object(web_app, 'check_context_memory', return_value={'allowed': True})
        self.memory_patch.start()
        self.addCleanup(self.memory_patch.stop)
        self.addCleanup(self.title_patch.stop)
        self.addCleanup(self.capabilities_patch.stop)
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
        self.directory.cleanup()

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

    def test_generation_settings_are_validated_saved_and_used(self):
        settings={'temperature':0.7,'max_output_tokens':777,'max_tool_iterations':6,
                  'timeout':90,'keep_alive':'10m'}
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

        with patch.object(web_app.main, "run", side_effect=fake_run):
            response = self.client.post("/api/chats/stream-test/messages", headers=self.headers,
                                        json={"message": "2+2", "think": True})
            events = [json.loads(line) for line in response.get_data(as_text=True).splitlines()]
        self.assertEqual(response.status_code, 200)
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
