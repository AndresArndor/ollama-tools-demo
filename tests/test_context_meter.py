import json
import threading
import unittest
from unittest.mock import Mock, patch

import main
import web_app
from context_runtime import ACTIVE_CONTEXT, ContextControl, memory_usage
import test_web


class MeterTests(unittest.TestCase):
    def test_preflight_waits_for_expansion_and_sends_once_with_larger_window(self):
        events, choices = [], []
        def choose(info):
            choices.append(info)
            return info['context_tokens'] * 2
        control = ContextControl(4096, lambda *event: events.append(event), choose)
        token = ACTIVE_CONTEXT.set(control)
        response = Mock()
        response.iter_lines.return_value = [json.dumps({'message': {'content': 'OK'}, 'done': True,
            'prompt_eval_count': 100, 'eval_count': 1, 'done_reason': 'stop'}).encode()]
        session = Mock()
        session.post.return_value = response
        try:
            main._ollama_chat(session, {'messages': [{'role': 'user', 'content': 'abcde ' * 1800}],
                                       'options': {'num_ctx': 4096, 'num_predict': 512}}, 10)
        finally:
            ACTIVE_CONTEXT.reset(token)
        self.assertEqual(len(choices), 1)
        self.assertEqual(session.post.call_count, 1)
        self.assertEqual(session.post.call_args.kwargs['json']['options']['num_ctx'], 8192)
        self.assertEqual(events[-1][1]['used_tokens'], 101)
        self.assertFalse(events[-1][1]['estimated'])
        self.assertIn('used_bytes', choices[0]['memory'])

    def test_context_exhaustion_retries_current_call_but_output_cap_does_not(self):
        for prompt, generated, should_retry in ((4000, 96, True), (1000, 96, False)):
            control = ContextControl(4096, choose=lambda info: 6144)
            token = ACTIVE_CONTEXT.set(control)
            outputs = [{'prompt_eval_count': prompt, 'eval_count': generated, 'done_reason': 'length'},
                       {'prompt_eval_count': 4000, 'eval_count': 120, 'done_reason': 'stop'}]
            try:
                with patch.object(main, '_ollama_chat_once', side_effect=outputs) as model:
                    main._ollama_chat(Mock(), {'options': {'num_predict': 96}}, 10)
                self.assertEqual(model.call_count, 2 if should_retry else 1)
            finally:
                ACTIVE_CONTEXT.reset(token)

    def test_cancellation_while_waiting_raises_without_restarting(self):
        control = ContextControl(4096, choose=lambda info: None)
        with self.assertRaises(InterruptedError):
            control.expand(4096, False)

    def test_memory_numbers_are_consistent(self):
        memory = memory_usage()
        if memory['total_bytes'] is not None:
            self.assertEqual(memory['used_bytes'] + memory['free_bytes'], memory['total_bytes'])


class ContextDecisionApiTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def begin(self):
        self.client.post('/api/chats', headers=self.headers, json={'id': 'context-wait', 'model': 'test'})
        def fake_run(instruction, model, **kwargs):
            limit = kwargs['context_handler']({'context_tokens': 4096, 'used_tokens': 4100,
                     'estimated': True, 'required_tokens': 5000, 'memory': memory_usage()})
            kwargs['run_details'].update(success=True, answer='OK', instruction=instruction,
                                         context_tokens=limit, messages=[])
        self.run_patch = patch.object(web_app.main, 'run', side_effect=fake_run)
        self.run_patch.start()
        self.addCleanup(self.run_patch.stop)
        response = self.client.post('/api/chats/context-wait/messages', headers=self.headers,
                                    json={'message': 'test', 'raw_mode': True}, buffered=False)
        iterator = iter(response.response)
        for line in iterator:
            pending = json.loads(line)
            if pending.get('type') == 'context_required':
                break
            self.assertNotIn(pending.get('type'), ('error', 'done', 'cancelled'))
        else:
            self.fail('Generation ended without a context decision.')
        return response, iterator, pending['data']

    def test_expansion_resumes_and_persists_limit(self):
        response, iterator, info = self.begin()
        try:
            stale = self.client.post('/api/chats/context-wait/context', headers=self.headers,
                                     json={'factor': 2, 'request_id': 'stale'})
            self.assertEqual(stale.status_code, 409)
            result = self.client.post('/api/chats/context-wait/context', headers=self.headers,
                                      json={'factor': 1.5, 'request_id': info['request_id']})
            self.assertEqual(result.get_json()['context_tokens'], 6144)
            events = [json.loads(line) for line in iterator]
            self.assertTrue(next(e['data']['persisted'] for e in events if e['type'] == 'done'))
            self.assertEqual(self.client.get('/api/chats/context-wait', headers=self.headers).get_json()['context_tokens'],6144)
        finally:
            response.close()

    def test_cancel_wakes_waiter_and_preserves_interrupted_request(self):
        response, iterator, info = self.begin()
        try:
            self.client.post('/api/chats/context-wait/cancel', headers=self.headers, json={})
            events = [json.loads(line) for line in iterator]
            self.assertIn('cancelled', [e['type'] for e in events])
            turns = self.client.get('/api/chats/context-wait', headers=self.headers).get_json()['turns']
            self.assertEqual(len(turns), 1)
            self.assertFalse(turns[0]['success'])
            self.assertEqual(turns[0]['stop_reason'], 'cancelled')
        finally:
            response.close()
