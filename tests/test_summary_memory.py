import json
import threading
import unittest
from unittest.mock import Mock

from summary_memory import complete, SCHEMA


class SummaryCompletionTests(unittest.TestCase):
    def payload(self):
        return {'model': 'test', 'options': {'num_ctx': 4096, 'num_predict': 512, 'num_gpu': 0},
                'keep_alive': '5m', 'messages': [{'role': 'user', 'content': 'Summarize this conversation.'}]}

    def test_raw_schema_bypasses_chat_thinking_templates(self):
        response = Mock()
        response.iter_lines.return_value = [json.dumps({'response': '{"theme":[]}', 'done': False}).encode(),
                                           b'{"response":"","done":true}']
        session = Mock(); session.post.return_value = response
        result = complete(session, self.payload(), 'http://localhost:11434/api/chat', 10)
        self.assertEqual(result['message']['content'], '{"theme":[]}')
        args, kwargs = session.post.call_args
        self.assertEqual(args[0], 'http://localhost:11434/api/generate')
        self.assertTrue(kwargs['json']['raw'])
        self.assertEqual(kwargs['json']['format'], SCHEMA)
        self.assertNotIn('messages', kwargs['json'])
        self.assertEqual(kwargs['json']['options']['num_gpu'], 0)
        response.close.assert_called()

    def test_incomplete_stream_and_output_limit_rejected(self):
        for chunks in ([b'{"response":"{}","done":false}'],
                       [b'{"response":"{}","done":true,"done_reason":"length"}']):
            session = Mock(); session.post.return_value.iter_lines.return_value = chunks
            with self.assertRaises(ValueError):
                complete(session, self.payload(), 'http://localhost:11434/api/chat', 10)

    def test_cancelled_before_request(self):
        event = threading.Event(); event.set()
        session = Mock()
        with self.assertRaises(InterruptedError):
            complete(session, self.payload(), 'http://localhost:11434/api/chat', 10, event)
        session.post.assert_not_called()
