import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chat_store
import main
import web_app
from chat_commands import execute_command


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = patch.object(chat_store, 'CHAT_DIR', Path(self.tmp.name))
        p.start(); self.addCleanup(p.stop)
        self.chat = chat_store.load_chat('commands', 'test')
        for i in range(7):
            self.chat['turns'].append({'instruction': f'question {i}', 'answer': 'answer ' * 500,
                'success': True, 'messages': [{'role': 'user', 'content': f'question {i}'},
                                             {'role': 'assistant', 'content': 'answer ' * 500}]})
        chat_store.save_chat(self.chat)

    def test_instructions_survive_summary_and_clear(self):
        execute_command(self.chat, '/instructions set Use Python. Отвечай кратко.')
        self.assertIn('Use Python', chat_store.context_messages(self.chat)[0][0]['content'])
        loaded = chat_store.load_chat('commands', 'test')
        self.assertEqual(loaded['instructions'], self.chat['instructions'])
        execute_command(self.chat, '/instructions clear')
        self.assertNotIn('instructions', self.chat)

    def test_manual_compaction_preserves_originals_and_excludes_failed_commands(self):
        self.chat['turns'][0]['success'] = False
        self.chat['turns'][1]['command'] = True
        original = copy.deepcopy(self.chat['turns'])
        data = {k: [] for k in ('theme', 'user_requests', 'assistant_claims', 'preferences',
                               'decisions', 'unresolved_questions', 'entities')}
        data['theme'] = ['Conversation questions and answers.']
        with patch('context_memory.check_context_memory', return_value={'allowed': True}), \
             patch.object(main, '_summary_completion', return_value={'message': {'content': json.dumps(data)}}) as call:
            result = execute_command(self.chat, '/compact')
        self.assertIn('Compacted', result)
        self.assertEqual(original, self.chat['turns'])
        digest = call.call_args.args[1]['messages'][0]['content']
        self.assertNotIn('question 0', digest)
        self.assertNotIn('question 1', digest)
        self.assertNotIn('question 3', digest)
        self.assertEqual(call.call_args.args[1]['options']['num_gpu'], 0)
        self.assertEqual(chat_store.context_messages(self.chat)[1], 4)

    def test_reject_bad_summary_without_losing_history(self):
        original = copy.deepcopy(self.chat)
        with patch('context_memory.check_context_memory', return_value={'allowed': True}), \
             patch.object(main, '_summary_completion', return_value={'message': {'content': '{}'}}):
            self.assertIn('unchanged', execute_command(self.chat, '/compact'))
        self.assertEqual(original, self.chat)

    def test_larger_summary_is_not_installed(self):
        for turn in self.chat['turns']:
            turn['messages'][-1]['content'] = 'short'
        original = copy.deepcopy(self.chat)
        data = {k: ['lengthy memory ' * 25] for k in ('theme', 'user_requests', 'assistant_claims',
                'preferences', 'decisions', 'unresolved_questions', 'entities')}
        with patch('context_memory.check_context_memory', return_value={'allowed': True}), \
             patch.object(main, '_summary_completion', return_value={'message': {'content': json.dumps(data)}}):
            self.assertIn('unchanged', execute_command(self.chat, '/compact'))
        self.assertEqual(original, self.chat)

    def test_active_chat_cannot_change_instructions(self):
        client = web_app.create_app('test-token').test_client()
        with patch.dict(web_app._ACTIVE_JOBS, {'commands': object()}):
            response = client.post('/api/chats/commands/messages',
                headers={'Authorization': 'Bearer test-token'},
                json={'message': '/instructions set Surprise'})
        self.assertEqual(response.status_code, 409)
        self.assertNotIn('instructions', chat_store.load_chat('commands', 'test'))

    def test_changes_uses_receipts_in_failed_attempts(self):
        self.chat['turns'][0].update(success=False, tool_trace=[{'workspace': {
            'ok': True, 'operation': 'create', 'path': 'test.py', 'diff': '+hello'}}])
        self.assertIn('+hello', execute_command(self.chat, '/changes test.py'))
        self.assertIn('No recorded', execute_command(self.chat, '/changes other.py'))

    def test_commands_stream_without_inference_and_do_not_enter_context(self):
        client = web_app.create_app('test-token').test_client()
        with patch.object(main, 'run', side_effect=AssertionError('No model call')):
            response = client.post('/api/chats/commands/messages', headers={'Authorization': 'Bearer test-token'},
                                   json={'message': '/instructions set Be concise.'})
            events = [json.loads(line) for line in response.data.splitlines()]
        self.assertEqual(response.status_code, 200)
        self.assertTrue(any(e['type'] == 'done' for e in events))
        loaded = chat_store.load_chat('commands', 'test')
        self.assertEqual(loaded['instructions'], 'Be concise.')
        self.assertTrue(loaded['turns'][-1]['command'])
        self.assertFalse(any(m.get('content') == '/instructions set Be concise.'
                             for m in chat_store.context_messages(loaded)[0]))
        with self.assertRaisesRegex(ValueError, 'cannot be retried'):
            web_app.retry_inputs(loaded, len(loaded['turns']) - 1, web_app.retry_key(loaded['turns'][-1]))

    def test_help_context_and_unknown(self):
        self.assertIn('/compact', execute_command(self.chat, '/help'))
        self.assertIn('Estimated input', execute_command(self.chat, '/context'))
        self.assertIn('Unknown command', execute_command(self.chat, '/nonsense'))
