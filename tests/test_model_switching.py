import copy
import threading
import unittest
from unittest.mock import patch

import chat_store
import web_app
from tests import test_web


class ModelSwitchTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def seed(self):
        self.client.post('/api/chats', headers=self.headers, json={'id': 'switch', 'model': 'old'})
        chat = chat_store.load_chat('switch', 'old')
        chat.update(title='Existing title', coding_mode=True, context_tokens=4096)
        chat_store.append_turn(chat, {'timestamp': 'original', 'instruction': 'Original question',
            'answer': 'Original answer', 'model': 'old', 'success': True, 'coding_mode': True,
            'attachments': [], 'messages': [{'role': 'user', 'content': 'Original question'},
                                          {'role': 'assistant', 'content': 'Original answer'}]})
        return copy.deepcopy(chat)

    def change(self, model='new'):
        return self.client.patch('/api/chats/switch/model', headers=self.headers, json={'model': model})

    def test_selection_persists_and_followup_uses_new_model_with_original_context(self):
        before = self.seed()
        with patch.object(web_app.main, 'get_installed_models', return_value=['old', 'new']), \
             patch.object(web_app, 'context_memory_plan', return_value={'useful_context_tokens': 8192}):
            response = self.change()
        self.assertEqual(response.status_code, 200)
        after = chat_store.load_chat('switch', 'old')
        self.assertEqual(after['model'], 'new')
        self.assertEqual(after['id'], before['id'])
        self.assertEqual(after['title'], before['title'])
        self.assertEqual(after['turns'], before['turns'])
        self.assertEqual(after['context_tokens'], 8192)
        self.assertTrue(after['coding_mode'])
        def run(instruction, model, **kwargs):
            self.assertEqual(model, 'new')
            self.assertEqual(kwargs['prior_messages'], before['turns'][0]['messages'])
            kwargs['run_details'].update(success=True, answer='Follow-up', model=model,
                messages=[{'role': 'user', 'content': instruction}, {'role': 'assistant', 'content': 'Follow-up'}])
        with patch.object(web_app.main, 'run', side_effect=run):
            response = self.client.post('/api/chats/switch/messages', headers=self.headers, json={'message': 'Continue'})
            response.get_data()
        stored = chat_store.load_chat('switch', 'old')
        self.assertEqual([turn['model'] for turn in stored['turns']], ['old', 'new'])
        self.assertEqual(stored['turns'][0], before['turns'][0])

    def test_rejects_uninstalled_model_bad_input_and_missing_chat_without_changes(self):
        before = self.seed()
        with patch.object(web_app.main, 'get_installed_models', return_value=['old']):
            self.assertEqual(self.change().status_code, 400)
        for body in (None, [], {}, {'model': None}, {'model': ''}, {'model': 'a' * 201}):
            response = self.client.patch('/api/chats/switch/model', headers=self.headers, json=body)
            self.assertEqual(response.status_code, 400)
        self.assertEqual(chat_store.load_chat('switch', 'old'), before)
        response = self.client.patch('/api/chats/missing/model', headers=self.headers, json={'model': 'new'})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.client.patch('/api/chats/switch/model', json={'model': 'new'}).status_code, 401)

    def test_active_generation_is_never_changed_or_cancelled(self):
        before = self.seed()
        cancel = threading.Event()
        web_app._ACTIVE_JOBS['switch'] = cancel
        try:
            with patch.object(web_app.main, 'get_installed_models') as installed:
                self.assertEqual(self.change().status_code, 409)
                installed.assert_not_called()
            self.assertFalse(cancel.is_set())
            self.assertEqual(chat_store.load_chat('switch', 'old'), before)
        finally:
            web_app._ACTIVE_JOBS.pop('switch', None)

    def test_generation_starting_during_metadata_lookup_is_protected(self):
        before = self.seed()
        cancel = threading.Event()
        def capabilities(model):
            web_app._ACTIVE_JOBS['switch'] = cancel
            return {'completion', 'tools'}
        try:
            with patch.object(web_app.main, 'get_installed_models', return_value=['new']), \
                 patch.object(web_app.main, 'get_model_capabilities', side_effect=capabilities):
                self.assertEqual(self.change().status_code, 409)
            self.assertEqual(chat_store.load_chat('switch', 'old'), before)
            self.assertFalse(cancel.is_set())
        finally:
            web_app._ACTIVE_JOBS.pop('switch', None)

    def test_busy_chat_lock_returns_conflict_instead_of_waiting(self):
        self.seed()
        with web_app._chat_lock('switch'), patch.object(web_app.main, 'get_installed_models', return_value=['new']):
            self.assertEqual(self.change().status_code, 409)
