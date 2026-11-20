import threading
import unittest
from unittest.mock import patch

import chat_store
import test_web
import web_app


class BulkDeletionTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def create(self, *ids):
        for chat_id in ids:
            response = self.client.post('/api/chats', headers=self.headers, json={'id': chat_id})
            self.assertEqual(response.status_code, 201)

    def delete(self, ids):
        return self.client.post('/api/chats/delete', headers=self.headers, json={'ids': ids})

    def test_only_selected_chats_are_deleted_and_duplicates_are_harmless(self):
        self.create('one', 'two', 'three')
        result = self.delete(['one', 'three', 'one']).get_json()
        self.assertEqual(result['deleted'], ['one', 'three'])
        self.assertEqual(result['failed'], [])
        self.assertTrue(chat_store.chat_path('two').exists())
        self.assertFalse(chat_store.chat_path('one').exists())

    def test_all_requires_explicit_snapshot_and_leaves_new_chats(self):
        self.create('one', 'two')
        ids = [chat['id'] for chat in chat_store.list_chats()]
        self.create('created-after-confirmation')
        self.assertCountEqual(self.delete(ids).get_json()['deleted'], ['one', 'two'])
        self.assertTrue(chat_store.chat_path('created-after-confirmation').exists())

    def test_auth_and_whole_request_validation_precede_deletion(self):
        self.create('one')
        self.assertEqual(self.client.post('/api/chats/delete', json={'ids': ['one']}).status_code, 401)
        for ids in ([], ['one', '../escape'], ['one', 123], 'one', ['x'] * 2001):
            self.assertEqual(self.delete(ids).status_code, 400)
            self.assertTrue(chat_store.chat_path('one').exists())

    def test_active_chat_is_skipped_while_idle_chat_is_deleted(self):
        self.create('active-bulk', 'idle')
        with web_app._JOBS_GUARD:
            web_app._ACTIVE_JOBS['active-bulk'] = threading.Event()
        try:
            result = self.delete(['active-bulk', 'idle']).get_json()
            self.assertEqual(result['deleted'], ['idle'])
            self.assertEqual(result['failed'][0]['reason'], 'busy')
            self.assertTrue(chat_store.chat_path('active-bulk').exists())
            self.assertEqual(self.client.delete('/api/chats/active-bulk', headers=self.headers).status_code, 409)
        finally:
            with web_app._JOBS_GUARD:
                web_app._ACTIVE_JOBS.pop('active-bulk', None)

    def test_missing_files_and_io_failures_are_reported_individually(self):
        self.create('good', 'bad')
        original = web_app.delete_chat
        def delete(chat_id):
            if chat_id == 'bad':
                raise RuntimeError('Permission denied')
            return original(chat_id)
        with patch.object(web_app, 'delete_chat', side_effect=delete):
            result = self.delete(['missing', 'good', 'bad']).get_json()
        self.assertEqual(result['deleted'], ['good'])
        self.assertEqual(result['missing'], ['missing'])
        self.assertEqual(result['failed'][0]['error'], 'Permission denied')
        self.assertTrue(chat_store.chat_path('bad').exists())

    def test_locked_chat_returns_immediately_instead_of_waiting(self):
        self.create('locked-bulk')
        lock = web_app._chat_lock('locked-bulk')
        lock.acquire()
        try:
            result = self.delete(['locked-bulk']).get_json()
            self.assertEqual(result['failed'][0]['reason'], 'busy')
        finally:
            lock.release()
