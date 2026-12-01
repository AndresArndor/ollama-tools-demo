import json
import threading
import unittest
from unittest.mock import Mock, patch
from tests import test_web
import chat_store
import chat_titles
import web_app


class TitleTests(unittest.TestCase):
    def test_title_request_is_short_text_only_and_handles_failure(self):
        response=Mock();response.json.return_value={'message':{'content':'"Russian handwriting transcription"'}}
        status = Mock()
        status.json.return_value = {'models': [
            {'name': 'vision-model:latest', 'context_length': 16384, 'size_vram': 0}]}
        options = {'context_tokens': 16384, 'keep_alive': '20m'}
        args = ('vision-model', 'Can you explain rain?', 'answer', 'http://local/api/chat', 'cpu')
        with patch.object(chat_titles.requests, 'get', return_value=status), \
             patch.object(chat_titles.requests,'post',return_value=response) as post:
            title=chat_titles.generate_title(*args, **options)
            self.assertEqual(title,'Russian handwriting transcription')
            payload=post.call_args.kwargs['json']
            self.assertFalse(payload['think']);self.assertFalse(payload['stream'])
            self.assertLessEqual(payload['options']['num_predict'],32)
            self.assertEqual(payload['options']['num_ctx'], 16384)
            self.assertEqual(payload['keep_alive'], '20m')
            self.assertTrue(all('images' not in m for m in payload['messages']))
            chat_titles.generate_title(*args, **options, thinking_modes=['low', 'medium', 'high'])
            self.assertEqual(post.call_args.kwargs['json']['think'], 'low')
            post.side_effect = chat_titles.requests.Timeout
            self.assertEqual(chat_titles.generate_title(*args, **options), 'explain rain?')
            post.reset_mock()
            self.assertEqual(chat_titles.generate_title(*args, **{**options, 'context_tokens': 2048}),
                             'explain rain?')
            self.assertEqual(chat_titles.generate_title(*args, **{**options, 'keep_alive': '0'}),
                             'explain rain?')
            post.assert_not_called()
        self.assertLessEqual(len(chat_titles.clean_title('word '*100)),80)


class AutoTitleApiTests(unittest.TestCase):
    setUp=test_web.WebApiTests.setUp
    tearDown=test_web.WebApiTests.tearDown
    def test_first_success_names_chat_once_and_keeps_id(self):
        self.client.post('/api/chats',headers=self.headers,json={'id':'original-id','model':'test'})
        renamed=threading.Event()
        def title(*args, **kwargs):renamed.set();return 'How rain forms'
        def run(instruction,model,**kw):kw['run_details'].update(success=True,instruction=instruction,answer='Water condenses.',model=model,messages=[],context_tokens=16384)
        with patch.object(web_app,'generate_title',side_effect=title) as generate, patch.object(web_app.main,'run',side_effect=run):
            self.client.post('/api/chats/original-id/messages',headers=self.headers,json={'message':'Why does it rain?'}).get_data()
            self.assertTrue(renamed.wait(2))
            import time
            for _ in range(200):
                if 'original-id' not in web_app._TITLE_JOBS:break
                time.sleep(.01)
            chat=self.client.get('/api/chats/original-id',headers=self.headers).get_json()
            self.assertEqual(chat['id'],'original-id');self.assertEqual(chat['title'],'How rain forms')
            self.assertEqual(self.client.get('/api/chats',headers=self.headers).get_json()['chats'][0]['title'],'How rain forms')
            self.assertEqual(generate.call_args.kwargs['context_tokens'], 16384)
            self.assertEqual(generate.call_args.kwargs['keep_alive'], '15m')
            self.client.post('/api/chats/original-id/messages',headers=self.headers,json={'message':'And snow?'}).get_data()
            self.assertEqual(generate.call_count,1)
            self.assertTrue(chat_store.chat_path('original-id').exists())

    def test_interruption_does_not_name_chat(self):
        self.client.post('/api/chats',headers=self.headers,json={'id':'no-title','model':'test'})
        with patch.object(web_app.main,'run',side_effect=InterruptedError):
            self.client.post('/api/chats/no-title/messages',headers=self.headers,json={'message':'Question'}).get_data()
        self.assertNotIn('title',chat_store.load_chat('no-title','test'))
