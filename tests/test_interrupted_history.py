import base64
import io
import json
import threading
import unittest
from unittest.mock import patch
from PIL import Image
from tests import test_web
import chat_store
import web_app


class InterruptedHistoryTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def test_cancelled_image_request_is_durable_previewable_retryable_and_excluded_from_context(self):
        photo=io.BytesIO();Image.new('RGB',(8,8),'green').save(photo,'JPEG')
        self.client.post('/api/chats',headers=self.headers,json={'id':'interrupted','model':'test'})
        entered=threading.Event()
        def run(instruction, model, **kw):
            kw['event_callback']('thinking','Working through the image')
            kw['event_callback']('content','Partial transcription')
            entered.set()
            self.assertTrue(kw['cancel_event'].wait(3))
            raise InterruptedError('stopped')
        with patch.object(web_app.main,'run',side_effect=run):
            response=self.client.post('/api/chats/interrupted/messages',headers=self.headers,json={
                'message':'Read this','images':[{'data':base64.b64encode(photo.getvalue()).decode(),'name':'photo.jpg'}]},buffered=False)
            self.assertTrue(entered.wait(2))
            durable=chat_store.load_chat('interrupted','test')['turns'][0]
            self.assertEqual(durable['stop_reason'],'generating')
            self.assertTrue(durable['messages'][0]['images'])
            self.client.post('/api/chats/interrupted/cancel',headers=self.headers,json={})
            events=[json.loads(l) for l in response.get_data(as_text=True).splitlines()]
        self.assertTrue(events[-1]['data']['persisted'])
        restored=self.client.get('/api/chats/interrupted',headers=self.headers).get_json()
        self.assertIsNone(restored['generation'])
        turn=restored['turns'][0]
        self.assertEqual(turn['stop_reason'],'cancelled')
        self.assertEqual(turn['answer'],'Partial transcription')
        self.assertEqual(turn['thinking'],'Working through the image')
        self.assertEqual(self.client.get('/api/chats/interrupted/images/0/0',headers=self.headers).status_code,200)
        chat=chat_store.load_chat('interrupted','test')
        self.assertEqual(chat_store.context_messages(chat)[0],[])
        text, images, prior=web_app.retry_inputs(chat,0,turn['retry_key'])
        self.assertEqual(text,'Read this');self.assertTrue(images[0]['data']);self.assertEqual(prior,[])

    def test_loop_failure_preserves_failure_reason_and_partial_thinking(self):
        self.client.post('/api/chats',headers=self.headers,json={'id':'failed-loop','model':'test'})
        def run(*args,**kw):
            kw['event_callback']('thinking','Repeated interpretation')
            raise web_app.main.RepetitionError('Generation stopped because the model entered a repetitive loop.')
        with patch.object(web_app.main,'run',side_effect=run):
            response=self.client.post('/api/chats/failed-loop/messages',headers=self.headers,json={'message':'Read it'})
            events=[json.loads(l) for l in response.get_data(as_text=True).splitlines()]
        self.assertTrue(events[-1]['data']['persisted'])
        turn=self.client.get('/api/chats/failed-loop',headers=self.headers).get_json()['turns'][0]
        self.assertFalse(turn['success']);self.assertEqual(turn['stop_reason'],'repetition')
        self.assertIn('repetitive loop',turn['error']);self.assertEqual(turn['thinking'],'Repeated interpretation')
