"""Browser disconnects must not discard or cancel an image generation."""
import json
import threading
import unittest
from unittest.mock import patch
from tests import test_web
import web_app


class GenerationResumeTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown
    def test_refresh_replays_image_request_and_stream_without_new_generation(self):
        from PIL import Image
        import io, base64
        image = io.BytesIO()
        Image.new('RGB', (8, 8), 'green').save(image, 'JPEG')
        entered, release, ended = threading.Event(), threading.Event(), threading.Event()
        self.client.post('/api/chats', headers=self.headers, json={'id':'resume-image','model':'test'})
        def run(instruction, model, **kw):
            kw['event_callback']('content', 'partial')
            entered.set()
            release.wait(5)
            try:
                self.assertFalse(kw['cancel_event'].is_set())
                kw['event_callback']('content', ' answer')
                kw['run_details'].update(success=True, instruction=instruction, answer='partial answer',
                    model=model, messages=[{'role':'user','content':instruction,'images':[kw['images'][0]['data']]}])
            finally:
                ended.set()
        with patch.object(web_app.main, 'run', side_effect=run) as runner:
            response=self.client.post('/api/chats/resume-image/messages',headers=self.headers,
                json={'message':'Read photo','images':[{'data':base64.b64encode(image.getvalue()).decode(),'name':'photo.jpg'}]},buffered=False)
            self.assertTrue(entered.wait(2))
            response.close()  # Refresh closes the original connection.
            restored=self.client.get('/api/chats/resume-image',headers=self.headers).get_json()
            self.assertEqual(restored['turns'],[])
            job=restored['generation']
            self.assertEqual(job['text'],'Read photo')
            self.assertTrue(job['previews'][0]['data'])
            url='/api/chats/resume-image/generation/'+job['id']
            self.assertEqual(self.client.get(url).status_code,401)
            duplicate=self.client.post('/api/chats/resume-image/messages',headers=self.headers,json={'message':'duplicate'})
            self.assertEqual(duplicate.status_code,409)
            release.set()
            replay=self.client.get(url,headers=self.headers)
            events=[json.loads(line) for line in replay.get_data(as_text=True).splitlines()]
            self.assertEqual(''.join(e['data'] for e in events if e['type']=='content'),'partial answer')
            self.assertTrue(events[-1]['data']['persisted'])
            self.assertEqual(runner.call_count,1)
            completed=self.client.get('/api/chats/resume-image',headers=self.headers).get_json()
            self.assertIsNone(completed['generation'])
            self.assertEqual(len(completed['turns']),1)

    def test_missing_replay_returns_404(self):
        self.assertEqual(self.client.get('/api/chats/missing/generation/old',headers=self.headers).status_code,404)
