"""Browser disconnects must not discard or cancel an image generation."""
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from tests import test_web
import web_app


class GenerationResumeTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def test_runner_log_progress_is_best_effort_and_bounded(self):
        job=web_app.Generation('test',[],'model',0)
        output=('slot operator(): id 0 | task 42 | new prompt, n_ctx_slot = 4096\n'
                'slot print_timing: id 0 | task 42 | prompt processing, n_tokens = 500, progress = 0.50\n'
                'slot print_timing: id 0 | task 42 | n_gen = 120, tg = 4.25 t/s\n')
        completed=type('Result',(),{'returncode':0,'stdout':output})()
        with patch.object(web_app.subprocess,'run',return_value=completed) as run:
            progress=job.runner_snapshot()
            self.assertEqual(progress['phase'],'buffered_generation')
            self.assertEqual(progress['generated_tokens'],120)
            self.assertTrue(progress['best_effort'])
            self.assertEqual(job.runner_snapshot(),progress)
            self.assertEqual(run.call_count,1)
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

    def test_duplicate_submission_replays_and_survives_loss_of_buffer(self):
        chat_id = 'keyed-send'
        path = f'/api/chats/{chat_id}/messages'
        self.client.post('/api/chats', headers=self.headers, json={'id': chat_id, 'model': 'test'})
        headers = {**self.headers, 'Idempotency-Key': 'send-1'}
        payload = {'message': 'A test', 'raw_mode': True}
        entered, release = threading.Event(), threading.Event()
        def run(instruction, model, **kw):
            kw['event_callback']('content', 'First')
            entered.set()
            release.wait(5)
            kw['run_details'].update(success=True, answer='First', model=model)

        with patch.object(web_app.main, 'run', side_effect=run) as runner:
            first = self.client.post(path, headers=headers, json=payload, buffered=False)
            try:
                self.assertTrue(entered.wait(2))
                generation_id = first.headers['X-Generation-ID']
                first.close()
                conflict = self.client.post(path, headers=headers, json={**payload, 'message': 'different'})
                self.assertEqual(conflict.status_code, 409)
                self.assertEqual(conflict.json['code'], 'idempotency_conflict')
                self.assertEqual(conflict.json['request_id'], conflict.headers['X-Request-ID'])
                with self.app.test_client() as reconnect:
                    duplicate = reconnect.post(path, headers=headers, json=payload, buffered=False)
                    try:
                        self.assertEqual(duplicate.headers['X-Generation-ID'], generation_id)
                        self.assertNotEqual(duplicate.headers['X-Request-ID'], first.headers['X-Request-ID'])
                        release.set()
                        events = [json.loads(line) for line in duplicate.get_data(as_text=True).splitlines()]
                        self.assertEqual(events[-1]['type'], 'done')
                    finally:
                        duplicate.close()
                with web_app._JOBS_GUARD:
                    web_app._GENERATIONS[chat_id].updated -= 3601
                expired = self.client.post(path, headers=headers, json=payload)
                self.assertEqual(expired.json['code'], 'generation_replay_unavailable')
                with web_app._JOBS_GUARD:
                    web_app._GENERATIONS.pop(chat_id)
                restarted = web_app.create_app('test-token').test_client()
                expired = restarted.post(path, headers=headers, json=payload)
                self.assertEqual(expired.status_code, 409)
                self.assertEqual(expired.json['code'], 'generation_replay_unavailable')
                self.assertEqual(expired.json['generation_id'], generation_id)
                self.assertEqual(runner.call_count, 1)
                chat = restarted.get(f'/api/chats/{chat_id}', headers=headers).json
                self.assertEqual(chat['turns'][0]['generation_id'], generation_id)
                retry = restarted.post(path, headers={**headers, 'Idempotency-Key': 'explicit-retry'},
                                       json={'retry_turn': 0, 'retry_key': chat['turns'][0]['retry_key'],
                                             'raw_mode': True})
                retry.get_data()
                self.assertNotEqual(retry.headers['X-Generation-ID'], generation_id)
                self.assertEqual(runner.call_count, 2)
            finally:
                release.set()

    def test_concurrent_submissions_reserve_one_generation(self):
        chat_id = 'simultaneous-send'
        self.client.post('/api/chats', headers=self.headers, json={'id': chat_id, 'model': 'test'})
        headers = {**self.headers, 'Idempotency-Key': 'concurrent-send'}
        validating = threading.Barrier(2, timeout=5)
        def validate(*_):
            validating.wait()
            return 'off'

        def send():
            with self.app.test_client() as client:
                response = client.post(f'/api/chats/{chat_id}/messages', headers=headers,
                                       json={'message': 'One run', 'raw_mode': True})
                events = [json.loads(line) for line in response.get_data(as_text=True).splitlines()]
                return response.status_code, response.headers['X-Generation-ID'], events

        def run(instruction, model, **kw):
            kw['run_details'].update(success=True, answer='One answer', model=model)

        with patch.object(web_app, 'validate_thinking', side_effect=validate), \
             patch.object(web_app.main, 'run', side_effect=run) as runner, \
             ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda _: send(), range(2)))
            self.assertEqual(responses[0], responses[1])
            self.assertEqual(responses[0][0], 200)
            self.assertEqual(responses[0][2][-1]['type'], 'done')
            self.assertEqual(runner.call_count, 1)
