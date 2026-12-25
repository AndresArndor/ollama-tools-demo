import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

from device_registry import DeviceRegistry
from ollama_benchmark import BenchmarkManager
from parallel_benchmark import configuration, summarize_pairs
from processor_mode import Job, ProcessorScheduler, screen_state
from tests import test_web
import web_app


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        manager = BenchmarkManager(self.root)
        self.scheduler = ProcessorScheduler(DeviceRegistry(self.root / 'settings.db'), manager, 'http://fake/api/chat')
        self.scheduler.save(dict(enabled=True, allow_screen_on=True, models=['small:latest']),
                            [{'name': 'small:latest', 'compatible': True}])
        self.scheduler.inventory = Mock(return_value=({'big:latest': {'digest': 'a'},
                                                        'small:latest': {'digest': 'b'}}, 'version'))
        self.report = {'configuration': dict(cpu_model='big:latest', gpu_model='small:latest',
                                              cpu_workload='text', gpu_workload='vision', parallel=True),
                       'state': 'complete', 'ollama_version': 'version',
                       'digests': {'big:latest': 'a', 'small:latest': 'b'},
                       'parallel_result': {'passed': True}}
        manager._saved_reports = Mock(return_value=[(None, self.report)])
        memory = patch('processor_mode.can_share_model_memory', return_value=True)
        self.memory = memory.start()
        self.addCleanup(memory.stop)
        self.scheduler._prepare_gpu = Mock()
        self.cpu = Job('chat', 'big', 4096, 'text')
        self.gpu = Job('camera', 'small', 8192, 'vision')

    def test_first_eligible_waiter_and_memory_guard(self):
        s = self.scheduler
        self.assertEqual(s.acquire(self.cpu), 'cpu')
        older = Job('telegram', 'big', 1024, 'text')
        s.waiting.append(older)
        self.assertEqual(s.acquire(self.gpu), 'gpu')
        self.memory.assert_called_with([('big', 4096), ('small', 8192)], s.url)
        self.memory.return_value = False
        self.assertFalse(s.resize(self.cpu, 8192))
        self.assertEqual(self.cpu.context, 4096)
        self.assertIsNone(s._next())
        self.memory.return_value = True
        s.release(self.cpu)
        self.assertEqual(s._next(), (older, 'cpu'))
        s.release(self.gpu)
        self.assertEqual(s._next(), (older, 'cpu'))

    def test_only_current_passing_workload_and_distinct_models(self):
        s = self.scheduler
        self.assertTrue(s._pair_allowed(self.cpu, self.gpu))
        for job in [Job('camera', 'big:latest', 4096, 'vision'), Job('chat', 'small', 4096, 'text')]:
            self.assertFalse(s._pair_allowed(self.cpu, job))
        self.report['parallel_result']['passed'] = False
        self.assertFalse(s._pair_allowed(self.cpu, self.gpu))
        self.report['parallel_result']['passed'] = True
        self.report['digests']['big:latest'] = 'stale'
        self.assertFalse(s._fits(self.cpu, self.gpu))

    def test_display_gate_and_persistence(self):
        s = self.scheduler
        display = self.root / 'card1-eDP-1'
        display.mkdir()
        self.assertEqual(screen_state(self.root), 'unknown')
        (display / 'status').write_text('connected')
        for power in ('Off', 'On'):
            (display / 'dpms').write_text(power)
            self.assertEqual(screen_state(self.root), power.lower())
        external = self.root / 'card1-HDMI-A-1'
        external.mkdir()
        (external / 'status').write_text('connected')
        (external / 'dpms').write_text('Off')
        self.assertEqual(screen_state(self.root), 'on')
        (display / 'dpms').write_text('Off')
        self.assertEqual(screen_state(self.root), 'off')
        catalog = [{'name': 'small:latest', 'compatible': True}]
        s.save({**s.settings(), 'allow_screen_on': False}, catalog)
        self.assertEqual(ProcessorScheduler(s.registry, s.benchmarks, s.url).settings(), s.settings())
        s.acquire(self.cpu)
        s.waiting.append(self.gpu)
        with patch('processor_mode.screen_state', side_effect=lambda: screen_state(self.root)):
            (external / 'dpms').write_text('On')
            self.assertIsNone(s._next())
            (external / 'dpms').unlink()
            self.assertIsNone(s._next())
            (external / 'dpms').write_text('Off')
            self.assertEqual(s._next(), (self.gpu, 'gpu'))
        s.save({**s.settings(), 'allow_screen_on': True}, catalog)
        for state in ('on', 'off', 'unknown'):
            with patch('processor_mode.screen_state', return_value=state):
                self.assertEqual(s._next(), (self.gpu, 'gpu'))

    def test_legacy_display_setting_keeps_model_selection_and_unrestricted_mode(self):
        s = self.scheduler
        for restricted in (True, False):
            old = dict(enabled=True, screen_on_only=restricted, models=['small:latest'])
            with s.registry.database() as db:
                db.execute("UPDATE metadata SET value=? WHERE key='processor_mode'", (json.dumps(old),))
            restored = ProcessorScheduler(s.registry, s.benchmarks, s.url)
            self.assertEqual(restored.settings(), {**s.settings(), 'allow_screen_on': not restricted})

    def test_failed_placement_requeues_cpu_once(self):
        s = self.scheduler
        s.acquire(self.cpu)
        s._prepare_gpu.side_effect = RuntimeError('GPU unavailable')
        waiting = threading.Event()
        worker = threading.Thread(target=s.acquire, args=(self.gpu,),
                                  kwargs={'status': lambda event, data: waiting.set()
                                          if event == 'processor_queued' else None}, daemon=True)
        with self.assertLogs('processor_mode', level='WARNING'):
            worker.start()
            self.assertTrue(waiting.wait(2))
        self.assertEqual(s.waiting, [self.gpu])
        s.release(self.cpu)
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(s.active, {'cpu': self.gpu})
        s._prepare_gpu.assert_called_once()

    def test_settings_change_wakes_waiter_and_does_not_preempt_running_jobs(self):
        s = self.scheduler
        s.acquire(self.cpu)
        catalog = [{'name':'small:latest', 'compatible':True}]
        s.save({**s.settings(), 'enabled': False}, catalog)
        queued = threading.Event()
        worker = threading.Thread(target=s.acquire, args=(self.gpu,), daemon=True,
                                  kwargs={'status':lambda event, info: queued.set()
                                          if event == 'processor_queued' else None})
        worker.start()
        try:
            self.assertTrue(queued.wait(2))
            s.save({**s.settings(), 'enabled': True}, catalog)
            worker.join(2)
            self.assertFalse(worker.is_alive())
            s.save({**s.settings(), 'enabled': False}, catalog)
            self.assertEqual(s.active, {'cpu': self.cpu, 'gpu': self.gpu})
            self.assertTrue(self.cpu.overlapped)
        finally:
            s.release(self.cpu)
            worker.join(2)
            s.release(self.gpu)

    def test_no_joint_memory_returns_job_to_its_original_position(self):
        s = self.scheduler
        s.acquire(self.cpu)
        self.memory.return_value = False
        queued = threading.Event()
        worker = threading.Thread(target=s.acquire, args=(self.gpu,), daemon=True,
                                  kwargs={'status':lambda event, info: queued.set()
                                          if event == 'processor_queued' else None})
        worker.start()
        try:
            self.assertTrue(queued.wait(2))
            self.assertEqual(s.waiting, [self.gpu])
            self.assertEqual(s.active, {'cpu': self.cpu})
        finally:
            s.release(self.cpu)
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(self.gpu.device, 'cpu')
        s._prepare_gpu.assert_not_called()

    def test_catalog_uses_latest_verified_speed_and_current_digest(self):
        s = self.scheduler
        def speed(model, rate, digest):
            return {'configuration': {'model':model}, 'state':'complete',
                    'samples':[{'verified':True, 'mode':'gpu', 'placement':{'digest':digest}}],
                    'summary':{'gpu':{'generation_tokens_per_second':rate}}}
        s.benchmarks._saved_reports = Mock(return_value=[
            (None, self.report), (None, speed('big:latest', 123, 'outdated')),
            (None, speed('small:latest', 5.2, 'b')), (None, speed('small:latest', 8.5, 'b'))])
        rows = s.catalog(lambda m: {'completion'})
        self.assertEqual([r['gpu_tps'] for r in rows], [5.2, None])
        self.assertTrue(rows[0]['tests'][0]['passed'])
        self.assertTrue(rows[0]['tests'][0]['current'])

    def test_pinned_devices_and_same_model(self):
        s = self.scheduler
        self.assertEqual(s.acquire(self.gpu), 'cpu')
        self.cpu.requested = 'gpu'
        s.waiting.append(self.cpu)
        self.assertIsNone(s._next())
        s.release(self.gpu)
        self.assertEqual(s._next(), (self.cpu, 'gpu'))


class ProcessorApiTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def test_authenticated_preferences_and_validation(self):
        scheduler = self.app.extensions['processor_scheduler']
        path = '/api/settings/processor'
        catalog = [{'name':'tiny','compatible':True},{'name':'embed','compatible':False}]
        with patch.object(scheduler, 'catalog', return_value=catalog):
            self.assertEqual(self.client.get(path).status_code, 401)
            initial = self.client.get(path, headers=self.headers).json['settings']
            self.assertFalse(initial['enabled'])
            self.assertFalse(initial['allow_screen_on'])
            for change in ({'enabled': 1}, {'allow_screen_on': 1}, {'models':['embed']},
                           {'models':['missing']}, {'models':['tiny']*2}):
                self.assertEqual(self.client.put(path, headers=self.headers, json={**initial, **change}).status_code, 400)
            data = {**initial, 'enabled':True, 'allow_screen_on': True, 'models':['tiny']}
            self.assertEqual(self.client.put(path, headers=self.headers, json=data).json['settings'], data)

    def test_chat_waits_server_side_replays_and_cancels(self):
        scheduler = self.app.extensions['processor_scheduler']
        other = Job('camera', 'test', 4096, 'vision')
        scheduler.acquire(other)
        self.addCleanup(scheduler.release, other)
        self.client.post('/api/chats', headers=self.headers, json={'id':'waiting', 'model':'test'})
        path = '/api/chats/waiting'
        with patch.object(web_app.main, 'run') as run:
            response = self.client.post(path + '/messages', headers=self.headers,
                                        json={'message':'Please wait'}, buffered=False)
            identifier = response.headers['X-Generation-ID']
            response.close()
            chat = self.client.get(path, headers=self.headers).json
            self.assertEqual(chat['generation']['id'], identifier)
            self.assertEqual(chat['generation']['text'], 'Please wait')
            self.assertEqual(len(scheduler.snapshot()['waiting']), 1)
            self.client.post(path + '/cancel', headers=self.headers)
            data = self.client.get(path+'/generation/'+identifier, headers=self.headers).data
            events = [json.loads(row) for row in data.splitlines()]
            self.assertEqual(events[0]['data']['message'], 'processor_queued')
            self.assertEqual(events[-1]['type'], 'cancelled')
            self.assertFalse(scheduler.waiting)
            self.assertFalse(self.client.get(path, headers=self.headers).json['turns'][-1]['success'])
            run.assert_not_called()

    def test_camera_and_telegram_share_one_scheduler_and_keep_their_device(self):
        s = self.app.extensions['processor_scheduler']
        cpu = Job('chat', 'writer', 4096, 'text')
        s.acquire(cpu)
        self.addCleanup(s.release, cpu)
        camera = self.app.extensions['camera_monitor']
        bot = self.app.extensions['telegram_bot']
        with patch.object(s, '_pair_allowed', return_value=True), \
             patch.object(s, '_fits', return_value=True), \
             patch.object(s, '_prepare_gpu') as prepare, \
             patch.object(web_app, 'normalize_image', return_value={'data':'fixture'}), \
             patch.object(web_app, 'confirm_camera_match', return_value=True) as confirm, \
             patch.object(web_app.main, '_ollama_chat_once') as stream:
            stream.return_value = {'done': True, 'message': {'content': '{"notify":false,"message":"ok"}'}}
            event = camera.analyze({'model':'tiny','prompt':'describe'}, b'jpeg', [])
            self.assertEqual(event['device'], 'gpu')
            self.assertEqual(stream.call_args.args[1]['options']['num_gpu'], 999)
            self.assertEqual(confirm.call_args.args[-1], 'gpu')
            self.assertEqual(s.active, {'cpu':cpu})
            stream.return_value = {'done':True, 'message':{'content':'hello'}}
            settings = dict(model='tiny', device='auto', max_output_tokens=128, instructions='')
            self.assertEqual(bot.generate(settings, [], 'hi'), 'hello')
            self.assertEqual(stream.call_args.args[1]['options']['num_gpu'], 999)
            self.assertEqual(s.active, {'cpu':cpu})
            self.assertEqual(prepare.call_count, 2)
        s.release(cpu)
        with patch.object(web_app.main, '_ollama_chat_once', return_value={
                'done':True, 'message':{'content':'hello'}}) as stream:
            self.assertEqual(bot.generate(settings, [], 'hi'), 'hello')
            self.assertEqual(stream.call_args.args[1]['options']['num_gpu'], 0)
        self.assertFalse(s.active)

    def test_queued_chat_starts_once_after_camera_release(self):
        s = self.app.extensions['processor_scheduler']
        cpu = Job('camera', 'camera', 4096, 'vision')
        s.acquire(cpu)
        self.addCleanup(s.release, cpu)
        self.client.post('/api/chats', headers=self.headers, json={'id':'queued', 'model':'test'})
        def answer(text, model, **options):
            self.assertEqual(options['device'], 'cpu')
            options['run_details'].update(success=True, answer='complete', messages=[])
        with patch.object(web_app.WatchNotifications, 'send'), patch.object(web_app.main, 'run', side_effect=answer) as run, \
             patch.object(web_app, '_CAMERA_ACTIVE', True):
            path = '/api/chats/queued/messages'
            headers = {**self.headers, 'Idempotency-Key':'queued-post'}
            body = dict(message='queued', raw_mode=True)
            response = self.client.post(path, headers=headers, json=body, buffered=False)
            response.close()
            duplicate = self.client.post(path, headers=headers, json=body, buffered=False)
            self.assertEqual(response.headers['X-Generation-ID'], duplicate.headers['X-Generation-ID'])
            self.assertEqual(len(s.waiting), 1)
            s.release(cpu)
            events = [json.loads(line) for line in duplicate.data.splitlines()]
            self.assertEqual(events[-1]['type'], 'done')
            self.assertTrue(events[-1]['data']['success'])
            self.assertEqual(run.call_count, 1)
            self.assertFalse(s.waiting)

    def test_parallel_benchmark_validation(self):
        with patch.object(web_app.main, 'get_installed_models', return_value=['a','b']), \
             patch.object(web_app.BENCHMARKS, 'start', return_value={'state':'running'}) as start:
            body = dict(parallel=True, cpu_model='a', gpu_model='a', cpu_workload='text', gpu_workload='vision')
            self.assertEqual(self.client.post('/api/benchmarks', headers=self.headers, json=body).status_code, 400)
            body['gpu_model'] = 'b'
            self.assertEqual(self.client.post('/api/benchmarks', headers=self.headers, json=body).status_code, 202)
            self.assertEqual(start.call_args.args[0]['repeats'], 3)
            with self.assertRaises(ValueError):
                configuration(body, ['a','b'], lambda m: {'completion'})


class PairTests(unittest.TestCase):
    def test_speed_alone_or_simultaneous_residency_cannot_qualify(self):
        def row(i, parallel):
            stats = {'generated_tokens':96, 'wall_seconds':10, 'suspended_seconds':0}
            return dict(trial=i, parallel=parallel, first=stats.copy(), second=stats.copy(),
                        seconds=15 if parallel else 20, cold=i==1, overlap_seconds=5)
        rows = [row(i, flag) for i in range(1, 4) for flag in (True, False)]
        self.assertTrue(summarize_pairs(rows)['passed'])
        for field, bad in [('overlap_seconds',0), ('seconds',21)]:
            self.assertFalse(summarize_pairs([{**rows[0], field:bad}, *rows[1:]])['passed'])
        for field, bad in [('wall_seconds',12), ('generated_tokens',50), ('suspended_seconds',5)]:
            self.assertFalse(summarize_pairs([{**rows[0], 'first': {**rows[0]['first'],field:bad}}, *rows[1:]])['passed'])
