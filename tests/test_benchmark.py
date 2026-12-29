import tempfile
import threading
import time
from pathlib import Path
import unittest
from unittest.mock import Mock,patch
import ollama_benchmark as bench
import web_app
from tests import test_web


class BenchmarkTests(unittest.TestCase):
    def test_comparison_uses_only_verified_samples_and_median(self):
        samples=[{'mode':mode,'verified':True,'generation_tokens_per_second':speed} for mode,speed in [('cpu',2),('cpu',3),('cpu',100),('gpu',6),('gpu',7),('gpu',8)]]
        samples.append({'mode':'gpu','verified':False,'generation_tokens_per_second':10000})
        summary=bench.summarize(samples)
        self.assertEqual(summary['cpu']['generation_tokens_per_second'],3)
        self.assertEqual(summary['gpu']['generation_tokens_per_second'],7)
        self.assertAlmostEqual(summary['gpu_speedup'],2.333)
    def test_wrong_placement_is_not_a_speed_comparison(self):
        session=Mock();session.get.return_value.json.return_value={'models':[{'name':'test','size':100,'size_vram':90}]}
        with self.assertRaisesRegex(RuntimeError,'placement was not observed'):bench.placement(session,'http://local','test','cpu')

    def test_speed_ratio_uses_only_paired_trials(self):
        samples = [{'trial': trial, 'mode': mode, 'verified': True, 'generation_tokens_per_second': rate}
                   for trial, mode, rate in [(1, 'cpu', 2), (1, 'gpu', 4), (2, 'cpu', 20)]]
        summary = bench.summarize(samples)
        self.assertEqual(summary['paired_runs'], 1)
        self.assertEqual(summary['gpu_speedup'], 2)
    def test_manager_reserves_once_and_saves_report(self):
        entered,release=threading.Event(),threading.Event()
        def run(config,url,cancel,update,*,on_output):
            on_output('x' * bench.OUTPUT_TAIL_CHARS)
            on_output('model answer')
            entered.set()
            release.wait(3)
            return {'summary':{'gpu_speedup':2},'samples':[]}
        with tempfile.TemporaryDirectory() as directory,patch.object(bench,'run_comparison',side_effect=run):
            manager=bench.BenchmarkManager(Path(directory));job=manager.start({'model':'test'},'url');self.assertTrue(entered.wait(2))
            output = manager.snapshot()['model_output']
            self.assertEqual(len(output), bench.OUTPUT_TAIL_CHARS)
            self.assertTrue(output.endswith('model answer'))
            with self.assertRaises(RuntimeError):manager.start({'model':'test'},'url')
            release.set()
            for _ in range(200):
                if not manager.running():break
                time.sleep(.01)
            result=manager.snapshot();self.assertEqual(result['state'],'complete');self.assertTrue((Path(directory)/result['report_file']).exists())
            self.assertNotIn('model_output', result['report'])
            restored=bench.BenchmarkManager(Path(directory));self.assertFalse(restored.running());self.assertEqual(restored.snapshot()['id'],job['id'])
    def test_memory_preflight_releases_unrelated_cached_model(self):
        session = Mock()
        session.get.return_value.json.return_value = {'models': [
            {'name': 'laguna:latest'}, {'name': 'qwen:latest'},
        ]}
        with patch.object(bench, 'check_context_memory', side_effect=[
                {'allowed': False}, {'allowed': True}]) as check, \
             patch.object(bench, 'unload_benchmark_model') as unload:
            result = bench.benchmark_memory_check(
                session, 'http://local/api/chat', 'qwen:latest', 4096,
                threading.Event(), Mock())
        self.assertTrue(result['allowed'])
        unload.assert_called_once_with(session, 'http://local/api/chat', 'laguna:latest')
        self.assertEqual(check.call_count, 2)

    def test_preflight_waits_after_previous_runner_disappears(self):
        session = Mock()
        session.get.return_value.json.return_value = {'models': []}
        cancel = Mock(spec=threading.Event)
        cancel.is_set.return_value = False
        cancel.wait.return_value = False
        blocked = {'allowed': False, 'reason': 'Insufficient available RAM'}
        with patch.object(bench, 'check_context_memory', side_effect=[
                blocked, blocked, {'allowed': True}]), \
             patch.object(bench, 'unload_benchmark_model') as unload:
            result = bench.benchmark_memory_check(
                session, 'http://local/api/chat', 'qwen:latest', 4096, cancel, Mock())
        self.assertTrue(result['allowed'])
        cancel.wait.assert_called_once_with(0.5)
        unload.assert_not_called()

    def test_preflight_stays_blocked_at_deadline_and_honors_cancel(self):
        session = Mock()
        session.get.return_value.json.return_value = {'models': []}
        blocked = {'allowed': False, 'reason': 'Insufficient available RAM'}
        args = (session, 'http://local/api/chat', 'qwen:latest', 4096, threading.Event(), Mock())
        with patch.object(bench, 'check_context_memory', return_value=blocked):
            with patch.object(bench.time, 'monotonic', side_effect=[1, 11]):
                self.assertEqual(bench.benchmark_memory_check(*args), blocked)
            args[4].set()
            with self.assertRaises(bench.BenchmarkCancelled):
                bench.benchmark_memory_check(*args)

    def test_wrong_context_is_rejected(self):
        session=Mock();session.get.return_value.json.return_value={'models':[{'name':'test','size':100,'size_vram':0,'context_length':16384}]}
        with self.assertRaisesRegex(RuntimeError,'requested context'):
            bench.placement(session,'http://local','test','cpu',4096)

    def test_warmups_are_excluded_and_orders_alternate(self):
        config={'model':'test','context_tokens':4096,'tokens':64,'repeats':2};cancel=threading.Event();calls=[]
        def gen(session,url,model,mode,prompt,context,tokens,event):
            calls.append((mode,prompt,tokens));return {'generation_tokens_per_second':3 if mode=='cpu' else 6}
        with patch.object(bench.requests,'Session') as session,patch.object(bench,'vulkan_inventory',return_value=[]),patch.object(bench,'check_context_memory',return_value={'allowed':True}),patch.object(bench,'generate',side_effect=gen),patch.object(bench,'placement',return_value={}):
            report=bench.run_comparison(config,'http://local/api/chat',cancel,lambda *a:None)
        self.assertEqual(len(report['samples']),4);self.assertEqual(len(report['warmups']),4)
        rows=[c for c in calls if c[2]==64];self.assertEqual([c[0] for c in rows],['cpu','gpu','gpu','cpu'])
        self.assertEqual(rows[0][1],rows[1][1]);self.assertEqual(rows[2][1],rows[3][1])
        self.assertEqual(report['summary']['gpu_speedup'],2)

class BenchmarkApiTests(unittest.TestCase):
    setUp=test_web.WebApiTests.setUp
    tearDown=test_web.WebApiTests.tearDown
    def test_auth_and_chat_exclusion(self):
        manager=Mock();manager.running.return_value=True
        with patch.object(web_app,'BENCHMARKS',manager):
            self.assertEqual(self.client.get('/api/benchmarks/current').status_code,401)
            self.client.post('/api/chats',headers=self.headers,json={'id':'bench-chat','model':'test'})
            response=self.client.post('/api/chats/bench-chat/messages',headers=self.headers,json={'message':'hello'})
            self.assertEqual(response.status_code,409);self.assertIn('benchmark',response.get_json()['error'])
    def test_start_rejects_chat_activity_and_invalid_sizes(self):
        with patch.object(web_app.main,'get_installed_models',return_value=['test']), \
             patch.object(web_app.main,'get_model_capabilities',return_value={'completion'}):
            self.assertEqual(self.client.post('/api/benchmarks',headers=self.headers,json={'model':'test','tokens':999}).status_code,400)
            web_app._ACTIVE_JOBS['active-test']=threading.Event()
            try:self.assertEqual(self.client.post('/api/benchmarks',headers=self.headers,json={'model':'test'}).status_code,409)
            finally:web_app._ACTIVE_JOBS.pop('active-test',None)
