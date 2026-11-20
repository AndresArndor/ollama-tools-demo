import unittest
from unittest.mock import Mock, patch

import requests
import system_metrics as metrics
import test_web
import web_app


class TelemetryTests(unittest.TestCase):
    def test_cpu_delta_excludes_idle_and_handles_counter_reset(self):
        self.assertEqual(metrics.cpu_delta((100, 40, 5), (200, 70, 15)), (70, 10))
        self.assertEqual(metrics.cpu_delta(None, (200, 70, 15)), (None, None))
        self.assertEqual(metrics.cpu_delta((100, 40, 5), (100, 40, 5)), (None, None))
        self.assertEqual(metrics.cpu_delta((100, 40, 5), (50, 20, 2)), (None, None))

    def test_guest_time_is_not_double_counted(self):
        text = 'cpu 10 0 5 50 5 1 1 0 1000 1000\ncpu0 10 0 5 50 5 1 1 0 1000 1000\nbtime 100\n'
        with patch.object(metrics, 'read_text', return_value=text):
            data = metrics.read_cpu()
        self.assertEqual(data['cpu'], (72, 55, 5))
        self.assertEqual(set(data), {'cpu', 'cpu0'})

    def test_memory_available_is_distinct_from_free_and_swap_is_computed(self):
        text = 'MemTotal: 1000 kB\nMemAvailable: 600 kB\nMemFree: 100 kB\nSwapTotal: 500 kB\nSwapFree: 200 kB\n'
        with patch.object(metrics, 'read_text', return_value=text):
            data = metrics.memory_snapshot()
        self.assertEqual(data['used_bytes'], 400 * 1024)
        self.assertEqual(data['available_bytes'], 600 * 1024)
        self.assertEqual(data['free_bytes'], 100 * 1024)
        self.assertEqual(data['swap_used_bytes'], 300 * 1024)

    def test_rates_do_not_turn_resets_or_new_devices_into_spikes(self):
        self.assertEqual(metrics.rate(100, 300, 2), 100)
        self.assertIsNone(metrics.rate(300, 100, 2))
        self.assertIsNone(metrics.rate(None, 300, 2))
        self.assertIsNone(metrics.rate(100, 300, 0))

    def test_missing_os_files_are_unavailable_not_fake_zeroes(self):
        with patch.object(metrics, 'read_text', return_value=''):
            self.assertEqual(metrics.read_cpu(), {})
            self.assertIsNone(metrics.memory_snapshot()['total_bytes'])
            self.assertEqual(metrics.pressure(), {})

    def test_ollama_errors_do_not_break_host_telemetry_and_are_cached(self):
        sampler = metrics.SystemMetrics()
        with patch.object(metrics.requests, 'get', side_effect=requests.ConnectionError('offline')) as call:
            a = sampler.running_models('http://localhost:11434/api/chat')
            b = sampler.running_models('http://localhost:11434/api/chat')
        self.assertFalse(a['available'])
        self.assertEqual(a, b)
        self.assertEqual(call.call_count, 1)

    def test_sample_cache_and_first_second_sample_cpu(self):
        sampler = metrics.SystemMetrics()
        with patch.object(sampler, 'running_models', return_value={'available': True, 'models': []}) as models, \
             patch.object(metrics, 'read_cpu', side_effect=[{'cpu': (100, 40, 5)}, {'cpu': (200, 70, 15)}]), \
             patch.object(metrics.time, 'monotonic', return_value=100) as clock:
            first = sampler.sample('http://localhost/api/chat', '.')
            self.assertIsNone(first['cpu']['busy_percent'])
            first['cpu']['busy_percent'] = 999
            cached = sampler.sample('http://localhost/api/chat', '.')
            self.assertIsNone(cached['cpu']['busy_percent'])
            clock.return_value = 101
            second = sampler.sample('http://localhost/api/chat', '.')
            self.assertEqual(second['cpu']['busy_percent'], 70)
            self.assertEqual(models.call_count, 2)


class TelemetryApiTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def test_requires_auth_before_sampling_and_forbids_browser_caching(self):
        with patch.object(web_app.METRICS, 'sample', return_value={'cpu': {'busy_percent': 20}}) as sample:
            self.assertEqual(self.client.get('/api/system/metrics').status_code, 401)
            sample.assert_not_called()
            response = self.client.get('/api/system/metrics', headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['Cache-Control'], 'no-store')
        self.assertIn('active_requests', response.get_json())
        self.assertIn('waiting_for_context', response.get_json())
        self.assertIn('token_meters', response.get_json())
