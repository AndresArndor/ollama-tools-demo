import threading
import unittest
from unittest.mock import patch

import main
from response_context import compact_weather, weather_comparison
from test_response_context import forecast
from tools import weather_forecast as weather
from weather_batch import fetch_weather_batch


class WeatherPerformanceTests(unittest.TestCase):
    def setUp(self):
        weather._GEOCODE_CACHE.clear()
        weather._FORECAST_CACHE.clear()

    def test_independent_calls_overlap_and_duplicates_execute_once(self):
        barrier = threading.Barrier(2)
        seen = []

        def execute(location):
            seen.append(location)
            barrier.wait(timeout=2)  # Sequential execution would fail.
            return {'ok': True, 'location': location}

        calls = [{'function': {'name': 'weather_forecast', 'arguments': {'location': name}}}
                 for name in ('A', 'B', 'A')]
        results = fetch_weather_batch(calls, execute, weather.SCHEMA, main._validate_arguments,
                                      lambda args: args, {})
        self.assertCountEqual(seen, ['A', 'B'])
        self.assertEqual(len(results), 2)
        self.assertTrue(all(error is None for _, error, _ in results.values()))

    def test_invalid_calls_are_not_prefetched(self):
        execute = unittest.mock.Mock()
        fetch_weather_batch([{'function': {'name': 'weather_forecast',
                                          'arguments': {'days': 'two'}}}],
                            execute, weather.SCHEMA, main._validate_arguments,
                            lambda args: args, {})
        execute.assert_not_called()

    def test_forecast_cache_preserves_retrieval_time_and_copies_results(self):
        with patch.object(weather, '_open_meteo_forecast', return_value={
                'provider': 'Open-Meteo', 'hourly': [], 'daily': []}) as provider:
            first = weather.execute(latitude=40, longitude=44, days=2)
            retrieved = first['forecast']['retrieved_at']
            first['forecast']['daily'].append({'time': 'corrupted'})
            second = weather.execute(latitude=40, longitude=44, days=2)
            self.assertEqual(provider.call_count, 1)
            self.assertFalse(first['forecast']['cache_hit'])
            self.assertTrue(second['forecast']['cache_hit'])
            self.assertEqual(second['forecast']['retrieved_at'], retrieved)
            self.assertEqual(second['forecast']['daily'], [])
            weather.execute(latitude=40, longitude=44, days=3)
            self.assertEqual(provider.call_count, 2)
            self.assertIn('forecast_fetch_seconds', second['timings'])

    def test_cache_expires(self):
        cache = {}
        with patch.object(weather.time, 'monotonic', return_value=10):
            weather._cache_put(cache, 'key', {'data': 1})
        with patch.object(weather.time, 'monotonic', return_value=309):
            self.assertIsNotNone(weather._cache_get(cache, 'key', 300))
        with patch.object(weather.time, 'monotonic', return_value=310):
            self.assertIsNone(weather._cache_get(cache, 'key', 300))

    def test_explicit_country_skips_local_bias_and_reuses_geocoding(self):
        place = {'name': 'Saratov', 'latitude': 51.5, 'longitude': 46, 'country_code': 'RU'}
        with patch.object(weather, '_configured_location', return_value={'country_code': 'AM'}), \
             patch.object(weather, '_open_meteo_geocode', return_value=place) as geocode, \
             patch.object(weather, '_open_meteo_forecast', return_value={'daily': [], 'hourly': []}):
            weather.execute(location='Saratov, Russia')
            second = weather.execute(location='Saratov, Russia')
        geocode.assert_called_once_with('Saratov, Russia', None)
        self.assertTrue(second['location']['geocode_cache_hit'])

    def test_comparison_uses_optional_comfort_fields_without_inventing_them(self):
        a, b = forecast('Saratov'), forecast('Nor Kharberd')
        a['forecast']['daily'][1].update(apparent_temperature_min=-4.0,
                                       apparent_temperature_max=1.2, wind_gusts_10m_max=45.4)
        result = weather_comparison([compact_weather(a, 'tomorrow'), compact_weather(b, 'tomorrow')])
        self.assertIn('Feels like', result)
        self.assertIn('Max precipitation probability', result)
        self.assertIn('-4.0–1.2 °C', result)
        self.assertIn('gusts up to 45.4 km/h', result)
        self.assertIn('unavailable', result)
        self.assertNotIn('| Date |', result)

    def test_thinking_auto_mode_and_override(self):
        self.assertIsNone(main.parse_args(['weather tomorrow']).no_think)
        self.assertFalse(main.parse_args(['--think', 'weather tomorrow']).no_think)
        self.assertTrue(main.parse_args(['--no-think', 'weather tomorrow']).no_think)
