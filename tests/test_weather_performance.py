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


class CurrentWeatherTests(unittest.TestCase):
    question = 'What is the weather like in Yerevan, Margahovit (Armenia) and Saratov (Russia)?'
    places = ('Yerevan', 'Margahovit (Armenia)', 'Saratov (Russia)')

    def run_weather(self, router_disabled, failing_place=None, question=None):
        details = {}
        events = []

        def execute(location, days):
            self.assertEqual(days, 1)
            if location == failing_place:
                return {'ok': False, 'error_code': 'location_unavailable'}
            result = forecast(location)
            result['forecast']['current']['temperature_2m'] = 5
            return result

        tool = unittest.mock.Mock(side_effect=execute)
        with patch.object(main, 'load_tools', return_value=([weather.SCHEMA], {'weather_forecast': tool})), \
             patch.object(main, 'plan_tool_route', return_value={
                 'mode': 'reasoning', 'tool': 'weather_forecast', 'arguments': {'location': '?'}}) as router, \
             patch.object(main, '_ollama_chat') as model:
            answer = main.run(question or self.question, 'test', router_disabled=router_disabled,
                              run_details=details, log_enabled=False, console_output=False,
                              event_callback=lambda kind, data: events.append((kind, data)))
        model.assert_not_called()
        self.assertEqual(''.join(data for kind, data in events if kind == 'content'), answer)
        return answer, details, tool, router

    def test_three_city_coverage_is_identical_in_both_router_modes(self):
        answers = []
        for router_disabled in (False, True):
            answer, details, tool, router = self.run_weather(router_disabled)
            router.assert_not_called()
            self.assertCountEqual(tool.call_args_list, [
                unittest.mock.call(location=place, days=1) for place in self.places])
            for place in self.places:
                self.assertIn(f'| {place} | 5 °C', answer)
            self.assertTrue(details['success'])
            self.assertTrue(details['answer_validated'])
            answers.append(answer)
        self.assertEqual(*answers)

    def test_failed_city_is_visible_and_turn_is_partial(self):
        for router_disabled in (False, True):
            with self.subTest(router_disabled=router_disabled):
                answer, details, _, _ = self.run_weather(router_disabled, self.places[1])
                self.assertIn('| Margahovit (Armenia) | Location could not be verified', answer)
                self.assertIn('| Saratov (Russia) | 5 °C', answer)
                self.assertFalse(details['success'])
                self.assertFalse(details['evidence_sufficient'])
                self.assertEqual(details['stop_reason'], 'weather_partial')

    def test_contradictory_router_result_recovers_literal_location(self):
        answer, details, tool, router = self.run_weather(False, question='Weather in Yerevan?')
        router.assert_called_once()
        tool.assert_called_once_with(location='Yerevan', days=1)
        self.assertIn('| Yerevan | 5 °C', answer)
        self.assertTrue(details['success'])

    def test_ambiguity_prompts_for_a_region_without_displaying_a_forecast(self):
        result = forecast('Springfield')
        result['location'].update(admin1='Illinois', country_code='US', alternatives=[
            {'name': 'Springfield', 'admin1': 'Missouri', 'country_code': 'US'},
        ])
        ambiguous = main.current_weather_evidence(result, 'Springfield')
        answer, complete = main.render_current_weather([ambiguous])
        self.assertFalse(complete)
        self.assertIn('Which region or country', answer)
        self.assertTrue(main.current_weather_evidence(result, 'Springfield (Illinois)')['ok'])

    def test_weather_location_must_come_from_the_request(self):
        prepare = main.prepare_weather_arguments
        self.assertEqual(prepare({'location': 'Россия / Москва'},
                                 'Можешь обновить погоду на часах?'), {})
        self.assertEqual(prepare({'location': 'Moscow'}, 'What is the weather like today?'), {})
        self.assertEqual(prepare({'location': 'Ереван'}, 'Обнови погоду на часах для Еревана'),
                         {'location': 'Ереван'})
        for location in ('Erevan', 'Yerevan', 'Moscow'):
            self.assertEqual(prepare({'location': location, 'days': 1},
                                     'Отправь на часы прогноз погоды в Ереване на сегодня'),
                             {'location': 'Ереване', 'days': 1})
        self.assertEqual(prepare({'location': 'Moscow'}, 'Weather in Yerevan?'),
                         {'location': 'Yerevan'})
        with self.assertRaisesRegex(ValueError, 'Which city'):
            prepare({'location': 'Moscow'}, 'Обнови погоду и для того города')
        prior = [{'role': 'user', 'content': 'Weather in Yerevan?'}]
        self.assertEqual(prepare({'location': 'Moscow'}, 'Update it there', prior),
                         {'location': 'Yerevan'})

    def test_weather_calls_cannot_invent_coordinates(self):
        args = {'location': 'Margahovit', 'latitude': 39, 'longitude': 44}
        self.assertEqual(main.prepare_weather_arguments(args, self.question), {'location': 'Margahovit'})
        self.assertEqual(main.prepare_weather_arguments(args, 'Weather at (39.0, 44.0)?'), args)
        with self.assertRaises(ValueError):
            main.prepare_weather_arguments({'latitude': 39, 'longitude': 44}, self.question)
