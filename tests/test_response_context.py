"""Regression coverage for multi-place forecasts overflowing Ollama context."""
import copy
import json
import unittest
from unittest.mock import patch

import main
from response_context import budget_payload, compact_weather, weather_comparison
from tools.weather_forecast import SCHEMA


def forecast(name, low=6.1, high=11.9, wind=5.8, probability=65):
    return {
        'ok': True, 'requested_location': name,
        'location': {'name': name, 'resolution_source': 'OpenStreetMap Nominatim'},
        'resolution_failures': ['geocoder timed out, fallback succeeded'],
        'limitations': 'IP-derived locations are approximate.',
        'forecast': {
            'current': {'time': '2026-11-05T02:30'},
            'timezone': 'Asia/Yerevan',
            'units': {'temperature': '°C', 'wind': 'km/h'},
            'source_url': 'https://open-meteo.com/en/docs',
            'hourly': [{'time': '2026-11-06T10:00', 'temperature_2m': 9.4}] * 48,
            'daily': [
                {'time': '2026-11-05', 'temperature_2m_max': 17.9},
                {'time': '2026-11-06', 'temperature_2m_min': low,
                 'temperature_2m_max': high, 'wind_speed_10m_max': wind,
                 'precipitation_probability_max': probability, 'condition': 'overcast'},
            ],
        },
    }


class ContextTests(unittest.TestCase):
    def setUp(self):
        router = patch.object(main, 'plan_tool_route', return_value={'mode': 'reasoning'})
        router.start(); self.addCleanup(router.stop)

    def test_budget_counts_schemas_and_reserves_output_without_mutation(self):
        payload = {'messages': [{'role': 'user', 'content': 'hello'}],
                   'tools': [{'description': 'x' * 16000}],
                   'options': {'num_ctx': 4096, 'num_predict': 2048}}
        original = copy.deepcopy(payload)
        with self.assertRaisesRegex(ValueError, 'context budget'):
            budget_payload(payload)
        self.assertEqual(payload, original)
        payload['options']['num_ctx'] = 16384
        self.assertEqual(budget_payload(payload)['options']['num_ctx'], 16384)

    def test_budget_never_drops_original_task_for_protocol_corrections(self):
        payload = {'messages': [{'role': 'user', 'content': 'x' * 16000},
                                {'role': 'user', 'content': 'Protocol correction'}],
                   'options': {'num_ctx': 4096, 'num_predict': 2048}}
        with self.assertRaises(ValueError):
            budget_payload(payload)

    def test_tomorrow_summary_preserves_date_units_source_and_original(self):
        raw = forecast('Nor Kharberd, Armenia')
        summary = compact_weather(raw, 'Which place is more pleasing tomorrow?')
        self.assertEqual(summary['target_date'], '2026-11-06')
        self.assertEqual(len(summary['forecast']['daily']), 1)
        self.assertNotIn('hourly', summary['forecast'])
        self.assertFalse(summary['location_is_approximate'])
        self.assertNotIn('IP', summary['limitations'])
        self.assertNotIn('resolution_failures', summary)
        self.assertEqual(len(raw['forecast']['hourly']), 48)
        self.assertEqual(summary['forecast']['units']['wind'], 'km/h')
        self.assertIn('source_url', summary['forecast'])

    def test_hourly_request_retains_hourly_data(self):
        summary = compact_weather(forecast('A'), 'How will temperatures change tomorrow?', detail='hourly')
        self.assertIn('hourly', summary['forecast'])

    def test_weather_detail_comes_from_the_tool_argument(self):
        raw = forecast('A')
        raw['watch_delivery'] = {'error': 'Could not connect'}
        daily = compact_weather(raw, 'hourly weather', detail='daily')
        self.assertNotIn('hourly', daily['forecast'])
        self.assertEqual(daily['watch_delivery'], raw['watch_delivery'])
        self.assertIn('hourly', raw['forecast'])

    def test_bip_forecast_is_compacted_before_answer_generation(self):
        from tools import watch_weather

        raw = forecast('A')
        raw['watch_delivery'] = {'status': 'sent', 'display_confirmed': False}
        for detail in ('daily', 'hourly'):
            with self.subTest(detail=detail):
                call = {'message': {'role': 'assistant', 'content': '', 'tool_calls': [{
                    'function': {'name': 'watch_weather', 'arguments': {'detail': detail}},
                }]}}
                final = {'message': {'role': 'assistant', 'content': 'Forecast ready.'}}
                tool = unittest.mock.Mock(return_value=raw)
                with patch.object(main, 'DiagnosticLog'), \
                     patch.object(main, 'load_tools', return_value=([watch_weather.SCHEMA],
                                  {'watch_weather': tool})), \
                     patch.object(main, '_ollama_chat', side_effect=[call, final]) as model:
                    main.run('Update weather on my watch', 'test', router_disabled=True,
                             log_enabled=False, console_output=False)
                tool.assert_called_once_with(detail=detail)
                payload = model.call_args.args[1]
                evidence = next(json.loads(message['content']) for message in payload['messages']
                                if message['role'] == 'tool')
                self.assertEqual('hourly' in evidence['forecast'], detail == 'hourly')
                self.assertEqual(evidence['watch_delivery'], raw['watch_delivery'])

    def test_current_request_preserves_current_observations(self):
        summary = compact_weather(forecast('A'), 'current weather')
        self.assertIn('current', summary['forecast'])

    def test_over_budget_request_never_reaches_transport(self):
        session = unittest.mock.Mock()
        with self.assertRaises(main.OllamaError):
            main._ollama_chat(session, {
                'messages': [{'role': 'user', 'content': 'x' * 16000}],
                'options': {'num_ctx': 4096, 'num_predict': 2048}}, 10)
        session.post.assert_not_called()

    def test_each_place_uses_its_own_local_date(self):
        raw = forecast('A')
        raw['forecast']['current']['time'] = '2026-11-04T23:30'
        self.assertEqual(compact_weather(raw, 'tomorrow')['target_date'], '2026-11-05')

    def test_missing_day_or_duplicate_location_cannot_produce_comparison(self):
        a = compact_weather(forecast('A'), 'tomorrow')
        self.assertIsNone(weather_comparison([a, a]))
        b = compact_weather(forecast('B'), 'tomorrow')
        b['forecast']['daily'] = []
        self.assertIsNone(weather_comparison([a, b]))

    def test_failed_chat_scenario_uses_verified_comparison_in_one_model_call(self):
        names = ['Saratov, Russia', 'Nor Kharberd, Armenia']
        results = [forecast(names[0], 0.3, 4.7, 16.7, 28), forecast(names[1])]
        call = {'message': {'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': str(i), 'function': {'name': 'weather_forecast',
             'arguments': {'location': name, 'days': 2}}} for i, name in enumerate(names)]}}
        details = {}
        with patch.object(main, 'DiagnosticLog'), \
             patch.object(main, 'load_tools', return_value=([SCHEMA], {
                 'weather_forecast': unittest.mock.Mock(side_effect=results)})), \
             patch.object(main, '_ollama_chat', return_value=call) as model:
            answer = main.run('Use weather_forecast for Saratov, Russia, and Nor Kharberd, Armenia; '
                              'where is more pleasing tomorrow?', 'test', think=False,
                              max_tool_iterations=1, log_enabled=False,
                              console_output=False, run_details=details)
        self.assertEqual(model.call_count, 1)
        self.assertIn('0.3–4.7 °C', answer)
        self.assertIn('6.1–11.9 °C', answer)
        self.assertIn('5.8 km/h', answer)
        self.assertIn('favor Nor Kharberd, Armenia', answer)
        self.assertNotIn('IP-derived', answer)
        self.assertTrue(details['success'])
        self.assertEqual(details['stop_reason'], 'completed')
        self.assertEqual(details['messages'][-1]['content'], answer)
        self.assertEqual(model.call_args.args[1]['options']['num_ctx'], 16384)


class ForecastRecoveryTests(unittest.TestCase):
    def setUp(self):
        router = patch.object(main, 'plan_tool_route', return_value={'mode': 'reasoning'})
        router.start(); self.addCleanup(router.stop)

    question = ('Use weather_forecast for Saratov, Russia, and Nor Kharberd, Armenia; '
                'where is more pleasing tomorrow?')
    names = ['Saratov, Russia', 'Nor Kharberd, Armenia']

    def run_scenario(self, outputs):
        call = {'message': {'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': str(i), 'function': {'name': 'weather_forecast',
             'arguments': {'location': name, 'days': 1}}} for i, name in enumerate(self.names)]}}
        details, events = {}, []
        from collections import defaultdict, deque
        responses = defaultdict(deque)
        for output in outputs:
            responses[output['requested_location']].append(output)
        tool = unittest.mock.Mock(side_effect=lambda **args: responses[args['location']].popleft())
        with patch.object(main, 'DiagnosticLog'), \
             patch.object(main, 'load_tools', return_value=([SCHEMA], {'weather_forecast': tool})), \
             patch.object(main, '_ollama_chat', return_value=call) as model:
            answer = main.run(self.question, 'test', think=False, log_enabled=False,
                              console_output=False, run_details=details,
                              event_callback=lambda kind, data: events.append((kind, data)))
        self.assertEqual(model.call_count, 1)  # Never invoke unsupported model synthesis.
        self.assertEqual(''.join(data for kind, data in events if kind == 'content'), answer)
        return answer, details, tool

    def test_one_day_arguments_are_corrected_before_fetch(self):
        answer, details, tool = self.run_scenario([forecast(self.names[0]), forecast(self.names[1])])
        self.assertEqual([call.kwargs['days'] for call in tool.call_args_list], [2, 2])
        self.assertTrue(details['answer_validated'])
        self.assertTrue(details['success'])
        self.assertEqual(sum(t['status'] == 'forecast_horizon_corrected'
                             for t in details['tool_trace']), 2)
        self.assertIn('2026-11-06', answer)

    def test_missing_date_recovers_once_with_larger_horizon(self):
        missing = forecast(self.names[0])
        missing['forecast']['daily'] = missing['forecast']['daily'][:1]
        answer, details, tool = self.run_scenario([
            missing, forecast(self.names[0]), forecast(self.names[1])])
        self.assertEqual([call.kwargs['days'] for call in tool.call_args_list
                          if call.kwargs['location'] == self.names[0]], [2, 3])
        self.assertTrue(details['success'])
        self.assertIn('forecast_coverage_retry', [t['status'] for t in details['tool_trace']])

    def test_failed_recovery_returns_partial_evidence_and_is_unsuccessful(self):
        missing = forecast(self.names[0])
        missing['forecast']['daily'] = missing['forecast']['daily'][:1]
        answer, details, tool = self.run_scenario([missing, missing, forecast(self.names[1])])
        self.assertEqual(tool.call_count, 3)
        self.assertFalse(details['success'])
        self.assertFalse(details['evidence_sufficient'])
        self.assertFalse(details['answer_validated'])
        self.assertEqual(details['stop_reason'], 'missing_forecast_date')
        self.assertIn('cannot make a supported comparison', answer)
        self.assertIn('Nor Kharberd, Armenia, 2026-11-06: 6.1–11.9 °C', answer)
        self.assertNotIn('-3', answer)

    def test_compaction_reports_missing_date_without_discarding_evidence(self):
        raw = forecast('A')
        raw['forecast']['daily'] = raw['forecast']['daily'][:1]
        result = compact_weather(raw, 'tomorrow')
        self.assertFalse(result['ok'])
        self.assertEqual(result['error_code'], 'missing_forecast_date')
        self.assertEqual(result['available_dates'], ['2026-11-05'])
        self.assertEqual(len(result['forecast']['daily']), 1)

    def test_missing_measurement_is_not_complete_evidence(self):
        raw = forecast('A')
        del raw['forecast']['daily'][1]['wind_speed_10m_max']
        self.assertFalse(compact_weather(raw, 'tomorrow')['ok'])


