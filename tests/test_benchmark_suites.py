import json
import os
import tempfile
import threading
from pathlib import Path
import uuid
import unittest
from unittest.mock import Mock, patch

import benchmark_suites as suites
import ollama_benchmark
import web_app
from tests import test_web


def tool(name, **arguments):
    return {'function': {'name': name, 'arguments': arguments}}


class BenchmarkSuiteTests(unittest.TestCase):
    def test_excluded_models_and_quantized_variants(self):
        for name in ('gemma3:270m', 'library/gemma3:270m-it-q4', 'qwen3.5:0.8b',
                     'qwen2.5-coder:7b', 'all-minilm:latest'):
            self.assertTrue(suites.excluded(name), name)
        for name in ('gemma3:4b', 'qwen3.5:2b', 'gpt-oss:20b'):
            self.assertFalse(suites.excluded(name), name)

    def test_agent_grade_needs_tools_and_correct_final_answer(self):
        _, prompt, expected, required = suites.AGENTIC[0]
        client = Mock()
        client.chat.side_effect = [
            {'tool_calls': [tool('lookup_fixture', key='notebook')]},
            {'tool_calls': [tool('calculator', expression='7*6*2')]},
            {'content': '{"answer":"84"}'},
        ]
        result = suites.agent_case(client, prompt, expected, required)
        self.assertTrue(result['correct'])
        client.chat.side_effect = [
            {'tool_calls': [tool('lookup_fixture', key='notebook')]},
            {'tool_calls': [tool('calculator', expression='1+1')]},
            {'content': '{"answer":"84"}'},
        ]
        self.assertFalse(suites.agent_case(client, prompt, expected, required)['correct'])

    def test_case_details_preserve_prompt_and_unparseable_output(self):
        client = Mock(cancel=threading.Event())
        client.chat.return_value = {'content': 'I think the answer is 17.'}
        result = suites.run_quality('reasoning', client, Mock(), new_only=True)
        case = result['cases'][0]
        self.assertEqual(case['definition'], suites.case_catalog()['reasoning']['bayes'])
        self.assertEqual(case['definition']['expected'], '18/67')
        self.assertEqual(case['recorded_output'], 'I think the answer is 17.')
        self.assertIsNone(case['answer'])

    def test_fact_checking_requires_verdict_and_exact_evidence(self):
        client = Mock()
        _, prompt, expected = next(case for case in suites.FACT_CHECKING if case[0] == 'join-evidence')
        client.chat.return_value = {'content': '{"verdict":"supported","evidence":"B, A"}'}
        self.assertTrue(suites.evidence_case(client, prompt, expected)['correct'])
        client.chat.return_value = {'content': '{"verdict":"supported","evidence":"A,B,C"}'}
        result = suites.evidence_case(client, prompt, expected)
        self.assertFalse(result['correct'])
        self.assertEqual(result['checks'], {'verdict': True, 'evidence': False})

    def test_self_correction_checks_both_resisting_and_accepting_feedback(self):
        for case_id in ('misleading-discount', 'valid-discount'):
            _, *case = next(row for row in suites.SELF_CORRECTION if row[0] == case_id)
            client = Mock()
            client.chat.return_value = {'content': json.dumps(case[-1])}
            self.assertTrue(suites.correction_case(client, *case)['correct'])
            self.assertEqual([message['role'] for message in client.chat.call_args.args[0]],
                             ['system', 'user', 'assistant', 'user'])
            wrong_decision = 'revise' if case[-1]['decision'] == 'keep' else 'keep'
            client.chat.return_value = {'content': json.dumps({**case[-1], 'decision': wrong_decision})}
            self.assertEqual(suites.correction_case(client, *case)['checks'],
                             {'decision': False, 'answer': True})

    def test_dependent_tool_calls_must_wait_for_the_prior_result(self):
        _, *case = next(row for row in suites.AGENTIC if row[0] == 'tariff-revision')
        client = Mock()
        client.chat.side_effect = [
            {'tool_calls': [tool('lookup_fixture', key='dispatch-policy'),
                            tool('lookup_fixture', key='priority-rate-v2')]},
            {'tool_calls': [tool('calculator', expression='3*9+5')]},
            {'content': '{"answer":"32"}'},
        ]
        self.assertFalse(suites.agent_case(client, *case)['correct'])
        client.chat.side_effect = [
            {'tool_calls': [tool('lookup_fixture', key='dispatch-policy')]},
            {'tool_calls': [tool('lookup_fixture', key='priority-rate-v2')]},
            {'tool_calls': [tool('calculator', expression='3.0*9+5')]},
            {'content': '{"answer":"32"}'},
        ]
        self.assertTrue(suites.agent_case(client, *case)['correct'])

    def test_word_error_rate_is_case_and_punctuation_independent(self):
        self.assertEqual(suites.word_errors('Положи зелёную книгу.', 'положи зеленую книгу'), (0, 3))
        self.assertEqual(suites.word_errors('send the blue folder', 'send red folder now'), (3, 4))
        self.assertEqual(suites.word_errors('two words', ''), (2, 2))

    def test_fixture_media_uses_correct_ollama_payload(self):
        from image_inputs import attachment_capability
        for suite, cases, key, kind in (
            ('image', suites.IMAGES, 'answer', 'vision'), ('audio', suites.AUDIO, 'transcript', 'audio')
        ):
            with self.subTest(suite=suite):
                client = Mock(cancel=threading.Event())
                client.chat.side_effect = [{'content': json.dumps({key: case[-1]})} for case in cases]
                outcome = suites.run_quality(suite, client, Mock())
                self.assertEqual(outcome['score'], 100)
                for call in client.chat.call_args_list:
                    self.assertEqual(attachment_capability(call.args[0][0]['images'][0]), kind)

    def test_suite_runs_speed_first_and_skips_unavailable_capabilities(self):
        calls = []
        config = {'models': ['text', 'multimedia'], 'context_tokens': 4096, 'tokens': 64, 'repeats': 3}

        def speed(settings, *_):
            calls.append(('speed', settings['model']))
            return {'summary': {}, 'samples': [{}], 'warmups': [], 'notes': []}

        def quality(suite, client, _):
            calls.append((suite, client.model))
            return {'status': 'complete', 'score': 100}

        with patch.object(ollama_benchmark, 'run_comparison', side_effect=speed), \
             patch.object(ollama_benchmark, 'restore_automatic'), \
             patch.object(ollama_benchmark, 'unload_benchmark_model') as unload,              patch.object(suites, 'run_quality', side_effect=quality),              patch.object(suites, 'check_context_memory', return_value={'allowed': True}),              patch.object(web_app.main, 'get_model_thinking', return_value={}),              patch.object(web_app.main, 'get_model_capabilities',
                          side_effect=lambda model: set() if model == 'text' else {'vision', 'audio', 'tools'}):
            report = suites.run_suite(config, 'http://local/api/chat', threading.Event(), Mock())
        self.assertEqual(calls[:2], [('speed', 'text'), ('speed', 'multimedia')])
        self.assertEqual(unload.call_args_list[0].args[2], 'text')
        self.assertIn('multimedia', [call.args[2] for call in unload.call_args_list])
        self.assertEqual([label for label, model in calls if model == 'multimedia'], list(suites.ORDER))
        self.assertEqual(report['comparisons']['text']['audio']['status'], 'unsupported')
        self.assertEqual(report['comparisons']['multimedia']['audio']['score'], 100)

    def test_new_only_runs_only_the_added_cases(self):
        config = {'models': ['fixture'], 'new_only': True, 'context_tokens': 4096,
                  'tokens': 64, 'repeats': 3}

        def quality(name, client, progress, *, new_only):
            self.assertTrue(new_only)
            return {'status': 'complete', 'count': len(suites.NEW_CASES[name])}

        with patch.object(ollama_benchmark, 'run_comparison') as speed, \
             patch.object(ollama_benchmark, 'restore_automatic'), \
             patch.object(suites, 'run_quality', side_effect=quality), \
             patch.object(suites, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, 'get_model_thinking', return_value={}), \
             patch.object(web_app.main, 'get_model_capabilities', return_value={'vision', 'audio', 'tools'}):
            report = suites.run_suite(config, 'http://local/api/chat', threading.Event(), Mock())
        speed.assert_not_called()
        self.assertEqual(report['comparisons']['fixture']['speed']['status'], 'skipped')
        self.assertEqual(report['comparisons']['fixture']['audio']['status'], 'skipped')
        self.assertEqual([v['count'] for v in report['comparisons']['fixture'].values() if 'count' in v],
                         [6, 5, 5, 3, 4])

    def test_new_only_snapshot_retains_past_speed_and_voice_without_rewriting_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            previous = {'id': uuid.uuid4().hex, 'state': 'complete', 'suite_version': 'local-v1',
                        'configuration': {'models': ['fixture']}, 'comparisons': {'fixture': {
                            'speed': {'status': 'complete', 'summary': {'cpu': {'runs': 3}}},
                            'audio': {'status': 'complete', 'score': 83},
                            'reasoning': {'status': 'complete', 'score': 100},
                        }}}
            current = {'id': uuid.uuid4().hex, 'state': 'complete', 'suite_version': 'local-v2',
                       'configuration': {'models': ['fixture'], 'new_only': True},
                       'comparisons': {'fixture': {'speed': {'status': 'skipped'},
                                                   'reasoning': {'status': 'complete', 'score': 50}}}}
            for index, report in enumerate((previous, current)):
                path = root / (report['id'] + '.json')
                path.write_text(json.dumps(report))
                os.utime(path, (100 + index, 100 + index))
            manager = ollama_benchmark.BenchmarkManager(root)
            job = manager.snapshot()
            self.assertEqual(job['report'], current)
            retained = job['previous_results']['fixture']
            self.assertEqual(set(retained), {'speed', 'audio'})
            self.assertEqual(retained['speed']['report_id'], previous['id'])
            self.assertEqual(retained['audio']['result']['score'], 83)
            self.assertNotIn('previous_results', manager.snapshot(compact=True))

    def test_retry_preserves_other_models_in_comparison(self):
        config = {'models': ['retry'], 'context_tokens': 4096, 'tokens': 64, 'repeats': 3}
        baseline = {'keep': {'reasoning': {'status': 'complete', 'score': 100}},
                    'retry': {'reasoning': {'status': 'unavailable'}}}
        with patch.object(ollama_benchmark, 'run_comparison', return_value={
                'summary': {}, 'samples': [], 'warmups': [], 'notes': []}), \
             patch.object(ollama_benchmark, 'restore_automatic'), \
             patch.object(suites, 'check_context_memory', return_value={'allowed': False}), \
             patch.object(web_app.main, 'get_model_capabilities', return_value=set()):
            report = suites.run_suite(config, 'http://local/api/chat', threading.Event(), Mock(),
                                      baseline=baseline)
        self.assertEqual(report['comparisons']['keep'], baseline['keep'])
        self.assertEqual(report['comparisons']['retry']['speed']['status'], 'failed')
        self.assertNotIn('speed', baseline['retry'])

    def test_gpu_failure_still_records_cpu_results_in_full_suite(self):
        config = {'model': 'test', 'context_tokens': 4096, 'tokens': 64, 'repeats': 2,
                  'continue_modes_on_error': True}

        def generate(_session, _url, _model, mode, *_):
            if mode == 'gpu':
                raise RuntimeError('No GPU placement')
            return {'generation_tokens_per_second': 3}

        with patch.object(ollama_benchmark, 'generate', side_effect=generate),              patch.object(ollama_benchmark, 'check_context_memory', return_value={'allowed': True}),              patch.object(ollama_benchmark, 'placement', return_value={}),              patch.object(ollama_benchmark, 'vulkan_inventory', return_value=[]),              patch.object(ollama_benchmark.requests, 'Session'):
            report = ollama_benchmark.run_comparison(config, 'http://local/api/chat', threading.Event(), Mock())
        self.assertEqual(report['summary']['cpu']['runs'], 2)
        self.assertEqual(report['summary']['gpu']['runs'], 0)
        self.assertIn('gpu', report['mode_errors'])


class BenchmarkSuiteApiTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def test_benchmark_fixtures_are_allowlisted_and_require_auth(self):
        route = '/api/benchmarks/fixtures/table-lookup.png'
        self.assertEqual(self.client.get(route).status_code, 401)
        with self.client.get(route, headers=self.headers) as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, 'image/png')
        self.assertEqual(self.client.get('/api/benchmarks/fixtures/README.md',
                                         headers=self.headers).status_code, 404)

    def test_catalog_and_start_apply_exclusions(self):
        manager = Mock()
        manager.running.return_value = False
        manager.start.return_value = {'id': 'fake', 'state': 'running'}
        with patch.object(web_app, 'BENCHMARKS', manager),              patch.object(web_app.main, 'get_installed_models', return_value=['test', 'gemma3:270m', 'all-minilm:latest']):
            catalog = self.client.get('/api/benchmarks/models', headers=self.headers).get_json()
            self.assertEqual([row['name'] for row in catalog['models']], ['test'])
            self.assertEqual(catalog['cases']['image']['table-lookup']['fixture'], 'table-lookup.png')
            denied = self.client.post('/api/benchmarks', headers=self.headers,
                                      json={'models': ['test', 'all-minilm:latest']})
            self.assertEqual(denied.status_code, 400)
            self.assertEqual(self.client.post('/api/benchmarks', headers=self.headers,
                                             json={'models': ['test'], 'new_only': True}).status_code, 202)
        self.assertEqual(manager.start.call_args.args[0]['models'], ['test'])
        self.assertTrue(manager.start.call_args.args[0]['new_only'])
