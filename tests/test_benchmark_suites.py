import json
import os
import tempfile
import threading
from pathlib import Path
import uuid
import unittest
from unittest.mock import Mock, patch

import benchmark_suites as suites
from benchmark_coding import coding_matches
import ollama_benchmark
import web_app
from tests import test_web


def tool(name, **arguments):
    return {'function': {'name': name, 'arguments': arguments}}


class BenchmarkSuiteTests(unittest.TestCase):
    def test_agent_grade_needs_tools_and_correct_final_answer(self):
        _, prompt, expected, required = suites.AGENTIC[0]
        client = Mock()
        client.chat.side_effect = [
            {'tool_calls': [tool('lookup_fixture', key='notebook')]},
            {'tool_calls': [tool('calculator', expression='7*6*2')]},
            {'content': '84'},
            {'content': '{"answer":84}'},
        ]
        result = suites.agent_case(client, prompt, expected, required)
        self.assertTrue(result['correct'])
        client.chat.side_effect = [
            {'tool_calls': [tool('lookup_fixture', key='notebook')]},
            {'tool_calls': [tool('calculator', expression='1+1')]},
            {'content': '84'},
            {'content': '{"answer":84}'},
        ]
        self.assertFalse(suites.agent_case(client, prompt, expected, required)['correct'])

    def test_native_tool_score_distinguishes_a_recoverable_text_call(self):
        _, *case = next(row for row in suites.AGENTIC if row[0] == 'easy-lookup-price')
        client = Mock()
        client.chat.return_value = {'content': '{"name":"lookup_fixture","arguments":{"key":"notebook"}}'}
        result = suites.agent_case(client, *case)
        self.assertFalse(result['correct'])
        self.assertEqual(result['recoverable_text_tool_call'], 'lookup_fixture')

    def test_assisted_agent_recovers_valid_text_call_and_formats_final_answer(self):
        _, *case = next(row for row in suites.AGENTIC if row[0] == 'easy-lookup-price')
        client = Mock()
        client.chat.side_effect = [
            {'content': '{"name":"lookup_fixture","arguments":{"key":"notebook"}}'},
            {'content': f'The price is {case[1]}.'},
            {'content': json.dumps({'answer': int(case[1])})},
        ]
        result = suites.agent_case(client, *case, tool_assistance=True)
        self.assertTrue(result['correct'])
        self.assertEqual(result['recovered_tool_calls'], ['lookup_fixture'])
        self.assertTrue(result['final_format_retry'])
        self.assertNotIn('tools', client.chat.call_args.kwargs)
        self.assertEqual(client.chat.call_args.kwargs['schema']['properties']['answer'],
                         {'anyOf': [{'type': 'integer'}, {'type': 'null'}]})
        messages = client.chat.call_args.args[0]
        self.assertEqual([message['role'] for message in messages], ['system', 'user'])
        self.assertEqual(json.loads(messages[-1]['content']), {'draft': 'The price is 7.'})

    def test_assisted_agent_keeps_invalid_text_call_out_of_tool_trace(self):
        _, *case = next(row for row in suites.AGENTIC if row[0] == 'easy-lookup-price')
        client = Mock()
        client.chat.side_effect = [
            {'content': '{"name":"lookup_fixture","arguments":{"key":"unknown"}}'},
            {'content': json.dumps({'answer': case[1]})},
        ]
        result = suites.agent_case(client, *case, tool_assistance=True)
        self.assertFalse(result['correct'])
        self.assertEqual(result['tool_trace'], [])

    def test_quality_client_sends_supported_thinking_modes(self):
        response = {'done': True, 'message': {'content': '{"answer":"5"}'}}
        for mode in (False, True, 'low', 'medium', 'high', 'auto'):
            with self.subTest(mode=mode), patch.object(web_app.main, '_ollama_chat_once', return_value=response) as chat:
                client = suites.QualityClient(Mock(), 'test', mode, 4096, threading.Event())
                client.chat([{'role': 'user', 'content': '2 + 3'}])
                payload = chat.call_args.args[1]
                if mode == 'auto':
                    self.assertNotIn('think', payload)
                else:
                    self.assertEqual(payload['think'], mode)

    def test_suite_uses_per_model_thinking_and_records_it(self):
        config = {'models': ['boolean', 'effort', 'default'], 'category': 'logic',
                  'context_tokens': 4096, 'thinking': {'boolean': 'on', 'effort': 'high'}}
        modes = {}

        def quality(category, client, progress):
            modes[client.model] = client.thinking
            return {'status': 'complete', 'score': 100}

        with patch.object(ollama_benchmark, 'restore_automatic'), \
             patch.object(ollama_benchmark, 'unload_benchmark_model'), \
             patch.object(ollama_benchmark, 'benchmark_memory_check', return_value={'allowed': True}), \
             patch.object(suites, 'run_quality', side_effect=quality), \
             patch.object(web_app.main, 'get_model_thinking', return_value={'values': ['low', 'medium', 'high']}):
            report = suites.run_suite(config, 'http://local/api/chat', threading.Event(), Mock())
        self.assertEqual(modes, {'boolean': True, 'effort': 'high', 'default': 'low'})
        self.assertEqual(report['configuration']['thinking'], config['thinking'])
        for model, thinking in modes.items():
            self.assertEqual(report['comparisons'][model]['logic']['thinking'], thinking)

    def test_quality_resume_skips_saved_cases_and_checkpoints_new_cases(self):
        client = suites.QualityClient(Mock(), 'test', False, 4096, threading.Event())
        name, _, value = suites.NEW_CASES['reasoning'][0]
        client.saved_cases = [{'id': name, 'correct': True, 'answer': value}]
        saved = []
        client.on_case = lambda cases: saved.append(len(cases))
        remaining = suites.NEW_CASES['reasoning'][1:]
        with patch.object(client, 'chat', side_effect=[
            {'content': json.dumps({'answer': expected})} for _, _, expected in remaining
        ]) as chat:
            result = suites.run_quality('reasoning', client, Mock(), new_only=True)
        self.assertEqual(chat.call_count, len(remaining))
        self.assertEqual(saved, list(range(2, len(remaining) + 2)))
        self.assertEqual(result['score'], 100)

    def test_case_details_preserve_prompt_and_unparseable_output(self):
        client = Mock(cancel=threading.Event())
        client.chat.return_value = {'content': 'I think the answer is 17.'}
        result = suites.run_quality('reasoning', client, Mock(), new_only=True)
        case = result['cases'][0]
        self.assertEqual(case['definition'], suites.case_catalog()['reasoning']['easy-subtraction'])
        self.assertEqual(case['definition']['expected'], '6')
        self.assertEqual(case['recorded_output'], 'I think the answer is 17.')
        self.assertIsNone(case['answer'])

    def test_logic_and_philosophy_score_and_expose_each_case(self):
        catalog = suites.case_catalog()
        for name in ('logic', 'philosophy_of_science'):
            with self.subTest(suite=name):
                cases = suites.QUALITY_CASES[name]
                self.assertEqual(len(cases), 12)
                self.assertEqual(len(catalog[name]), 12)
                client = Mock(cancel=threading.Event())
                client.chat.side_effect = [
                    {'content': json.dumps({'answer': expected if index else 'incorrect'})}
                    for index, (_, _, expected) in enumerate(cases)
                ]
                result = suites.run_quality(name, client, Mock())
                self.assertEqual((result['passed'], result['total'], result['score']), (11, 12, 91.67))
                for row in result['cases']:
                    self.assertEqual(row['definition'], catalog[name][row['id']])

    def test_fact_checking_requires_verdict_and_exact_evidence(self):
        client = Mock()
        _, prompt, expected = next(case for case in suites.FACT_CHECKING if case[0] == 'join-evidence')
        client.chat.return_value = {'content': '{"verdict":"supported","evidence":["B","A"]}'}
        result = suites.evidence_case(client, prompt, expected)
        self.assertTrue(result['correct'])
        self.assertTrue(result['format_valid'])
        fields = client.chat.call_args.kwargs['schema']['properties']
        self.assertEqual(fields['verdict']['enum'], ['supported', 'contradicted', 'insufficient'])
        self.assertEqual(fields['evidence']['items']['enum'], ['A', 'B', 'C'])
        client.chat.return_value = {'content': '{"verdict":"supported","evidence":"B, A"}'}
        result = suites.evidence_case(client, prompt, expected)
        self.assertTrue(result['correct'])
        self.assertFalse(result['format_valid'])
        for evidence in ('A,B,C', ['A', 'A', 'B'], ['A', 'D'], []):
            client.chat.return_value = {'content': json.dumps({'verdict': 'supported', 'evidence': evidence})}
            result = suites.evidence_case(client, prompt, expected)
            self.assertFalse(result['correct'])
            self.assertEqual(result['checks'], {'verdict': True, 'evidence': False})

    def test_fact_checking_packets_and_independent_scores(self):
        import re
        for identifier, prompt, expected in suites.FACT_CHECKING:
            with self.subTest(case=identifier):
                self.assertIn('\n\n', prompt)
                ids = re.findall(r'^\[([A-Z]+)\]', prompt, re.MULTILINE)
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(set(expected['evidence'].split(',')).issubset(ids))
        case = next(row for row in suites.FACT_CHECKING if row[0] == 'easy-single-source')
        client = Mock(cancel=threading.Event())
        client.chat.return_value = {'content': '{"verdict":"supported","evidence":"A"}'}
        with patch.dict(suites.QUALITY_CASES, fact_checking=(case,)):
            result = suites.run_quality('fact_checking', client, Mock())
        self.assertEqual(result['score'], 100)
        self.assertEqual(result['by_check'], {
            'verdict': {'passed': 1, 'total': 1}, 'evidence': {'passed': 1, 'total': 1},
            'format': {'passed': 0, 'total': 1}, 'strict': {'passed': 0, 'total': 1},
        })

    def test_coding_grade_and_catalog_cover_both_tasks_in_each_language(self):
        cases = suites.QUALITY_CASES['coding']
        catalog = suites.case_catalog()['coding']
        languages = {'Bash', 'Ruby', 'C', 'C++', 'C#', 'Python', 'Go', 'Brainfuck'}
        self.assertEqual(len(catalog), 32)
        self.assertEqual({row['language'] for row in catalog.values()}, languages)
        for language in languages:
            for task in ('read', 'write'):
                self.assertEqual(sum(row['language'] == language and row['task'] == task
                                     for row in catalog.values()), 2)
        client = Mock(cancel=threading.Event())
        client.chat.side_effect = [
            {'content': json.dumps({'answer': references[-1] if index else 'a  b|2'})}
            for index, (_, _, _, _, references) in enumerate(cases)
        ]
        result = suites.run_quality('coding', client, Mock())
        self.assertEqual(result['passed'], 31)
        self.assertEqual(result['by_task'], {'read': {'passed': 15, 'total': 16},
                                             'write': {'passed': 16, 'total': 16}})
        self.assertEqual(result['cases'][0]['definition'], catalog['bash-quoted-array'])
        self.assertEqual(client.chat.call_args.kwargs['schema'], suites.answer_schema('answer'))

    def test_coding_whitespace_preserves_operator_and_shell_word_boundaries(self):
        self.assertTrue(coding_matches('Python', 'write', "counts.get( 'cats',0 )",
                                       ("counts.get('cats', 0)",)))
        self.assertFalse(coding_matches('C#', 'write', 's? .Length ?? -1', ('s?.Length ?? -1',)))
        self.assertFalse(coding_matches('Bash', 'write', '"${port :-8080}"', ('"${port:-8080}"',)))
        self.assertTrue(coding_matches('Brainfuck', 'write', '[ - ]', ('[-]',)))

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

    def test_correction_uses_typed_schema_and_reports_separate_dimensions(self):
        case = next(row for row in suites.SELF_CORRECTION if row[0] == 'valid-discount')
        client = Mock(cancel=threading.Event())
        client.chat.side_effect = [
            {'content': '{"decision":"revise","answer":"The correct final price is 99."}'},
            {'content': '{"answer":99}'},
        ]
        with patch.dict(suites.QUALITY_CASES, self_correction=(case,)):
            result = suites.run_quality('self_correction', client, Mock())
        first, formatter = client.chat.call_args_list
        self.assertEqual(first.kwargs['schema']['properties']['answer'], {'type': 'integer'})
        self.assertEqual(first.kwargs['schema']['properties']['decision']['enum'], ['keep', 'revise'])
        self.assertEqual(json.loads(formatter.args[0][-1]['content']),
                         {'draft': 'The correct final price is 99.'})
        self.assertNotIn('tools', formatter.kwargs)
        row = result['cases'][0]
        self.assertTrue(row['correct'])
        self.assertFalse(row['format_valid'])
        self.assertEqual(row['formatted_answer'], '99')
        self.assertEqual(result['by_check'], {
            'answer': {'passed': 1, 'total': 1}, 'decision': {'passed': 1, 'total': 1},
            'format': {'passed': 0, 'total': 1}, 'strict': {'passed': 0, 'total': 1},
        })

    def test_correction_wrong_decision_and_invalid_answer_are_independent(self):
        _, *case = next(row for row in suites.SELF_CORRECTION if row[0] == 'easy-record-revise')
        client = Mock()
        client.chat.return_value = {'content': '{"decision":"keep","answer":"D7"}'}
        result = suites.correction_case(client, *case)
        self.assertTrue(result['format_valid'])
        self.assertEqual(result['checks'], {'decision': False, 'answer': True})
        self.assertFalse(result['correct'])
        _, *case = next(row for row in suites.SELF_CORRECTION if row[0] == 'easy-addition-revise')
        client.chat.return_value = {'content': '{"decision":"revise","answer":true}'}
        result = suites.correction_case(client, *case)
        self.assertFalse(result['correct'])
        self.assertFalse(result['format_valid'])
        self.assertEqual(result['checks'], {'decision': True, 'answer': False})

    def test_correction_recognizes_only_unambiguous_answer_field_aliases(self):
        _, *case = next(row for row in suites.SELF_CORRECTION if row[0] == 'easy-subtraction-keep')
        for answer, passed in [
                ({'decision': 'keep', 'value': 5}, True),
                ({'decision': 'keep', 'final_answer': '5'}, True),
                ({'decision': 'keep', 'confidence': 5}, False),
                ({'decision': 'keep', 'value': 5, 'result': 4}, False),
                ({'decision': 'keep', 'answer': 4, 'value': 5}, False)]:
            with self.subTest(answer=answer):
                client = Mock()
                client.chat.return_value = {'content': json.dumps(answer)}
                result = suites.correction_case(client, *case)
                self.assertEqual(result['correct'], passed)
                self.assertFalse(result['format_valid'])
                self.assertEqual(result['checks']['decision'], True)
                self.assertEqual(result['checks']['answer'], passed)
                self.assertEqual(client.chat.call_count, 1)

    def test_native_agent_finalization_cannot_change_a_bare_conclusion(self):
        _, *case = next(row for row in suites.AGENTIC if row[0] == 'easy-calculator-multiply')
        client = Mock()
        client.chat.side_effect = [
            {'tool_calls': [tool('calculator', expression='4*6')]},
            {'content': '25'},
            {'content': '{"answer":24}'},
        ]
        result = suites.agent_case(client, *case)
        self.assertEqual(result['answer'], '25')
        self.assertFalse(result['correct'])
        self.assertFalse(result['format_valid'])
        self.assertTrue(result['checks']['tool calls'])
        self.assertEqual(result['formatted_answer'], '24')
        self.assertNotIn('tools', client.chat.call_args.kwargs)
        self.assertNotIn('4*6', client.chat.call_args.args[0][-1]['content'])

    def test_dependent_tool_calls_must_wait_for_the_prior_result(self):
        _, *case = next(row for row in suites.AGENTIC if row[0] == 'tariff-revision')
        client = Mock()
        client.chat.side_effect = [
            {'tool_calls': [tool('lookup_fixture', key='dispatch-policy'),
                            tool('lookup_fixture', key='priority-rate-v2')]},
            {'tool_calls': [tool('calculator', expression='3*9+5')]},
            {'content': '32'},
            {'content': '{"answer":32}'},
        ]
        self.assertFalse(suites.agent_case(client, *case)['correct'])
        client.chat.side_effect = [
            {'tool_calls': [tool('lookup_fixture', key='dispatch-policy')]},
            {'tool_calls': [tool('lookup_fixture', key='priority-rate-v2')]},
            {'tool_calls': [tool('calculator', expression='3.0*9+5')]},
            {'content': '32'},
            {'content': '{"answer":32}'},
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

    def test_math_solution_lists_allow_spaces_but_require_all_distinct_roots(self):
        cases = tuple(case for case in suites.REASONING if case[0].startswith('hard-math-'))
        client = Mock(cancel=threading.Event())
        answers = [expected.replace(',', ', ') for _, _, expected in cases]
        answers[-1] = answers[-1].rsplit(',', 1)[0] + ', 75'
        client.chat.side_effect = [{'content': json.dumps({'answer': answer})} for answer in answers]
        with patch.dict(suites.QUALITY_CASES, reasoning=cases):
            result = suites.run_quality('reasoning', client, Mock())
        self.assertEqual(result['total'], 7)
        self.assertEqual(result['passed'], 6)
        self.assertFalse(result['cases'][-1]['correct'])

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
             patch.object(ollama_benchmark, 'unload_benchmark_model') as unload,              patch.object(suites, 'run_quality', side_effect=quality),              patch.object(ollama_benchmark, 'benchmark_memory_check', return_value={'allowed': True}),              patch.object(web_app.main, 'get_model_thinking', return_value={}),              patch.object(web_app.main, 'get_model_capabilities',
                          side_effect=lambda model: set() if model == 'text' else {'vision', 'audio', 'tools'}):
            report = suites.run_suite(config, 'http://local/api/chat', threading.Event(), Mock())
        self.assertEqual(calls[:2], [('speed', 'text'), ('speed', 'multimedia')])
        self.assertEqual(unload.call_args_list[0].args[2], 'text')
        self.assertIn('multimedia', [call.args[2] for call in unload.call_args_list])
        self.assertEqual([label for label, model in calls if model == 'multimedia'], list(suites.ORDER))
        self.assertEqual(calls[2:], [
            ('reasoning', 'text'), ('logic', 'text'), ('philosophy_of_science', 'text'), ('coding', 'text'),
            ('fact_checking', 'text'), ('self_correction', 'text'),
            *((category, 'multimedia') for category in suites.ORDER if category != 'speed'),
        ])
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
             patch.object(ollama_benchmark, 'benchmark_memory_check', return_value={'allowed': True}), \
             patch.object(web_app.main, 'get_model_thinking', return_value={}), \
             patch.object(web_app.main, 'get_model_capabilities', return_value={'vision', 'audio', 'tools'}):
            report = suites.run_suite(config, 'http://local/api/chat', threading.Event(), Mock())
        speed.assert_not_called()
        self.assertEqual(report['comparisons']['fixture']['speed']['status'], 'skipped')
        self.assertEqual([v['count'] for v in report['comparisons']['fixture'].values() if 'count' in v],
                         [11, 12, 12, 32, 3, 8, 7, 10, 2])

    def test_new_only_snapshot_retains_past_scores_without_rewriting_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            previous = {'id': uuid.uuid4().hex, 'state': 'complete', 'suite_version': 'local-v1',
                        'configuration': {'models': ['fixture']}, 'comparisons': {'fixture': {
                            'speed': {'status': 'complete', 'summary': {'cpu': {'runs': 3}}},
                            'audio': {'status': 'complete', 'score': 83},
                            'reasoning': {'status': 'complete', 'score': 100},
                        }, 'older-model': {
                            'reasoning': {'status': 'complete', 'score': 75, 'suite_version': 'local-v0'},
                            'coding': {'status': 'complete', 'score': 0},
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
            older = job['previous_results']['older-model']
            self.assertEqual(older['reasoning']['result']['score'], 75)
            self.assertEqual(older['reasoning']['version'], 'local-v0')
            self.assertEqual(older['coding']['result']['score'], 0)
            self.assertEqual(json.loads((root / (previous['id'] + '.json')).read_text()), previous)
            self.assertNotIn('previous_results', manager.snapshot(compact=True))

    def test_retry_preserves_other_models_in_comparison(self):
        config = {'models': ['retry'], 'context_tokens': 4096, 'tokens': 64, 'repeats': 3}
        baseline = {'keep': {'reasoning': {'status': 'complete', 'score': 100}},
                    'retry': {'reasoning': {'status': 'unavailable'}}}
        with patch.object(ollama_benchmark, 'run_comparison', return_value={
                'summary': {}, 'samples': [], 'warmups': [], 'notes': []}), \
             patch.object(ollama_benchmark, 'restore_automatic'), \
             patch.object(ollama_benchmark, 'benchmark_memory_check', return_value={'allowed': False}), \
             patch.object(web_app.main, 'get_model_capabilities', return_value=set()):
            report = suites.run_suite(config, 'http://local/api/chat', threading.Event(), Mock(),
                                      baseline=baseline)
        self.assertEqual(report['comparisons']['keep'], baseline['keep'])
        self.assertEqual(report['comparisons']['retry']['speed']['status'], 'failed')
        self.assertNotIn('speed', baseline['retry'])

    def test_append_full_suite_models_to_new_cases_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'models': ['new'], 'context_tokens': 4096, 'tokens': 64, 'repeats': 3}
            baseline = {'existing': {'speed': {'status': 'skipped'}}}
            previous = {'id': uuid.uuid4().hex, 'state': 'complete', 'suite_version': suites.VERSION,
                        'configuration': {**config, 'models': ['existing'], 'new_only': True},
                        'comparisons': baseline}
            path = root / (previous['id'] + '.json')
            path.write_text(json.dumps(previous))
            manager = ollama_benchmark.BenchmarkManager(root)
            with patch.object(suites, 'run_suite', return_value={
                    'comparisons': {**baseline, 'new': {'speed': {'status': 'complete'}}}
            }) as run, patch.object(ollama_benchmark.threading, 'Thread') as thread:
                manager.start(config, 'http://local/api/chat', retry_from=previous['id'])
                thread.call_args.kwargs['target']()
            self.assertEqual(run.call_args.args[0]['models'], ['new'])
            self.assertEqual(run.call_args.kwargs['baseline'], baseline)
            result = manager.snapshot()
            self.assertTrue(result['report']['mixed_coverage'])
            self.assertEqual(result['report']['comparisons']['existing'], baseline['existing'])
            self.assertEqual(json.loads(path.read_text()), previous)

    def test_interrupted_suite_can_resume_from_disk_with_original_settings(self):
        config = {'models': ['fixture'], 'context_tokens': 4096, 'tokens': 64, 'repeats': 3}
        run_id = uuid.uuid4().hex
        partial = {'fixture': {'reasoning': {'status': 'partial', 'cases': [{'id': 'elapsed'}]}}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'suite.checkpoint').write_text(json.dumps({
                'id': run_id, 'configuration': config,
                'suite_version': suites.VERSION, 'comparisons': partial,
            }))
            manager = ollama_benchmark.BenchmarkManager(root)
            self.assertEqual(manager.snapshot()['state'], 'interrupted')
            with self.assertRaisesRegex(RuntimeError, 'original settings'):
                manager.start({**config, 'tokens': 32}, 'http://local/api/chat', resume_from=run_id)
            with patch.object(suites, 'run_suite', return_value={'comparisons': partial}) as run, \
                 patch.object(ollama_benchmark.threading, 'Thread') as thread:
                manager.start(config, 'http://local/api/chat', resume_from=run_id)
                thread.call_args.kwargs['target']()
            self.assertEqual(run.call_args.kwargs['resume'], partial)
            self.assertEqual(manager.snapshot()['report']['resume_from'], run_id)
            self.assertFalse((root / 'suite.checkpoint').exists())

    def test_category_run_replaces_only_requested_category_for_selected_models(self):
        config = {'models': ['selected'], 'category': 'image', 'context_tokens': 4096}
        baseline = {'selected': {'image': {'score': 20}, 'reasoning': {'score': 60}},
                    'other': {'image': {'score': 50}}}
        with patch.object(ollama_benchmark, 'run_comparison') as speed, \
             patch.object(ollama_benchmark, 'restore_automatic'), \
             patch.object(ollama_benchmark, 'benchmark_memory_check', return_value={'allowed': True}), \
             patch.object(web_app.main, 'get_model_thinking', return_value={}), \
             patch.object(web_app.main, 'get_model_capabilities', return_value={'vision'}), \
             patch.object(suites, 'run_quality', return_value={'status': 'complete', 'score': 80}) as quality:
            report = suites.run_suite(config, 'http://local/api/chat', threading.Event(), Mock(), baseline=baseline)
        speed.assert_not_called()
        quality.assert_called_once()
        self.assertEqual(quality.call_args.args[0], 'image')
        self.assertEqual(report['comparisons']['selected']['image']['score'], 80)
        self.assertEqual(report['comparisons']['selected']['reasoning'], baseline['selected']['reasoning'])
        self.assertEqual(report['comparisons']['other'], baseline['other'])
        self.assertEqual(baseline['selected']['image']['score'], 20)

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

    def test_catalog_and_start_validate_model_specific_thinking(self):
        manager = Mock()
        manager.running.return_value = False
        manager.start.return_value = {'id': 'fake', 'state': 'running'}
        profiles = {
            'boolean': {'values': [False, True], 'default': True},
            'effort': {'values': ['low', 'medium', 'high'], 'default': 'medium'},
        }
        with patch.object(web_app, 'BENCHMARKS', manager), \
             patch.object(web_app.main, 'get_installed_models', return_value=list(profiles)), \
             patch.object(web_app.main, 'get_model_capabilities', return_value={'completion', 'thinking'}), \
             patch.object(web_app.main, 'get_model_thinking', side_effect=profiles.get):
            catalog = self.client.get('/api/benchmarks/models', headers=self.headers).get_json()
            options = {row['name']: row['thinking']['values'] for row in catalog['models']}
            self.assertEqual(options, {'boolean': ['off', 'on'], 'effort': ['low', 'medium', 'high']})
            route = '/api/benchmarks'
            for choice in ({'effort': 'off'}, {'boolean': 'high'}, {'unselected': 'on'}, []):
                self.assertEqual(self.client.post(route, headers=self.headers,
                    json={'models': list(profiles), 'thinking': choice}).status_code, 400)
            self.assertFalse(manager.start.called)
            response = self.client.post(route, headers=self.headers, json={
                'models': list(profiles), 'category': 'logic',
                'thinking': {'boolean': True, 'effort': 'high'},
            })
            self.assertEqual(response.status_code, 202)
            self.assertEqual(manager.start.call_args.args[0]['thinking'], {'boolean': 'on', 'effort': 'high'})

    def test_catalog_and_start_use_generation_capability(self):
        manager = Mock()
        manager.running.return_value = False
        manager.start.return_value = {'id': 'fake', 'state': 'running'}
        models = ['test', 'gemma3:270m', 'library/gemma3:270m-it-q4']
        capabilities = {model: {'completion'} for model in models}
        capabilities['embedding-alias'] = {'embedding'}
        with patch.object(web_app, 'BENCHMARKS', manager), \
             patch.object(web_app.main, 'get_installed_models', return_value=list(capabilities)), \
             patch.object(web_app.main, 'get_model_capabilities', side_effect=capabilities.get), \
             patch.object(web_app.main, 'get_model_thinking', return_value=None):
            catalog = self.client.get('/api/benchmarks/models', headers=self.headers).get_json()
            self.assertEqual([row['name'] for row in catalog['models']], models)
            self.assertEqual(catalog['unsupported_models'], [{'name': 'embedding-alias', 'capabilities': ['embedding']}])
            self.assertEqual(catalog['cases']['image']['table-lookup']['fixture'], 'table-lookup.png')
            denied = self.client.post('/api/benchmarks', headers=self.headers,
                                      json={'models': ['test', 'embedding-alias']})
            self.assertEqual(denied.status_code, 400)
            self.assertEqual(self.client.post('/api/benchmarks', headers=self.headers,
                                             json={'models': models, 'new_only': True}).status_code, 202)
        self.assertEqual(manager.start.call_args.args[0]['models'], models)
        self.assertTrue(manager.start.call_args.args[0]['new_only'])
