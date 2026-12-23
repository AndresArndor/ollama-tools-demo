import copy
import json
import unittest
from unittest.mock import patch

import main
from response_context import budget_payload, estimated_input_tokens
from tools.wikipedia_search import SCHEMA


class CompactionTests(unittest.TestCase):
    def setUp(self):
        router = patch.object(main, 'plan_tool_route', return_value={'mode': 'reasoning'})
        router.start(); self.addCleanup(router.stop)

    def test_russian_text_does_not_count_each_utf8_byte_as_a_token(self):
        payload = {'messages': [{'role': 'user', 'content': 'Расскажи про шотландских вислоухих'}]}
        long = {'messages': [{'role': 'user', 'content': 'Шотландская вислоухая кошка. ' * 200}]}
        self.assertLess(estimated_input_tokens(long), len(json.dumps(long, ensure_ascii=False).encode()))
        self.assertGreater(estimated_input_tokens(payload), 0)

    def test_tool_text_compacts_with_provenance_and_honest_pagination(self):
        source = {'ok': True, 'matched_title': 'Example', 'source': 'Wikipedia', 'url': 'https://example.org',
                  'extract': 'Source evidence. ' * 2000, 'offset': 6000, 'next_offset': 40000,
                  'has_more': True, 'total_chars': 50000}
        payload = {'messages': [{'role': 'user', 'content': 'Tell me about Example'},
                                {'role': 'assistant', 'thinking': 'thinking ' * 1000,
                                 'tool_calls': [{'id': 'one', 'function': {'name': 'wikipedia_search',
                                                'arguments': {'query': 'Example'}}}]},
                                {'role': 'tool', 'tool_call_id': 'one', 'tool_name': 'wikipedia_search',
                                 'content': json.dumps(source)}],
                   'options': {'num_ctx': 4096, 'num_predict': 1024}}
        original = copy.deepcopy(payload)
        actions = []
        result = budget_payload(payload, lambda kind, data: actions.append(kind))
        compact = json.loads(result['messages'][-1]['content'])
        self.assertEqual(payload, original)
        self.assertEqual(compact['url'], source['url'])
        self.assertEqual(compact['matched_title'], 'Example')
        self.assertEqual(compact['next_offset'], 6000 + len(compact['extract']))
        self.assertEqual(result['messages'][-1]['tool_call_id'], 'one')
        self.assertEqual(result['messages'][1]['tool_calls'], original['messages'][1]['tool_calls'])
        self.assertIn('thinking_removed', actions)
        self.assertIn('tool_text_shortened', actions)
        self.assertLessEqual(estimated_input_tokens(result) + 1024, 4096)

    def test_previous_thinking_can_be_preserved_or_dropped_under_budget_pressure(self):
        base = {'messages': [{'role': 'user', 'content': 'Continue.'},
                             {'role': 'assistant', 'content': 'Answer.',
                              'thinking': 'A bounded prior reasoning trace.'}],
                'options': {'num_ctx': 4096, 'num_predict': 1024}}
        preserved = budget_payload(base, preserve_thinking=True)
        self.assertEqual(preserved['messages'][1]['thinking'], 'A bounded prior reasoning trace.')

        oversized = {'messages': [{'role': 'user', 'content': 'Continue.'},
                                  {'role': 'assistant', 'content': 'Answer.',
                                   'thinking': 'reasoning ' * 5000}],
                     'options': {'num_ctx': 4096, 'num_predict': 1024}}
        compacted = budget_payload(oversized)
        self.assertNotIn('thinking', compacted['messages'][1])
        with self.assertRaisesRegex(ValueError, 'after compaction'):
            budget_payload(oversized, preserve_thinking=True)

    def test_resolved_candidates_keep_titles_and_urls_but_drop_snippets(self):
        payload = {'messages': [
            {'role': 'tool', 'content': json.dumps({'requires_selection': True, 'candidates': [
                {'title': 'Example', 'url': 'u', 'snippet': 'irrelevant now'}]})},
            {'role': 'tool', 'content': json.dumps({'ok': True, 'requires_selection': False,
                'matched_title': 'Example', 'extract': 'Verified source'})}]}
        result = budget_payload(payload)
        candidate = json.loads(result['messages'][0]['content'])['candidates'][0]
        self.assertEqual(candidate, {'title': 'Example', 'url': 'u'})
        self.assertEqual(json.loads(result['messages'][1]['content'])['extract'], 'Verified source')

    def test_russian_article_and_schemas_fit_without_false_byte_limit(self):
        from tool_loader import load_tools
        schemas, _ = load_tools(diagnostics=False)
        payload = {'model': 'test', 'tools': schemas,
                   'messages': [{'role': 'system', 'content': main.build_system_prompt()},
                                {'role': 'user', 'content': 'Расскажи про шотландских вислоухих'},
                                {'role': 'tool', 'content': json.dumps({
                                    'extract': 'Шотландская вислоухая кошка. ' * 210,
                                    'matched_title': 'Шотландская вислоухая кошка',
                                    'url': 'https://ru.wikipedia.org/wiki/Example'}, ensure_ascii=False)}],
                   'options': {'num_ctx': 16384, 'num_predict': 2048}}
        self.assertLess(estimated_input_tokens(budget_payload(payload)) + 2048, 16384)

    def test_unknown_scripts_and_punctuation_still_have_a_budget(self):
        payload = {'messages': [{'role': 'user', 'content': '😀' * 10000}],
                   'options': {'num_ctx': 4096, 'num_predict': 1024}}
        with self.assertRaisesRegex(ValueError, 'after compaction'):
            budget_payload(payload)

    def test_summary_first_allows_subsequent_full_text_when_needed(self):
        calls = [
            {'message': {'role': 'assistant', 'content': '', 'tool_calls': [{'id': str(i), 'function': {
                'name': 'wikipedia_search', 'arguments': {'query': 'Example', 'full_text': True}}}]} }
            for i in range(2)]
        calls.append({'message': {'role': 'assistant', 'content': 'Supported answer'}})
        tool = unittest.mock.Mock(return_value={'ok': True, 'requires_selection': False,
                                                'original_query': 'Example', 'matched_title': 'Example',
                                                'extract': 'Evidence'})
        details = {}
        with patch.object(main, 'DiagnosticLog'), \
             patch.object(main, 'load_tools', return_value=([SCHEMA], {'wikipedia_search': tool})), \
             patch.object(main, '_ollama_chat', side_effect=calls):
            answer = main.run('Use Wikipedia to tell me about Example', 'test', log_enabled=False, console_output=False,
                              run_details=details)
        self.assertEqual(answer, 'Supported answer')
        self.assertTrue(details['success'])
        self.assertEqual([c.kwargs['full_text'] for c in tool.call_args_list], [False, True])
