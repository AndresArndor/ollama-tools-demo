import unittest
from unittest.mock import Mock, patch
import requests
import context_memory as cm
import main
import chat_store
import web_app
from tests import test_web

G=1024**3
class MemoryPlanTests(unittest.TestCase):
    def plan(self,tokens,available=7*G,loaded=5*G):
        show=Mock();show.json.return_value={'model_info':{'general.architecture':'qwen3vl',
          'qwen3vl.block_count':36,'qwen3vl.attention.head_count_kv':8,
          'qwen3vl.attention.key_length':128,'qwen3vl.attention.value_length':128}}
        tags=Mock();tags.json.return_value={'models':[{'name':'test','size':3*G}]}
        ps=Mock();ps.json.return_value={'models':[{'name':'test','size':loaded,'size_vram':0,'context_length':8192}]}
        with patch.object(cm,'memory_usage',return_value={'total_bytes':16*G,'free_bytes':available}), \
             patch.object(cm.requests,'post',return_value=show),patch.object(cm.requests,'get',side_effect=[ps,tags]):
            return cm.check_context_memory('test',tokens,'http://local/api/chat')
    def test_observed_64k_failure_is_blocked_but_16k_fits(self):
        result=self.plan(65536)
        self.assertEqual(result['kv_bytes'],9*G)
        self.assertIn('Use 16,384 tokens.', result['reason'])
        self.assertFalse(result['allowed']);self.assertEqual(result['suggested_context_tokens'],16384)
        self.assertTrue(self.plan(16384)['allowed'])
        self.assertEqual(result['resident_contexts'], {'cpu': [8192]})
    def test_insufficient_ram_blocks_even_small_context(self):
        result = self.plan(16384, available=3*G, loaded=0)
        self.assertFalse(result['allowed'])
        self.assertIsNone(result['suggested_context_tokens'])
        self.assertIn('Even the minimum context of 2,048 tokens', result['reason'])
    def test_unloaded_8b_model_fits_16k_with_ten_gib_available(self):
        show=Mock();show.json.return_value={'model_info':{'general.architecture':'qwen3',
          'qwen3.block_count':36,'qwen3.attention.head_count_kv':8,
          'qwen3.attention.key_length':128,'qwen3.attention.value_length':128}}
        tags=Mock();tags.json.return_value={'models':[{'name':'qwen3:8b','size':int(4.87*G)}]}
        ps=Mock();ps.json.return_value={'models':[]}
        with patch.object(cm,'memory_usage',return_value={'total_bytes':16*G,'free_bytes':int(9.7*G)}), \
             patch.object(cm.requests,'post',return_value=show), \
             patch.object(cm.requests,'get',side_effect=[ps,tags]):
            result=cm.check_context_memory('qwen3:8b',16384,'http://local/api/chat')
        self.assertTrue(result['allowed'])
        self.assertLess(result['estimated_ram_bytes'],result['budget_bytes'])
    def test_full_model_window_is_selected_when_ram_allows_it(self):
        show=Mock();show.json.return_value={'model_info':{'general.architecture':'qwen2',
          'qwen2.block_count':28,'qwen2.attention.head_count_kv':4,
          'qwen2.attention.head_count':28,'qwen2.embedding_length':3584,
          'qwen2.context_length':32768}}
        tags=Mock();tags.json.return_value={'models':[{'name':'coder','size':int(4.7*G)}]}
        ps=Mock();ps.json.return_value={'models':[]}
        with patch.object(cm,'memory_usage',return_value={'total_bytes':32*G,'free_bytes':21*G}), \
             patch.object(cm.requests,'post',return_value=show), \
             patch.object(cm.requests,'get',side_effect=[ps,tags]):
            plan=cm.context_memory_plan('coder','http://local/api/chat')
        self.assertEqual(plan['model_max_context_tokens'],32768)
        self.assertEqual(plan['useful_context_tokens'],32768)
    def test_hybrid_model_per_layer_kv_heads_allow_context_expansion(self):
        info = {
            'general.architecture': 'qwen35',
            'qwen35.block_count': 24,
            'qwen35.attention.head_count_kv': [0, 0, 0, 2] * 6,
            'qwen35.attention.key_length': 256,
            'qwen35.attention.value_length': 256,
            'qwen35.context_length': 262144,
        }
        show = Mock()
        show.json.return_value = {'model_info': info}
        tags = Mock()
        tags.json.return_value = {'models': [{'name': 'test', 'size': G}]}
        ps = Mock()
        ps.json.return_value = {'models': []}
        with patch.object(cm, 'memory_usage', return_value={'total_bytes': 32*G, 'free_bytes': 25*G}), \
             patch.object(cm.requests, 'post', return_value=show), \
             patch.object(cm.requests, 'get', side_effect=[ps, tags] * 4):
            for tokens in (24576, 32768):
                result = cm.check_context_memory('test', tokens, 'http://local/api/chat')
                self.assertTrue(result['allowed'])
                self.assertEqual(result['kv_bytes'], tokens * 24 * 2 * (256 + 256) * 2)
            for invalid in ([2], [0] * 24):
                info['qwen35.attention.head_count_kv'] = invalid
                self.assertFalse(cm.check_context_memory('test', 32768, 'http://local/api/chat')['allowed'])

    def test_unavailable_metadata_does_not_allow_large_expansion(self):
        with patch.object(cm.requests,'get',side_effect=requests.ConnectionError):
            self.assertFalse(cm.check_context_memory('m',65536,'http://local/api/chat')['allowed'])
    def test_exact_oom_killer_wording_is_recognized(self):
        session=Mock();session.post.side_effect=requests.ConnectionError('RemoteDisconnected')
        diagnostic=Mock();diagnostic.capture_ollama_service_log.return_value='ollama.service: A process of this unit has been killed by the OOM killer.'
        with self.assertRaisesRegex(main.OllamaError,'ran out of memory'):
            main._ollama_chat_once(session,{'model':'test'},5,diagnostic=diagnostic)

class MemoryApiTests(unittest.TestCase):
    setUp=test_web.WebApiTests.setUp
    tearDown=test_web.WebApiTests.tearDown
    def test_blocked_request_is_saved_without_calling_model_and_resets_context(self):
        self.client.post('/api/chats',headers=self.headers,json={'id':'too-large','model':'test'})
        chat = chat_store.load_chat('too-large', 'test')
        chat['context_policy'] = 'fixed'
        chat_store.save_chat(chat)
        with patch.object(web_app,'check_context_memory',return_value={'allowed':False,'reason':'Too much RAM.', 'suggested_context_tokens':16384}),patch.object(web_app.main,'run') as run:
            response=self.client.post('/api/chats/too-large/messages',headers=self.headers,json={'message':'Test','context_tokens':65536})
            response.get_data();run.assert_not_called()
        data=self.client.get('/api/chats/too-large',headers=self.headers).get_json()
        self.assertEqual(data['context_tokens'],16384);self.assertFalse(data['turns'][0]['success'])
        self.assertIn('Context reset',data['turns'][0]['error'])
    def test_rejected_expansion_remains_pending_for_smaller_choice(self):
        import queue
        pending={'id':'request','limit':32768,'answered':False,'queue':queue.Queue()}
        web_app._CONTEXT_WAITS['memory-wait']=pending
        try:
            with patch.object(web_app,'check_context_memory',return_value={'allowed':False,'reason':'Too much RAM.'}):
                r=self.client.post('/api/chats/memory-wait/context',headers=self.headers,json={'request_id':'request','factor':2})
            self.assertEqual(r.status_code,409);self.assertFalse(pending['answered']);self.assertTrue(pending['queue'].empty())
        finally:web_app._CONTEXT_WAITS.pop('memory-wait',None)
    def test_auto_sizes_short_requests_and_reuses_only_suitable_resident_context(self):
        cases = [
            ('small', {'cpu': [65536], 'gpu': [8192]}, 4096),
            ('resident', {'cpu': [2048, 8192, 65536]}, 8192),
        ]
        for identifier, residents, expected in cases:
            with self.subTest(identifier=identifier):
                self.client.post('/api/chats', headers=self.headers, json={'id': identifier, 'model': 'test'})
                with patch.object(web_app, 'check_context_memory', return_value={
                        'allowed': True, 'useful_context_tokens': 66560, 'resident_contexts': residents}) as check, \
                        patch.object(web_app.main, 'run') as run:
                    self.client.post(f'/api/chats/{identifier}/messages', headers=self.headers, json={
                        'message': 'Continue', 'tools_disabled': True, 'context_tokens': 74752
                    }).get_data()
                    self.assertEqual(check.call_args.args[1], 4096)
                    self.assertEqual(run.call_args.kwargs['context_tokens'], expected)
                chat = self.client.get(f'/api/chats/{identifier}', headers=self.headers).get_json()
                self.assertEqual(chat['context_tokens'], expected)

    def test_auto_shrinks_to_safe_limit_without_retry_when_request_fits(self):
        self.client.post('/api/chats', headers=self.headers, json={'id':'auto-shrink','model':'test'})
        with patch.object(web_app, 'check_context_memory', return_value={
                'allowed': False, 'suggested_context_tokens': 6144,
                'useful_context_tokens': 6144, 'reason': 'Too much RAM.'
        }) as check, patch.object(web_app.main, 'run') as run:
            self.client.post('/api/chats/auto-shrink/messages', headers=self.headers, json={
                'message': 'Continue', 'context_tokens': 74752, 'raw_mode': True,
                'generation_settings': {'max_output_tokens': 4500},
            }).get_data()
            self.assertEqual(check.call_args.args[1], 8192)
            self.assertEqual(run.call_args.kwargs['context_tokens'], 6144)

    def test_auto_preserves_a_request_that_cannot_fit_safely(self):
        self.client.post('/api/chats', headers=self.headers, json={'id':'auto-block','model':'test'})
        with patch.object(web_app, 'check_context_memory', return_value={
                'allowed': False, 'suggested_context_tokens': 2048, 'reason': 'Too much RAM.'
        }), patch.object(web_app.main, 'run') as run:
            self.client.post('/api/chats/auto-block/messages', headers=self.headers,
                             json={'message': 'Continue', 'raw_mode': True}).get_data()
            run.assert_not_called()
        chat = self.client.get('/api/chats/auto-block', headers=self.headers).get_json()
        self.assertFalse(chat['turns'][0]['success'])
        self.assertIn('This request needs about', chat['turns'][0]['error'])
