import unittest
from unittest.mock import Mock, patch
import requests
import context_memory as cm
import main
import web_app
from tests import test_web

G=1024**3
class MemoryPlanTests(unittest.TestCase):
    def plan(self,tokens,available=7*G,loaded=5*G):
        show=Mock();show.json.return_value={'model_info':{'general.architecture':'qwen3vl',
          'qwen3vl.block_count':36,'qwen3vl.attention.head_count_kv':8,
          'qwen3vl.attention.key_length':128,'qwen3vl.attention.value_length':128}}
        tags=Mock();tags.json.return_value={'models':[{'name':'test','size':3*G}]}
        ps=Mock();ps.json.return_value={'models':[{'name':'test','size':loaded,'size_vram':0}]}
        with patch.object(cm,'memory_usage',return_value={'total_bytes':16*G,'free_bytes':available}), \
             patch.object(cm.requests,'post',return_value=show),patch.object(cm.requests,'get',side_effect=[tags,ps]):
            return cm.check_context_memory('test',tokens,'http://local/api/chat')
    def test_observed_64k_failure_is_blocked_but_16k_fits(self):
        result=self.plan(65536)
        self.assertEqual(result['kv_bytes'],9*G)
        self.assertFalse(result['allowed']);self.assertEqual(result['suggested_context_tokens'],16384)
        self.assertTrue(self.plan(16384)['allowed'])
    def test_insufficient_ram_blocks_even_small_context(self):
        self.assertFalse(self.plan(16384,available=3*G,loaded=0)['allowed'])
    def test_unloaded_8b_model_fits_16k_with_ten_gib_available(self):
        show=Mock();show.json.return_value={'model_info':{'general.architecture':'qwen3',
          'qwen3.block_count':36,'qwen3.attention.head_count_kv':8,
          'qwen3.attention.key_length':128,'qwen3.attention.value_length':128}}
        tags=Mock();tags.json.return_value={'models':[{'name':'qwen3:8b','size':int(4.87*G)}]}
        ps=Mock();ps.json.return_value={'models':[]}
        with patch.object(cm,'memory_usage',return_value={'total_bytes':16*G,'free_bytes':int(9.7*G)}), \
             patch.object(cm.requests,'post',return_value=show), \
             patch.object(cm.requests,'get',side_effect=[tags,ps]):
            result=cm.check_context_memory('qwen3:8b',16384,'http://local/api/chat')
        self.assertTrue(result['allowed'])
        self.assertLess(result['estimated_ram_bytes'],result['budget_bytes'])
    def test_unavailable_metadata_does_not_allow_large_expansion(self):
        with patch.object(cm.requests,'post',side_effect=requests.ConnectionError):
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
