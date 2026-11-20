import unittest
from unittest.mock import patch
import main
import web_app


class LiveDeliveryTests(unittest.TestCase):
    def setUp(self):
        router = patch.object(main, 'plan_tool_route', return_value={'mode': 'reasoning'})
        router.start(); self.addCleanup(router.stop)

    def test_cursor_replay_delivers_only_missing_events(self):
        job=web_app.Generation('request',[],'model',0)
        job.publish('thinking','one');job.publish('content','two');job.publish('done',{'persisted':True})
        job.finished=True
        import json
        events=[json.loads(line) for line in job.stream(after=1)]
        self.assertEqual([e['id'] for e in events],[2,3])
        self.assertEqual([e['type'] for e in events],['content','done'])

    def test_live_token_snapshot_becomes_exact_after_metrics(self):
        job=web_app.Generation('request',[],'model',0)
        job.publish('context_usage',{'used_tokens':120,'context_tokens':4096})
        job.publish('thinking','one');job.publish('content','two')
        live=job.token_snapshot('chat')
        self.assertTrue(live['active']);self.assertEqual(live['phase'],'generating')
        self.assertEqual(live['output_tokens'],2);self.assertTrue(live['output_tokens_estimated'])
        self.assertEqual(live['context_usage']['used_tokens'],120)
        job.publish('metrics',{'model':'model','prompt_tokens':100,'generated_tokens':7,
                               'generation_tokens_per_second':2.5,'elapsed_seconds':4})
        job.finished=True
        final=job.token_snapshot('chat')
        self.assertFalse(final['active']);self.assertEqual(final['output_tokens'],7)
        self.assertFalse(final['output_tokens_estimated']);self.assertEqual(final['tokens_per_second'],2.5)

    def test_thinking_off_does_not_hide_thinking_actually_returned_by_model(self):
        events=[]
        def chat(session,payload,timeout,on_thinking=None,on_content=None,*args,**kw):
            self.assertFalse(payload['think'])
            on_thinking('Model ignored Thinking Off')
            on_content('Visible answer')
            return {'message':{'role':'assistant','thinking':'Model ignored Thinking Off','content':'Visible answer'}}
        with patch.object(main,'load_tools',return_value=([],{})), patch.object(main,'_ollama_chat',side_effect=chat):
            main.run('Describe image','test',think=False,images=[{'data':'test'}],
                     model_capabilities={'vision','thinking','completion'},log_enabled=False,
                     event_callback=lambda k,d:events.append((k,d)),console_output=False)
        self.assertIn(('thinking','Model ignored Thinking Off'),events)
        self.assertIn(('content','Visible answer'),events)
