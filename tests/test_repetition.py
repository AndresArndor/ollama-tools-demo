import json
import threading
import unittest
from unittest.mock import Mock, patch
import main
from context_runtime import ACTIVE_CONTEXT, ContextControl


class RepetitionTests(unittest.TestCase):
    def test_prompt_processing_status_is_emitted_before_stream_output(self):
        response=Mock(status_code=200,headers={},reason='OK')
        response.iter_lines.return_value=[json.dumps({'message':{'content':'Ready'},'done':True})]
        session=Mock();session.post.return_value=response
        events=[];token=ACTIVE_CONTEXT.set(ContextControl(4096,emit=lambda k,d:events.append((k,d))))
        try:
            main._ollama_chat_once(session,{'model':'test','messages':[{'role':'user','content':'Hello'}],
                                           'options':{'num_ctx':4096}},20)
        finally:ACTIVE_CONTEXT.reset(token)
        status=next(data for kind,data in events
                    if kind=='status' and data.get('message')=='prompt_processing')
        self.assertGreater(status['estimated_prompt_tokens'],0)

    def test_detects_observed_loop_and_long_phrase_loops(self):
        self.assertTrue(main.repetitive_tail('Reading this: '+ '-1'*100))
        self.assertTrue(main.repetitive_tail('Let me inspect the image again. '*12))
        self.assertFalse(main.repetitive_tail('-'*1000))
        self.assertFalse(main.repetitive_tail('1-1-1-1-1'))
        self.assertFalse(main.repetitive_tail('Readable Russian text, 123, followed by different text.'))

    def test_varied_reasoning_loop_and_progressing_reasoning(self):
        repeated = ""
        for ending in ['look', 'check', 'see', 'look again', 'check again', 'inspect']:
            repeated += ("Wait, the handwritten text might be different. Let's examine the first line. "
                         "Perhaps this abbreviation refers to the same word, but the handwriting is unclear. "
                         "The top left could contain a date followed by a name. Let's " + ending + ". ")
        self.assertTrue(main.repetitive_tail(repeated))
        self.assertFalse(main.repetitive_tail(repeated, fuzzy=False))
        progressing = ' '.join(f"Step {i}: observation{i} yields evidence{i} and result{i}. "
                               f"Next compare source{i} with candidate{i} before concluding fact{i}."
                               for i in range(200))
        self.assertFalse(main.repetitive_tail(progressing))

    def test_stream_closes_when_thinking_repeats(self):
        response=Mock(status_code=200,headers={},reason='OK')
        response.iter_lines.return_value=[json.dumps({'message':{'thinking': '-1'*100}})]
        session=Mock();session.post.return_value=response
        with self.assertRaises(main.RepetitionError):
            main._ollama_chat_once(session,{'model':'test','messages':[],'options':{'num_ctx':4096}},20)
        response.close.assert_called_once()

    def test_image_recovery_once_preserves_image_and_clears_partial_output(self):
        payload={'model':'test','think':True,'messages':[{'role':'user','images':['photo'],'content':'Read it'}],
                 'options':{'num_ctx':4096,'num_predict':100}}
        result={'message':{'role':'assistant','content':'Readable text'}}
        events=[]; token=ACTIVE_CONTEXT.set(ContextControl(4096,emit=lambda k,d:events.append((k,d))))
        try:
            with patch.object(main,'_ollama_chat_once',side_effect=[main.RepetitionError('loop'),result]) as call:
                self.assertEqual(main._ollama_chat(Mock(),payload,20),result)
                retry=call.call_args_list[1].args[1]
                self.assertFalse(retry['think']);self.assertEqual(retry['messages'][:-1],payload['messages'])
                self.assertIn('UNVERIFIED',retry['messages'][-1]['content'])
                self.assertEqual(events[0][0],'generation_restart')
            with patch.object(main,'_ollama_chat_once',side_effect=main.RepetitionError('loop')) as call:
                with self.assertRaises(main.RepetitionError):main._ollama_chat(Mock(),payload,20)
                self.assertEqual(call.call_count,2)
        finally:ACTIVE_CONTEXT.reset(token)

    def test_thinking_off_loop_recovery_keeps_unverified_chinese_candidates(self):
        payload={'model':'test','think':False,'messages':[{'role':'user','images':['photo'],'content':'Read and translate'}]}
        loop=main.RepetitionError('loop',{'thinking':'Maybe "中國杭州都錦生絲織絃"? Wait, maybe "中國杭州都錦生絲織絃".'})
        result={'message':{'content':'Transcription: 中國杭州 [unclear]. Translation: China, Hangzhou [unclear].'}}
        with patch.object(main,'_ollama_chat_once',side_effect=[loop,result]) as call:
            self.assertEqual(main._ollama_chat(Mock(),payload,20),result)
            recovery=call.call_args_list[1].args[1]
            self.assertFalse(recovery['think'])
            self.assertIn('中國杭州都錦生絲織絃',recovery['messages'][-1]['content'])
            self.assertIn('[unclear]',recovery['messages'][-1]['content'])
            self.assertEqual(len(payload['messages']),1)
            self.assertEqual(recovery['messages'][0]['images'],['photo'])
        with patch.object(main,'_ollama_chat_once',side_effect=loop) as call:
            with self.assertRaises(main.RepetitionError):main._ollama_chat(Mock(),payload,20)
            self.assertEqual(call.call_count,2)

    def test_stream_loop_passes_candidates_into_real_recovery_request(self):
        first=Mock(status_code=200,reason='OK',headers={})
        first.iter_lines.return_value=[json.dumps({'message':{'thinking':'"中國杭州" '*40}})]
        second=Mock(status_code=200,reason='OK',headers={})
        second.iter_lines.return_value=[json.dumps({'message':{'content':'中國杭州 [unclear] — China, Hangzhou [unclear].'},'done':True})]
        session=Mock();session.post.side_effect=[first,second]
        payload={'model':'test','think':False,'messages':[{'role':'user','content':'Read and translate','images':['photo']}],
                 'options':{'num_ctx':16384}}
        result=main._ollama_chat(session,payload,20)
        self.assertIn('[unclear]',result['message']['content'])
        first.close.assert_called_once()
        retry=session.post.call_args_list[1].kwargs['json']
        self.assertIn('中國杭州',retry['messages'][-1]['content'])
        self.assertEqual(retry['messages'][0]['images'],['photo'])

    def test_cancel_prevents_automatic_retry(self):
        cancel=threading.Event();cancel.set()
        with patch.object(main,'_ollama_chat_once',side_effect=main.RepetitionError('loop')) as call:
            with self.assertRaises(InterruptedError):
                main._ollama_chat(Mock(),{'think':True,'messages':[{'images':['photo']}]},20,cancel_event=cancel)
            self.assertEqual(call.call_count,1)
