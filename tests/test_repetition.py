import json
import threading
import unittest
from unittest.mock import Mock, patch
from requests import HTTPError
import main
from context_runtime import ACTIVE_CONTEXT, ContextControl
from tools.workspace_files import SCHEMA as WORKSPACE_SCHEMA
from tools.page_check import SCHEMA as PAGE_SCHEMA


class RepetitionTests(unittest.TestCase):
    def test_split_tool_protocol_is_excluded_from_stream_and_answer(self):
        response = Mock(status_code=200, headers={}, reason='OK')
        pieces = ['Weather result. 【ass', 'istant to=func', 'tions.weather_forecast ',
                  '<|constrain|>json<|message|>{"private":"tool output"}']
        response.iter_lines.return_value = [
            json.dumps({'message': {'content': piece}, 'done': index == len(pieces) - 1})
            for index, piece in enumerate(pieces)]
        session = Mock()
        session.post.return_value = response
        emitted = []
        result = main._ollama_chat_once(session, {'model': 'test', 'messages': [],
                                                'options': {'num_ctx': 4096}}, 20,
                                        on_content=emitted.append)
        self.assertEqual(''.join(emitted), 'Weather result. ')
        self.assertEqual(result['message']['content'], 'Weather result. ')
        self.assertTrue(result['content_protocol_leak'])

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

    def test_reports_conservative_kv_cache_reuse_status(self):
        main._PROMPT_TIMING_BASELINES.clear()
        def run(duration):
            response=Mock(status_code=200,headers={},reason='OK')
            response.iter_lines.return_value=[json.dumps({
                'message':{'content':'Ready'},'done':True,
                'prompt_eval_count':1000,'prompt_eval_duration':duration})]
            session=Mock();session.post.return_value=response
            events=[];token=ACTIVE_CONTEXT.set(ContextControl(4096,emit=lambda k,d:events.append((k,d))))
            try:
                main._ollama_chat_once(session,{
                    'model':'test','messages':[{'role':'user','content':'word '*800}],
                    'options':{'num_ctx':8192}},20)
            finally:
                ACTIVE_CONTEXT.reset(token)
            return next(data for kind,data in events
                        if kind=='status' and data.get('message')=='kv_cache')

        first=run(50_000_000_000)
        self.assertEqual(first['state'],'uncertain')
        self.assertFalse(first['baseline_available'])
        self.assertEqual(run(5_000_000_000)['state'],'benefit_detected')
        self.assertEqual(run(45_000_000_000)['state'],'not_detected')

    def test_reports_ollama_cached_tokens_and_keeps_thinking_protocol_fields(self):
        response = Mock(status_code=200, headers={}, reason='OK')
        response.iter_lines.return_value = [json.dumps({
            'message': {'role': 'assistant', 'thinking': 'Next step.', 'content': 'Done.'},
            'done': True, 'prompt_eval_count': 1000, 'prompt_eval_cached_count': 720,
            'prompt_eval_duration': 3_000_000_000,
        })]
        session = Mock(); session.post.return_value = response
        events = []
        token = ACTIVE_CONTEXT.set(ContextControl(8192, emit=lambda kind, data: events.append((kind, data))))
        try:
            main._ollama_chat_once(session, {
                'model': 'test', '_preserve_thinking': True,
                'messages': [{'role': 'assistant', 'content': 'Earlier answer', 'thinking': 'Earlier thought'},
                             {'role': 'user', 'content': 'Continue'}],
                'options': {'num_ctx': 8192, 'num_predict': 512},
            }, 20)
        finally:
            ACTIVE_CONTEXT.reset(token)
        sent = session.post.call_args.kwargs['json']
        self.assertNotIn('_preserve_thinking', sent)
        self.assertEqual(sent['messages'][0]['thinking'], 'Earlier thought')
        status = next(data for kind, data in events
                      if kind == 'status' and data.get('message') == 'kv_cache')
        self.assertEqual(status['state'], 'benefit_detected')
        self.assertTrue(status['cache_reported'])
        self.assertEqual(status['cached_prompt_tokens'], 720)
        self.assertEqual(status['prompt_tokens'], 1000)
        self.assertEqual(status['cache_hit_ratio'], 0.72)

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
        with self.assertRaises(main.RepetitionError) as error:
            main._ollama_chat_once(session,{'model':'test','messages':[],'options':{'num_ctx':4096}},20)
        self.assertEqual(error.exception.channel, 'thinking')
        self.assertIn('try lowering it or turning it off', str(error.exception))
        self.assertNotIn('image', str(error.exception))
        response.close.assert_called_once()

    def test_answer_loop_only_suggests_image_advice_for_image_requests(self):
        for has_image in (False, True):
            with self.subTest(has_image=has_image):
                response = Mock(status_code=200, headers={}, reason='OK')
                repeated = 'The clocks are the pigeons. ' * 32
                response.iter_lines.return_value = [json.dumps({'message': {'content': repeated}})]
                session = Mock()
                session.post.return_value = response
                user = {'role': 'user', 'content': 'Tell a story.'}
                if has_image:
                    user['images'] = ['encoded-image']
                with self.assertRaises(main.RepetitionError) as error:
                    main._ollama_chat_once(session, {'model': 'test', 'messages': [user],
                                                    'options': {'num_ctx': 16384}}, 20)
                self.assertEqual(error.exception.channel, 'content')
                self.assertEqual(error.exception.partial['content'], repeated)
                self.assertEqual('clearer image' in str(error.exception), has_image)

    def test_uniquely_valid_raw_ollama_tool_error_is_recovered(self):
        raw='{"path":"sites/snake/index.html","operation":"read","offset":0,"limit":4000"}'
        error=f"error parsing tool call: raw={raw!r}, err=invalid character"
        call=main._recover_ollama_tool_parse_error(error,[PAGE_SCHEMA,WORKSPACE_SCHEMA])
        self.assertEqual(call['function']['name'],'workspace_files')
        self.assertEqual(call['function']['arguments']['path'],'sites/snake/index.html')
        self.assertIsNone(main._recover_ollama_tool_parse_error(error,[WORKSPACE_SCHEMA,WORKSPACE_SCHEMA]))
        self.assertIsNone(main._recover_ollama_tool_parse_error(
            "error parsing tool call: raw='{bad'",[WORKSPACE_SCHEMA]))

        response=Mock(status_code=200,headers={},reason='OK')
        response.iter_lines.return_value=[
            json.dumps({'message':{'thinking':'I will read it.'}}),
            json.dumps({'error':error})]
        session=Mock();session.post.return_value=response
        result=main._ollama_chat_once(session,{
            'model':'test','messages':[{'role':'user','content':'Fix the site'}],
            'tools':[PAGE_SCHEMA,WORKSPACE_SCHEMA], 'options':{'num_ctx':8192}},20)
        self.assertTrue(result['tool_call_parse_recovered'])
        self.assertEqual(result['message']['tool_calls'][0]['function']['name'],'workspace_files')
        response.close.assert_called_once()

    def test_unrepairable_native_tool_error_gets_one_tool_free_protocol_retry(self):
        payload={'model':'test','think':'high','_quiet_think':'low',
                 'messages':[{'role':'user','content':'Fix app.py'}],
                 'tools':[WORKSPACE_SCHEMA], 'options':{'num_ctx':8192}}
        result={'message':{'role':'assistant','content':
            '{"name":"workspace_files","arguments":{"operation":"read","path":"app.py"}}'}}
        failure=main.OllamaError("Ошибка Ollama: error parsing tool call: raw='{definitely broken}'")
        with patch.object(main,'_ollama_chat_once',side_effect=[failure,result]) as call:
            self.assertEqual(main._ollama_chat(Mock(),payload,20),result)
            retry=call.call_args_list[1].args[1]
            self.assertNotIn('tools',retry)
            self.assertEqual(retry['think'],'low')
            self.assertIn('Native tool-call serialization failed',retry['messages'][-1]['content'])
        with patch.object(main,'_ollama_chat_once',side_effect=failure) as call:
            with self.assertRaises(main.OllamaError):
                main._ollama_chat(Mock(),payload,20)
            self.assertEqual(call.call_count,2)

    def test_http_500_tool_parse_error_uses_existing_protocol_retry(self):
        payload = {'model': 'test', 'tools': [WORKSPACE_SCHEMA], 'options': {'num_ctx': 8192},
                   'messages': [{'role': 'user', 'content': 'Fix app.py'},
                                {'role': 'tool', 'content': '{"path":"app.py"}'}]}
        reply = '{"name":"workspace_files","arguments":{"operation":"read","path":"app.py"}}'
        for detail, should_retry in (('error parsing tool call: raw=private reasoning', True),
                                     ('model runner exited', False)):
            with self.subTest(detail=detail):
                error = Mock(status_code=500, headers={}, reason='Internal Server Error',
                             text=json.dumps({'error': detail}))
                error.raise_for_status.side_effect = HTTPError('HTTP 500')
                success = Mock(status_code=200, headers={}, reason='OK')
                success.iter_lines.return_value = [json.dumps(
                    {'message': {'content': reply}, 'done': True, 'done_reason': 'stop'})]
                session = Mock()
                session.post.side_effect = [error, success]
                diagnostic = Mock()
                diagnostic.capture_ollama_service_log.return_value = ''
                if should_retry:
                    result = main._ollama_chat(session, payload, 20, diagnostic=diagnostic)
                    self.assertEqual(result['message']['content'], reply)
                    retry = session.post.call_args.kwargs['json']
                    self.assertNotIn('tools', retry)
                    self.assertEqual(retry['messages'][:-1], payload['messages'])
                    self.assertEqual(session.post.call_count, 2)
                else:
                    with self.assertRaisesRegex(main.OllamaError, 'HTTP 500'):
                        main._ollama_chat(session, payload, 20, diagnostic=diagnostic)
                    self.assertEqual(session.post.call_count, 1)
                http_error = next(call.args[1] for call in diagnostic.event.call_args_list
                                  if call.args[0] == 'ollama_http_error')
                self.assertEqual(http_error['response_body'], error.text)
                error.close.assert_called_once()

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

    def test_coding_loop_gets_one_focused_tool_retry(self):
        tools=[{'type':'function','function':{'name':'workspace_files','parameters':{}}}]
        payload={'model':'test','think':'high','_quiet_think':'low',
                 'messages':[{'role':'user','content':'Fix game.py'},
                             {'role':'tool','content':'{"path":"game.py","sha256":"abc"}'}],
                 'tools':tools}
        result={'message':{'role':'assistant','content':'','tool_calls':[{'function':{
            'name':'workspace_files','arguments':{'operation':'edit','path':'game.py'}}}]}}
        events=[]; token=ACTIVE_CONTEXT.set(ContextControl(4096,emit=lambda k,d:events.append((k,d))))
        try:
            with patch.object(main,'_ollama_chat_once',side_effect=[main.RepetitionError('loop'),result]) as call:
                self.assertEqual(main._ollama_chat(Mock(),payload,20),result)
                retry=call.call_args_list[1].args[1]
                self.assertEqual(retry['think'],'low')
                self.assertEqual(retry['messages'][:-1],payload['messages'])
                self.assertIn('NEXT response must be exactly one appropriate tool call',retry['messages'][-1]['content'])
                self.assertIn(('generation_restart', {'message': 'Repeated coding reasoning detected. Retrying once for a concrete workspace action.'}),events)
            with patch.object(main,'_ollama_chat_once',side_effect=main.RepetitionError('loop')) as call:
                with self.assertRaises(main.RepetitionError):
                    main._ollama_chat(Mock(),payload,20)
                self.assertEqual(call.call_count,2)
        finally:
            ACTIVE_CONTEXT.reset(token)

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
