import json
import unittest
from unittest.mock import Mock,patch
import main
import tool_routing as routing
from tool_loader import load_tools

class RoutingTests(unittest.TestCase):
    def plan(self, instruction, decision):
        response=Mock();response.json.return_value={'response':json.dumps(decision)}
        schemas,_=load_tools(diagnostics=False)
        with patch.object(routing.requests,'post',return_value=response) as post:
            result=routing.plan_tool_route('test',instruction,schemas,[],False,'http://local/api/chat',16384,'5m')
            request=post.call_args.kwargs['json']
            self.assertFalse(request['think']);self.assertTrue(request['raw']);self.assertNotIn('messages',request)
            return result
    def test_reference_topics_and_wordings_do_not_require_lookup_verbs(self):
        for instruction,query in [
            ('А ты можешь назвать дату основная города Маркса в Саратовской области?','Маркс Саратовская область'),
            ('What did Ada Lovelace contribute?','Ada Lovelace'),
            ('Расскажи о картине Чёрный квадрат','Чёрный квадрат'),
            ('Why is the sky blue?','Rayleigh scattering'),
            ('Who invented the transistor?','transistor')]:
            route=self.plan(instruction,{'mode':'tool','tool':'wikipedia_search','arguments':{'query':query},'question':''})
            self.assertEqual(route['tool'],'wikipedia_search')
    def test_entity_or_region_replacement_falls_back_to_original_request(self):
        question='Tell me about Маркс in Саратовской области'
        r=self.plan(question,{'mode':'tool','tool':'wikipedia_search','arguments':'{"query":"Karl Marx","selected_title":"Karl Marx"}','question':''})
        self.assertEqual(r['arguments']['query'],question)
        self.assertNotIn('selected_title',r['arguments'])
    def test_abbreviated_entity_is_not_silently_expanded(self):
        r=self.plan('Tell me about Saint P',{'mode':'tool','tool':'wikipedia_search',
                    'arguments':{'query':'Saint Petersburg'},'question':''})
        self.assertEqual(r['arguments']['query'],'Tell me about Saint P')

    def test_malformed_routes_fail_closed_and_creative_stays_direct(self):
        r=self.plan('Write a poem',{'mode':'creative','tool':'','arguments':'{}','question':''})
        self.assertEqual(r['mode'],'creative')
        r=self.plan('Question',{'mode':'tool','tool':'invented_tool','arguments':'{}','question':''})
        self.assertEqual(r['mode'],'clarify');self.assertTrue(r['routing_failed'])

    def test_symbolic_text_bypasses_factual_tool_routing(self):
        schemas,_=load_tools(diagnostics=False)
        with patch.object(routing.requests,'post') as post:
            result=routing.plan_tool_route('test','.... . ... ... ___',schemas,[],False,
                                           'http://local/api/chat',16384,'5m')
        self.assertEqual(result['mode'],'reasoning')
        post.assert_not_called()

    def test_literal_arithmetic_bypasses_model_router(self):
        schemas,_=load_tools(diagnostics=False)
        for expression, normalized in (('2+3', '2+3'), (' (5 * -4) ', '(5 * -4)'),
                                       ('6×7', '6*7'), ('8÷2', '8/2')):
            with self.subTest(expression=expression), patch.object(routing.requests, 'post') as post:
                result=routing.plan_tool_route('test',expression,schemas,[],False,
                                               'http://local/api/chat',16384,'5m')
            self.assertEqual(result, {'mode':'tool','tool':'calculator',
                                      'arguments':{'expression':normalized},'question':'',
                                      'fast_path':'literal_arithmetic'})
            post.assert_not_called()

    def test_obvious_casual_conversation_bypasses_model_router(self):
        schemas,_=load_tools(diagnostics=False)
        for message in ('Hi there', "Let's talk", 'Привет!', 'Давай поговорим',
                        'Բարև', 'Եկեք զրուցենք'):
            with self.subTest(message=message), patch.object(routing.requests,'post') as post:
                result=routing.plan_tool_route('test',message,schemas,[],False,
                                               'http://local/api/chat',16384,'5m')
            self.assertEqual(result['mode'],'reasoning')
            self.assertEqual(result['fast_path'],'casual_conversation')
            post.assert_not_called()

    def test_greeting_plus_request_still_uses_model_router(self):
        result=self.plan('Hi, what is the weather in Yerevan?',
                         {'mode':'tool','tool':'weather_forecast',
                          'arguments':{'location':'Yerevan'},'question':''})
        self.assertEqual(result['mode'],'tool')

    def test_router_uses_small_bounded_context_and_output(self):
        response=Mock();response.json.return_value={'response':json.dumps(
            {'mode':'reasoning','tool':'','arguments':{},'question':''})}
        schemas,_=load_tools(diagnostics=False)
        with patch.object(routing.requests,'post',return_value=response) as post:
            routing.plan_tool_route('test','Explain this idea',schemas,[],False,
                                    'http://local/api/chat',65536,'5m')
        options=post.call_args.kwargs['json']['options']
        self.assertEqual(options['num_ctx'],4096)
        self.assertEqual(options['num_predict'],128)

    def test_arithmetic_in_prose_still_uses_model_router(self):
        result=self.plan('Please explain why 2+3 is 5',
                         {'mode':'reasoning','tool':'','arguments':{},'question':''})
        self.assertEqual(result['mode'],'reasoning')

    def test_weather_detail_followup_uses_existing_tool_evidence(self):
        schemas,_=load_tools(diagnostics=False)
        prior=[{'role':'tool','tool_name':'weather_forecast','content':json.dumps({
            'ok':True,'location':{'name':'Yerevan'},
            'forecast':{'current':{'relative_humidity_2m':75}}})}]
        for question in ('Humidity in Yerevan?', 'Влажность в Yerevan?', 'Խոնավությունը Yerevan-ում՞'):
            with self.subTest(question=question), patch.object(routing.requests,'post') as post:
                result=routing.plan_tool_route('test',question,schemas,prior,False,
                                               'http://local/api/chat',16384,'5m')
                self.assertEqual(result['mode'],'context')
                post.assert_not_called()

    def test_weather_detail_does_not_reuse_different_named_location(self):
        schemas,_=load_tools(diagnostics=False)
        prior=[{'role':'tool','tool_name':'weather_forecast','content':json.dumps({
            'ok':True,'location':{'name':'Yerevan'},
            'forecast':{'current':{'relative_humidity_2m':75}}})}]
        response=Mock();response.json.return_value={'response':json.dumps(
            {'mode':'tool','tool':'weather_forecast','arguments':{'location':'Tokyo'},'question':''})}
        with patch.object(routing.requests,'post',return_value=response) as post:
            result=routing.plan_tool_route('test','Humidity in Tokyo?',schemas,prior,False,
                                           'http://local/api/chat',16384,'5m')
        self.assertEqual(result['mode'],'tool')
        self.assertEqual(result['arguments']['location'],'Tokyo')
        post.assert_called_once()
    def test_routed_tool_executes_before_any_answer_generation(self):
        schemas,_=load_tools(diagnostics=False)
        cases=[('wikipedia_search',{'query':'Ada Lovelace'}),('calculator',{'expression':'37*29'}),
               ('get_current_datetime',{}),('weather_forecast',{'location':'Yerevan'}),('read_file',{'path':'README.md'}),('list_directory',{'path':'.'})]
        for name,args in cases:
            executed=[];details={}
            execute=Mock(side_effect=lambda **kw:(executed.append(kw) or {'ok':True,'result':'verified'}))
            schema=next(s for s in schemas if s['function']['name']==name)
            def answer(*a,**kw):
                self.assertEqual(len(executed),1)
                return {'message':{'role':'assistant','content':'Based on the tool evidence.'}}
            with patch.object(main,'plan_tool_route',return_value={'mode':'tool','tool':name,'arguments':args}), \
                 patch.object(main,'load_tools',return_value=([schema],{name:execute})), \
                 patch.object(main,'_ollama_chat',side_effect=answer):
                main.run('Please help with this question','test',run_details=details,log_enabled=False,console_output=False)
            self.assertEqual(details['tools_used'],[name]);self.assertEqual(details['model_calls'],1)

    def test_literal_arithmetic_returns_verified_result_without_model_call(self):
        from tools.calculator import SCHEMA, execute
        details={}
        route={'mode':'tool','tool':'calculator','arguments':{'expression':'2+3'},
               'question':'','fast_path':'literal_arithmetic'}
        with patch.object(main,'plan_tool_route',return_value=route), \
             patch.object(main,'load_tools',return_value=([SCHEMA],{'calculator':execute})), \
             patch.object(main,'_ollama_chat') as model:
            answer=main.run('2+3','test',run_details=details,log_enabled=False,
                            console_output=False)
        self.assertEqual(answer,'**5**')
        self.assertEqual(details['tools_used'],['calculator'])
        self.assertEqual(details['model_calls'],0)
        self.assertEqual(details['stop_reason'],'completed')
        model.assert_not_called()

    def test_answer_payload_keeps_only_the_routed_tool(self):
        schemas,dispatch=load_tools(diagnostics=False)
        dispatch['wikipedia_search']=Mock(return_value={
            'ok':True,'requires_selection':False,'matched_title':'Ada Lovelace',
            'extract':'Evidence'})
        payloads=[]
        def answer(session,payload,*args,**kwargs):
            payloads.append(payload)
            return {'message':{'role':'assistant','content':'Grounded answer.'}}
        route={'mode':'tool','tool':'wikipedia_search',
               'arguments':{'query':'Ada Lovelace'},'question':''}
        with patch.object(main,'plan_tool_route',return_value=route), \
             patch.object(main,'load_tools',return_value=(schemas,dispatch)), \
             patch.object(main,'_ollama_chat',side_effect=answer):
            result=main.run('Who was Ada Lovelace?','test',log_enabled=False,
                            console_output=False)
        self.assertEqual(result,'Grounded answer.')
        self.assertEqual([[s['function']['name'] for s in p.get('tools',[])] for p in payloads],
                         [['wikipedia_search']])

    def test_prompt_rules_are_scoped_to_available_tools(self):
        direct=main.build_system_prompt(available_tools=[])
        wiki=main.build_system_prompt(available_tools=['wikipedia_search'])
        weather=main.build_system_prompt(available_tools=['weather_forecast'])
        self.assertLess(len(direct),500)
        self.assertNotIn('requires_selection',direct)
        self.assertIn('requires_selection',wiki)
        self.assertNotIn('weather',wiki.casefold())
        self.assertIn('Never invent a location',weather)
        self.assertNotIn('Current local', direct)
        self.assertEqual(direct, main.build_system_prompt(available_tools=[]))
    def test_ambiguous_lookup_uses_structured_selection_before_answer(self):
        from tools.wikipedia_search import SCHEMA
        decisions=[{'mode':'tool','tool':'wikipedia_search','arguments':{'query':'subject'}},
                   {'mode':'tool','tool':'wikipedia_search','arguments':{'query':'subject','selected_title':'Exact subject'}}]
        results=[{'ok':True,'requires_selection':True,'candidates':[{'title':'Exact subject'}]},
                 {'ok':True,'requires_selection':False,'matched_title':'Exact subject','extract':'Verified fact'}]
        dispatch=Mock(side_effect=results)
        def answer(*args,**kw):
            self.assertEqual(dispatch.call_count,2)
            return {'message':{'role':'assistant','content':'Verified fact'}}
        with patch.object(main,'plan_tool_route',side_effect=decisions) as planner, \
             patch.object(main,'load_tools',return_value=([SCHEMA],{'wikipedia_search':dispatch})), \
             patch.object(main,'_ollama_chat',side_effect=answer):
            text=main.run('What is known about this subject?','test',log_enabled=False,console_output=False)
            self.assertEqual(text,'Verified fact');self.assertEqual(planner.call_count,2)

    def test_clarification_never_starts_speculative_answer_generation(self):
        schemas,dispatch=load_tools(diagnostics=False)
        with patch.object(main,'plan_tool_route',return_value={'mode':'clarify','question':'Which person do you mean?'}), \
             patch.object(main,'_ollama_chat') as model,patch.object(main,'load_tools',return_value=(schemas,dispatch)):
            answer=main.run('Tell me about Alex','test',log_enabled=False,console_output=False)
            self.assertEqual(answer,'Which person do you mean?');model.assert_not_called()
