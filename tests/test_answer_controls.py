from copy import deepcopy
import json
import threading
import unittest
from unittest.mock import patch

import chat_store
import image_inputs
import main
import test_images
import test_web
import web_app


class AnswerControlTests(unittest.TestCase):
    setUp = test_web.WebApiTests.setUp
    tearDown = test_web.WebApiTests.tearDown

    def seed(self):
        photo = image_inputs.prepare_attachment(test_images.raw_image())
        chat = chat_store.load_chat('retry-chat', 'test')
        turns = [
            {'instruction': 'Earlier question', 'answer': 'Earlier answer', 'success': True,
             'messages': [{'role': 'user', 'content': 'Earlier question'},
                          {'role': 'assistant', 'content': 'Earlier answer', 'thinking': 'Earlier thinking'}]},
            {'instruction': 'Describe this photo', 'answer': 'Original answer', 'success': True,
             'attachments': image_inputs.image_metadata([photo]), 'messages': [
                 {'role': 'user', 'content': 'Describe this photo', 'images': [photo['data']]},
                 {'role': 'assistant', 'content': '', 'thinking': 'Reasoning 1'},
                 {'role': 'assistant', 'content': 'Original answer', 'thinking': 'Reasoning 2'}]},
            {'instruction': 'Later question', 'answer': 'Later answer', 'success': True,
             'messages': [{'role': 'user', 'content': 'Later question'},
                          {'role': 'assistant', 'content': 'Later answer'}]},
        ]
        chat['turns'] = deepcopy(turns)
        chat['model'] = 'test'
        for turn in chat['turns']:
            turn['model'] = 'test'
        chat['summary'] = {'through_turn': 2, 'data': {'assistant_claims': ['Original answer in summary']}}
        chat_store.save_chat(chat)
        return chat, photo

    def test_previous_thinking_is_opt_in_and_only_replayed_for_the_same_model(self):
        chat, _ = self.seed()
        chat.pop('summary', None)
        chat['turns'].append({
            'model': 'test', 'instruction': 'Failed request', 'answer': '', 'success': False,
            'messages': [{'role': 'user', 'content': 'Failed request'},
                         {'role': 'assistant', 'content': '', 'thinking': 'Failed reasoning'}],
        })
        ordinary, _ = chat_store.context_messages(chat, model='test')
        enabled, _ = chat_store.context_messages(chat, model='test', include_thinking=True)
        other_model, _ = chat_store.context_messages(chat, model='other', include_thinking=True)
        raw, _ = chat_store.context_messages(chat, model='test', include_thinking=True, raw_mode=True)
        self.assertNotIn('Earlier thinking', json.dumps(ordinary))
        self.assertIn('Earlier thinking', json.dumps(enabled))
        self.assertIn('Reasoning 1', json.dumps(enabled))
        self.assertNotIn('Failed reasoning', json.dumps(enabled))
        self.assertNotIn('Earlier thinking', json.dumps(other_model))
        self.assertNotIn('Earlier thinking', json.dumps(raw))

    def test_generation_setting_replays_and_persists_previous_thinking(self):
        chat, _ = self.seed()
        chat.pop('summary', None)
        chat_store.save_chat(chat)

        def fake_run(instruction, model, **kwargs):
            self.assertTrue(kwargs['include_previous_thinking'])
            self.assertIn('Earlier thinking', json.dumps(kwargs['prior_messages']))
            kwargs['run_details'].update(
                success=True, instruction=instruction, answer='Continued answer', model=model,
                messages=[{'role': 'user', 'content': instruction},
                          {'role': 'assistant', 'content': 'Continued answer'}])

        with patch.object(main, 'run', side_effect=fake_run):
            response = self.client.post('/api/chats/retry-chat/messages', headers=self.headers, json={
                'message': 'Continue the reasoning.',
                'generation_settings': {'include_previous_thinking': True},
            })
            response.get_data()
        stored = chat_store.load_chat('retry-chat', 'test')
        self.assertTrue(stored['generation_settings']['include_previous_thinking'])

    def retry(self, source, index=1):
        return self.client.post('/api/chats/retry-chat/messages', headers=self.headers,
            json={'retry_turn': index, 'retry_key': web_app.retry_key(source), 'model': 'new-model', 'think': True})

    def test_retry_uses_original_request_images_and_only_preceding_context(self):
        chat, photo = self.seed()
        original = deepcopy(chat['turns'])
        def fake_run(instruction, model, **kwargs):
            self.assertEqual(instruction, 'Describe this photo')
            self.assertEqual(model, 'new-model')
            self.assertTrue(kwargs['think'])
            self.assertEqual(kwargs['images'][0]['data'], photo['data'])
            history = json.dumps(kwargs['prior_messages'])
            self.assertIn('Earlier answer', history)
            self.assertNotIn('Original answer', history)
            self.assertNotIn('Later question', history)
            self.assertNotIn('Earlier thinking', history)
            kwargs['run_details'].update(success=True, instruction=instruction, answer='Alternative answer',
                model=model, messages=[{'role': 'user', 'content': instruction},
                                       {'role': 'assistant', 'content': 'Alternative answer', 'thinking': 'New reasoning'}])
        with patch.object(main, 'run', side_effect=fake_run), \
             patch.object(image_inputs, 'download_image', side_effect=AssertionError('Must not re-fetch saved image')):
            response = self.retry(chat['turns'][1])
            events = [json.loads(line) for line in response.get_data(as_text=True).splitlines()]
        done = next(e['data'] for e in events if e['type'] == 'done')
        self.assertTrue(done['persisted'])
        self.assertEqual(done['turn_index'], 3)
        stored = chat_store.load_chat('retry-chat', 'test')
        self.assertEqual(stored['turns'][:3], original)
        self.assertEqual(stored['turns'][3]['retry_of']['turn_index'], 1)
        self.assertEqual(done['retry_key'], web_app.retry_key(stored['turns'][3]))
        context, _ = chat_store.context_messages(stored)
        context_text = json.dumps(context)
        self.assertIn('Alternative answer', context_text)
        self.assertNotIn('Original answer', context_text)

    def test_retry_chain_does_not_share_sibling_attempt_answers(self):
        chat,_=self.seed()
        alternative={'instruction':'Describe this photo','answer':'Alternative answer','success':True,
                     'messages':[{'role':'user','content':'Describe this photo'},
                                 {'role':'assistant','content':'Alternative answer'}],
                     'retry_of':{'turn_index':1,'retry_key':web_app.retry_key(chat['turns'][1])}}
        chat['turns'].append(alternative)
        _instruction,_images,prior=web_app.retry_inputs(chat,3,web_app.retry_key(alternative))
        text=json.dumps(prior)
        self.assertIn('Earlier answer',text)
        self.assertNotIn('Original answer',text)
        self.assertNotIn('Alternative answer',text)
        self.assertNotIn('Later answer',text)

    def test_edit_and_resend_uses_new_text_with_original_context_and_images(self):
        chat,photo=self.seed()
        def fake_run(instruction,model,**kwargs):
            self.assertEqual(instruction,'Describe this photo more briefly')
            self.assertEqual(kwargs['images'][0]['data'],photo['data'])
            history=json.dumps(kwargs['prior_messages'])
            self.assertIn('Earlier answer',history)
            self.assertNotIn('Original answer',history)
            self.assertNotIn('Later answer',history)
            kwargs['run_details'].update(success=True,instruction=instruction,answer='Brief answer',
                model=model,messages=[{'role':'user','content':instruction},
                                      {'role':'assistant','content':'Brief answer'}])
        with patch.object(main,'run',side_effect=fake_run):
            response=self.client.post('/api/chats/retry-chat/messages',headers=self.headers,json={
                'retry_turn':1,'retry_key':web_app.retry_key(chat['turns'][1]),
                'edited_message':'Describe this photo more briefly'})
            response.get_data()
        stored=chat_store.load_chat('retry-chat','test')['turns'][-1]
        self.assertEqual(stored['instruction'],'Describe this photo more briefly')
        self.assertEqual(stored['retry_of']['turn_index'],1)
        self.assertEqual(stored['attachments'],chat['turns'][1]['attachments'])

    def test_cancelled_retry_preserves_all_original_answers(self):
        chat, _ = self.seed()
        with patch.object(main, 'run', side_effect=InterruptedError('stopped')):
            response = self.retry(chat['turns'][1])
            events = [json.loads(line) for line in response.get_data(as_text=True).splitlines()]
        self.assertIn('cancelled', [event['type'] for event in events])
        stored = chat_store.load_chat('retry-chat', 'test')['turns']
        self.assertEqual(stored[:len(chat['turns'])], chat['turns'])
        self.assertFalse(stored[-1]['success'])
        self.assertEqual(stored[-1]['stop_reason'], 'cancelled')

    def test_retry_can_override_original_router_setting(self):
        chat, _ = self.seed()
        self.assertFalse(chat['turns'][1].get('router_disabled', False))
        def fake_run(instruction, model, **kwargs):
            self.assertTrue(kwargs['router_disabled'])
            kwargs['run_details'].update(success=True, instruction=instruction, answer='No-router answer',
                model=model, messages=[{'role':'user','content':instruction},
                                       {'role':'assistant','content':'No-router answer'}])
        with patch.object(main,'run',side_effect=fake_run):
            response=self.client.post('/api/chats/retry-chat/messages',headers=self.headers,json={
                'retry_turn':1,'retry_key':web_app.retry_key(chat['turns'][1]),'router_disabled':True})
            response.get_data()
        stored=chat_store.load_chat('retry-chat','test')
        self.assertTrue(stored['turns'][-1]['router_disabled'])
        self.assertTrue(stored['router_disabled'])

    def test_stale_or_missing_source_never_starts_generation(self):
        chat, _ = self.seed()
        stale = {**chat['turns'][1], 'answer': 'Changed answer'}
        for source, index in ((stale, 1), (chat['turns'][1], 9)):
            with patch.object(main, 'run') as run:
                response = self.retry(source, index)
                self.assertEqual(response.status_code, 400)
                self.assertIn('error', response.get_json())
                run.assert_not_called()

    def test_retry_validation_auth_and_busy_generation(self):
        chat, _ = self.seed()
        self.assertEqual(self.client.post('/api/chats/retry-chat/messages', json={
            'retry_turn': 1, 'retry_key': web_app.retry_key(chat['turns'][1])}).status_code, 401)
        for value in (-1, True, 'one'):
            response = self.client.post('/api/chats/retry-chat/messages', headers=self.headers,
                json={'retry_turn': value, 'retry_key': web_app.retry_key(chat['turns'][1])})
            self.assertEqual(response.status_code, 400)
        with web_app._JOBS_GUARD:
            web_app._ACTIVE_JOBS['retry-chat'] = threading.Event()
        try:
            self.assertEqual(self.retry(chat['turns'][1]).status_code, 409)
        finally:
            with web_app._JOBS_GUARD:
                web_app._ACTIVE_JOBS.pop('retry-chat', None)

    def test_history_exposes_thinking_and_stable_retry_keys(self):
        chat, _ = self.seed()
        response = self.client.get('/api/chats/retry-chat', headers=self.headers).get_json()
        turn = response['turns'][1]
        self.assertEqual(turn['thinking'], 'Reasoning 1\n\nReasoning 2')
        self.assertEqual(turn['retry_key'], web_app.retry_key(chat['turns'][1]))

    def test_delete_individual_retry_attempt_relinks_the_group(self):
        chat, _ = self.seed()
        first_retry = {'instruction':'Describe this photo','answer':'Retry one','success':True,
                       'messages':[{'role':'user','content':'Describe this photo'},
                                   {'role':'assistant','content':'Retry one'}],
                       'retry_of':{'turn_index':1,'retry_key':web_app.retry_key(chat['turns'][1])}}
        second_retry = {'instruction':'Describe this photo','answer':'Retry two','success':True,
                        'messages':[{'role':'user','content':'Describe this photo'},
                                    {'role':'assistant','content':'Retry two'}],
                        'retry_of':{'turn_index':3,'retry_key':web_app.retry_key(first_retry)}}
        chat['turns'].extend([first_retry,second_retry]);chat_store.save_chat(chat)
        response=self.client.delete('/api/chats/retry-chat/attempts/3',headers=self.headers,
                                    json={'retry_key':web_app.retry_key(first_retry)})
        self.assertEqual(response.status_code,200)
        stored=chat_store.load_chat('retry-chat','test')
        self.assertNotIn('summary',stored)
        self.assertEqual(stored['turns'][3]['answer'],'Retry two')
        self.assertEqual(stored['turns'][3]['retry_of']['turn_index'],1)
        self.assertEqual(stored['stats']['turns'],4)

        original=stored['turns'][1]
        response=self.client.delete('/api/chats/retry-chat/attempts/1',headers=self.headers,
                                    json={'retry_key':web_app.retry_key(original)})
        self.assertEqual(response.status_code,200)
        stored=chat_store.load_chat('retry-chat','test')
        promoted=next(turn for turn in stored['turns'] if turn['answer']=='Retry two')
        self.assertNotIn('retry_of',promoted)
        context,_=chat_store.context_messages(stored)
        self.assertIn('Retry two',json.dumps(context))

    def test_only_attempt_and_stale_delete_are_rejected(self):
        chat,_=self.seed()
        only=chat['turns'][0]
        response=self.client.delete('/api/chats/retry-chat/attempts/0',headers=self.headers,
                                    json={'retry_key':web_app.retry_key(only)})
        self.assertEqual(response.status_code,409)
        response=self.client.delete('/api/chats/retry-chat/attempts/1',headers=self.headers,
                                    json={'retry_key':'0'*64})
        self.assertEqual(response.status_code,409)

    def test_continue_from_attempt_selects_context_branch(self):
        chat,_=self.seed()
        retry={'instruction':'Describe this photo','answer':'Alternative answer','success':True,
               'messages':[{'role':'user','content':'Describe this photo'},
                           {'role':'assistant','content':'Alternative answer'}],
               'retry_of':{'turn_index':1,'retry_key':web_app.retry_key(chat['turns'][1])}}
        chat['turns'].append(retry);chat_store.save_chat(chat)
        before,_=chat_store.context_messages(chat_store.load_chat('retry-chat','test'))
        self.assertIn('Alternative answer',json.dumps(before))
        response=self.client.patch('/api/chats/retry-chat/branch',headers=self.headers,
                                   json={'turn_index':1,'retry_key':web_app.retry_key(chat['turns'][1])})
        self.assertEqual(response.status_code,200)
        stored=chat_store.load_chat('retry-chat','test')
        context,_=chat_store.context_messages(stored);text=json.dumps(context)
        self.assertIn('Original answer',text);self.assertNotIn('Alternative answer',text)
        opened=self.client.get('/api/chats/retry-chat',headers=self.headers).get_json()
        self.assertTrue(opened['turns'][1]['active_branch'])
        self.assertFalse(opened['turns'][3]['active_branch'])
