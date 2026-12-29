import base64
import io
import os
import wave
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

import telegram_bot
from scheduled_tasks import TaskScheduler
import web_app

TOKEN = '12345:abcdefghijklmnopqrstuvwxyz'


class TelegramBotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'private' / 'bot.sqlite3'
        capabilities = patch.object(web_app.main, 'get_model_capabilities', return_value=set())
        self.capabilities = capabilities.start()
        self.addCleanup(capabilities.stop)
        self.generate = Mock(side_effect=lambda settings, history, text, **_: f'{len(history)} {text}')
        self.bot = telegram_bot.TelegramBot(self.path, self.generate, lambda *_: True, lambda *_: None)
        self.bot.save({'token': TOKEN, 'enabled': True, 'model': 'model',
                       'allowed_users': [1, 2], 'idle_minutes': 1}, ['model'],
                      validate_thinking=web_app.validate_thinking)

    def receive(self, *updates):
        with patch.object(telegram_bot, 'telegram_call', return_value=updates):
            with self.bot.database() as db:
                settings, cursor = self.bot.config(db)
            self.bot.receive(settings, cursor)

    @staticmethod
    def update(identifier, chat, text, kind='private'):
        return {'update_id': identifier, 'message': {
            'chat': {'type': kind, 'id': chat}, 'from': {'id': chat}, 'text': text, 'date': int(time.time()),
        }}

    def drain(self, count):
        with patch.object(telegram_bot, 'telegram_call') as remote:
            for _ in range(count * 2):
                self.bot.step()
        return [(call.kwargs['chat_id'], call.kwargs['text']) for call in remote.call_args_list]

    def enable_dynamic(self):
        models = {'text': 'writer', 'vision': 'camera', 'audio': 'listener',
                  'video': 'film', 'task': 'planner'}
        self.bot.save({'model_mode': 'dynamic', 'models': models}, list(models.values()),
                      validate_thinking=web_app.validate_thinking,
                      capabilities=lambda _: {'completion', 'vision', 'audio'})
        return models

    def test_completion_receives_only_successful_generated_answer(self):
        self.bot.on_generated = Mock()
        self.generate.side_effect = ['Visible answer', RuntimeError('failed')]
        self.receive(self.update(10, 1, 'Question'), self.update(11, 1, 'Another'), self.update(12, 1, '/help'))
        self.drain(3)
        self.bot.on_generated.assert_called_once_with('Visible answer')

    def test_text_reply_supplies_context_without_saved_history(self):
        original = self.update(9, 1, 'Salve! Quid agis?')['message']
        reply = self.update(10, 1, 'Translate this')
        reply['message'].update(reply_to_message=original, quote={'text': 'Quid agis?'})
        self.generate.return_value = 'Как дела?'
        self.generate.side_effect = None
        self.receive(reply)
        self.drain(1)
        _, history, request = self.generate.call_args.args
        self.assertEqual(history, [])
        self.assertIn('Quid agis?', request)
        self.assertNotIn('Salve!', request)
        self.assertTrue(request.endswith('Translate this'))
        self.receive(self.update(11, 1, 'Cite the original'))
        self.drain(1)
        _, followup_history, followup = self.generate.call_args.args
        self.assertEqual(followup, 'Cite the original')
        self.assertEqual(followup_history, [
            {'role': 'user', 'content': request},
            {'role': 'assistant', 'content': 'Как дела?'},
        ])

    def test_context_memory_error_retries_with_route_fallback(self):
        self.bot.save({'fallback_models': {'text': 'small-model'}}, ['model', 'small-model'],
                      validate_thinking=web_app.validate_thinking,
                      capabilities=lambda _: {'completion'})
        self.generate.side_effect = [telegram_bot.TelegramError('No room', code='context_memory'), 'Fallback answer']
        self.receive(self.update(10, 1, 'Hello'))
        self.bot.step()
        self.assertEqual([call.args[0]['model'] for call in self.generate.call_args_list], ['model', 'small-model'])

    def test_users_can_be_allowed_or_blocked_and_unknown_users_are_listed_without_queueing(self):
        denied = self.update(10, 3, 'Hello')
        denied['message']['from']['username'] = 'new_user'
        self.receive(denied)
        self.assertIsNone(self.bot.next_item()[2])
        self.assertEqual(self.bot.user_contacts(), [{'id': 3, 'name': '', 'username': 'new_user',
                                                     'allowed': False, 'blocked': False}])
        self.bot.save({'allow_all': True, 'blocked_users': [3]}, ['model'],
                      validate_thinking=web_app.validate_thinking)
        settings = self.bot.settings()
        self.assertFalse(self.bot.allowed(settings, 3))
        self.assertNotIn(3, [contact['id'] for contact in self.bot.notification_targets()[1]])
        self.assertTrue(self.bot.allowed(settings, 1))

    def test_dynamic_routes_media_and_replies_but_shares_text_history(self):
        self.enable_dynamic()
        photo = self.update(10, 1, '')
        photo['message'].update(photo=[{'file_id': 'photo'}], caption='Describe this')
        followup = self.update(11, 1, 'What did you say it looked like?')
        inspect = self.update(12, 1, 'Look again at its color')
        inspect['message']['reply_to_message'] = photo['message']
        voice = self.update(13, 1, '')
        voice['message']['voice'] = {'file_id': 'voice'}
        video = self.update(14, 1, '')
        video['message']['video_note'] = {'file_id': 'video'}
        self.receive(photo, followup, inspect, voice, video)
        self.drain(5)
        calls = self.generate.call_args_list
        self.assertEqual([call.args[0]['model'] for call in calls],
                         ['camera', 'writer', 'camera', 'listener', 'film'])
        self.assertNotIn('media', calls[1].kwargs)
        self.assertEqual(calls[1].args[1], [
            {'role': 'user', 'content': '[Photo attachment] Describe this'},
            {'role': 'assistant', 'content': '0 Describe this'},
        ])
        self.assertEqual(calls[2].kwargs['media']['file_id'], 'photo')
        self.assertEqual(calls[2].args[2], 'Look again at its color')

    def test_two_workers_preserve_chat_order_and_process_another_chat(self):
        self.enable_dynamic()
        photo = self.update(12, 2, '')
        photo['message']['photo'] = [{'file_id': 'photo'}]
        self.receive(self.update(10, 1, 'first'), self.update(11, 1, 'follow-up'), photo)
        entered, finish = threading.Event(), threading.Event()

        def generate(settings, history, text, **kwargs):
            if text == 'first':
                entered.set()
                if not finish.wait(5):
                    raise RuntimeError('Test generation timed out')
            return f'{settings["model"]} {len(history)}'

        self.generate.side_effect = generate
        worker = threading.Thread(target=self.bot.step)
        worker.start()
        try:
            self.assertTrue(entered.wait(5))
            self.bot.step()
            self.assertEqual([call.args[0]['model'] for call in self.generate.call_args_list],
                             ['writer', 'camera'])
        finally:
            finish.set()
            worker.join(5)
        replies = self.drain(3)
        self.assertEqual([reply for chat, reply in replies if chat == 1], ['writer 0', 'writer 2'])

    def test_concurrency_reservation_requires_distinct_models(self):
        self.assertTrue(web_app.reserve_telegram('writer', True))
        try:
            self.assertFalse(web_app.reserve_telegram('writer:latest', True))
            self.assertTrue(web_app.reserve_telegram('camera', True))
            try:
                self.assertFalse(web_app.reserve_telegram('planner', True))
            finally:
                web_app.release_telegram('camera')
            self.assertTrue(web_app._TELEGRAM_ACTIVE)
        finally:
            web_app.release_telegram('writer')
        self.assertFalse(web_app._TELEGRAM_ACTIVE)

    def test_ram_admission_uses_actual_context_and_waits_when_models_do_not_fit(self):
        waiting, admitted = threading.Event(), threading.Event()

        def run_photo():
            with web_app.telegram_inference('camera', 9216, lambda *_, **__: waiting.set()) as plan:
                if plan['allowed']:
                    admitted.set()

        with patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app, 'can_share_model_memory', return_value=False) as budget:
            with web_app.telegram_inference('writer', 3072):
                worker = threading.Thread(target=run_photo, daemon=True)
                worker.start()
                self.assertTrue(waiting.wait(5))
                self.assertFalse(admitted.is_set())
                budget.assert_called_with([('writer', 3072), ('camera', 9216)], web_app.main.OLLAMA_URL)
            worker.join(5)
            self.assertTrue(admitted.is_set())
            budget.return_value = True
            with web_app.telegram_inference('writer', 3072), web_app.telegram_inference('camera', 9216):
                self.assertEqual(len(web_app._TELEGRAM_ALLOCATIONS), 2)
        self.assertFalse(web_app._TELEGRAM_ALLOCATIONS)

    def test_photo_context_expands_with_full_reply_budget_and_reports_ram_failure(self):
        self.capabilities.return_value = {'vision'}
        settings = {'model': 'camera', 'token': TOKEN, 'instructions': '',
                    'max_output_tokens': 2048, 'thinking': 'auto'}
        media = {'kind': 'vision', 'file_id': 'fixture'}
        with patch.object(web_app, 'prepare_media', return_value={'data': 'fixture-image'}), \
             patch.object(web_app.main, 'estimated_input_tokens', return_value=5371), \
             patch.object(web_app, 'check_context_memory') as memory, \
             patch.object(web_app.main, '_ollama_chat_once', return_value={
                 'done': True, 'message': {'content': 'photo understood'}}) as stream:
            memory.return_value = {'allowed': True, 'model_max_context_tokens': 131072}
            self.assertEqual(web_app.telegram_answer(settings, [], 'Describe this photo', media=media),
                             'photo understood')
            self.assertEqual(stream.call_args.args[1]['options'], {'num_ctx': 9216, 'num_predict': 3072})
            stream.reset_mock()
            memory.return_value = {'allowed': False, 'model_max_context_tokens': 131072}
            with self.assertRaisesRegex(web_app.TelegramError, 'available RAM'):
                web_app.telegram_answer(settings, [], 'Describe this photo', media=media)
            memory.return_value = {'allowed': True, 'model_max_context_tokens': None}
            with self.assertRaisesRegex(web_app.TelegramError, 'could not verify'):
                web_app.telegram_answer(settings, [], 'Describe this photo', media=media)
            stream.assert_not_called()

    def test_dynamic_settings_require_installed_and_compatible_models(self):
        models = self.enable_dynamic()
        with self.assertRaisesRegex(ValueError, 'Voice and audio.*installed'):
            self.bot.save({'models': {'audio': 'missing'}}, list(models.values()),
                          validate_thinking=web_app.validate_thinking)
        with self.assertRaisesRegex(ValueError, 'Voice and audio.*support audio'):
            self.bot.save({}, list(models.values()), validate_thinking=web_app.validate_thinking,
                          capabilities=lambda _: {'completion', 'vision'})
        self.assertEqual(self.bot.public_settings()['models'], models)

    def test_media_is_queued_for_authorized_users_and_bytes_are_not_saved_in_history(self):
        voice = self.update(10, 1, '', 'private')
        voice['message']['voice'] = {'file_id': 'fixture-audio', 'file_size': 300}
        voice['message']['caption'] = 'What did I say?'
        denied = self.update(11, 9, '', 'private')
        denied['message']['photo'] = [{'file_id': 'fixture-denied'}]
        photo = self.update(12, 2, '', 'private')
        photo['message']['photo'] = [{'file_id': 'small', 'width': 32, 'height': 32},
                                    {'file_id': 'large', 'width': 64, 'height': 64}]
        self.receive(voice, denied, photo)
        self.assertEqual(self.bot.usage_metrics()['queued_messages'], 2)
        self.drain(2)
        calls = self.generate.call_args_list
        self.assertEqual(calls[0].args[2], 'What did I say?')
        self.assertEqual(calls[0].kwargs['media']['kind'], 'audio')
        self.assertEqual(calls[1].args[2], '')
        self.assertEqual(calls[1].kwargs['media']['file_id'], 'large')
        with self.bot.database() as storage:
            history = ' '.join(row['history'] for row in storage.execute('SELECT history FROM sessions'))
        self.assertIn('[Audio attachment]', history)
        self.assertIn('[Photo attachment]', history)
        self.assertNotIn('fixture-audio', history)
        self.assertNotIn('images', history)

    def test_video_circle_is_queued_and_retained_as_text_only(self):
        circle = self.update(10, 1, '')
        circle['message']['video_note'] = {'file_id': 'fixture-circle', 'duration': 3}
        self.receive(circle)
        self.assertEqual(self.bot.usage_metrics()['queued_messages'], 1)
        self.drain(1)
        self.assertEqual(self.generate.call_args.kwargs['media']['kind'], 'video')
        with self.bot.database() as db:
            history = db.execute('SELECT history FROM sessions').fetchone()['history']
        self.assertIn('[Video attachment]', history)
        self.assertNotIn('fixture-circle', history)

    def test_video_requests_vision_and_passes_soundtrack_only_to_audio_models(self):
        settings = {'model': 'model', 'token': TOKEN, 'instructions': '', 'max_output_tokens': 2048,
                    'thinking': 'low'}
        media = {'kind': 'video', 'file_id': 'clip'}
        data = io.BytesIO()
        Image.new('RGB', (320, 320)).save(data, 'JPEG')
        frame = {'data': base64.b64encode(data.getvalue()).decode()}
        data = io.BytesIO()
        with wave.open(data, 'wb') as audio:
            audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            audio.writeframes(bytes(16000 * 30 * 2))
        soundtrack = {'data': base64.b64encode(data.getvalue()).decode()}
        frames = [(5, frame), (15, frame), (25, frame)]
        with patch.object(web_app, 'prepare_video') as prepare:
            self.capabilities.return_value = {'audio'}
            with self.assertRaisesRegex(web_app.TelegramMediaError, 'does not support video frames'):
                web_app.telegram_answer(settings, [], '', media=media)
            prepare.assert_not_called()
        for supports_audio in (False, True):
            with self.subTest(supports_audio=supports_audio), \
                 patch.object(web_app, 'prepare_video',
                              return_value=(frames, soundtrack if supports_audio else None)) as prepare, \
                 patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
                 patch.object(web_app.main, '_ollama_chat_once', return_value={
                     'done': True, 'message': {'content': 'video understood'}}) as stream:
                caps = {'vision', 'tools'}
                self.capabilities.return_value = caps | ({'audio'} if supports_audio else set())
                self.assertEqual(web_app.telegram_answer(settings, [], 'Explain this', media=media), 'video understood')
                self.assertEqual(prepare.call_args.kwargs['include_audio'], supports_audio)
                message = stream.call_args.args[1]['messages'][-1]
                self.assertEqual(len(message['images']), 4 if supports_audio else 3)
                self.assertIn('5.00s, 15.00s, 25.00s', message['content'])
                self.assertIn('Explain this', message['content'])
                if supports_audio:
                    self.assertEqual(message['images'][-1], soundtrack['data'])

    def test_media_capability_rejection_never_downloads_the_attachment(self):
        settings = {'model': 'model', 'instructions': '', 'max_output_tokens': 128, 'thinking': 'auto'}
        with patch.object(web_app, 'prepare_media') as prepare:
            with self.assertRaisesRegex(web_app.TelegramMediaError, 'does not support audio'):
                web_app.telegram_answer(settings, [], '', media={'kind': 'audio'})
        prepare.assert_not_called()

    def test_photo_and_audio_are_sent_to_ollama_using_the_caption(self):
        settings = {'model': 'model', 'token': TOKEN, 'instructions': '', 'max_output_tokens': 128,
                    'thinking': 'auto'}
        response = {'done': True, 'message': {'content': 'media understood'}}
        for kind in ('audio', 'vision'):
            data = io.BytesIO()
            if kind == 'audio':
                with wave.open(data, 'wb') as audio:
                    audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    audio.writeframes(bytes(320))
            else:
                Image.new('RGB', (64, 64)).save(data, 'JPEG')
            encoded = base64.b64encode(data.getvalue()).decode()
            with self.subTest(kind=kind), \
                 patch.object(web_app, 'prepare_media', return_value={'data': encoded}), \
                 patch.object(web_app, 'prepare_audio_segments', return_value=([(1, {'data': encoded})], 1)), \
                 patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
                 patch.object(web_app.main, '_ollama_chat_once', return_value=response) as stream:
                self.capabilities.return_value = {kind}
                reply = web_app.telegram_answer(settings, [], 'Caption', media={'kind': kind})
                self.assertEqual(reply, 'media understood')
                user = stream.call_args.args[1]['messages'][-1]
                self.assertEqual(user, {'role': 'user', 'content': 'Caption', 'images': [encoded]})

    def test_long_audio_transcribes_in_order_and_answers_with_full_transcript(self):
        self.capabilities.return_value = {'audio'}
        settings = {'model': 'model', 'token': TOKEN, 'instructions': '', 'max_output_tokens': 128}
        clips = []
        for seconds in (30, 19):
            data = io.BytesIO()
            with wave.open(data, 'wb') as audio:
                audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                audio.writeframes(bytes(seconds * 32000))
            clips.append(base64.b64encode(data.getvalue()).decode())
        segments = [(30, {'data': clips[0]}), (49, {'data': clips[1]})]
        results = [{'done': True, 'message': {'content': text}}
                   for text in ('First words', 'Last words', 'Summary')]
        progress = Mock()
        with patch.object(web_app, 'prepare_audio_segments', return_value=(segments, 49)), \
             patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, '_ollama_chat_once', side_effect=results) as stream:
            answer = web_app.telegram_answer(settings, [], 'Summarize', media={'kind': 'audio'},
                                             on_audio_progress=progress)
        self.assertEqual(answer, 'Summary')
        messages = [call.args[1]['messages'][-1] for call in stream.call_args_list]
        self.assertEqual([m.get('images') for m in messages], [[clips[0]], [clips[1]], None])
        self.assertIn('First words\nLast words', messages[-1]['content'])
        self.assertIn('Summarize', messages[-1]['content'])
        self.assertEqual([call.args for call in progress.call_args_list], [(30, 49), (49, 49)])

    def test_long_captioned_audio_passes_sound_evidence_to_the_reply(self):
        self.capabilities.return_value = {'audio'}
        settings = {'model': 'model', 'token': TOKEN, 'instructions': '', 'max_output_tokens': 128}
        caption = "Can you identify the signal on the 30-meter band?"
        clips = []
        for end, seconds in ((30, 30), (49, 19)):
            data = io.BytesIO()
            with wave.open(data, 'wb') as audio:
                audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                audio.writeframes(bytes(seconds * 32000))
            clips.append((end, {'data': base64.b64encode(data.getvalue()).decode()}))
        results = [{'done': True, 'message': {'content': value}} for value in
                   ('No speech. A repeating short tone.', 'The pulses stop.', 'It contains pulsed tones.')]
        with patch.object(web_app, 'prepare_audio_segments', return_value=(clips, 49)), \
             patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, '_ollama_chat_once', side_effect=results) as stream:
            answer = web_app.telegram_answer(settings, [], caption, media={'kind': 'audio'})
        self.assertEqual(answer, 'It contains pulsed tones.')
        first, second, reply = [call.args[1]['messages'][-1] for call in stream.call_args_list]
        for message, (_, clip) in zip((first, second), clips):
            self.assertEqual(message['images'], [clip['data']])
            self.assertIn(caption, message['content'])
        self.assertIn('A repeating short tone.\nThe pulses stop.', reply['content'])
        self.assertNotIn('images', reply)

    def test_users_are_isolated_and_expiry_clears_only_local_memory(self):
        self.receive(self.update(10, 1, 'First'), self.update(11, 2, 'Second'),
                     self.update(12, 1, 'Follow-up'), self.update(13, 3, 'Denied'),
                     self.update(14, 1, 'Group', 'group'))
        self.assertEqual(self.drain(3), [(1, '0 First'), (2, '0 Second'), (1, '2 Follow-up')])
        with self.bot.database() as db:
            db.execute('UPDATE sessions SET seen=?', (time.time() - 61,))
        self.receive(self.update(15, 1, 'After idle'))
        self.assertEqual(self.drain(1), [(1, '0 After idle')])
        self.assertEqual(self.generate.call_count, 4)

    def test_notification_contacts_follow_current_bot_and_access(self):
        self.bot.save({'allow_all': True, 'allowed_users': []}, ['model'],
                      validate_thinking=web_app.validate_thinking)
        update = self.update(10, 3, 'Hello')
        update['message']['from'].update(first_name='Alice', username='alice')
        self.receive(update, self.update(11, 4, 'Hi'), self.update(12, -5, 'Group', kind='group'))
        settings, contacts = self.bot.notification_targets()
        self.assertTrue(settings['allow_all'])
        self.assertEqual({contact['id'] for contact in contacts}, {3, 4})
        alice = next(contact for contact in contacts if contact['id'] == 3)
        self.assertEqual((alice['name'], alice['username'], alice['known']), ('Alice', 'alice', True))
        self.bot.save({'allow_all': False, 'allowed_users': [4, 9]}, ['model'],
                      validate_thinking=web_app.validate_thinking)
        _, contacts = self.bot.notification_targets()
        self.assertEqual([contact['id'] for contact in contacts], [4, 9])
        self.assertFalse(contacts[1]['known'])
        self.bot.save({'allow_all': True, 'allowed_users': [], 'token': '98765:abcdefghijklmnopqrstuvwxyz'}, ['model'],
                      validate_thinking=web_app.validate_thinking)
        self.assertEqual(self.bot.notification_targets()[1], [])

    def test_usage_counts_sessions_and_unique_users_by_local_period(self):
        def receive(at, *updates):
            with patch.object(telegram_bot.time, 'time', return_value=at.timestamp()):
                self.receive(*updates)

        receive(datetime(2026, 10, 30, 12), self.update(10, 1, 'October'))
        receive(datetime(2026, 11, 8, 12), self.update(11, 1, 'Earlier week'))
        receive(datetime(2026, 11, 9, 12), self.update(12, 2, 'Monday'))
        receive(datetime(2026, 11, 10, 19), self.update(13, 1, 'Earlier hour'))
        first = datetime(2026, 11, 10, 20, 0, 10)
        message = self.update(14, 1, 'New connection')
        receive(first, message, message, self.update(15, 3, 'Denied'))
        receive(datetime(2026, 11, 10, 20, 0, 20), self.update(16, 1, 'Same session'))
        receive(datetime(2026, 11, 10, 20, 0, 30), self.update(17, 2, 'Another user'))
        now = datetime(2026, 11, 10, 20, 0, 40).timestamp()
        reopened = telegram_bot.TelegramBot(self.path, self.generate, lambda *_: True, lambda *_: None)
        stats = reopened.usage_metrics(now)
        self.assertEqual(stats['active_users'], 2)
        self.assertEqual(stats['periods'], {
            'all_time': {'connections': 6, 'unique_users': 2},
            'month': {'connections': 5, 'unique_users': 2},
            'week': {'connections': 4, 'unique_users': 2},
            'day': {'connections': 3, 'unique_users': 2},
            'hour': {'connections': 2, 'unique_users': 2},
        })
        self.assertEqual(reopened.usage_metrics(now + 60)['active_users'], 0)

    def test_restart_reuses_durable_reply_and_deduplicates_update(self):
        update = self.update(10, 1, 'Retried')
        self.receive(update, update)
        self.bot.step()
        with patch.object(telegram_bot, 'telegram_call', side_effect=telegram_bot.TelegramError('Offline')):
            with self.assertRaises(telegram_bot.TelegramError):
                self.bot.step()
        self.bot = telegram_bot.TelegramBot(self.path, self.generate, lambda *_: True, lambda *_: None)
        self.assertEqual(self.deliver_once(), [(1, '0 Retried')])
        self.receive(update)
        self.assertIsNone(self.bot.next_item()[2])
        self.assertEqual(self.generate.call_count, 1)

    def test_message_stays_queued_when_camera_owns_model_slot(self):
        self.bot.reserve = Mock(side_effect=[False, True])
        self.receive(self.update(10, 1, 'Please analyze this after the camera finishes'))
        self.assertEqual(self.bot.step(), 1)
        with self.bot.database() as db:
            item = db.execute('SELECT state FROM inbox WHERE id=10').fetchone()
        self.assertEqual(item['state'], 'pending')
        self.assertEqual(self.bot.usage_metrics()['queued_messages'], 1)

        self.assertEqual(self.bot.step(), 0)
        with self.bot.database() as db:
            item = db.execute('SELECT state FROM inbox WHERE id=10').fetchone()
        self.assertEqual(item['state'], 'reply')
        self.generate.assert_called_once()

    def test_telegram_model_reservation_waits_for_camera_analysis(self):
        with patch.object(web_app, '_CAMERA_ACTIVE', True), \
                patch.object(web_app, '_TELEGRAM_ACTIVE', False), \
                patch.object(web_app, '_TELEGRAM_MODELS', {}), \
                patch.object(web_app, '_ACTIVE_JOBS', {}), \
                patch.object(web_app, '_TITLE_JOBS', set()), \
                patch.object(web_app, '_MODEL_LOAD_ACTIVE', False), \
                patch.object(web_app.BENCHMARKS, 'running', return_value=False):
            self.assertFalse(web_app.reserve_telegram('model', False))

    def test_task_command_and_next_message_work_without_an_inference_slot(self):
        self.bot.tasks = TaskScheduler(self.path.with_name('tasks.sqlite3'))
        self.bot.reserve = Mock(return_value=False)
        self.receive(self.update(10, 1, '/task next-message | remind | Hello'))
        self.assertIn('Task scheduled', self.drain(1)[0][1])
        self.bot.reserve.assert_not_called()
        self.receive(self.update(11, 2, 'Different sender'), self.update(12, 1, '/help'))
        deliver = Mock(return_value=True)
        self.assertFalse(self.bot.tasks.step(deliver, lambda task: True))
        self.receive(self.update(13, 1, 'Trigger'))
        self.assertTrue(self.bot.tasks.step(deliver, lambda task: True))
        self.assertEqual(deliver.call_args.args[0]['destination'], '1')
        self.assertIn('Reminder: Hello', deliver.call_args.args[1])
        self.generate.assert_not_called()

    def test_free_form_task_waits_for_capacity_and_skips_normal_chat(self):
        self.enable_dynamic()
        self.bot.tasks = TaskScheduler(self.path.with_name('tasks.sqlite3'))
        self.bot.reserve = Mock(side_effect=[False, True])
        self.bot.task_interpreter = Mock(return_value={
            'when': 'in 20m', 'action': 'remind', 'details': 'stretch', 'question': '',
            'outcome': 'complete', 'action_evidence': 'remind me to', 'trigger_evidence': 'in twenty minutes'})
        self.receive(self.update(10, 1, '/task I was hoping you might remind me to stretch in twenty minutes.'))
        self.assertEqual(self.bot.step(), 1)
        self.bot.task_interpreter.assert_not_called()
        self.assertIn('Task scheduled', self.drain(1)[0][1])
        self.bot.task_interpreter.assert_called_once()
        self.assertEqual(self.bot.task_interpreter.call_args.kwargs['model'], 'planner')
        self.generate.assert_not_called()
        with self.bot.database() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM sessions').fetchone()[0], 0)

    def test_plain_followup_completes_telegram_draft_without_model_slot(self):
        self.bot.tasks = TaskScheduler(self.path.with_name('tasks.sqlite3'))
        self.bot.reserve = Mock(return_value=False)
        self.receive(self.update(10, 1, '/task Напомни мне почистить зубы'),
                     self.update(11, 1, 'через 20 минут'))
        replies = self.drain(2)
        self.assertIn('Когда', replies[0][1])
        self.assertIn('Task scheduled', replies[1][1])
        self.bot.reserve.assert_not_called()

    def test_next_message_in_same_polled_batch_triggers_task(self):
        self.bot.tasks = TaskScheduler(self.path.with_name('tasks.sqlite3'))
        self.receive(self.update(10, 1, '/task next-message | remind | Batch'),
                     self.update(11, 1, 'Trigger'))
        self.assertIn('Task scheduled', self.drain(1)[0][1])
        deliver = Mock(return_value=True)
        self.assertTrue(self.bot.tasks.step(deliver, lambda task: True))
        self.assertIn('Reminder: Batch', deliver.call_args.args[1])

    def test_polling_and_queue_count_continue_during_generation(self):
        self.receive(self.update(10, 1, 'First'))
        self.assertEqual(self.bot.usage_metrics()['queued_messages'], 1)

        def generate(*args, **kwargs):
            self.assertEqual(self.bot.usage_metrics()['queued_messages'], 0)
            with patch.object(telegram_bot, 'telegram_call',
                              return_value=[self.update(11, 2, 'Waiting')]) as remote:
                self.assertEqual(self.bot.poll(), 0)
            self.assertEqual(remote.call_args.args[1], 'getUpdates')
            self.assertEqual(self.bot.usage_metrics()['queued_messages'], 1)
            return 'Answer'

        self.generate.side_effect = generate
        self.bot.step()
        self.assertEqual(self.bot.usage_metrics()['queued_messages'], 1)
        self.assertEqual(self.bot.next_item()[2]['reply'], 'Answer')

    def test_poller_requests_only_available_inbox_capacity(self):
        with self.bot.database() as db:
            db.executemany('INSERT INTO inbox (id) VALUES (?)',
                           [(i,) for i in range(telegram_bot.INBOX_CAPACITY - 1)])
        with patch.object(self.bot, 'receive') as receive:
            self.assertEqual(self.bot.poll(), 0)
            self.assertEqual(receive.call_args.args[2], 1)
            with self.bot.database() as db:
                db.execute('INSERT INTO inbox (id) VALUES (?)', (telegram_bot.INBOX_CAPACITY,))
            self.assertEqual(self.bot.poll(), 2)
            receive.assert_called_once()

    def deliver_once(self):
        with patch.object(telegram_bot, 'telegram_call') as remote:
            self.bot.step()
        return [(call.kwargs['chat_id'], call.kwargs['text']) for call in remote.call_args_list]

    def test_restarted_inflight_run_reports_failure_without_rerunning(self):
        self.receive(self.update(10, 1, 'Interrupted'))
        with self.bot.database() as db:
            db.execute("UPDATE inbox SET state='running'")
        self.assertEqual(self.drain(1), [(1, telegram_bot.FAILURE_REPLY)])
        self.generate.assert_not_called()

    def test_admin_endpoints_protect_and_never_return_the_bot_token(self):
        path = '/api/telegram'
        with patch.dict(os.environ, {'OLLAMA_TELEGRAM_DB': str(self.path), 'OLLAMA_WEB_TOKEN': ''}):
            public = web_app.create_app().test_client()
            self.assertEqual(public.put(path, json={'enabled': False},
                                        base_url='http://192.168.1.10:8080').status_code, 403)
            self.assertEqual(public.put(path, json={'enabled': False},
                                        environ_overrides={'REMOTE_ADDR': '192.168.1.11'}).status_code, 403)
            self.assertEqual(public.put(path, json={'enabled': False},
                                        headers={'X-Forwarded-For': '192.168.1.11'}).status_code, 403)
            self.assertEqual(public.post(path + '/test', data='{}').status_code, 400)
            self.assertEqual(public.put(path, json={'enabled': False}).status_code, 200)
            admin = web_app.create_app('web-secret').test_client()
        self.assertEqual(admin.get(path).status_code, 401)
        headers = {'Authorization': 'Bearer web-secret'}
        settings = admin.get(path, headers=headers)
        self.assertTrue(settings.json['token_saved'])
        self.assertNotIn(TOKEN, settings.get_data(as_text=True))
        with patch.object(web_app, 'telegram_call', side_effect=[{'username': 'example_bot'}, {'url': ''}]):
            check = admin.post(path + '/test', json={}, headers=headers)
        self.assertEqual(check.json, {'username': 'example_bot', 'webhook_configured': False})
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def test_temperature_persists_and_is_forwarded_to_ollama(self):
        self.assertIsNone(self.bot.public_settings()['temperature'])
        response = {'done': True, 'message': {'content': 'Answer'}}
        with patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, '_ollama_chat_once', return_value=response) as request:
            for temperature in (0.7, 0, None):
                self.bot.save({'temperature': temperature}, ['model'],
                              validate_thinking=web_app.validate_thinking)
                self.assertEqual(self.bot.public_settings()['temperature'], temperature)
                web_app.telegram_answer(self.bot.settings(), [], 'Question')
                options = request.call_args.args[1]['options']
                if temperature is None:
                    self.assertNotIn('temperature', options)
                else:
                    self.assertEqual(options['temperature'], temperature)
        for invalid in (-0.1, 2.1, True, '0.7', float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, 'Temperature'):
                self.bot.save({'temperature': invalid}, ['model'],
                              validate_thinking=web_app.validate_thinking)

    def test_ollama_payload_has_only_explicit_bot_context(self):
        settings = {'model': 'model', 'instructions': 'Bot policy', 'max_output_tokens': 128}
        history = [{'role': 'assistant', 'content': 'Previous bot reply'}]
        response = {'done': True, 'message': {'content': 'Answer'}}
        with patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, '_ollama_chat_once', return_value=response) as request:
            for value, expected in (('auto', None), ('off', False), ('on', True),
                                    ('low', 'low')):
                self.assertEqual(web_app.telegram_answer({**settings, 'thinking': value}, history, 'Question'),
                                 'Answer')
                payload = request.call_args.args[1]
                self.assertEqual(payload.get('think'), expected)
                self.assertEqual(payload['options']['num_predict'], 128 if value == 'off' else 1152)
        self.assertEqual([message['content'] for message in payload['messages']],
                         ['Bot policy', 'Previous bot reply', 'Question'])
        self.assertNotIn('tools', payload)

    def test_tools_have_a_fixed_allowlist_and_a_single_execution_round(self):
        self.capabilities.return_value = {'tools'}
        settings = {'model': 'model', 'instructions': '', 'max_output_tokens': 128, 'thinking': 'off'}
        def call(name, arguments):
            return {'function': {'name': name, 'arguments': arguments}}

        first = {'done': True, 'message': {'content': '', 'tool_calls': [
            call('read_file', {'path': 'private'}),
            call('calculator', {'expression': '6 * 7'}),
            call('get_current_datetime', {}),
            call('ham_radio_reference', {'query': 'CQ'}),
        ]}}
        final = {'done': True, 'message': {'content': 'The answer is 42.'}}
        with patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, '_ollama_chat_once', side_effect=[first, final]) as stream:
            self.assertEqual(web_app.telegram_answer(settings, [], 'Question'), 'The answer is 42.')
        initial, followup = [call.args[1] for call in stream.call_args_list]
        self.assertEqual({tool['function']['name'] for tool in initial['tools']},
                         {'calculator', 'get_current_datetime', 'ham_radio_reference', 'weather_forecast', 'schedule_task'})
        self.assertNotIn('tools', followup)
        self.assertNotIn('read_file', str(followup))
        self.assertNotIn('ham_radio_reference', str(followup))
        self.assertIn('"result": 42', followup['messages'][-2]['content'])
        self.assertEqual(followup['messages'][-2]['role'], 'tool')
        self.assertIn('UTC', followup['messages'][-1]['content'])

    def test_russian_relative_reminder_draft_returns_confirmation_command(self):
        self.capabilities.return_value = {'tools'}
        settings = {'model': 'model', 'instructions': '', 'max_output_tokens': 128, 'thinking': 'off'}
        call = {'function': {'name': 'schedule_task', 'arguments': {
            'when': 'in 20m', 'action': 'remind', 'details': 'почистить зубы'}}}
        result = {'done': True, 'message': {'content': '', 'tool_calls': [call]}}
        with patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, '_ollama_chat_once', return_value=result) as stream:
            reply = web_app.telegram_answer(settings, [], 'Напомни мне через 20 минут почистить зубы')
        self.assertIn('/task in 20m | remind | почистить зубы', reply)
        self.assertIn('через 20 минут', stream.call_args.args[1]['messages'][0]['content'])
        stream.assert_called_once()

    def test_bot_rejects_unknown_tools_and_invalid_arguments(self):
        self.assertEqual(web_app.telegram_tool_results([
            {'function': {'name': 'read_file', 'arguments': {'path': 'private'}}},
            {'function': {'name': 'calculator', 'arguments': {'expression': [], 'path': 'private'}}},
        ]), [])

    def test_weather_without_location_never_looks_up_server_location(self):
        weather = web_app.weather_forecast
        self.capabilities.return_value = {'tools'}
        settings = {'model': 'model', 'instructions': '', 'max_output_tokens': 128, 'thinking': 'off'}
        result = {'done': True, 'message': {'content': '', 'tool_calls': [
            {'function': {'name': 'weather_forecast', 'arguments': {}}},
        ]}}
        with patch.object(weather, 'execute') as execute, \
             patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, '_ollama_chat_once', return_value=result) as stream:
            reply = web_app.telegram_answer(settings, [], 'How is the weather?')
        self.assertIn('Which city', reply)
        execute.assert_not_called()
        stream.assert_called_once()

    def test_telegram_weather_uses_unbiased_geocoding_and_shared_deadline(self):
        weather = web_app.weather_forecast
        geocoder = Mock()
        geocoder.json.return_value = {'results': [{'name': 'Yerevan', 'latitude': 40.18, 'longitude': 44.5}]}
        forecast = Mock()
        forecast.json.return_value = {'current': {'temperature_2m': 10}}
        with patch.object(weather, '_GEOCODE_CACHE', {}), patch.object(weather, '_FORECAST_CACHE', {}), \
             patch.object(weather, '_configured_location') as local, \
             patch.object(weather, '_network_location') as network, \
             patch.object(weather.requests, 'get', side_effect=[geocoder, forecast]) as http:
            result = weather.execute_for_telegram(location='Yerevan')
        local.assert_not_called()
        network.assert_not_called()
        self.assertEqual(result['forecast']['current']['temperature_2m'], 10)
        geocode, fetch = [call.kwargs for call in http.call_args_list]
        self.assertNotIn('countryCode', geocode['params'])
        for arguments in (geocode, fetch):
            self.assertFalse(arguments['allow_redirects'])
            self.assertLessEqual(arguments['timeout'].total, weather.TELEGRAM_PROVIDER_BUDGET)
        self.assertLessEqual(fetch['timeout'].total, geocode['timeout'].total)
        self.assertIsNone(weather._PROVIDER_DEADLINE.get())

    def test_thinking_has_separate_reserve_and_visible_reply_is_bounded(self):
        settings = {'model': 'model', 'instructions': '', 'max_output_tokens': 32, 'thinking': 'on'}
        reply = 'A visible answer with enough words to check the configured budget. ' * 3
        def stream(_session, payload, _timeout, *, on_content, on_thinking):
            self.assertEqual(payload['options']['num_predict'], 1056)
            on_content(reply)
            self.fail('Visible reply should have reached its budget.')
        with patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, '_ollama_chat_once', side_effect=stream):
            answer = web_app.telegram_answer(settings, [], 'Question')
        body, notice = answer.split('\n\n')
        self.assertTrue(body and reply.startswith(body + ' '))
        self.assertEqual(notice, '[Reply limit reached.]')

    def test_long_telegram_prompt_reduces_reply_budget_to_fit(self):
        settings = {'model': 'model', 'instructions': '', 'max_output_tokens': 4096, 'thinking': 'auto'}
        result = {'done': True, 'done_reason': 'stop', 'message': {'content': 'Translation'}}
        with patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, 'estimated_input_tokens', return_value=3831), \
             patch.object(web_app.main, '_ollama_chat_once', return_value=result) as generate:
            self.assertEqual(web_app.telegram_answer(settings, [], 'Translate this'), 'Translation')
        options = generate.call_args.args[1]['options']
        self.assertEqual(options['num_ctx'], 8192)
        self.assertEqual(options['num_predict'], 8192 - 3831 - 512)

    def test_ollama_length_limit_marks_partial_reply(self):
        settings = {'model': 'model', 'instructions': '', 'max_output_tokens': 32, 'thinking': 'off'}
        result = {'done': True, 'done_reason': 'length', 'message': {'content': 'The partial answer'}}
        with patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, '_ollama_chat_once', return_value=result):
            self.assertEqual(web_app.telegram_answer(settings, [], 'Question'),
                             'The partial answer\n\n[Reply limit reached.]')

    def test_thinking_sends_one_status_before_reply_even_with_setting_off(self):
        self.bot.save({'thinking': 'off'}, ['model'], validate_thinking=lambda _, value: value)
        self.receive(self.update(10, 1, 'Question'))

        def generate(settings, _history, _text, *, on_thinking, log_event):
            self.assertEqual(settings['thinking'], 'off')
            on_thinking(' ')
            on_thinking('Private reasoning')
            on_thinking('More private reasoning')
            return 'Final answer'

        self.generate.side_effect = generate
        messages = self.drain(1)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0][0], 1)
        self.assertIn(messages[0][1], telegram_bot.THINKING_REPLIES)
        self.assertEqual(messages[1], (1, 'Final answer'))

    def test_request_logs_correlate_and_exclude_request_reply_and_secrets(self):
        self.receive(self.update(10, 1, 'private prompt'))
        self.generate.side_effect = web_app.telegram_answer
        response = {'done': True, 'done_reason': 'stop', 'eval_count': 14,
                    'message': {'content': 'private answer', 'thinking': 'private reasoning'}}
        with patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, '_ollama_chat_once', return_value=response), \
             self.assertLogs(telegram_bot.LOGGER, level='INFO') as records:
            self.drain(1)
        output = '\n'.join(records.output)
        for marker in ('generation_started', 'ollama_finished', 'reply_delivered', '"update_id": 10',
                       '"tool_calls": 0', '"generated_tokens": 14'):
            self.assertIn(marker, output)
        for private in (TOKEN, 'private prompt', 'private answer', 'private reasoning'):
            self.assertNotIn(private, output)

    def test_settings_validate_thinking_against_selected_model(self):
        with patch.dict(os.environ, {'OLLAMA_TELEGRAM_DB': str(self.path), 'OLLAMA_WEB_TOKEN': ''}), \
             patch.object(web_app.main, 'get_installed_models', return_value=['model', 'other']), \
             patch.object(web_app.main, 'get_model_capabilities', return_value={'completion'}), \
             patch.object(web_app, 'model_thinking_options', return_value={'values': ['off', 'on']}):
            client = web_app.create_app().test_client()
            self.assertEqual(client.get('/api/telegram').json['thinking'], 'auto')
            self.assertEqual(client.put('/api/telegram', json={'thinking': 'low'}).status_code, 400)
            self.assertEqual(client.put('/api/telegram', json={'thinking': 'off'}).json['thinking'], 'off')
            self.assertEqual(client.put('/api/telegram', json={'model': 'other'}).json['thinking'], 'auto')

    def test_device_setting_controls_ollama_placement(self):
        settings = {'model': 'model', 'instructions': '', 'max_output_tokens': 128}
        result = {'done': True, 'message': {'content': 'Answer'}}
        with patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, '_ollama_chat_once', return_value=result) as stream:
            for device, layers in (('auto', None), ('cpu', 0), ('gpu', 999)):
                web_app.telegram_answer({**settings, 'device': device}, [], 'Question')
                self.assertEqual(stream.call_args.args[1]['options'].get('num_gpu'), layers)
        submitted = self.bot.save({'device': 'cpu'}, ['model'], validate_thinking=web_app.validate_thinking)
        self.assertEqual(submitted['device'], 'cpu')
        self.assertEqual(self.bot.public_settings()['device'], 'cpu')
        with self.assertRaises(ValueError):
            self.bot.save({'device': 'npu'}, ['model'], validate_thinking=web_app.validate_thinking)

    def test_reply_chunks_fit_telegram_and_keep_all_text(self):
        text = '😊' * 4500
        parts = list(telegram_bot.split_reply(text))
        self.assertEqual(''.join(parts), text)
        self.assertTrue(all(len(part.encode('utf-16-le')) <= 8192 for part in parts))
