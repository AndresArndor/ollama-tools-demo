import json
import os
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import chat_store
import web_app
from scheduled_tasks import TaskScheduler, draft
from task_language import common_task


class ScheduledTasksTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'tasks.sqlite3'
        self.tasks = TaskScheduler(self.path)

    def test_time_task_survives_restart_and_delivery_retry_without_recalculating(self):
        when = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(timespec='seconds')
        command = f'/task {when} | calculate | 6 * 7'
        self.assertIn('Task scheduled', self.tasks.command('web', 'web', 'chat-a', command, source='request'))
        self.assertIn('Task recorded', self.tasks.command('web', 'web', 'chat-a', command, source='request'))
        scheduler = TaskScheduler(self.path)
        deliver = Mock(side_effect=[None, True])
        allowed = Mock(return_value=True)
        self.assertFalse(scheduler.step(deliver, allowed))
        with scheduler.database() as db:
            db.execute('UPDATE tasks SET due=?', (time.time() - 1,))
        self.assertTrue(scheduler.step(deliver, allowed))
        self.assertFalse(scheduler.step(deliver, allowed))
        with scheduler.database() as db:
            db.execute('UPDATE tasks SET retry_at=0')
        with patch('scheduled_tasks.calculator.execute') as calculator:
            self.assertTrue(scheduler.step(deliver, allowed))
            calculator.assert_not_called()
        self.assertEqual(scheduler.results('chat-a')[0]['result'], 'Calculation for 6 * 7: 42')
        self.assertEqual(scheduler.results('chat-b'), [])
        self.assertFalse(scheduler.step(deliver, allowed))

    def test_scope_limits_event_and_cancel(self):
        self.tasks.limit(1)
        command = '/task next-message | remind | Hello'
        first = self.tasks.command('telegram', 'sender-a', 1, command)
        identifier = first.split()[2]
        self.assertIn('limit reached', self.tasks.command('telegram', 'sender-a', 1, command))
        self.assertIn('Task scheduled', self.tasks.command('telegram', 'sender-b', 2, command))
        self.assertEqual(self.tasks.command('telegram', 'sender-b', 2, '/task cancel ' + identifier),
                         'No cancellable task with that ID here.')
        self.tasks.on_message('telegram', 'sender-a', 1, time.time() - 5)
        deliver = Mock(return_value=True)
        self.assertFalse(self.tasks.step(deliver, lambda task: True))
        self.tasks.on_message('telegram', 'sender-a', 1, time.time())
        self.assertTrue(self.tasks.step(deliver, lambda task: True))
        self.assertFalse(self.tasks.step(deliver, lambda task: True))
        self.assertEqual(deliver.call_args.args[0]['destination'], '1')
        self.assertEqual(self.tasks.command('telegram', 'sender-a', 1, '/task list'), 'No pending tasks here.')
        self.tasks.limit(0)
        self.assertIn('limit reached', self.tasks.command('web', 'web', 'chat-a', command))

    def test_draft_validates_action_and_requires_confirmation(self):
        result = draft('next-message', 'remind', 'Hello')
        self.assertEqual(result['command'], '/task next-message | remind | Hello')
        self.assertFalse(result['scheduled'])
        self.assertFalse(draft('next-message', 'calculate', '2 + 2', mode='telegram')['ok'])
        self.assertFalse(draft('2030-01-01T09:00', 'weather', 'Yerevan')['ok'])
        self.assertFalse(draft('next-message', 'remind', 'one\ntwo')['ok'])

    def test_relative_delay_uses_submission_time_and_replay_keeps_original_due(self):
        submitted = time.time() - 30
        command = '/task in 20m | remind | Почистить зубы'
        self.assertEqual(draft('in 20m', 'remind', 'Почистить зубы', mode='telegram')['command'], command)
        for mode in ('web', 'telegram'):
            self.assertIn('Task scheduled', self.tasks.command(
                mode, 'owner', 'chat', command, source='update', relative_base=submitted))
            self.assertIn('Task recorded', self.tasks.command(
                mode, 'owner', 'chat', command, source='update', relative_base=submitted + 90))
        with self.tasks.database() as db:
            self.assertEqual([row[0] for row in db.execute('SELECT due FROM tasks')],
                             [submitted + 1200, submitted + 1200])
        for invalid in ('in 0m', 'in -4m', 'in 366d', 'in 2w'):
            with self.subTest(delay=invalid):
                self.assertFalse(draft(invalid, 'remind', 'Reminder')['ok'])

    def test_draft_logs_validation_reason_without_user_text(self):
        log_event = Mock()
        draft('in 20 minutes', 'private-action', 'private-reminder', mode='telegram', log_event=log_event)
        self.assertEqual(log_event.call_args.args, ('task_draft_rejected',))
        fields = log_event.call_args.kwargs
        self.assertEqual(fields['reason'], 'unsupported_action')
        self.assertEqual(fields['action'], 'unrecognized')
        self.assertEqual(fields['details_chars'], len('private-reminder'))
        for private_value in ('private-action', 'private-reminder', 'in 20 minutes'):
            self.assertNotIn(private_value, repr(log_event.call_args))

    def test_model_fallback_uses_structured_chat_with_configured_device(self):
        extraction = {'outcome': 'clarify', 'action': '', 'when': '', 'details': '', 'question': 'When?',
                      'action_evidence': '', 'trigger_evidence': ''}
        with patch.object(web_app, 'check_context_memory', return_value={'allowed': True}), \
             patch.object(web_app.main, 'get_model_thinking', return_value={'values': ['low', 'high']}), \
             patch.object(web_app.requests, 'post') as post:
            post.return_value.json.return_value = {'done': True, 'message': {'content': json.dumps(extraction)}}
            result = web_app.interpret_task('telegram', 'Example', model='fixture', device='cpu')
        self.assertEqual(result, extraction)
        payload = post.call_args.kwargs['json']
        self.assertEqual(payload['think'], 'low')
        self.assertEqual(payload['options']['num_gpu'], 0)
        self.assertNotIn('tools', payload)
        self.assertEqual(payload['format']['properties']['action']['enum'], ['', 'remind', 'weather'])

    def test_common_english_and_russian_task_variants(self):
        examples = (
            ('Could you remind me to call in twenty minutes?', ('remind', 'in 20m', 'call')),
            ('Будь добр, напомни мне позвонить через 20 минут.', ('remind', 'in 20m', 'позвонить.')),
            ('После следующего сообщения проверь погоду в Ереване', ('weather', 'next-message', 'Ереване')),
            ('Remind me to call at 2030-01-01T09:00+04:00', ('remind', '2030-01-01T09:00+04:00', 'call')),
        )
        for text, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(common_task(text), expected)
        self.assertIsNone(common_task('Remind me to call in 20 minutes and in 1 hour'))

    def test_free_form_uses_direct_parser_and_scoped_draft(self):
        interpret = Mock()
        self.assertIn('Task scheduled', self.tasks.command(
            'telegram', 'a', 'a', '/task Напомни мне через 20 минут почистить зубы', interpret=interpret))
        self.assertIn('Когда', self.tasks.command('telegram', 'a', 'a', '/task Напомни мне позвонить'))
        self.assertFalse(self.tasks.continuation('telegram', 'b', 'b', 'через 20 минут'))
        self.assertTrue(self.tasks.continuation('telegram', 'a', 'a', 'через 20 минут'))
        self.assertIn('Task scheduled', self.tasks.command('telegram', 'a', 'a', '/task через 20 минут'))
        self.assertFalse(self.tasks.continuation('telegram', 'a', 'a', 'через 20 минут'))
        interpret.assert_not_called()

    def test_fallback_accepts_grounded_extraction_and_rejects_hallucination(self):
        extraction = {'when': 'in 20m', 'action': 'remind', 'details': 'brush my teeth', 'question': '',
                      'action_evidence': 'remind', 'trigger_evidence': 'in 20 minutes', 'outcome': 'complete'}
        interpret = Mock(return_value=extraction)
        text = "/task I was hoping you might remind me to brush my teeth in 20 minutes."
        self.assertIn('Task scheduled', self.tasks.command(
            'telegram', 'a', 'a', text, source='update', interpret=interpret))
        self.assertIn('Task recorded', self.tasks.command(
            'telegram', 'a', 'a', text, source='update', interpret=interpret))
        interpret.assert_called_once_with('telegram', text[6:])
        for result in ({**extraction, 'when': 'in 30m'}, {**extraction, 'action': 'weather'}, [],
                       {**extraction, 'outcome': 'clarify', 'question': 'When should this run?'}):
            interpret.return_value = result
            self.assertTrue(self.tasks.command('telegram', 'a', 'a', text, interpret=interpret)
                            .startswith('Task not scheduled.'))
        with self.tasks.database() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM tasks').fetchone()[0], 1)

    def test_grounding_failures_log_exact_checks_without_request_contents(self):
        text = 'I would like you to remind me to brush my teeth in 20 minutes.'
        accepted = {'when': 'in 20m', 'action': 'remind', 'details': 'brush my teeth', 'question': '',
                    'action_evidence': 'remind', 'trigger_evidence': 'in 20 minutes', 'outcome': 'complete'}
        for changes, checks in (
            ({'action_evidence': 'secret action'}, ['action_evidence_not_in_request']),
            ({'when': 'in 30m'}, ['timing_evidence_mismatch']),
            ({'details': 'secret details'}, ['details_not_in_request']),
            ({'when': 'in 30m', 'details': ''}, ['details_empty', 'timing_evidence_mismatch']),
        ):
            with self.subTest(checks=checks):
                record = Mock()
                with self.assertRaises(ValueError):
                    TaskScheduler.interpret_command('telegram', text, lambda *_: {**accepted, **changes}, record)
                self.assertEqual(record.call_args.args, ('task_grounding_failed',))
                self.assertEqual(record.call_args.kwargs, {'checks': checks})
                for private in ('secret action', 'secret details', 'brush my teeth', 'in 20 minutes'):
                    self.assertNotIn(private, repr(record.call_args_list))

    def test_malformed_model_output_logs_schema_fields_only(self):
        record = Mock()
        output = {'when': ['secret timing'], 'action': 'remind', 'details': 'secret message',
                  'question': '', 'outcome': 'complete', 'action_evidence': 'remind',
                  'secret unexpected field': 'secret value'}
        with self.assertRaises(ValueError):
            TaskScheduler.interpret_command('telegram', 'Private request', lambda *_: output, record)
        self.assertEqual(record.call_args.args, ('task_model_output_invalid',))
        self.assertEqual(record.call_args.kwargs, {'missing_fields': ['trigger_evidence'],
                                                  'wrong_type_fields': ['when'], 'extra_field_count': 1})
        self.assertNotIn('secret', repr(record.call_args_list))

    def test_model_clarification_can_keep_a_grounded_draft(self):
        text = '/task I was hoping you could remind me to call my brother.'
        interpret = Mock(return_value={'outcome': 'clarify', 'action': 'remind', 'when': '',
                                       'details': 'call my brother', 'question': 'When?',
                                       'action_evidence': 'remind', 'trigger_evidence': ''})
        answer = self.tasks.command('telegram', 'sender', 'chat', text, interpret=interpret)
        self.assertTrue(answer.startswith('When should'))
        self.assertIn('Task scheduled', self.tasks.command(
            'telegram', 'sender', 'chat', '/task in half an hour'))
        interpret.assert_called_once()

    def test_web_free_form_command_saves_and_accepts_plain_followup(self):
        with patch.dict(os.environ, {'OLLAMA_TASK_DB': str(self.path)}), \
             patch.object(chat_store, 'CHAT_DIR', self.path.parent / 'chats'), \
             patch.object(web_app, 'interpret_task') as interpret:
            chat_store.save_chat(chat_store.load_chat('task-test', 'fixture'))
            client = web_app.create_app('test-token').test_client()
            headers = {'Authorization': 'Bearer test-token'}
            path = '/api/chats/task-test/messages'
            response = client.post(path, headers=headers, json={'message': '/task Calculate 6 * 7'})
            self.assertIn('When should', response.get_data(as_text=True))
            response = client.post(path, headers=headers, json={'message': 'in 10 minutes'})
            self.assertIn('Task scheduled', response.get_data(as_text=True))
            interpret.assert_not_called()
        with self.tasks.database() as db:
            self.assertEqual(db.execute('SELECT action FROM tasks').fetchone()[0], 'calculate')

    def test_web_task_command_without_model_inference_and_authenticated_settings(self):
        with patch.dict(os.environ, {'OLLAMA_TASK_DB': str(self.path)}), \
             patch.object(chat_store, 'CHAT_DIR', self.path.parent / 'chats'), \
             patch.object(web_app.main, 'run') as run, \
             patch.object(web_app.main, 'get_model_capabilities', side_effect=AssertionError):
            chat_store.save_chat(chat_store.load_chat('task-test', 'offline'))
            app = web_app.create_app('test-token')
            client = app.test_client()
            headers = {'Authorization': 'Bearer test-token', 'Idempotency-Key': 'scheduled-test'}
            self.assertEqual(client.put('/api/tasks/settings', json={'limit': 1}).status_code, 401)
            self.assertEqual(client.put('/api/tasks/settings', headers=headers, json={'limit': 1}).json['limit'], 1)
            for command in ('/task next-message | remind | Hello',) * 2:
                response = client.post('/api/chats/task-test/messages', headers=headers, json={'message': command})
                self.assertEqual(response.status_code, 200)
                self.assertIn('Task scheduled', response.get_data(as_text=True))
            self.assertEqual(len(chat_store.load_chat('task-test', 'offline')['turns']), 1)
            run.assert_not_called()
