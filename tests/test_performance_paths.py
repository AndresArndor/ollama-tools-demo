import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import chat_store
import context_memory
import debug_log
from web_app import Generation, ReplayEvents


class PerformancePathTests(unittest.TestCase):
    def test_chat_index_observes_external_edits_and_returns_independent_rows(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(chat_store, 'CHAT_DIR', Path(directory)):
            chat = chat_store.load_chat('index-test', 'fixture')
            chat_store.save_chat(chat)
            initial = chat_store.list_chats()
            initial[0]['title'] = 'temporary annotation'
            self.assertEqual(chat_store.list_chats()[0]['title'], 'index-test')
            chat['title'] = 'External edit'
            replacement = Path(directory) / 'replacement.tmp'
            replacement.write_text(json.dumps(chat))
            replacement.replace(Path(directory) / 'index-test.json')
            self.assertEqual(chat_store.list_chats()[0]['title'], 'External edit')
            (Path(directory) / 'index-test.json').unlink()
            self.assertEqual(chat_store.list_chats(), [])

    def test_replay_spools_and_delivers_all_chunks_after_cursor(self):
        job = Generation('test', [], 'fixture', 0)
        job.events = ReplayEvents(threshold=128)
        for index in range(150):
            job.publish('content', f'{index} · Привет\u2028world')
        job.publish('done', {'success': True})
        job.finished = True
        self.assertIsNotNone(job.events.file)
        rows = [json.loads(line) for line in job.stream(after=11)]
        self.assertEqual([row['id'] for row in rows], list(range(12, 152)))
        self.assertIn('Привет\u2028world', rows[0]['data'])
        self.assertEqual(rows[-1]['type'], 'done')

    def test_replay_remains_available_when_temporary_file_open_fails(self):
        spool = ReplayEvents(threshold=8)
        with patch('web_app.TemporaryFile', side_effect=OSError) as temporary:
            spool.append({'id': 1, 'data': 'large'})
            spool.append({'id': 2, 'data': 'second'})
        temporary.assert_called_once()
        self.assertEqual([json.loads(line)['id'] for line in spool.batch(0)], [1, 2])

    def test_terminal_diagnostic_flushes_pending_stream_in_order(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(debug_log, 'DEBUG_LOG_FILE', Path(directory) / 'debug.log'), \
             patch.object(debug_log.DiagnosticLog, 'capture_host_state'):
            log = debug_log.DiagnosticLog('fixture', 'model', {})
            log.event('ollama_stream_line', 'first')
            log.event('ollama_stream_line', 'second')
            log.event('dialog_complete')
            rows = [json.loads(line) for line in log.path.read_text().splitlines()]
        self.assertEqual([row['event'] for row in rows],
                         ['dialog_start', 'ollama_stream_line', 'ollama_stream_line', 'dialog_complete'])

    def test_metadata_cache_uses_digest_but_never_caches_residency_or_current_ram(self):
        base = 'http://model-metadata-cache.invalid'
        show = Mock()
        show.json.return_value = {'model_info': {'general.architecture': 'fixture',
            'fixture.block_count': 10, 'fixture.attention.head_count_kv': 4,
            'fixture.attention.key_length': 128}}
        tags, resident = Mock(), Mock()
        resident.json.return_value = {'models': []}
        tag = {'name': 'test', 'size': 3 * 1024 ** 3, 'digest': 'one'}
        tags.json.return_value = {'models': [tag]}
        with patch.object(context_memory.requests, 'post', return_value=show) as architecture, \
             patch.object(context_memory.requests, 'get',
                          side_effect=lambda url, **_: tags if url.endswith('/tags') else resident) as read, \
             patch.object(context_memory, 'memory_usage', side_effect=[
                 {'total_bytes': 16 * 1024 ** 3, 'free_bytes': available * 1024 ** 3}
                 for available in (10, 2, 10)]):
            self.assertTrue(context_memory.check_context_memory('test', 4096, base)['allowed'])
            self.assertFalse(context_memory.check_context_memory('test', 4096, base)['allowed'])
            self.assertEqual(architecture.call_count, 1)
            tag['digest'] = 'two'
            self.assertTrue(context_memory.check_context_memory('test', 4096, base)['allowed'])
        self.assertEqual(architecture.call_count, 2)
        self.assertEqual(read.call_count, 6)
