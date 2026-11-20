import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import debug_log
import main


class AttemptLoggingTests(unittest.TestCase):
    def setUp(self):
        router = patch.object(main, 'plan_tool_route', return_value={'mode': 'reasoning'})
        router.start(); self.addCleanup(router.stop)

    def test_errors_and_cancellations_retain_independent_terminal_traces(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(debug_log, 'DEBUG_LOG_FILE', Path(directory) / 'debug.log'), \
             patch.object(debug_log.DiagnosticLog, 'capture_host_state'), \
             patch.object(debug_log.DiagnosticLog, 'capture_ollama_service_log'), \
             patch.object(main, 'load_tools', return_value=([], {})):
            for failure in (main.OllamaError('connection failed'), InterruptedError('cancelled')):
                with patch.object(main, '_ollama_chat', side_effect=failure):
                    with self.assertRaises(type(failure)):
                        main.run('hello', 'test', console_output=False, log_enabled=False)
            files = list((Path(directory) / 'debug_traces').glob('*.jsonl'))
            self.assertEqual(len(files), 2)
            outcomes = []
            for path in files:
                events = [json.loads(line) for line in path.read_text().splitlines()]
                outcomes.append(events[-1]['event'])
                self.assertFalse(events[-1]['success'])
            self.assertCountEqual(outcomes, ['attempt_failed', 'attempt_cancelled'])

    def test_transport_failure_reports_proven_memory_failure(self):
        import requests
        session = unittest.mock.Mock()
        session.post.side_effect = requests.ConnectionError('disconnected')
        diagnostic = unittest.mock.Mock()
        diagnostic.capture_ollama_service_log.return_value = "ollama.service: Failed with result 'oom-kill'"
        diagnostic.path = '/tmp/trace.jsonl'
        with self.assertRaisesRegex(main.OllamaError, 'ran out of memory'):
            main._ollama_chat(session, {'model': 'test', 'messages': []}, 10,
                              diagnostic=diagnostic)
