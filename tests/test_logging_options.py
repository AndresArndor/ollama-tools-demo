import unittest
from unittest.mock import patch

import main
from tool_loader import load_tools


class LoggingOptionsTests(unittest.TestCase):
    def test_cli_logging_depends_only_on_explicit_no_log_option(self):
        for options, expected in (([], True), (['--no-log'], False)):
            with patch.object(main, 'run') as run:
                self.assertEqual(main.main(options + ['My password is a test token']), 0)
                self.assertEqual(run.call_args.kwargs['log_enabled'], expected)

    def test_available_tools_exclude_removed_integration(self):
        with patch('tool_loader.bip_config', return_value=None):
            schemas, dispatch = load_tools(diagnostics=False)
        self.assertEqual(set(dispatch), {'calculator', 'get_current_datetime', 'list_directory',
                                        'ham_radio_reference', 'read_file', 'weather_forecast',
                                        'wikipedia_search'})
