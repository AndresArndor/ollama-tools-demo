import unittest
from unittest.mock import Mock, patch

import main


class ModelProfileTests(unittest.TestCase):
    def test_boolean_and_named_thinking_values_are_preserved(self):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            'capabilities': ['completion', 'thinking'],
            'thinking': {'values': [False, 'low', 'medium', 'xhigh'], 'default': 'medium'},
        }
        with patch.object(main.requests, 'post', return_value=response):
            capabilities, thinking = main.get_model_profile('mixed-thinking-test')
        self.assertEqual(capabilities, {'completion', 'thinking'})
        self.assertEqual(thinking, {
            'values': [False, 'low', 'medium', 'xhigh'], 'default': 'medium'})


if __name__ == '__main__':
    unittest.main()
