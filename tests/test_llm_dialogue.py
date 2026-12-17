import unittest
from unittest.mock import patch

from llm_dialogue import dialogue_payload, dialogue_settings


class DialoguePromptTests(unittest.TestCase):
    def setUp(self):
        self.settings = dialogue_settings({
            'speakers': [{'model': 'model', 'instructions': 'A private detail'},
                         {'model': 'model', 'instructions': 'B private detail'}],
            'first': 'a',
            'situation': 'On the station',
        }, ['model'])

    @patch('llm_dialogue.check_context_memory', return_value={'useful_context_tokens': 8192})
    def test_each_speaker_sees_public_turns_from_its_own_perspective(self, _check_memory):
        turns = [{'speaker': 0, 'answer': 'Opening', 'success': True},
                 {'speaker': 1, 'answer': 'Answer', 'success': True}]
        payload = dialogue_payload(self.settings, turns, 0)
        messages = payload['messages']
        self.assertIn('A private detail', messages[0]['content'])
        self.assertNotIn('B private detail', messages[0]['content'])
        self.assertEqual(messages[-2:], [{'role': 'assistant', 'content': 'Opening'},
                                        {'role': 'user', 'content': 'Answer'}])
        self.assertNotIn('tools', payload)

    @patch('llm_dialogue.check_context_memory', return_value={'useful_context_tokens': 8192})
    def test_context_trimming_keeps_latest_reply_and_system_instructions(self, _check_memory):
        turns = [{'speaker': index % 2, 'answer': 'old ' * 2500, 'success': True}
                 for index in range(8)]
        turns[-1]['answer'] = 'latest'
        messages = dialogue_payload(self.settings, turns, 0)['messages']
        self.assertEqual(messages[0]['role'], 'system')
        self.assertLess(len(messages), len(turns))
        self.assertEqual(messages[-1], {'role': 'user', 'content': 'latest'})
        self.assertEqual([message['role'] for message in messages[1:]][::2],
                         ['user'] * (len(messages) // 2))

    @patch('llm_dialogue.secrets.randbelow', return_value=1)
    def test_random_starter_resolves_to_one_saved_speaker(self, random_pick):
        settings = dialogue_settings({'speakers': self.settings['speakers']}, ['model'])
        self.assertEqual(settings['first'], 1)
        self.assertEqual(settings['max_turns'], 12)
        random_pick.assert_called_once_with(2)
