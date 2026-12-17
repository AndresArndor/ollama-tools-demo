"""Configuration and Ollama prompts for alternating model dialogue."""

import secrets

import main
from context_memory import MIN_CONTEXT_TOKENS, check_context_memory


def dialogue_settings(body, installed_models):
    def read_text(source, key, maximum):
        value = source.get(key, '')
        if not isinstance(value, str) or len(value) > maximum:
            raise ValueError(f'{key} must be text of at most {maximum} characters.')
        return value.strip()

    if not isinstance(body, dict):
        raise ValueError('Expected a JSON object.')
    speakers = body.get('speakers')
    if not isinstance(speakers, list) or len(speakers) != 2:
        raise ValueError('Choose exactly two speakers.')
    profiles = []
    for index, speaker in enumerate(speakers):
        if not isinstance(speaker, dict):
            raise ValueError('Expected a speaker profile.')
        model = read_text(speaker, 'model', 200)
        if model not in installed_models:
            raise ValueError('Choose an installed model for each speaker.')
        profiles.append({'model': model, 'name': read_text(speaker, 'name', 60) or f'Speaker {"AB"[index]}',
                         'instructions': read_text(speaker, 'instructions', 4000)})
    first = body.get('first', 'random')
    if first not in ('a', 'b', 'random'):
        raise ValueError('Choose Speaker A, Speaker B, or Random to start.')
    limit = body.get('max_turns', 12)
    if type(limit) is not int or not 1 <= limit <= 40:
        raise ValueError('Choose a turn limit between 1 and 40.')
    return {'speakers': profiles, 'situation': read_text(body, 'situation', 4000),
            'first': secrets.randbelow(2) if first == 'random' else int(first == 'b'),
            'max_turns': limit}


def dialogue_payload(settings, turns, speaker):
    profile = settings['speakers'][speaker]
    partner = settings['speakers'][1 - speaker]
    model = profile['model']
    plan = check_context_memory(model, 8192, main.OLLAMA_URL)
    context = min(8192, plan.get('useful_context_tokens') or 0)
    if context < MIN_CONTEXT_TOKENS:
        raise main.OllamaError(plan['reason'])
    output = min(1024, context // 4)
    system = {'role': 'system', 'content': (
        f'You are {profile["name"]}, speaking with {partner["name"]}. '
        'Write only your next spoken turn as yourself. Address your conversation partner directly. '
        'Use the language established by the situation or conversation.\n\n'
        f'Shared situation:\n{settings["situation"]}\n\n'
        f'Your private circumstances and instructions:\n{profile["instructions"]}')}
    history = [{'role': 'assistant' if turn['speaker'] == speaker else 'user',
                'content': turn['answer']} for turn in turns if turn['success']]
    if not history or history[0]['role'] == 'assistant':
        history.insert(0, {'role': 'user', 'content': 'Start the conversation now.'})
    same_model = model == partner['model']
    payload = {'model': model, 'messages': [system, *history], 'think': False,
               'keep_alive': '15m' if same_model else 0,
               'options': {'num_ctx': context, 'num_predict': output}}
    while main.estimated_input_tokens(payload) + output > context and len(history) > 1:
        del history[:2]
        payload['messages'] = [system, *history]
    return payload
