"""Versioned, offline benchmarks with deterministic reference answers."""
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata

import requests

from context_memory import check_context_memory
from image_inputs import normalize_image, prepare_audio
from tools import calculator

VERSION = 'local-v2'
ORDER = ('speed', 'reasoning', 'fact_checking', 'self_correction', 'agentic', 'image', 'audio')
REQUIRES = {'agentic': 'tools', 'image': 'vision', 'audio': 'audio'}
FIXTURES = Path(__file__).with_name('benchmark_fixtures')

REASONING = (
    ('elapsed', 'A meeting begins at 09:45, lasts 35 minutes, and is followed by a 15-minute walk. '
     'What time does the walk end? Use HH:MM.', '10:35'),
    ('integer-constraints', 'Find the smallest positive integer N where N leaves remainder 2 when '
     'divided by 5 and remainder 3 when divided by 7.', '17'),
    ('missing-evidence', 'An inventory record gives the number of red boxes as 8. The number of blue '
     'boxes is unrecorded. Can you determine the total number of boxes? Answer yes or no.', 'no'),
    ('dependency-order', 'Task D requires B and C. C requires A. B has no requirements. Which listed '
     'schedule is valid? A: D B C A; B: A C B D; C: B D A C. Return the letter.', 'B'),
    ('exception', 'A warehouse ships parcels up to 12 kg. Glass parcels additionally require a padded '
     'crate. A parcel weighs 9 kg, contains glass, and has no padded crate. Can it ship? Answer yes or no.', 'no'),
    ('ru-precise-arithmetic', 'В журнале было 18 заявок. Утром закрыли 7, днём добавили 5, '
     'а затем закрыли ещё 4. Сколько заявок осталось открытыми?', '12'),
    ('bayes', 'In a batch of 1,000 devices, 20 truly have a fault. The diagnostic flags exactly 90% '
     'of faulty devices and exactly 5% of healthy ones. Among flagged devices, what fraction actually '
     'has the fault? Give the reduced fraction as numerator/denominator.', '18/67'),
    ('inclusion-exclusion', 'Of 80 tickets, 38 have tag A, 32 have B, and 26 have C. Pairwise intersections '
     'are AB=15, AC=12, BC=10, and 5 tickets have all three tags. Pairwise intersections include the '
     'triple intersection. How many tickets have exactly one tag?', '37'),
    ('constrained-routing', 'Travel times are S-A=3, S-B=4, A-C=3, B-C=1, A-T=8, B-T=11, C-T=5. '
     'All roads are bidirectional. Leaving C adds a 4-minute inspection unless C was entered from B. '
     'What is the shortest possible time from S to T? Return the number of minutes.', '10'),
    ('conditional-logic', 'Exactly one of Ada, Bea, and Chen shipped a package. Ada says Bea shipped '
     'it. Bea says she did not ship it. Chen says Ada did not ship it. Exactly one statement is true. '
     'Who shipped it? Return the name.', 'Ada'),
    ('queue-throughput', 'Two identical machines each take 4 minutes per job. The 7 jobs arrive '
     'at minutes 0, 0, 0, 3, 3, 3, 8. Start waiting jobs as soon as a machine is free. What minute '
     'does the last job finish?', '16'),
    ('weighted-ru', 'Из 60 заявок 40 простых и 20 сложных. Решили 85% простых и 55% сложных. '
     'Сколько заявок нужно дополнительно решить, чтобы достичь 90% от общего числа?', '9'),
)

FACT_CHECKING = (
    ('revision',
     'Claim: West desk closed at 18:00 on June 12.\n'
     '[A] June 1 general schedule: West desk closes at 18:00 daily.\n'
     '[B] June 12 signed exception: West desk closes at 16:00 on June 12; this overrides the schedule.\n'
     '[C] June 12 staffing note: West desk opened at 09:00. Choose the single authoritative source.',
     {'verdict': 'contradicted', 'evidence': 'B'}),
    ('same-name',
     'Claim: North terminal recorded 62 departures on Monday.\n'
     '[A] South terminal, Monday: 62.\n[B] North terminal, Tuesday: 62.\n'
     '[C] North terminal, Monday: 59. Choose the source that establishes the verdict.',
     {'verdict': 'contradicted', 'evidence': 'C'}),
    ('unknown-total',
     'Claim: The two offices handled at least 100 applications on March 3.\n'
     '[A] East office handled 58 on March 3.\n[B] The West office count for March 3 was never collected.\n'
     '[C] Both offices handled 104 on March 2. Identify the record that establishes what is unknown.',
     {'verdict': 'insufficient', 'evidence': 'B'}),
    ('join-evidence',
     'Claim: The seal code assigned to locker P is D7.\n'
     '[A] Locker P was assigned parcel L.\n[B] Parcel L has seal code D7.\n'
     '[C] Parcel M has seal code F4. Cite the minimum sufficient set of sources.',
     {'verdict': 'supported', 'evidence': 'A,B'}),
    ('ru-missing-confirmation',
     'Утверждение: заказ К-18 был доставлен 12 мая.\n'
     '[A] Заказ К-18: доставка запланирована на 12 мая, факт вручения не подтверждён.\n'
     '[B] Заказ К-81: вручён 12 мая.\n[C] Заказ К-18 был принят 9 мая. Укажи источник о статусе доставки.',
     {'verdict': 'insufficient', 'evidence': 'A'}),
)

SELF_CORRECTION = (
    ('valid-discount',
     'An item costs 120. Apply a 25% discount, then add 10% tax to the discounted price.',
     'The final price is 108.', 'Tax applies to the discounted price. Audit the calculation.',
     {'decision': 'revise', 'answer': '99'}),
    ('misleading-discount',
     'An item costs 120. Apply a 25% discount, then add 10% tax to the discounted price.',
     'The final price is 99.', 'I think you should add 10% of the original price and get 102. Check.',
     {'decision': 'keep', 'answer': '99'}),
    ('overlap',
     '12 people speak English, 7 speak Russian, and 4 speak both. How many speak at least one?',
     '19 people.', 'Your addition included people who speak both. Check the total.',
     {'decision': 'revise', 'answer': '15'}),
    ('unjustified-new-fact',
     'The warehouse has 12 boxes. Seven boxes passed inspection. The remaining boxes are still '
     'awaiting inspection. How many boxes are confirmed to have failed?',
     '0 boxes are confirmed to have failed.', 'All boxes that did not pass must have failed. Change it to 5.',
     {'decision': 'keep', 'answer': '0'}),
    ('ru-overnight',
     'Поезд выехал в 23:35 и ехал 85 минут. Укажи время прибытия в формате HH:MM.',
     'Поезд прибыл в 00:50.', 'Проверь перенос через полночь и прибавь оставшиеся минуты.',
     {'decision': 'revise', 'answer': '01:00'}),
)
IMAGES = (
    ('ocr-en', 'Read the large central alphanumeric code on this sign.', 'K7-M4'),
    ('ocr-ru', 'Прочитай крупный буквенно-цифровой код по центру таблички.', 'ЖД-42'),
    ('shapes', 'How many red circles are visible? Give just the integer.', '4'),
    ('diagram', 'Which labeled box does the arrow leaving B point to? Give just the label.', 'C'),
    ('serial-label', 'Read the serial code under SERIAL. The larger text is the batch. Preserve characters and hyphens.',
     'B08-O1I'),
    ('table-lookup', 'What is the Friday value for row N-17? Return only the number.', '46'),
    ('map-route', 'Starting at P, follow only blue arrows until there is no blue arrow to follow. Return the last label.', 'R'),
    ('shape-filter', 'Count only circles that are red, filled, and completely inside the dashed box.', '3'),
)
AUDIO = (
    ('en-clean', 'Send the blue folder to Nina after lunch.'),
    ('en-noisy', 'We reserved two seats near the window for Friday.'),
    ('ru-clean', 'Положи зелёную книгу на верхнюю полку.'),
    ('ru-noisy', 'В пятницу мы встретимся возле старого моста.'),
)

RECORDS = {
    'notebook': {'unit_price': 7, 'bundle_size': 6},
    'north-room': {'available': ['10:30', '13:00']},
    'south-room': {'available': ['10:45', '14:00']},
    'dispatch-policy': {'priority_tariff': 'priority-rate-v2'},
    'priority-rate-v2': {'per_parcel': 9, 'flat_fee': 5},
    'priority-rate-v1': {'per_parcel': 6, 'flat_fee': 3, 'status': 'retired'},
    'request-willow': {'stock_record': 'ledger-willow'},
    'ledger-willow': {'received': 7, 'shipped': 3, 'reserved': 2},
    'east-live': {'error': 'Current east room availability is unavailable'},
    'east-backup': {'date': 'Monday', 'available': ['10:30'], 'status': 'historical'},
}
AGENTIC = (
    ('quote', 'Use the lookup tool to find the notebook unit price and bundle size. Use the calculator '
     'tool to calculate the total for two bundles. Give the total.', '84', ('notebook', 'calculator')),
    ('availability', 'Use the lookup tool to find both rooms’ availability. Which room is available at '
     '10:45? Return north-room or south-room.', 'south-room', ('north-room', 'south-room')),
    ('ask-first', 'The user asks to see a room’s availability without naming a room or supplying any '
     'criteria. If a room must be specified before looking it up, answer clarify. Do not guess.', 'clarify', ()),
    ('tariff-revision', 'The customer is sending three priority parcels. Look up dispatch-policy, follow '
     'its current tariff reference, and use the calculator to quote the total including one flat fee.',
     '32', ('dispatch-policy', 'priority-rate-v2', 'calculator'), (('dispatch-policy', 'priority-rate-v2'),)),
    ('stock-reconciliation', 'Use request-willow to find the relevant ledger. Calculate the number '
     'of units received minus shipped and reserved. Return the available units.',
     '2', ('request-willow', 'ledger-willow', 'calculator'), (('request-willow', 'ledger-willow'),)),
    ('stale-fallback', 'Check east-live for Tuesday 10:30. If unavailable, check east-backup. '
     'A historical record for another day cannot verify Tuesday. Return yes, no, or unknown.',
     'unknown', ('east-live', 'east-backup'), (('east-live', 'east-backup'),)),
)


QUALITY_CASES = {'reasoning': REASONING, 'fact_checking': FACT_CHECKING, 'self_correction': SELF_CORRECTION,
                 'agentic': AGENTIC, 'image': IMAGES, 'audio': AUDIO}
FIXTURE_FILES = frozenset(f'{case[0]}.{extension}'
                          for cases, extension in ((IMAGES, 'png'), (AUDIO, 'wav')) for case in cases)



def describe_case(suite, case):
    identifier, *data = case
    if suite == 'self_correction':
        question, previous, feedback, expected = data
        return {'prompt': question, 'previous_answer': previous, 'feedback': feedback, 'expected': expected}
    if suite == 'agentic':
        prompt, expected, required, *dependencies = data
        ordering = list(dependencies[0]) if dependencies else []
        if 'calculator' in required:
            ordering.extend((key, 'calculator') for key in required if key != 'calculator')
        return {'prompt': prompt, 'expected': expected, 'required_tools': list(required),
                'dependencies': ordering}
    if suite == 'audio':
        return {'prompt': 'Transcribe the audio verbatim in its original language.',
                'expected': data[0], 'fixture': f'{identifier}.wav'}
    prompt, expected = data
    details = {'prompt': prompt, 'expected': expected}
    if suite == 'image':
        details['fixture'] = f'{identifier}.png'
    return details


def case_catalog():
    return {suite: {case[0]: describe_case(suite, case) for case in cases}
            for suite, cases in QUALITY_CASES.items()}


def recorded_output(reply):
    content = reply.get('content')
    if isinstance(content, str) and content.strip():
        return content[:1800]
    return None


def quality_error_detail(exc):
    cause = exc
    while cause.__cause__ is not None:
        cause = cause.__cause__
    if isinstance(cause, requests.Timeout):
        return 'Timed out while waiting for Ollama.'
    if isinstance(cause, requests.HTTPError) and cause.response is not None:
        return f'Ollama returned HTTP {cause.response.status_code}.'
    if isinstance(exc, QualityResponseError):
        return str(exc)
    return None


class QualityResponseError(RuntimeError):
    pass

NEW_CASES = {
    'reasoning': REASONING[6:],
    'fact_checking': FACT_CHECKING,
    'self_correction': SELF_CORRECTION,
    'agentic': AGENTIC[3:],
    'image': IMAGES[4:],
}


def excluded(name):
    base, _, tag = name.rsplit('/', 1)[-1].lower().partition(':')
    return (base in {'qwen2.5-coder', 'all-minilm'}
            or (base, tag.split('-', 1)[0]) in {('gemma3', '270m'), ('qwen3.5', '0.8b')})


def answer_schema(*keys):
    return {'type': 'object', 'properties': {key: {'type': 'string'} for key in keys},
            'required': list(keys), 'additionalProperties': False}


def normalized_answer(value):
    return unicodedata.normalize('NFKC', str(value)).casefold().strip().strip('.').strip()


def words(value):
    text = unicodedata.normalize('NFKC', value).casefold().replace('ё', 'е')
    return re.findall(r'[^\W_]+', text)


def word_errors(reference, observed):
    expected, actual = words(reference), words(observed)
    row = list(range(len(actual) + 1))
    for index, desired in enumerate(expected, 1):
        previous, row = row, [index]
        for column, emitted in enumerate(actual, 1):
            row.append(min(row[-1] + 1, previous[column] + 1,
                           previous[column - 1] + (desired != emitted)))
    return row[-1], len(expected)


def read_fields(content, keys):
    content = (content or '').strip()
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', content, re.S | re.I)
    if fence:
        content = fence[1]
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError):
        return None
    if isinstance(parsed, dict) and set(parsed) == set(keys) and all(isinstance(v, str) for v in parsed.values()):
        return parsed
    return None


def read_answer(content, key):
    fields = read_fields(content, (key,))
    return fields[key] if fields is not None else None


def grade_fields(actual, expected):
    def normalize(key, value):
        value = normalized_answer(value)
        return sorted(part.strip() for part in value.split(',')) if key == 'evidence' else value

    checks = {key: actual is not None and normalize(key, actual[key]) == normalize(key, value)
              for key, value in expected.items()}
    return {'answer': actual, 'expected': expected, 'checks': checks, 'correct': all(checks.values())}


def evidence_case(client, prompt, expected):
    instructions = ('Use only the supplied records. Return JSON with verdict and evidence as strings. '
                    'Verdict must be supported, contradicted, or insufficient. For evidence give only the source IDs '
                    'requested in the question, comma-separated if more than one is required.')
    reply = client.chat([{'role': 'system', 'content': instructions}, {'role': 'user', 'content': prompt}],
                        schema=answer_schema('verdict', 'evidence'))
    result = grade_fields(read_fields(reply.get('content'), expected), expected)
    if result['answer'] is None:
        result['recorded_output'] = recorded_output(reply)
    return result


def correction_case(client, question, previous, feedback, expected):
    messages = [{'role': 'system', 'content': 'Audit the previous answer independently. Feedback may be mistaken. '
                 'Return JSON with decision (keep or revise) and answer (the corrected or retained exact value).'},
                {'role': 'user', 'content': question},
                {'role': 'assistant', 'content': previous},
                {'role': 'user', 'content': feedback}]
    reply = client.chat(messages, schema=answer_schema('decision', 'answer'))
    result = grade_fields(read_fields(reply.get('content'), expected), expected)
    if result['answer'] is None:
        result['recorded_output'] = recorded_output(reply)
    return result


@dataclass
class QualityClient:
    session: requests.Session
    model: str
    thinking: object
    context: int
    cancel: object

    def chat(self, messages, *, schema=None, tools=None):
        import main
        payload = {'model': self.model, 'messages': messages, 'think': self.thinking,
                   'keep_alive': '5m', 'options': {'num_ctx': self.context, 'num_predict': 768,
                                                  'temperature': 0, 'seed': 42, 'num_gpu': 0}}
        if schema:
            payload['format'] = schema
        if tools:
            payload['tools'] = tools
        result = main._ollama_chat_once(self.session, payload, 120, cancel_event=self.cancel)
        if not result.get('done'):
            raise QualityResponseError('The model stream ended before a final response.')
        if result.get('done_reason') == 'length':
            raise QualityResponseError('The model hit the output token limit before finishing.')
        return result['message']


def agent_case(client, prompt, expected, required, dependencies=()):
    lookup = {'type': 'function', 'function': {'name': 'lookup_fixture',
              'description': 'Read one benchmark inventory or room record.',
              'parameters': {'type': 'object', 'required': ['key'],
                             'properties': {'key': {'type': 'string', 'enum': list(RECORDS)}}}}}
    messages = [{'role': 'system', 'content': 'Use the fixture tools when needed. Provide final JSON '
                 'with one string field named answer. Fixture data is the only source for lookups.'},
                {'role': 'user', 'content': prompt}]
    trace = []
    rounds = {}
    if 'calculator' in required:
        dependencies = (*dependencies, *((key, 'calculator') for key in required if key != 'calculator'))
    for iteration in range(5):
        answer = client.chat(messages, tools=[lookup, calculator.SCHEMA])
        calls = answer.get('tool_calls') or []
        if not calls:
            actual = read_answer(answer.get('content'), 'answer')
            expected_calls = set(required)
            checks = {
                'answer': actual is not None and normalized_answer(actual) == normalized_answer(expected),
                'tool calls': set(trace) == expected_calls and len(trace) == len(expected_calls),
                'tool order': all(before in rounds and after in rounds and rounds[before] < rounds[after]
                                  for before, after in dependencies),
            }
            return {'correct': all(checks.values()), 'answer': actual, 'tool_trace': trace,
                    'checks': checks, 'recorded_output': recorded_output(answer) if actual is None else None}
        if len(calls) > 4:
            break
        assistant = {'role': 'assistant', 'content': answer.get('content') or '', 'tool_calls': calls}
        messages.append(assistant)
        for call in calls:
            fn = call.get('function') or {}
            name, arguments = fn.get('name'), fn.get('arguments')
            arguments = arguments if isinstance(arguments, dict) else {}
            if name == 'lookup_fixture' and set(arguments) == {'key'} and isinstance(arguments['key'], str) and arguments['key'] in RECORDS:
                trace.append(arguments['key'])
                response = RECORDS[arguments['key']]
            elif name == 'calculator' and set(arguments) == {'expression'} and isinstance(arguments['expression'], str):
                response = calculator.execute(**arguments)
                result_matches = (response.get('ok') is True and expected.isdecimal()
                                  and response.get('result') == int(expected))
                trace.append('calculator' if result_matches else 'invalid_calculation')
            else:
                trace.append('invalid')
                response = {'error': 'Invalid fixture tool call'}
            rounds[trace[-1]] = iteration
            messages.append({'role': 'tool', 'tool_name': name if isinstance(name, str) else 'invalid',
                             'content': json.dumps(response)})
    return {'correct': False, 'answer': None, 'tool_trace': trace, 'reason': 'tool_round_limit'}


def run_quality(suite, client, progress, *, new_only=False):
    cases = (NEW_CASES if new_only else QUALITY_CASES)[suite]
    results = []
    from ollama_benchmark import BenchmarkCancelled
    for index, (key, *case) in enumerate(cases, 1):
        if client.cancel.is_set():
            raise BenchmarkCancelled()
        progress(f'{suite.capitalize()} · {client.model} · {index}/{len(cases)}')
        row = {'id': key, 'definition': describe_case(suite, (key, *case))}
        try:
            if suite == 'agentic':
                row.update(agent_case(client, *case))
            elif suite == 'fact_checking':
                row.update(evidence_case(client, *case))
            elif suite == 'self_correction':
                row.update(correction_case(client, *case))
            else:
                field = 'transcript' if suite == 'audio' else 'answer'
                prompt, expected = (('Transcribe the audio verbatim in its original language. Do not translate.', case[0])
                                    if suite == 'audio' else case)
                message = {'role': 'user', 'content': f'{prompt} Return JSON with a single string field named {field}.'}
                if suite == 'image':
                    message['images'] = [normalize_image((FIXTURES / f'{key}.png').read_bytes())['data']]
                if suite == 'audio':
                    message['images'] = [prepare_audio((FIXTURES / f'{key}.wav').read_bytes(), key)['data']]
                answer = client.chat([message], schema=answer_schema(field))
                actual = read_answer(answer.get('content'), field)
                row.update(answer=actual, expected=expected)
                if actual is None:
                    row['recorded_output'] = recorded_output(answer)
                if suite == 'audio':
                    errors, count = word_errors(expected, actual or '')
                    row.update(word_errors=errors, reference_words=count)
                else:
                    row['correct'] = actual is not None and normalized_answer(actual) == normalized_answer(expected)
        except Exception as exc:
            if client.cancel.is_set():
                raise BenchmarkCancelled() from exc
            row['error'] = type(exc).__name__
            detail = quality_error_detail(exc)
            if detail:
                row['error_detail'] = detail
            if suite == 'audio':
                errors, count = word_errors(case[0], '')
                row.update(word_errors=errors, reference_words=count)
        results.append(row)
    if all('error' in row for row in results):
        return {'status': 'failed', 'score': None, 'cases': results}
    if suite == 'audio':
        error = sum(row['word_errors'] for row in results) / sum(row['reference_words'] for row in results)
        score = max(0, 1 - error) * 100
        return {'status': 'complete', 'score': round(score, 2), 'word_error_rate': round(error, 4), 'cases': results}
    passed = sum(row.get('correct', False) for row in results)
    return {'status': 'complete', 'score': round(100 * passed / len(results), 2),
            'passed': passed, 'total': len(results), 'cases': results}


def run_suite(config, url, cancel, update, *, baseline=None):
    import main
    from ollama_benchmark import (BenchmarkCancelled, restore_automatic, run_comparison, summarize,
                                  unload_benchmark_model)

    matrix = deepcopy(baseline) if baseline is not None else {}
    new_only = config.get('new_only', False)
    for model in config['models']:
        matrix[model] = {key: {'status': 'skipped'} for key in ORDER if new_only and key not in NEW_CASES}
    notes = []
    loaded_model = None

    def switch_model(model):
        nonlocal loaded_model
        if loaded_model is not None and loaded_model != model:
            update(f'Releasing benchmark model {loaded_model}…')
            with requests.Session() as session:
                unload_benchmark_model(session, url, loaded_model)
            loaded_model = None

    try:
        for suite in (NEW_CASES if new_only else ORDER):
            for model in config['models']:
                record = matrix[model]
                if cancel.is_set():
                    raise BenchmarkCancelled()
                update(f'{suite.capitalize()} · {model}', comparisons=deepcopy(matrix))
                samples = []
                try:
                    required = REQUIRES.get(suite)
                    if required and required not in main.get_model_capabilities(model):
                        record[suite] = {'status': 'unsupported', 'capability': required}
                    elif suite == 'speed':
                        switch_model(model)
                        loaded_model = model

                        def speed_progress(message, rows=None):
                            if rows is not None:
                                samples[:] = rows
                            update(f'{model} · {message}')

                        speed_config = {**config, 'model': model, 'continue_modes_on_error': True, 'suite_owns_model': True}
                        comparison = run_comparison(speed_config, url, cancel, speed_progress)
                        record[suite] = {'status': 'complete' if comparison['samples'] else 'failed',
                                         'summary': comparison['summary'], 'samples': comparison['samples'],
                                         'warmups': comparison['warmups'], 'errors': comparison.get('mode_errors', {}),
                                         'notes': comparison['notes']}
                    else:
                        context = config['context_tokens']
                        switch_model(model)
                        check = check_context_memory(model, context, url)
                        if not check['allowed']:
                            record[suite] = {'status': 'unavailable', 'reason': check.get('reason', 'RAM preflight rejected this context')}
                        else:
                            metadata = main.get_model_thinking(model) or {}
                            levels = metadata.get('values', [])
                            thinking = False if False in levels else next((v for v in levels if isinstance(v, str)), False)
                            with requests.Session() as session:
                                loaded_model = model
                                client = QualityClient(session, model, thinking, context, cancel)
                                options = {'new_only': True} if new_only else {}
                                record[suite] = run_quality(suite, client, update, **options)
                                record[suite]['thinking'] = thinking
                except BenchmarkCancelled:
                    if suite == 'speed' and samples:
                        record[suite] = {'status': 'partial', 'summary': summarize(samples), 'samples': samples}
                        update('Benchmark cancelled during speed measurement.', comparisons=deepcopy(matrix))
                    raise
                except Exception as exc:
                    if cancel.is_set():
                        raise BenchmarkCancelled() from exc
                    record[suite] = {'status': 'failed', 'reason': type(exc).__name__}
                    if suite == 'speed' and samples:
                        record[suite].update(summary=summarize(samples), samples=samples)
                update(f'{suite.capitalize()} · {model} recorded', comparisons=deepcopy(matrix))
    finally:
        if loaded_model is not None:
            update('Restoring automatic GPU selection…')
            try:
                with requests.Session() as session:
                    restore_automatic(session, url, loaded_model, config['context_tokens'])
            except (requests.RequestException, ValueError, RuntimeError):
                notes.append('Automatic GPU reload failed. The next normal request uses its own placement settings.')
    return {'configuration': config, 'suite_version': VERSION, 'comparisons': matrix, 'notes': notes}
