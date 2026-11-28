"""Recognize explicit scheduling phrases shared by web and Telegram."""
import re

_NUMBER = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6,
           'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'fifteen': 15,
           'twenty': 20, 'thirty': 30, 'forty': 40, 'forty-five': 45, 'sixty': 60,
           'одну': 1, 'один': 1, 'две': 2, 'два': 2, 'три': 3, 'четыре': 4, 'пять': 5,
           'шесть': 6, 'семь': 7, 'восемь': 8, 'девять': 9, 'десять': 10, 'пятнадцать': 15,
           'двадцать': 20, 'тридцать': 30, 'сорок': 40, 'шестьдесят': 60}
_UNIT = {
    's': r's(?:ec(?:ond)?s?)?|секунд(?:а|у|ы)?|сек',
    'm': r'm(?:in(?:ute)?s?)?|минут(?:а|у|ы)?|мин',
    'h': r'h(?:r|our)?s?|час(?:а|ов)?',
    'd': r'd(?:ays?)?|день|дня|дней|сутки|суток',
}
_SPAN = re.compile(
    r'(?<!\w)(?:(?:in|after|через)\s+(?P<amount>[0-9]{1,8}|' + '|'.join(
        sorted(_NUMBER, key=len, reverse=True)) + r')\s*(?:' +
    '|'.join(f'(?P<{unit}>{words})' for unit, words in _UNIT.items()) + r')\b'
    r'|(?P<half_hour>(?:in|after) half an hour|через полчаса)\b'
    r'|(?P<event>next-message|(?:on |after |with )?(?:the |my )?next (?:ordinary )?message'
    r'|(?:при |после |на )?следующ\w+ сообщени\w+)\b'
    r'|(?:(?:at|в)\s+)?(?P<absolute>[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(?::[0-9]{2})?(?:Z|[+-][0-9]{2}:[0-9]{2})))',
    re.I,
)
_INTENT = {
    'remind': r'(?:(?:please|пожалуйста)[, ]+)?(?:remind me(?:\s+to)?|напомни(?:те)?(?:\s+мне)?|поставь(?:те)? напоминание)\b',
    'weather': r'(?:please\s+)?(?:(?:check|look up|get)\s+(?:the\s+)?weather(?:\s+(?:in|for))?'
               r'|(?:проверь(?:те)?|узнай(?:те)?|посмотри(?:те)?)\s+погоду(?:\s+в)?)\b',
    'calculate': r'(?:please\s+)?(?:calculate|compute|посчитай(?:те)?|вычисли(?:те)?)\b',
}
_POLITE_PREFIX = re.compile(
    r"^(?:(?:could|can|would|will) you(?: please)?|(?:не )?мог(?:ли бы| бы)(?: вы| ты)?"
    r"|будь(?:те)? добр(?:ы)?)\s*[, ]+",
    re.I,
)
_SHORT_ACTION = {
    'remind': r'remind|напомни(?:те)?|напоминание',
    'weather': r'weather|погод(?:а|у)',
    'calculate': r'calculate|compute|посчитай(?:те)?|вычисли(?:те)?',
}
_OTHER_TIMING = re.compile(r'\b(?:today|tomorrow|tonight|at\s+\d|every|сегодня|завтра|послезавтра'
                           r'|кажд\w+|в\s+\d|через|in\s+\d)\b', re.I)


def normalize_trigger(match):
    if match['absolute']:
        return match['absolute'].upper()
    if match['event']:
        return 'next-message'
    if match['half_hour']:
        return 'in 30m'
    amount = match['amount'].lower()
    quantity = int(amount) if amount.isascii() and amount.isdecimal() else _NUMBER[amount]
    unit = next(unit for unit in _UNIT if match[unit] is not None)
    return f'in {quantity}{unit}'


def standalone_trigger(text):
    match = _SPAN.fullmatch(text.strip().rstrip('.!?').strip())
    return normalize_trigger(match) if match else None


def unique_trigger(text):
    matches = list(_SPAN.finditer(text))
    return normalize_trigger(matches[0]) if len(matches) == 1 else None


def action_phrase(text, action):
    return re.fullmatch(f'(?:{_INTENT[action]}|{_SHORT_ACTION[action]})', text.strip(), re.I) is not None


def common_task(text):
    text = text.strip().strip('“”«»"').strip()
    text, polite = _POLITE_PREFIX.subn('', text, count=1)
    if polite and text.endswith('?'):
        text = text[:-1]
    matches = list(_SPAN.finditer(text))
    if len(matches) > 1:
        return None
    trigger = matches[0] if matches else None
    remainder = text
    if trigger:
        before, after = text[:trigger.start()].rstrip(), text[trigger.end():].lstrip()
        joiner = '' if after.startswith(('.', ',', '!', '?', ':', ';')) else ' '
        remainder = before + joiner + after
    remainder = remainder.strip(' ,:;')
    for action, pattern in _INTENT.items():
        match = re.match(pattern, remainder, re.I)
        if not match:
            continue
        details = remainder[match.end():].strip(' ,:;')
        if action == 'remind':
            details = re.sub(r'^to\s+', '', details, flags=re.I)
        if action == 'weather':
            details = re.sub(r'^(?:in|for|в)\s+', '', details, flags=re.I).rstrip('.!?')
        if _OTHER_TIMING.search(details):
            return None
        if not any(character.isalnum() for character in details):
            details = ''
        if re.search(r'(?:[;,]|\band\b|\bи\b)\s*(?:remind|check|calculate|напомни|проверь|посчитай)\b',
                     details, re.I):
            return None
        return action, normalize_trigger(trigger) if trigger else '', details
    return None
