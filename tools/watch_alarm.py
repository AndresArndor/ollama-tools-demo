"""Set a one-time alarm on the configured Amazfit Bip."""

import re

from watch_notifications import watch_tool

SCHEMA = {
    'type': 'function',
    'function': {
        'name': 'watch_alarm',
        'description': 'Set a one-time alarm on the Amazfit Bip only when explicitly requested. '
                       'Use local_time for an exact time such as 12:00, or minutes for a delay. '
                       'Replaces the previous alarm in watch slot 1. Never retry an unconfirmed write automatically.',
        'parameters': {
            'type': 'object',
            'properties': {
                'minutes': {'type': 'integer', 'minimum': 1, 'maximum': 1438,
                            'description': 'Minutes from now until the alarm.'},
                'local_time': {'type': 'string', 'description': 'Next local time in 24-hour HH:MM format.'},
            },
            'required': [],
        },
    },
}


def execute(minutes=None, local_time=None):
    if local_time is not None and minutes is None:
        if isinstance(local_time, str) and re.fullmatch(r'(?:[01]?[0-9]|2[0-3]):[0-5][0-9]', local_time):
            return watch_tool('alarm', local_time)
        return {'error': 'Specify a local clock time in HH:MM format.'}
    if local_time is not None or type(minutes) is not int or not 1 <= minutes <= 1438:
        return {'error': 'Specify either a local clock time or a delay of 1 to 1438 whole minutes.'}
    return watch_tool('alarm', minutes)
