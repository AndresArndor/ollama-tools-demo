"""Request a fresh pulse reading from the configured Amazfit Bip."""

from watch_notifications import watch_tool

SCHEMA = {
    'type': 'function',
    'function': {
        'name': 'watch_heart_rate',
        'description': 'Measure the user’s current pulse in bpm on their Amazfit Bip. '
                       'Use when the user requests a fresh pulse or heart-rate reading from the watch.',
        'parameters': {'type': 'object', 'properties': {}, 'required': []},
    },
}


def execute():
    return watch_tool('pulse')
