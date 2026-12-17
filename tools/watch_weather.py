"""Send current conditions and a forecast to the Bip and return the chat report data."""

import json
from datetime import datetime
from struct import pack

from tools import weather_forecast
from watch_notifications import watch_tool

SCHEMA = {
    'type': 'function',
    'function': {
        'name': 'watch_weather',
        'description': 'Update the Amazfit Bip Weather screen when requested and return the full weather report for chat.',
        'parameters': {
            'type': 'object',
            'properties': {
                'detail': weather_forecast.FORECAST_DETAIL,
                'location': {'type': 'string', 'description': 'City or place. Omit for the usual weather location.'},
                'days': {'type': 'integer', 'minimum': 1, 'maximum': 7, 'description': 'Forecast days, including today.'},
            },
            'required': [],
        },
    },
}

# Open-Meteo WMO codes converted to the legacy Bip icon set.
_BIP_CODES = {
    0: 0, 1: 1, 2: 1, 3: 2, 45: 18, 48: 18, 51: 19, 53: 19, 55: 19,
    56: 19, 57: 19, 61: 7, 63: 8, 65: 9, 66: 7, 67: 9, 71: 14, 73: 15,
    75: 16, 77: 14, 80: 7, 81: 8, 82: 9, 85: 14, 86: 16, 95: 4, 96: 4, 97: 4, 99: 4,
}


def _text(value):
    return value.replace('\0', '').encode('utf-8')[:60].decode('utf-8', 'ignore').encode('utf-8') + b'\0'


def _condition(item):
    label = str(item.get('condition') or 'Unknown').split('_')[0]
    return _BIP_CODES.get(item.get('weather_code'), 255), _text(label)


def weather_packets(city, forecast, now):
    current = forecast['current']
    icon, label = _condition(current)
    offset = int(now.utcoffset().total_seconds() / 900)
    stamp = pack('<Ib', int(now.timestamp()), offset)
    conditions = b'\x02' + stamp + pack('<Bb', icon, round(current['temperature_2m'])) + label
    days = []
    for day in forecast['daily'][:7]:
        high, low = day.get('temperature_2m_max'), day.get('temperature_2m_min')
        if high is None or low is None:
            break
        icon, label = _condition(day)
        days.append(pack('<BBbb', icon, icon, round(high), round(low)) + label)
    if not days:
        raise ValueError('No complete daily forecast is available.')
    return [
        conditions,
        b'\x04' + stamp + pack('<h', -1) + b'(n/a)\0',
        b'\x01' + stamp + bytes([len(days)]) + b''.join(days),
        b'\x08' + _text(city),
    ]


def execute(location='', days=3, detail='daily'):
    if type(days) is not int or not 1 <= days <= 7:
        return {'ok': False, 'error': 'Specify 1 to 7 forecast days.'}
    report = weather_forecast.execute(location=location, days=days, explicit_location=bool(location.strip()), detail=detail)
    if not report.get('ok'):
        return report
    try:
        packets = weather_packets(report['location']['name'], report['forecast'], datetime.now().astimezone())
    except (KeyError, TypeError, ValueError, OverflowError):
        report['watch_delivery'] = {'error': 'The forecast lacks the fields needed by the Bip.'}
    else:
        report['watch_delivery'] = watch_tool('weather', json.dumps([packet.hex() for packet in packets]))
    return report
