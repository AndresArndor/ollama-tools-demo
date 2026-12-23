"""Bound complete Ollama requests and retain concise, attributable weather evidence."""

from copy import deepcopy
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import math
import json
import re

from image_inputs import image_token_reserve

DEFAULT_CONTEXT_TOKENS = 16384


def weather_target(result: dict, instruction: str) -> str | None:
    """Resolve requested day using each forecast's local clock."""
    if not re.search(r'\btomorrow\b|завтра', instruction, re.I):
        dates = re.findall(r'\b\d{4}-\d{2}-\d{2}\b', instruction)
        if len(set(dates)) == 1:
            try:
                return date.fromisoformat(dates[0]).isoformat()
            except ValueError:
                return None
        return None
    forecast = result.get('forecast', {})
    today = (forecast.get('current') or {}).get('time', '')[:10]
    try:
        if not today:
            generated = datetime.fromisoformat(result['generated_at'])
            generated = generated.astimezone(ZoneInfo(forecast['timezone']))
            today = generated.date().isoformat()
        return (date.fromisoformat(today) + timedelta(days=1)).isoformat()
    except (ValueError, KeyError):
        return None


def current_weather_locations(instruction: str) -> list[str]:
    """Recognize direct current-weather questions with literal place names."""
    match = re.fullmatch(
        r"\s*(?:(?:what(?:'s| is) the weather(?: like)?|current weather|weather)"
        r"(?: right now| now)? (?:in|for)|(?:какая |какая сейчас )?погода в) (.+?)\s*[?!.]?\s*",
        instruction, re.I)
    if not match:
        return []
    location_list = match[1]
    separator = r"(?:,\s*(?:and\s+|и\s+)?|\s+(?:and|и)\s+)(?![^()]*\))"
    locations = re.split(separator, location_list, flags=re.I)
    name = r"[^\W\d_]+(?:[ .’'\-][^\W\d_]+)*"
    place = rf"{name}(?: \({name}(?:, {name})*\))?"
    if (not 1 <= len(locations) <= 8
            or re.search(r'\b(?:today|tomorrow|tonight|yesterday|next|hourly|сегодня|завтра|вчера)\b',
                         location_list, re.I)
            or any(not re.fullmatch(place, location) for location in locations)):
        return []
    return list(dict.fromkeys(locations))


def current_weather_evidence(result: dict, location: str) -> dict:
    """Treat exact-name geocoding candidates in different jurisdictions as ambiguous."""
    requested = re.sub(r'\s*\(.*\)$', '', location).casefold()
    place = result.get('location') or {}
    if not result.get('ok') or str(place.get('name') or '').casefold() != requested:
        return result

    def jurisdiction(candidate):
        return (str(candidate.get('country_code') or candidate.get('country') or '').casefold(),
                str(candidate.get('admin1') or '').casefold())

    qualifier = location[location.rfind('(') + 1:-1].casefold() if location.endswith(')') else ''
    country, region = jurisdiction(place)
    for candidate in place.get('alternatives', []):
        name = str(candidate.get('name') or '').split(',', 1)[0].strip().casefold()
        other_country, other_region = jurisdiction(candidate)
        different = ((country and other_country and country != other_country)
                     or (region and other_region and region != other_region))
        if (name == requested and different and
                (not qualifier or qualifier in {other_country, other_region,
                                                 str(candidate.get('country') or '').casefold()})):
            return {**result, 'ok': False, 'error_code': 'ambiguous_location'}
    return result


def render_current_weather(results: list[dict]) -> tuple[str, bool]:
    """Render one row per requested place using only the returned observations."""
    lines = ['| Location | Current conditions |', '|---|---|']
    complete = True
    for result in results:
        name = result['requested_location']
        forecast = result.get('forecast') or {}
        current = forecast.get('current') or {}
        units = (forecast.get('units') or {}).get('temperature')
        temperature = current.get('temperature_2m')
        if (result.get('ok') and isinstance(temperature, (int, float))
                and not isinstance(temperature, bool) and math.isfinite(temperature)
                and units and current.get('time')):
            summary = f"{temperature:g} {units}"
            if condition := current.get('condition'):
                summary += f", {condition.replace('_', ' ')}"
            summary += f" at {current['time']}"
            if forecast.get('timezone'):
                summary += f" ({forecast['timezone']})"
            if url := forecast.get('source_url'):
                provider = forecast.get('provider') or 'Weather provider'
                summary += f" · [{provider}]({url})"
        else:
            complete = False
            if result.get('error_code') == 'ambiguous_location':
                summary = 'Multiple places match. Which region or country did you mean?'
            elif result.get('error_code') == 'location_unavailable':
                summary = 'Location could not be verified. Please confirm the region or nearby city.'
            else:
                summary = 'Current conditions could not be verified.'
        lines.append(f'| {name} | {summary} |')
    return '\n'.join(lines), complete


_WEATHER_PLACE_REFERENCE = re.compile(
    r"\b(?:there|that (?:city|town|place|location)|same (?:city|town|place|location)|"
    r"там|туда|(?:тот|того|том|этот|этого|этом|тому)\s+(?:город\w*|мест\w*))\b", re.I)
_WEATHER_PLACE_CLAUSE = re.compile(
    r"\b(?:in|for|at|near|в|во|для|по)\s+([^?!;]+)", re.I)
_WEATHER_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)


def _weather_place_tokens(text):
    return _WEATHER_TOKEN.findall(text.casefold().replace('ё', 'е'))


def _weather_place_matches(location, text):
    expected = _weather_place_tokens(location)
    observed = _weather_place_tokens(text)
    if not expected:
        return False

    def same_place_word(left, right):
        if left == right:
            return True
        # Russian place names often differ only in their case ending.
        if not all(re.fullmatch(r'[а-я]+', word) for word in (left, right)):
            return False
        endings = r'(?:ами|ями|ому|ему|ого|его|ой|ый|ий|ая|яя|ом|ем|у|ю|а|я|е|ы|и|о)$'
        stem = re.sub(endings, '', left)
        return len(stem) >= 4 and stem == re.sub(endings, '', right)

    return any(all(same_place_word(left, right) for left, right in zip(expected, observed[i:]))
               for i in range(len(observed) - len(expected) + 1))


def _ground_weather_location(arguments, instruction, prior):
    location = str(arguments.get('location') or '').strip()
    if location and _weather_place_matches(location, instruction):
        return
    if _WEATHER_PLACE_REFERENCE.search(instruction):
        for message in reversed(prior):
            if message.get('role') != 'user':
                continue
            places = current_weather_locations(str(message.get('content') or ''))
            if places:
                if len(places) == 1:
                    arguments['location'] = places[0]
                    return
                break
        raise ValueError('Which city should I use for the weather forecast?')
    places = current_weather_locations(instruction)
    if len(places) == 1 and places[0].casefold() not in {'my area', 'my city', 'моем городе', 'нашем городе'}:
        arguments['location'] = places[0]
        return
    clauses = []
    for match in _WEATHER_PLACE_CLAUSE.finditer(instruction):
        phrase = re.split(
            r'\s+(?:on today|today|tomorrow|tonight|right now|now|на сегодня|на завтра|'
            r'сегодня|завтра|сейчас|and (?:send|show|give)|и (?:пришли|отправь|покажи))\b',
            match[1], maxsplit=1, flags=re.I,
        )[0].strip(' ,.')
        words = _weather_place_tokens(phrase)
        if words and words[0] not in {
            'the', 'my', 'our', 'a', 'an', 'today', 'tomorrow', 'tonight', 'now', 'this', 'next',
            'часах', 'часов', 'часам', 'моем', 'моих', 'моего', 'меня', 'нас',
            'сегодня', 'завтра', 'ближайшие', 'неделю', 'этом', 'следующие',
        }:
            clauses.append(phrase)
    if len(clauses) == 1 and re.fullmatch(r"[^\W\d_]+(?:[ ,.’'()-]+[^\W\d_]+)*\)?", clauses[0]):
        if not re.search(r'\b(?:and|or|и|или)\b', clauses[0], re.I):
            arguments['location'] = clauses[0]
            return
    if clauses:
        raise ValueError('Which city should I use for the weather forecast?')
    arguments.pop('location', None)


def prepare_weather_arguments(arguments: dict, instruction: str, prior=()) -> dict:
    arguments = dict(arguments)
    if 'latitude' in arguments or 'longitude' in arguments:
        number = r'[+-]?\d+(?:\.\d+)?'
        pairs = re.findall(rf'(?<![\w.])({number})\s*[,;]\s*({number})(?![\w.])', instruction)
        labelled = re.findall(
            rf'\b(?:lat(?:itude)?)[ :=]+({number})[ ,;]+(?:lon(?:gitude)?)[ :=]+({number})(?![\w.])',
            instruction, re.I)
        coordinates = (arguments.get('latitude'), arguments.get('longitude'))
        if not any(coordinates == (float(lat), float(lon)) for lat, lon in pairs + labelled):
            arguments.pop('latitude', None)
            arguments.pop('longitude', None)
            if not str(arguments.get('location') or '').strip():
                raise ValueError('Weather coordinates must appear in the user request, or provide a place name.')
    if 'latitude' not in arguments:
        _ground_weather_location(arguments, instruction, prior)
    if re.search(r'\btomorrow\b|завтра', instruction, re.I):
        arguments['days'] = max(2, arguments.get('days', 3))
    return arguments


def weather_partial(results: list[dict]) -> str:
    lines = ['I could not verify the requested forecast for every location, so I cannot '
             'make a supported comparison.']
    for result in results:
        name = result.get('requested_location') or result.get('location', {}).get('name', 'Requested location')
        target = result.get('target_date') or 'the requested date'
        if not result.get('ok'):
            lines.append(f"{name}: forecast unavailable for {target}.")
            continue
        forecast = result.get('forecast', {})
        for row in forecast.get('daily', []):
            units = forecast.get('units', {})
            lines.append(f"{name}, {row['time']}: {row['temperature_2m_min']}–"
                         f"{row['temperature_2m_max']} {units.get('temperature', '')}; "
                         f"maximum wind {row['wind_speed_10m_max']} {units.get('wind', '')}; "
                         f"precipitation probability {row['precipitation_probability_max']}%.")
        if forecast.get('source_url'):
            lines.append('Source: ' + forecast['source_url'])
    return '\n\n'.join(lines)


def compact_weather(result: dict, instruction: str, *, detail="daily") -> dict:
    """Keep daily evidence; detailed hourly data remains in the diagnostic log."""
    if not result.get('ok') or not isinstance(result.get('forecast'), dict):
        return result
    result = deepcopy(result)
    forecast = result['forecast']
    if detail != 'hourly':
        for key in ('hourly', 'hourly_sampling_note', 'output_compaction_note'):
            forecast.pop(key, None)
    target = weather_target(result, instruction)
    tomorrow = bool(re.search(r'\btomorrow\b|завтра', instruction, re.I))
    if target:
        result['target_date'] = target
        selected = [row for row in forecast.get('daily', []) if row.get('time') == target]
        required = ('temperature_2m_min', 'temperature_2m_max', 'wind_speed_10m_max',
                    'precipitation_probability_max')
        complete = (len(selected) == 1 and all(
            isinstance(selected[0].get(key), (int, float))
            and not isinstance(selected[0][key], bool) and math.isfinite(selected[0][key])
            for key in required) and forecast.get('units', {}).get('temperature')
            and forecast.get('units', {}).get('wind'))
        if not complete:
            result.update(ok=False, error_code='missing_forecast_date',
                          message='Requested date or required weather fields are missing.',
                          available_dates=[row.get('time') for row in forecast.get('daily', [])])
            return result
        forecast['daily'] = selected
    elif tomorrow:
        result.update(ok=False, error_code='missing_forecast_date',
                      message='Cannot resolve tomorrow in the forecast local timezone.')
        return result
    if tomorrow:
        forecast.pop('current', None)
    location = result.get('location', {})
    location.pop('alternatives', None)
    result['location_is_approximate'] = bool(location.get('approximate', False))
    result['limitations'] = 'Forecasts are model estimates.'
    if result['location_is_approximate']:
        result['limitations'] += ' Location is approximate.'
    result.pop('resolution_failures', None)
    result.pop('provider_failures', None)
    result['detail_note'] = 'Full tool output retained in diagnostics.'
    return result


def estimated_input_tokens(payload: dict) -> int:
    """Language-aware estimate with 25% headroom, not an exact tokenizer count.

    Count model-visible content rather than UTF-8 bytes or JSON escape sequences.
    ASCII/Cyrillic runs use distinct ratios; unfamiliar scripts use a byte bound.
    """
    def estimate(value):
        if isinstance(value, dict):
            return sum((sum(image_token_reserve(image) for image in v) + 8
                        if k == 'images' and isinstance(v, list) else estimate(k) + estimate(v) + 2)
                       for k, v in value.items())
        if isinstance(value, list):
            return sum(estimate(v) + 2 for v in value)
        text = str(value)
        count = 0.0
        for run in re.findall(r'[a-zA-Z0-9_]+|[\u0400-\u052f]+|\s+|.', text, re.S):
            if run.isspace():
                count += max(1, len(run) / 4)
            elif run.isascii() and re.fullmatch(r'[a-zA-Z0-9_]+', run):
                count += max(1, len(run) / 3)
            elif all('\u0400' <= char <= '\u052f' for char in run):
                count += max(1, len(run) / 1.5)
            else:
                count += len(run.encode('utf-8'))
        return count
    visible = {key: payload[key] for key in ('messages', 'tools') if key in payload}
    return math.ceil(estimate(visible) * 1.25) + 256


def budget_payload(payload: dict, on_compaction=None, on_usage=None, *,
                   preserve_thinking: bool = False) -> dict:
    """Compact evidence before rejecting; preserve users, schemas and tool-call IDs."""
    payload = deepcopy(payload)
    options = payload.setdefault('options', {})
    context = int(options.setdefault('num_ctx', DEFAULT_CONTEXT_TOKENS))
    output = int(options.setdefault('num_predict', 2048))
    if output <= 0:
        raise ValueError('Output allowance must be a positive token count.')
    if context <= output + 256:
        raise ValueError('Context window must exceed output allowance plus prompt overhead.')

    def fits():
        return estimated_input_tokens(payload) + output <= context

    def record(kind, **details):
        if on_compaction:
            on_compaction(kind, details)

    decoded = []
    for message in payload.get('messages', []):
        if message.get('role') == 'tool':
            try:
                data = json.loads(message.get('content', ''))
                if isinstance(data, dict):
                    decoded.append((message, data))
            except (ValueError, TypeError):
                pass
    resolved = {data.get('matched_title') for _, data in decoded
                if data.get('ok') and data.get('requires_selection') is False}
    for message, data in decoded:
        candidates = data.get('candidates')
        if isinstance(candidates, list) and any(
                c.get('title') in resolved for c in candidates if isinstance(c, dict)):
            for candidate in candidates:
                if isinstance(candidate, dict):
                    candidate.pop('snippet', None)
            data['context_note'] = 'Candidate snippets omitted; selected source appears later in the transcript.'
            message['content'] = json.dumps(data, ensure_ascii=False)
            record('resolved_candidates', tool=message.get('tool_name'))
    if fits():
        return payload

    # Drop private reasoning under pressure unless the user explicitly asked
    # to replay it. In preserve mode, keep Ollama's assistant protocol intact
    # and continue compacting tool evidence before reporting a budget error.
    if not preserve_thinking:
        for message in payload.get('messages', []):
            if message.get('thinking'):
                message.pop('thinking')
                record('thinking_removed')
                if fits():
                    return payload

    for limit in (3000, 1500, 750, 350):
        for message, data in decoded:
            changed = False
            for key in ('extract', 'content', 'preview'):
                value = data.get(key)
                if isinstance(value, str) and len(value) > limit:
                    data[key] = value[:limit]
                    data['context_note'] = 'Source text shortened for context; full original remains in diagnostics.'
                    if key == 'extract' and isinstance(data.get('offset'), int):
                        data['next_offset'] = data['offset'] + limit
                        data['has_more'] = True
                    changed = True
            for candidate in (data.get('candidates') or []):
                if isinstance(candidate, dict) and len(str(candidate.get('snippet', ''))) > min(limit, 120):
                    candidate['snippet'] = candidate['snippet'][:min(limit, 120)]
                    changed = True
            if changed:
                message['content'] = json.dumps(data, ensure_ascii=False)
                record('tool_text_shortened', tool=message.get('tool_name'), character_limit=limit)
                if fits():
                    return payload
    if not fits():
        if on_usage:
            on_usage(estimated_input_tokens(payload), output, context)
        raise ValueError(f'Request exceeds the configured context budget after compaction '
                         f'(estimated input {estimated_input_tokens(payload)}, output {output}, '
                         f'context {context}). Increase --context-tokens or reduce the request.')
    return payload


def weather_comparison(results: list[dict]) -> str | None:
    """Render a comparison from verified daily fields without unit conversions."""
    if (len(results) < 2 or any(not r.get('target_date') for r in results)
            or len({r.get('requested_location') for r in results}) != len(results)):
        return None
    dates = sorted({r['target_date'] for r in results})
    lines = ['Forecast comparison: ' + ', '.join(dates) + ' (local dates)', '',
             '| Location | Temperature | Feels like | Max wind / gusts | Max precipitation probability | Conditions |',
             '|---|---|---|---|---|---|']
    rows = []
    for result in results:
        name = str(result.get('requested_location') or result.get('location', {}).get('name', '?'))
        name = name.replace('|', '\\|').replace('\n', ' ')
        forecast = result['forecast']
        daily = forecast.get('daily', [])
        if not result.get('ok') or len(daily) != 1:
            return None
        row = daily[0]
        required = ('temperature_2m_min', 'temperature_2m_max', 'wind_speed_10m_max',
                    'precipitation_probability_max')
        if any(not isinstance(row.get(k), (int, float)) for k in required):
            return None
        units = forecast.get('units', {})
        if not units.get('temperature') or not units.get('wind'):
            return None
        def value(key):
            number = row.get(key)
            return str(number) if isinstance(number, (int, float)) and math.isfinite(number) else 'unavailable'

        apparent = ('unavailable' if row.get('apparent_temperature_min') is None or
                    row.get('apparent_temperature_max') is None else
                    f"{value('apparent_temperature_min')}–{value('apparent_temperature_max')} {units['temperature']}")
        lines.append(f"| {name} | {row['temperature_2m_min']}–"
                     f"{row['temperature_2m_max']} {units['temperature']} | {apparent} | "
                     f"{row['wind_speed_10m_max']} {units['wind']} / {value('wind_gusts_10m_max')} {units['wind']} | "
                     f"{row['precipitation_probability_max']}% | {row.get('condition', 'unknown')} |")
        rows.append((name, row, units))
    # Avoid an arbitrary combined score: state the criteria behind the preference.
    if len({json.dumps(units, sort_keys=True) for _, _, units in rows}) == 1:
        warmer = max(rows, key=lambda item: item[1]['temperature_2m_max'])
        calmer = min(rows, key=lambda item: item[1]['wind_speed_10m_max'])
        drier = min(rows, key=lambda item: item[1]['precipitation_probability_max'])
        if warmer[0] == calmer[0] and all(
                warmer[1]['temperature_2m_max'] > row['temperature_2m_max']
                and warmer[1]['wind_speed_10m_max'] < row['wind_speed_10m_max']
                for name, row, _ in rows if name != warmer[0]):
            lines += ['', f"For warmer weather and lighter wind, I would favor {warmer[0]}. "
                      f"{drier[0]} has the lowest maximum precipitation probability. "
                      'For walking or ordinary outdoor activities, this preference assumes warmth and lighter wind matter most to you; other activities may favor different conditions.']
        else:
            lines += ['', f"Highest daytime maximum: {warmer[0]}; lowest maximum wind: {calmer[0]}; "
                      f"lowest maximum precipitation probability: {drier[0]}. "
                      'The more pleasant choice depends on which conditions you prefer.']
    for name, row, units in rows:
        apparent_low, apparent_high = row.get('apparent_temperature_min'), row.get('apparent_temperature_max')
        gust = row.get('wind_gusts_10m_max')
        evidence = []
        if apparent_low is not None and apparent_high is not None:
            evidence.append(f"feels like {apparent_low}–{apparent_high} {units['temperature']}")
        if gust is not None:
            evidence.append(f"gusts up to {gust} {units['wind']}")
        if evidence:
            lines += ['', f"{name}: " + '; '.join(evidence) + '.']
    lines += ['', 'Forecasts are model estimates.']
    for result in results:
        if result.get('location_is_approximate'):
            lines.append(f"Location for {result.get('requested_location') or 'this forecast'} is approximate.")
    if any(r.get('location', {}).get('resolution_source') == 'OpenStreetMap Nominatim' for r in results):
        lines.append('Location lookup: © OpenStreetMap contributors (https://www.openstreetmap.org/copyright).')
    sources = sorted({r['forecast'].get('source_url', '') for r in results} - {''})
    lines += [f'Source: {source}' for source in sources]
    for result in results:
        forecast = result['forecast']
        if forecast.get('cache_hit'):
            lines.append(f"Cached forecast for {result.get('requested_location')}: retrieved {forecast.get('retrieved_at', 'unknown')}.")
    return '\n'.join(lines)
