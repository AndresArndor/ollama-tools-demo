"""Worldwide current weather and forecast with independent provider fallback."""

from __future__ import annotations

import os
import re
import json
import time
import threading
from copy import deepcopy
from collections import defaultdict
from contextvars import ContextVar
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Any

import requests
from urllib3.util import Timeout

USER_AGENT = os.getenv(
    "OLLAMA_WEATHER_USER_AGENT",
    "ollama-tools-demo/1.0 (local personal assistant; contact: local-user)",
)
TIMEOUT = 12
TELEGRAM_PROVIDER_BUDGET = 6
_PROVIDER_DEADLINE = ContextVar('weather_provider_deadline', default=None)
MAX_DAYS = 10
LOCATION_FILE = Path(os.getenv(
    "OLLAMA_WEATHER_LOCATION_FILE", Path(__file__).parent.parent / "weather_location.json"
))

_CACHE_LOCK = threading.Lock()
_GEOCODE_CACHE = {}
_FORECAST_CACHE = {}
_NOMINATIM_LOCK = threading.Lock()
_LAST_NOMINATIM_REQUEST = 0.0
NOMINATIM_URL = os.getenv("OLLAMA_NOMINATIM_URL", "https://nominatim.openstreetmap.org/search")


def _cache_get(cache, key, ttl):
    with _CACHE_LOCK:
        entry = cache.get(key)
        if entry and time.monotonic() - entry[0] < ttl:
            return deepcopy(entry[1])
        cache.pop(key, None)
    return None


def _cache_put(cache, key, value):
    with _CACHE_LOCK:
        if len(cache) >= 128:
            cache.pop(next(iter(cache)))
        cache[key] = (time.monotonic(), deepcopy(value))


FORECAST_DETAIL = {
    "type": "string",
    "enum": ["daily", "hourly"],
    "default": "daily",
    "description": "Use hourly for conditions at specific times or changes during a day. "
                   "Use daily for current conditions and a per-day outlook.",
}


SCHEMA = {
    "type": "function",
    "function": {
        "name": "weather_forecast",
        "description": (
            "Get current weather and an hourly/daily forecast worldwide. Give a place name or "
            "coordinates when known. If omitted, use the configured local location first, then approximate from the network."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City, address, or place name"},
                "latitude": {"type": "number", "description": "WGS84 latitude"},
                "longitude": {"type": "number", "description": "WGS84 longitude"},
                "days": {"type": "integer", "description": "Forecast days including today, 1-10. Tomorrow requires at least 2."},
                "units": {"type": "string", "description": "metric or imperial"},
                "detail": FORECAST_DETAIL,
            },
            "additionalProperties": False,
        },
    },
}

_CODES = {
    0: "clear", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "rime fog", 51: "light drizzle", 53: "drizzle",
    55: "heavy drizzle", 56: "light freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "light freezing rain",
    67: "freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow",
    77: "snow grains", 80: "light rain showers", 81: "rain showers",
    82: "violent rain showers", 85: "light snow showers", 86: "snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "severe hail thunderstorm",
}


def _get_json(url: str, params: dict | None = None) -> dict:
    options = {'timeout': TIMEOUT}
    deadline = _PROVIDER_DEADLINE.get()
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise requests.Timeout('Weather lookup deadline reached.')
        options = {'timeout': Timeout(total=remaining, connect=min(2, remaining)), 'allow_redirects': False}
    response = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, **options)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("provider returned non-object JSON")
    return data


def _coordinate(value: Any, low: float, high: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not low <= value <= high:
        raise ValueError(f"{name} is outside its valid range")
    return round(value, 5)


def _open_meteo_geocode(query: str, country_code: str | None = None) -> dict:
    params = {"name": query, "count": 5, "language": "en", "format": "json"}
    if country_code:
        params["countryCode"] = country_code.upper()
    data = _get_json("https://geocoding-api.open-meteo.com/v1/search", params)
    results = data.get("results") or []
    if not results:
        raise LookupError("location not found by Open-Meteo")
    item = results[0]
    return {
        "name": item.get("name"), "admin1": item.get("admin1"),
        "country": item.get("country"), "country_code": item.get("country_code"),
        "latitude": float(item["latitude"]), "longitude": float(item["longitude"]),
        "elevation_m": item.get("elevation"), "timezone": item.get("timezone"),
        "resolution_source": "Open-Meteo Geocoding",
        "country_bias": country_code.upper() if country_code else None,
        "alternatives": [{"name": x.get("name"), "admin1": x.get("admin1"),
                           "country": x.get("country"), "country_code": x.get("country_code"),
                           "latitude": x.get("latitude"),
                           "longitude": x.get("longitude")} for x in results[1:4]],
    }


def _nominatim_geocode(query: str, country_code: str | None = None) -> dict:
    params = {"q": query, "format": "jsonv2", "limit": 6, "addressdetails": 1}
    if country_code:
        params["countrycodes"] = country_code.casefold()
    global _LAST_NOMINATIM_REQUEST
    # The public fallback permits at most one request per second, application-wide.
    with _NOMINATIM_LOCK:
        delay = 1.0 - (time.monotonic() - _LAST_NOMINATIM_REQUEST)
        if delay > 0:
            time.sleep(delay)
        _LAST_NOMINATIM_REQUEST = time.monotonic()
        response = requests.get(NOMINATIM_URL, params=params,
                                headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    response.raise_for_status()
    results = response.json()
    if not isinstance(results, list) or not results:
        raise LookupError("location not found by Nominatim")

    def rank(item: dict) -> tuple[float, float]:
        category = str(item.get("category") or "")
        kind = str(item.get("type") or "")
        suitability = 0.0
        if category in {"place", "boundary"}:
            suitability += 3
        if kind in {"city", "town", "village", "administrative"}:
            suitability += 2
        if category in {"water", "landuse"} or kind in {"lake", "reservoir"}:
            suitability -= 4
        return suitability, float(item.get("importance") or 0)

    results = sorted(results, key=rank, reverse=True)
    item = results[0]
    address = item.get("address") or {}
    return {
        "name": item.get("name") or item.get("display_name"),
        "admin1": address.get("state"), "country": address.get("country"),
        "country_code": str(address.get("country_code") or "").upper(),
        "latitude": float(item["lat"]), "longitude": float(item["lon"]),
        "place_type": item.get("type"), "resolution_source": "OpenStreetMap Nominatim",
        "country_bias": country_code.upper() if country_code else None,
        "alternatives": [{"name": x.get("display_name"), "type": x.get("type"),
                           "latitude": x.get("lat"), "longitude": x.get("lon")}
                          for x in results[1:4]],
    }


def _network_location() -> dict:
    errors = []
    providers = [
        ("ipwho.is", "https://ipwho.is/", lambda d: d.get("success", True),
         lambda d: (d.get("latitude"), d.get("longitude"), d.get("city"),
                    d.get("region"), d.get("country"), d.get("timezone", {}).get("id"))),
        ("ipapi.co", "https://ipapi.co/json/", lambda d: not d.get("error"),
         lambda d: (d.get("latitude"), d.get("longitude"), d.get("city"),
                    d.get("region"), d.get("country_name"), d.get("timezone"))),
    ]
    for name, url, valid, extract in providers:
        try:
            data = _get_json(url)
            if not valid(data):
                raise ValueError(str(data.get("reason") or data.get("error") or "lookup failed"))
            lat, lon, city, region, country, timezone = extract(data)
            return {
                "name": city or region or country or "network location", "admin1": region,
                "country": country, "latitude": float(lat), "longitude": float(lon),
                "timezone": timezone, "resolution_source": name,
                "approximate": True,
                "accuracy_note": "IP geolocation is approximate and may identify an ISP or nearby city.",
            }
        except (requests.RequestException, ValueError, TypeError) as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError("; ".join(errors))


def _configured_location() -> dict | None:
    """Return an explicit local default before attempting approximate IP lookup."""
    configured_name = os.getenv("OLLAMA_WEATHER_DEFAULT_LOCATION", "").strip()
    if configured_name:
        place = _open_meteo_geocode(configured_name)
        place["resolution_source"] = "OLLAMA_WEATHER_DEFAULT_LOCATION"
        place["approximate"] = False
        return place
    if not LOCATION_FILE.exists():
        return None
    data = json.loads(LOCATION_FILE.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("weather location file must contain an object")
    place = {
        "name": str(data.get("name") or "configured location"),
        "admin1": data.get("admin1"), "country": data.get("country"),
        "country_code": str(data.get("country_code") or "").upper() or None,
        "latitude": _coordinate(data.get("latitude"), -90, 90, "latitude"),
        "longitude": _coordinate(data.get("longitude"), -180, 180, "longitude"),
        "timezone": data.get("timezone"), "resolution_source": "local weather configuration",
        "approximate": False,
    }
    return place


_CYRILLIC_TO_LATIN = str.maketrans(dict(zip(
    'абвгдежзийклмнопрстуфхцчшщъыьэюяё',
    ('a', 'b', 'v', 'g', 'd', 'e', 'zh', 'z', 'i', 'y', 'k', 'l', 'm', 'n',
     'o', 'p', 'r', 's', 't', 'u', 'f', 'kh', 'ts', 'ch', 'sh', 'shch', '',
     'y', '', 'e', 'yu', 'ya', 'yo'),
)))


def _inflected_location_fallback(location, country_bias):
    """Resolve a Cyrillic locality after the literal query misses."""
    if not re.fullmatch(r'[а-яё][а-яё -]*', location, re.I):
        return None
    query = location.casefold()
    candidates = [query]
    if re.search(r'[аеуяюыи]$', query) and len(query) >= 5:
        candidates.append(query[:-1])
    for candidate in candidates:
        latin = candidate.translate(_CYRILLIC_TO_LATIN)
        if candidate.startswith('е'):
            latin = 'y' + latin
        try:
            place = _open_meteo_geocode(latin, country_bias)
        except (requests.RequestException, ValueError, LookupError):
            continue
        if str(place.get('name') or '').casefold() == latin:
            return place
    return None


def _resolve(location: str, latitude: Any, longitude: Any, *, explicit_location=False) -> tuple[dict, list[str]]:
    failures = []
    supplied_lat = latitude is not None
    supplied_lon = longitude is not None
    if supplied_lat != supplied_lon:
        raise ValueError("latitude and longitude must be supplied together")
    if supplied_lat:
        return ({"name": location or "specified coordinates",
                 "latitude": _coordinate(latitude, -90, 90, "latitude"),
                 "longitude": _coordinate(longitude, -180, 180, "longitude"),
                 "resolution_source": "user coordinates", "approximate": False}, failures)
    if location:
        if len(location) > 200:
            raise ValueError("location is too long")
        if location.endswith(')') and ' (' in location:
            name, qualifier = location[:-1].rsplit(' (', 1)
            location = f'{name}, {qualifier}'
        configured = None if explicit_location else _configured_location()
        country_bias = str((configured or {}).get("country_code") or "").upper() or None
        if ',' in location:
            country_bias = None
        cache_key = (location.casefold(), country_bias)
        cached = _cache_get(_GEOCODE_CACHE, cache_key, 86400)
        if cached is not None:
            cached['geocode_cache_hit'] = True
            return cached, failures
        attempts = []
        if country_bias:
            attempts.extend(((_open_meteo_geocode, country_bias),
                             (_nominatim_geocode, country_bias)))
        attempts.append((_open_meteo_geocode, None))
        if not explicit_location:
            attempts.append((_nominatim_geocode, None))
        for resolver, bias in attempts:
            try:
                place = resolver(location, bias)
                _cache_put(_GEOCODE_CACHE, cache_key, place)
                place['geocode_cache_hit'] = False
                return place, failures
            except (requests.RequestException, ValueError, LookupError) as exc:
                resolver_name = getattr(resolver, "__name__", resolver.__class__.__name__)
                label = f"{resolver_name}[{bias or 'global'}]"
                failures.append(f"{label}: {exc}")
        place = _inflected_location_fallback(location, country_bias)
        if place is not None:
            _cache_put(_GEOCODE_CACHE, cache_key, place)
            place['geocode_cache_hit'] = False
            return place, failures
        raise LookupError("unable to resolve location")
    if explicit_location:
        raise ValueError('Provide a city or coordinates for the weather lookup.')
    configured = _configured_location()
    return (configured if configured is not None else _network_location()), failures


def _series(data: dict, fields: list[str], limit: int = 240, max_points: int = 48) -> list[dict]:
    times = data.get("time") or []
    count = min(len(times), limit)
    step = max(1, (count + max_points - 1) // max_points)
    return [{"time": times[index],
             **{field: (data.get(field) or [None] * len(times))[index] for field in fields}}
            for index in range(0, count, step)]


def _open_meteo_forecast(place: dict, days: int, units: str) -> dict:
    imperial = units == "imperial"
    current_fields = ["temperature_2m", "apparent_temperature", "relative_humidity_2m",
                      "precipitation", "weather_code", "cloud_cover", "pressure_msl",
                      "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m"]
    hourly_fields = ["temperature_2m", "apparent_temperature", "precipitation_probability",
                     "precipitation", "weather_code", "cloud_cover", "visibility",
                     "wind_speed_10m", "wind_gusts_10m"]
    daily_fields = ["weather_code", "temperature_2m_max", "temperature_2m_min",
                    "apparent_temperature_max", "apparent_temperature_min", "sunrise", "sunset",
                    "precipitation_sum", "precipitation_probability_max", "wind_speed_10m_max",
                    "wind_gusts_10m_max", "uv_index_max"]
    params = {
        "latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto",
        "forecast_days": days, "current": ",".join(current_fields),
        "hourly": ",".join(hourly_fields), "daily": ",".join(daily_fields),
        "temperature_unit": "fahrenheit" if imperial else "celsius",
        "wind_speed_unit": "mph" if imperial else "kmh",
        "precipitation_unit": "inch" if imperial else "mm",
    }
    data = _get_json("https://api.open-meteo.com/v1/forecast", params)
    current = dict(data.get("current") or {})
    if "weather_code" in current:
        current["condition"] = _CODES.get(current["weather_code"], "unknown")
    max_hourly_points = 24
    hourly = _series(data.get("hourly") or {}, hourly_fields, 24 * days, max_hourly_points)
    daily = _series(data.get("daily") or {}, daily_fields, MAX_DAYS)
    for item in hourly + daily:
        if item.get("weather_code") is not None:
            item["condition"] = _CODES.get(item["weather_code"], "unknown")
    return {
        "provider": "Open-Meteo", "source_url": "https://open-meteo.com/en/docs",
        "timezone": data.get("timezone"), "timezone_abbreviation": data.get("timezone_abbreviation"),
        "elevation_m": data.get("elevation"), "units": {
            "temperature": "°F" if imperial else "°C", "wind": "mph" if imperial else "km/h",
            "precipitation": "inch" if imperial else "mm", "visibility": "m",
        }, "current": current, "hourly": hourly, "daily": daily,
        "hourly_sampling_note": "Hourly points may be evenly sampled for longer forecasts.",
    }


def _met_forecast(place: dict, days: int, units: str) -> dict:
    data = _get_json("https://api.met.no/weatherapi/locationforecast/2.0/compact", {
        "lat": round(place["latitude"], 4), "lon": round(place["longitude"], 4),
    })
    timeseries = (data.get("properties") or {}).get("timeseries") or []
    cutoff = 24 * days
    hourly = []
    daily_groups: dict[str, list[dict]] = defaultdict(list)
    max_hourly_points = 24
    step = max(1, (min(len(timeseries), cutoff) + max_hourly_points - 1) // max_hourly_points)
    for index, point in enumerate(timeseries[:cutoff]):
        instant = point.get("data", {}).get("instant", {}).get("details", {})
        next_hour = point.get("data", {}).get("next_1_hours", {})
        summary = next_hour.get("summary", {}).get("symbol_code")
        precipitation = next_hour.get("details", {}).get("precipitation_amount")
        item = {"time": point.get("time"), "temperature_2m": instant.get("air_temperature"),
                "relative_humidity_2m": instant.get("relative_humidity"),
                "pressure_msl": instant.get("air_pressure_at_sea_level"),
                "cloud_cover": instant.get("cloud_area_fraction"),
                "wind_speed_10m": instant.get("wind_speed"),
                "wind_direction_10m": instant.get("wind_from_direction"),
                "wind_gusts_10m": instant.get("wind_speed_of_gust"),
                "precipitation": precipitation, "condition": summary}
        daily_groups[str(point.get("time", ""))[:10]].append(item)
        if index % step == 0:
            hourly.append(item)
    daily = []
    for date, values in list(daily_groups.items())[:days]:
        temperatures = [x["temperature_2m"] for x in values if x["temperature_2m"] is not None]
        precipitation = [x["precipitation"] for x in values if x["precipitation"] is not None]
        daily.append({"time": date, "temperature_2m_max": max(temperatures, default=None),
                      "temperature_2m_min": min(temperatures, default=None),
                      "precipitation_sum": round(sum(precipitation), 2),
                      "condition": next((x["condition"] for x in values if x["condition"]), None)})
    if units == "imperial":
        for item in hourly + daily:
            for key in ("temperature_2m", "temperature_2m_max", "temperature_2m_min"):
                if item.get(key) is not None:
                    item[key] = round(item[key] * 9 / 5 + 32, 1)
            for key in ("wind_speed_10m", "wind_gusts_10m"):
                if item.get(key) is not None:
                    item[key] = round(item[key] * 2.23694, 1)
            if item.get("precipitation") is not None:
                item["precipitation"] = round(item["precipitation"] / 25.4, 3)
            if item.get("precipitation_sum") is not None:
                item["precipitation_sum"] = round(item["precipitation_sum"] / 25.4, 3)
    return {"provider": "MET Norway Locationforecast", "source_url":
            "https://api.met.no/weatherapi/locationforecast/2.0/documentation",
            "timezone": "UTC", "units": {"temperature": "°F" if units == "imperial" else "°C",
            "wind": "mph" if units == "imperial" else "m/s",
            "precipitation": "inch" if units == "imperial" else "mm"},
            "current": hourly[0] if hourly else {}, "hourly": hourly, "daily": daily,
            "hourly_sampling_note": "Hourly points may be evenly sampled for longer forecasts."}


def execute(location: str = "", latitude: float | None = None,
            longitude: float | None = None, days: int = 3, units: str = "metric",
            *, explicit_location=False, detail="daily") -> dict:
    location = str(location or "").strip()
    if detail not in FORECAST_DETAIL["enum"]:
        return {"ok": False, "error_code": "invalid_detail", "message": "Use daily or hourly detail."}
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= MAX_DAYS:
        return {"ok": False, "error_code": "invalid_days", "message": "days must be 1-10"}
    if units not in {"metric", "imperial"}:
        return {"ok": False, "error_code": "invalid_units", "message": "use metric or imperial"}
    resolve_started = time.monotonic()
    try:
        place, resolution_failures = _resolve(location, latitude, longitude, explicit_location=explicit_location)
    except (ValueError, LookupError, RuntimeError, requests.RequestException) as exc:
        return {"ok": False, "error_code": "location_unavailable", "error": str(exc)[:500]}
    geocoding_seconds = time.monotonic() - resolve_started
    forecast_started = time.monotonic()
    provider_failures = []
    for provider_name, provider in (("Open-Meteo", _open_meteo_forecast),
                                    ("MET Norway", _met_forecast)):
        try:
            cache_key = (provider_name, place['latitude'], place['longitude'], days, units)
            forecast = _cache_get(_FORECAST_CACHE, cache_key, 300)
            if forecast is not None and forecast.get('timezone'):
                local_date = datetime.now(ZoneInfo(forecast['timezone'])).date().isoformat()
                forecast_date = (forecast.get('current') or {}).get('time', '')[:10]
                if forecast_date and forecast_date != local_date:
                    forecast = None
            cache_hit = forecast is not None
            if forecast is None:
                forecast = provider(place, days, units)
                forecast['retrieved_at'] = datetime.now().astimezone().isoformat(timespec="seconds")
                _cache_put(_FORECAST_CACHE, cache_key, forecast)
            forecast['cache_hit'] = cache_hit
            result = {"ok": True, "location": place, "requested_location": location or None,
                      "forecast": forecast, "resolution_failures": resolution_failures,
                      "provider_failures": provider_failures,
                      "timings": {"geocoding_seconds": round(geocoding_seconds, 3),
                                  "forecast_fetch_seconds": round(time.monotonic() - forecast_started, 3)},
                      "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                      "limitations": "Forecasts are model estimates; IP-derived locations are approximate."}
            compacted = False
            while len(json.dumps(result, ensure_ascii=False, default=str)) > 13_000:
                hourly = result["forecast"].get("hourly") or []
                if len(hourly) <= 8:
                    result["location"].pop("alternatives", None)
                    break
                result["forecast"]["hourly"] = hourly[::2]
                compacted = True
            if compacted:
                result["forecast"]["output_compaction_note"] = (
                    "Hourly points were evenly reduced to fit the tool context; daily data is complete."
                )
            return result
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            provider_failures.append(f"{provider_name}: {exc}")
    return {"ok": False, "error_code": "forecast_unavailable", "location": place,
            "provider_failures": provider_failures}


def execute_for_telegram(location="", latitude=None, longitude=None, days=3, units="metric", detail="daily"):
    if not location.strip() and latitude is None and longitude is None:
        return {"ok": False, "error_code": "location_required",
                "message": "Which city should I check? You can also provide latitude and longitude."}
    deadline = _PROVIDER_DEADLINE.set(time.monotonic() + TELEGRAM_PROVIDER_BUDGET)
    try:
        result = execute(location, latitude, longitude, days, units, explicit_location=True, detail=detail)
    finally:
        _PROVIDER_DEADLINE.reset(deadline)
    if not result.get('ok'):
        return {"ok": False, "error_code": result['error_code'],
                "message": "Live weather is unavailable for that location. Check the city name or try again."}
    forecast = result['forecast']
    if not any(forecast.get(key) for key in ('current', 'daily', 'hourly')):
        return {"ok": False, "error_code": "forecast_unavailable",
                "message": "Live weather is unavailable for that location. Try again later."}
    place = {key: result['location'].get(key) for key in ('name', 'admin1', 'country')}
    report = {key: forecast.get(key) for key in ('provider', 'timezone', 'units', 'current', 'daily')}
    if detail == 'hourly':
        report['hourly'] = forecast.get('hourly', [])[:8]
        report['hourly_sampling_note'] = "Only the first eight available forecast samples are included."
    return {"ok": True, "location": place, "forecast": report}
