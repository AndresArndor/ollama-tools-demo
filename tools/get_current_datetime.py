"""
Тул: текущая дата/время — своя система ИЛИ конкретная таймзона.
Каждый файл-тул в этой папке следует одному контракту:
  - SCHEMA: dict — описание тула для модели (что видит LLM)
  - execute(**kwargs): функция — реальный код, который выполняется локально

Loader.py сам найдёт этот файл, прочитает SCHEMA и подключит execute —
тебе не нужно ничего регистрировать руками в основном скрипте.

Важно: без указания таймзоны раньше тул отдавал "голое" системное время
без контекста, какая это зона — модель иногда путала его с временем в
другом городе, о котором спрашивали, не пересчитывая разницу. Теперь
всегда явно указываем зону в ответе, и даём возможность запросить
время в ЛЮБОЙ IANA-таймзоне напрямую — это надёжнее, чем полагаться
на то, что модель сама правильно посчитает разницу в часах (особенно
с учётом летнего/зимнего времени, которое легко перепутать).
"""

from datetime import datetime
from zoneinfo import ZoneInfo, available_timezones

SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_current_datetime",
        "description": "Returns current date/time and zone. Omit timezone for local time; use an IANA zone for another place (handles DST).",
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "IANA zone, e.g. America/New_York or Asia/Yerevan.",
                }
            },
            "required": [],
        },
    },
}


def _extract_city_part(query: str) -> str:
    """
    Модель иногда придумывает правдоподобный, но несуществующий префикс
    региона (например 'Asia/Larnaca' вместо просто 'Larnaca' — Кипр на
    самом деле в зоне 'Asia/Nicosia'). Берём только последний сегмент
    после '/', чтобы алиасы и fuzzy-поиск матчились по названию города,
    а не по всей (возможно неверной) строке целиком.
    """
    return query.split("/")[-1].strip()


def _find_close_timezone(query: str) -> str | None:
    """
    Если точное имя зоны не сработало — ищем частичное совпадение
    по подстроке среди всех известных IANA-зон (например 'zurich' найдёт
    'Europe/Zurich' даже без указания континента). Возвращает найденное
    имя, если совпадение ровно одно — при неоднозначности лучше вернуть
    None и явно спросить, чем гадать какое из нескольких имел в виду.
    """
    city = _extract_city_part(query).lower()
    matches = [tz for tz in available_timezones() if city in tz.lower()]
    if len(matches) == 1:
        return matches[0]
    return None


# Явные алиасы для городов, чьё IANA-имя не содержит сам город
# (например у Кипра вся страна живёт под одной зоной Asia/Nicosia,
# так что подстрочный поиск "larnaca" ничего не найдёт).
# Ключи — только имя города в нижнем регистре, без региона/префикса.
_CITY_ALIASES = {
    "larnaca": "Asia/Nicosia",
    "limassol": "Asia/Nicosia",
    "paphos": "Asia/Nicosia",
}


def execute(timezone: str = "") -> dict:
    if timezone:
        try:
            tz = ZoneInfo(timezone)
            resolved_name = timezone
        except Exception:
            # точное имя не сработало — пробуем алиас, потом подстрочный поиск,
            # и только если ничего не нашли — честная ошибка без угадывания
            alias = _CITY_ALIASES.get(_extract_city_part(timezone).lower())
            close_match = alias or _find_close_timezone(timezone)

            if close_match is None:
                return {
                    "error": f"Неизвестная таймзона '{timezone}'. "
                    "Используй формат IANA, например 'America/New_York'.",
                }

            tz = ZoneInfo(close_match)
            resolved_name = close_match

        now = datetime.now(tz)
        tz_label = resolved_name
    else:
        now = datetime.now().astimezone()  # локальная зона системы, с offset
        tz_label = str(now.tzinfo)

    return {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": now.strftime("%A"),
        "timezone": tz_label,
        "utc_offset": now.strftime("%z"),  # например +0400 — явный офсет от UTC
    }
