"""Stateless Wikipedia lookup with explicit entity selection and pagination."""

import html
import re
from functools import lru_cache
from urllib.parse import quote

import requests

CHUNK_SIZE = 6000
MAX_OFFSET = 2_000_000
SEARCH_LIMIT = 8
_TIME_QUALIFIERS = {
    "сейчас", "нынешний", "нынешняя", "нынешнее", "текущий", "текущая", "текущее",
    "действующий", "действующая", "действующее", "сегодня", "current", "currently",
    "present", "today", "latest", "incumbent",
}
USER_AGENT = "OllamaToolDemo/2.0 (local educational tool)"
_LANG_RE = re.compile(r"^[a-z][a-z0-9-]{1,11}$")
_TAG_RE = re.compile(r"<[^>]+>")
_INTENT_WORDS_RE = re.compile(
    r"\b(дата|год|основан\w*|истори\w*|найти|найди|поиск|поищи|расскажи|про|"
    r"when|founded|foundation|history|find|search|about)\b",
    re.IGNORECASE,
)

SCHEMA = {
    "type": "function",
    "function": {
        "name": "wikipedia_search",
        "description": (
            "Searches Wikipedia without silently changing entity identity. First call with query. "
            "If requires_selection is true, call again with selected_title copied exactly from a "
            "candidate. Use full_text and explicit offset only when the summary is insufficient. "
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "lang": {"type": "string", "default": "ru"},
                "selected_title": {"type": "string"},
                "full_text": {"type": "boolean", "default": False},
                "offset": {"type": "integer", "default": 0},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def _normalize(value: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", value.casefold()).split())


def _entity_query(query: str) -> str:
    """Remove common intent words that hurt MediaWiki entity ranking."""
    cleaned = " ".join(_INTENT_WORDS_RE.sub(" ", query).split(" ,"))
    cleaned = " ".join(cleaned.split())
    return cleaned.strip(" ,") or query


def _request_json(url: str, *, params: dict | None = None, timeout: int = 10) -> dict:
    response = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Wikipedia returned a non-object JSON response")
    return data


def _search(query: str, lang: str) -> list[dict]:
    data = _request_json(f"https://{lang}.wikipedia.org/w/api.php", params={
        "action": "query", "list": "search", "srsearch": query,
        "format": "json", "srlimit": SEARCH_LIMIT,
    })
    candidates = []
    for item in data.get("query", {}).get("search", []):
        title = str(item.get("title", ""))
        snippet = html.unescape(_TAG_RE.sub("", str(item.get("snippet", ""))))
        candidates.append({
            "title": title, "snippet": snippet, "page_id": item.get("pageid"),
            "url": f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
            "exact_title_match": _normalize(title) == _normalize(query),
        })
    return candidates


def _summary(title: str, lang: str) -> dict:
    data = _request_json(
        f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(title.replace(' ', '_'))}"
    )
    return {
        "ok": True, "source": "Wikipedia", "matched_title": data.get("title", title),
        "extract": data.get("extract") or "", "content_kind": "summary",
        "url": data.get("content_urls", {}).get("desktop", {}).get("page"),
    }


def execute_selected(title: str, lang: str = "ru", original_query: str = "") -> dict:
    """Fetch the exact article a user selected, without searching again."""
    title = title.strip()
    if not title:
        return {"ok": False, "error_code": "empty_title"}
    if len(title) > 300:
        return {"ok": False, "error_code": "title_too_long"}
    if not _LANG_RE.fullmatch(lang):
        return {"ok": False, "error_code": "invalid_language"}
    try:
        result = _summary(title, lang)
        result.update({"original_query": original_query or title, "requires_selection": False})
        return result
    except requests.Timeout:
        return {"ok": False, "error_code": "timeout", "error": "Wikipedia timed out"}
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        return {"ok": False, "error_code": "not_found" if status == 404 else "network_error",
                "message": "The selected Wikipedia article could not be loaded."}
    except requests.RequestException:
        return {"ok": False, "error_code": "network_error",
                "message": "Wikipedia could not be reached."}
    except (ValueError, KeyError):
        return {"ok": False, "error_code": "invalid_response",
                "message": "Wikipedia returned an invalid article response."}


@lru_cache(maxsize=8)
def _article(title: str, lang: str) -> str:
    data = _request_json(f"https://{lang}.wikipedia.org/w/api.php", params={
        "action": "query", "prop": "extracts", "explaintext": True,
        "titles": title, "format": "json",
    }, timeout=15)
    pages = data.get("query", {}).get("pages", {})
    page = next(iter(pages.values()), {})
    return str(page.get("extract") or "")


def _full_text(title: str, lang: str, offset: int) -> dict:
    text = _article(title, lang)
    if not text:
        return {"ok": False, "error_code": "empty_article", "matched_title": title}
    if offset >= len(text):
        return {
            "ok": False, "error_code": "end_of_article", "matched_title": title,
            "total_chars": len(text), "offset": offset,
        }
    end = min(offset + CHUNK_SIZE, len(text))
    if end < len(text):
        boundary = text.rfind("\n\n", offset + CHUNK_SIZE // 2, end)
        if boundary > offset:
            end = boundary
    return {
        "ok": True, "source": "Wikipedia", "matched_title": title,
        "extract": text[offset:end], "content_kind": "article_chunk",
        "offset": offset, "next_offset": end if end < len(text) else None,
        "has_more": end < len(text), "total_chars": len(text),
        "url": f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
    }


def _focused_text(title: str, lang: str, query: str) -> dict | None:
    """Return matching paragraphs from anywhere in an article for topical queries."""
    title_words = set(_normalize(title).split())
    query_words = [word for word in _normalize(_entity_query(query)).split()
                   if len(word) >= 4 and word not in title_words]
    if not query_words:
        return None
    def stem(word: str) -> str:
        for ending in ("ами", "ями", "ах", "ях", "ов", "ев", "ы", "и", "а", "я"):
            if word.endswith(ending) and len(word) - len(ending) >= 4:
                return word[:-len(ending)]
        return word[:-1] if word.endswith("s") and len(word) > 4 else word

    patterns = [re.compile(rf"\b{re.escape(stem(word))}\w*", re.IGNORECASE)
                for word in query_words]
    article = _article(title, lang)
    paragraphs = [part.strip() for part in article.split("\n\n") if part.strip()]
    matches = [part for part in paragraphs if any(pattern.search(part) for pattern in patterns)]
    if not matches:
        return None
    extract = "\n\n".join(matches[:8])[:CHUNK_SIZE]
    return {
        "ok": True, "source": "Wikipedia", "matched_title": title,
        "extract": extract, "content_kind": "focused_article_passages",
        "focus_terms": query_words, "matches_found": len(matches),
        "offset": 0, "next_offset": None, "has_more": len(matches) > 8,
        "total_chars": len(article),
        "url": f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
    }


def execute(query: str = "", lang: str = "ru", selected_title: str = "",
            full_text: bool = False, offset: int = 0) -> dict:
    query = query.strip()
    if not query:
        return {"ok": False, "error_code": "empty_query", "error": "query is required"}
    if len(query) > 300:
        return {"ok": False, "error_code": "query_too_long"}
    if not _LANG_RE.fullmatch(lang):
        return {"ok": False, "error_code": "invalid_language"}
    if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset <= MAX_OFFSET:
        return {"ok": False, "error_code": "invalid_offset"}
    try:
        search_query = _entity_query(query)
        candidates = _search(search_query, lang)
        if not candidates:
            return {"ok": False, "error_code": "not_found", "original_query": query}
        titles = {item["title"]: item for item in candidates}
        if selected_title:
            if selected_title not in titles:
                return {
                    "ok": False, "error_code": "invalid_selection", "original_query": query,
                    "message": "selected_title must exactly match one of the returned candidates",
                    "candidates": candidates,
                }
            chosen = selected_title
        else:
            exact = [item["title"] for item in candidates if item["exact_title_match"]]
            normalized_query = _normalize(search_query)
            qualified = []
            for item in candidates:
                title = _normalize(item["title"])
                if not title or not normalized_query.startswith(title + " "):
                    continue
                suffix = normalized_query[len(title):].split()
                if (suffix and not any(word in _TIME_QUALIFIERS or word.isdigit()
                                       for word in suffix)):
                    qualified.append(item["title"])
            if len(exact) == 1:
                chosen = exact[0]
            elif len(qualified) == 1:
                chosen = qualified[0]
            else:
                return {
                    "ok": True, "original_query": query, "requires_selection": True,
                    "candidates": candidates,
                    "message": "Entity identity is uncertain; select a candidate or ask the user.",
                }
        if full_text:
            result = (_focused_text(chosen, lang, query) if offset == 0 else None)
            result = result or _full_text(chosen, lang, offset)
        else:
            result = _summary(chosen, lang)
        result.update({"original_query": query, "requires_selection": False})
        return result
    except requests.Timeout:
        return {"ok": False, "error_code": "timeout", "error": "Wikipedia timed out"}
    except requests.RequestException as exc:
        return {"ok": False, "error_code": "network_error", "error": str(exc)[:300]}
    except (ValueError, KeyError) as exc:
        return {"ok": False, "error_code": "invalid_response", "error": str(exc)[:300]}
