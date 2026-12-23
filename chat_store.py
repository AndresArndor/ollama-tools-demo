"""Persistent, bounded chat sessions for the Ollama CLI."""

import json
import hashlib
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from image_inputs import message_context_size

CHAT_DIR = Path(os.getenv("OLLAMA_CHAT_DIR", Path(__file__).parent / "chats"))
MAX_CHAT_CONTEXT_TURNS = 20
MAX_CHAT_CONTEXT_CHARS = 30_000
KEEP_RECENT_TURNS = 4
COMPACTION_TRIGGER_CHARS = 20_000
_VALID_CHAT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


def new_chat_id() -> str:
    return datetime.now().astimezone().strftime("chat-%Y%m%d-%H%M%S")


def validate_chat_id(chat_id: str) -> str:
    if not _VALID_CHAT_ID.fullmatch(chat_id):
        raise ValueError("chat name must use 1-80 letters, numbers, dots, underscores, or hyphens")
    return chat_id


def chat_path(chat_id: str) -> Path:
    return CHAT_DIR / f"{validate_chat_id(chat_id)}.json"


def load_chat(chat_id: str, model: str) -> dict[str, Any]:
    path = chat_path(chat_id)
    if not path.exists():
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        return {
            "schema_version": 1, "id": chat_id, "created_at": now,
            "updated_at": now, "model": model, "turns": [],
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to read chat {chat_id!r}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("turns"), list):
        raise RuntimeError(f"Chat {chat_id!r} has an invalid format")
    return data


def save_chat(chat: dict[str, Any]) -> None:
    CHAT_DIR.mkdir(parents=True, exist_ok=True)
    path = chat_path(str(chat["id"]))
    chat["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(chat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    except OSError as exc:
        raise RuntimeError(f"Unable to save chat {chat['id']!r}: {exc}") from exc


def delete_chat(chat_id: str) -> bool:
    """Delete one validated chat file; return False when it does not exist."""
    path = chat_path(chat_id)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise RuntimeError(f"Unable to delete chat {chat_id!r}: {exc}") from exc


def append_turn(chat: dict[str, Any], turn: dict[str, Any]) -> None:
    chat["turns"].append(turn)
    chat["stats"] = {
        "turns": len(chat["turns"]),
        "elapsed_seconds": round(sum(float(item.get("elapsed_seconds") or 0)
                                     for item in chat["turns"]), 3),
        "prompt_tokens": sum(int(item.get("prompt_tokens") or 0) for item in chat["turns"]),
        "generated_tokens": sum(int(item.get("generated_tokens") or 0)
                                for item in chat["turns"]),
        "total_tokens": sum(int(item.get("total_tokens") or 0) for item in chat["turns"]),
    }
    save_chat(chat)


def _context_copy(messages: list[dict], *, include_thinking: bool = False) -> list[dict]:
    """Copy Ollama protocol fields, optionally retaining returned reasoning."""
    copied = []
    for message in messages:
        item = {key: value for key, value in message.items()
                if include_thinking or key != "thinking"}
        copied.append(item)
    return copied


def _compact_tool_results(messages: list[dict], *, include_thinking: bool = False) -> list[dict]:
    """Keep provenance and a text preview when one turn exceeds the prompt budget."""
    compacted = _context_copy(messages, include_thinking=include_thinking)
    for message in compacted:
        if message.get("role") != "tool" or len(str(message.get("content", ""))) <= 4_000:
            continue
        content = str(message["content"])
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            result = {"preview": content[:3_000]}
        if isinstance(result, dict):
            large_fields = {}
            for key in ("extract", "content"):
                if key in result and isinstance(result[key], str):
                    large_fields[f"{key}_preview"] = result.pop(key)[:3_000]
            result.update(large_fields)
            result["history_note"] = "Large stored result compacted for prompt context; full result remains in chat file."
        message["content"] = json.dumps(result, ensure_ascii=False, default=str)
    return compacted


def context_messages(chat: dict[str, Any], *, raw_mode: bool = False,
                     include_thinking: bool = False, model: str | None = None) -> tuple[list[dict], int]:
    """Select newest whole turns within the context budget."""
    selected: list[list[dict]] = []
    summary_messages: list[dict] = []
    if not raw_mode and chat.get("instructions"):
        summary_messages.append({"role": "system", "content": "User instructions for this chat:\n" + chat["instructions"]})
    used = message_context_size(summary_messages)
    summary = chat.get("summary") if not raw_mode and isinstance(chat.get("summary"), dict) else None
    through_turn = int(summary.get("through_turn", -1)) if summary else -1
    if summary:
        memory = {
            "kind": "rolling_chat_memory",
            "warning": "Older assistant statements may be unverified; source_ledger entries are tool evidence.",
            "summary": summary.get("data", {}),
            "source_ledger": source_ledger(chat.get("turns", [])[:through_turn + 1], 0),
        }
        summary_message = {"role": "system", "content": json.dumps(memory, ensure_ascii=False)}
        summary_messages.append(summary_message)
        used += len(summary_message["content"])
    all_turns = chat.get("turns", [])
    # Retries are alternate answers to one logical user turn. Keep their stored
    # history, but expose only the newest selected branch to subsequent context.
    latest_attempt = {}
    roots = {}
    for index, turn in enumerate(all_turns):
        root = index
        seen = set()
        while (isinstance(all_turns[root].get("retry_of"), dict)
               and isinstance(all_turns[root]["retry_of"].get("turn_index"), int)):
            parent = all_turns[root]["retry_of"]["turn_index"]
            if parent < 0 or parent >= len(all_turns) or root in seen:
                break
            seen.add(root)
            root = parent
        roots[index] = root
        latest_attempt[root] = index
    selections = chat.get('attempt_selections') if isinstance(chat.get('attempt_selections'), dict) else {}
    for root_text, choice in selections.items():
        try:
            root = int(root_text); choice = int(choice)
        except (TypeError, ValueError):
            continue
        if (root in latest_attempt and 0 <= choice < len(all_turns)
                and roots.get(choice) == root):
            latest_attempt[root] = choice
    selected_indexes = set(latest_attempt.values())
    eligible = [turn for index, turn in enumerate(all_turns)
                if index > through_turn and index in selected_indexes
                and not turn.get("command")
                and turn.get("success") is not False
                and turn.get("answer") != "[модель не вернула текстовый ответ]"]
    turns = eligible[-MAX_CHAT_CONTEXT_TURNS:]
    for turn in reversed(turns):
        # Reasoning traces are model-specific protocol data. Never replay them
        # after a model switch, even if the user left this setting enabled.
        turn_model = turn.get("model")
        keep_thinking = (include_thinking and not raw_mode and isinstance(model, str)
                         and isinstance(turn_model, str) and turn_model == model)
        messages = _context_copy(turn.get("messages", []), include_thinking=keep_thinking)
        if raw_mode:
            user = next((message for message in messages if message.get('role') == 'user'), {})
            user = {key: user[key] for key in ('role', 'content', 'images') if key in user}
            messages = [user] if user else []
            if turn.get('answer'):
                messages.append({'role': 'assistant', 'content': turn['answer']})
        size = message_context_size(messages)
        if used + size > MAX_CHAT_CONTEXT_CHARS:
            if not selected and not raw_mode:
                messages = _compact_tool_results(turn.get("messages", []),
                                                 include_thinking=keep_thinking)
                size = message_context_size(messages)
                if size <= MAX_CHAT_CONTEXT_CHARS or any(m.get("images") for m in messages):
                    selected.insert(0, messages)
                    used += size
            break
        selected.insert(0, messages)
        used += size
    flattened = summary_messages + [message for turn in selected for message in turn]
    return flattened, len(selected)


def selected_attempt_indexes(chat: dict[str, Any]) -> set[int]:
    """Return the effective attempt used for each logical user turn."""
    turns = chat.get('turns', [])
    roots = {}
    selected = {}
    for index in range(len(turns)):
        root, seen = index, set()
        while root not in seen:
            seen.add(root)
            ref = turns[root].get('retry_of')
            parent = ref.get('turn_index') if isinstance(ref, dict) else None
            if not isinstance(parent, int) or parent < 0 or parent >= len(turns):
                break
            root = parent
        roots[index] = root
        selected[root] = index
    choices = chat.get('attempt_selections') if isinstance(chat.get('attempt_selections'), dict) else {}
    for root_text, choice in choices.items():
        try:
            root, choice = int(root_text), int(choice)
        except (TypeError, ValueError):
            continue
        if root in selected and roots.get(choice) == root:
            selected[root] = choice
    return set(selected.values())


def compaction_batch(chat: dict[str, Any], force=False) -> tuple[int, int, list[dict]] | None:
    """Return newly archivable turns while always preserving recent turns verbatim."""
    turns = chat.get("turns", [])
    eligible = [i for i in sorted(selected_attempt_indexes(chat))
                if not turns[i].get("command") and turns[i].get("success") is not False]
    if len(eligible) <= KEEP_RECENT_TURNS:
        return None
    target = eligible[-KEEP_RECENT_TURNS - 1]
    through = int(chat.get("summary", {}).get("through_turn", -1)) if isinstance(
        chat.get("summary"), dict) else -1
    if target <= through:
        return None
    raw_size = sum(message_context_size(turn.get("messages", [])) for turn in turns[through + 1:])
    if not force and raw_size < COMPACTION_TRIGGER_CHARS:
        return None
    return through + 1, target, [turns[i] for i in eligible if through < i <= target]


def source_ledger(turns: list[dict], start_index: int) -> list[dict]:
    """Extract tool provenance deterministically; a summarizer cannot alter these records."""
    ledger = []
    for relative, turn in enumerate(turns):
        for message in turn.get("messages", []):
            if message.get("role") != "tool":
                continue
            content = str(message.get("content", ""))
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                result = {}
            evidence = {}
            if isinstance(result, dict) and result.get("requires_selection") is not True:
                for key, value in result.items():
                    if isinstance(value, (bool, int, float)) or value is None:
                        evidence[key] = value
                    elif isinstance(value, str) and key not in {"content", "extract"}:
                        evidence[key] = value[:500]
                for key in ("extract", "content"):
                    if isinstance(result.get(key), str):
                        evidence[f"{key}_preview"] = result[key][:800]
            ledger.append({
                "turn": start_index + relative,
                "tool": message.get("tool_name"),
                "result_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                "matched_title": result.get("matched_title"),
                "source": result.get("source"), "url": result.get("url"),
                "offset": result.get("offset"), "next_offset": result.get("next_offset"),
                "result": result.get("result"), "requires_selection": result.get("requires_selection"),
                "evidence": evidence,
            })
    return ledger


def install_summary(chat: dict[str, Any], through_turn: int, model: str,
                    data: dict, new_sources: list[dict]) -> None:
    old_sources = chat.get("summary", {}).get("source_ledger", []) if isinstance(
        chat.get("summary"), dict) else []
    chat["summary"] = {
        "through_turn": through_turn,
        "model": model,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data": data,
        "source_ledger": old_sources + new_sources,
    }
    save_chat(chat)


_CHAT_INDEX_LOCK = threading.Lock()
_CHAT_INDEX = {}


def list_chats() -> list[dict[str, Any]]:
    """Read only histories with a changed filesystem revision."""
    entries = []
    for path in CHAT_DIR.glob('*.json'):
        try:
            info = path.stat()
        except OSError:
            continue
        revision = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)
        entries.append((path, revision))
    entries.sort(key=lambda entry: entry[1][2], reverse=True)
    with _CHAT_INDEX_LOCK:
        paths = {path for path, _ in entries}
        for stale in _CHAT_INDEX.keys() - paths:
            del _CHAT_INDEX[stale]
        output = []
        for path, revision in entries:
            cached = _CHAT_INDEX.get(path)
            if cached and cached[0] == revision:
                output.append(dict(cached[1]))
                continue
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                row = {'id': data.get('id', path.stem),
                       'title': data.get('title') or data.get('id', path.stem),
                       'updated_at': data.get('updated_at', '?'), 'model': data.get('model', '?'),
                       'dialogue': bool(data.get('dialogue')), 'thinking': data.get('thinking', 'auto'), 'turns': len(data.get('turns', []))}
            except (OSError, ValueError, TypeError, AttributeError):
                row = {'id': path.stem, 'updated_at': 'invalid', 'model': '?', 'turns': 0}
                _CHAT_INDEX.pop(path, None)
            else:
                _CHAT_INDEX[path] = revision, row
            output.append(dict(row))
        return output
