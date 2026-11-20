"""List a bounded page of entries inside the project root."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
MAX_ENTRIES = 200

SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_directory",
        "description": "Lists one bounded page of non-hidden project entries.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": "."},
                "offset": {"type": "integer", "default": 0},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
}


def execute(path: str = ".", offset: int = 0) -> dict:
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        return {"ok": False, "error": "offset must be a non-negative integer"}
    try:
        target = (PROJECT_ROOT / path).resolve()
        if not target.is_relative_to(PROJECT_ROOT):
            return {"ok": False, "error": "access outside the project is denied"}
        if not target.exists():
            return {"ok": False, "error": "directory not found"}
        if not target.is_dir():
            return {"ok": False, "error": "path is not a directory"}
        entries = []
        for item in sorted(target.iterdir(), key=lambda value: value.name.casefold()):
            if item.name.startswith(".") or item.name == "__pycache__":
                continue
            entries.append({"name": item.name, "type": "directory" if item.is_dir() else "file"})
        page = entries[offset:offset + MAX_ENTRIES]
        next_offset = offset + len(page)
        return {
            "ok": True, "path": str(target.relative_to(PROJECT_ROOT)) or ".",
            "entries": page, "total_entries": len(entries),
            "next_offset": next_offset if next_offset < len(entries) else None,
        }
    except OSError as exc:
        return {"ok": False, "error": f"unable to list directory: {exc.strerror or type(exc).__name__}"}
