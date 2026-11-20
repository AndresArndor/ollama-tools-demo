"""Read a bounded UTF-8 text preview inside the project root."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
MAX_CHARS = 15_000
DENIED_NAMES = {"history.log", ".env"}

SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Reads a bounded text preview from a non-sensitive project file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}


def execute(path: str = "") -> dict:
    if not path:
        return {"ok": False, "error": "path is required"}
    try:
        target = (PROJECT_ROOT / path).resolve()
        if not target.is_relative_to(PROJECT_ROOT):
            return {"ok": False, "error": "access outside the project is denied"}
        if target.name in DENIED_NAMES or any(part in {".git", ".ssh"} for part in target.parts):
            return {"ok": False, "error": "this file is excluded by the sensitive-file policy"}
        if not target.exists():
            return {"ok": False, "error": "file not found"}
        if not target.is_file():
            return {"ok": False, "error": "path is not a file"}
        with target.open("r", encoding="utf-8") as handle:
            content = handle.read(MAX_CHARS + 1)
        truncated = len(content) > MAX_CHARS
        if truncated:
            content = content[:MAX_CHARS]
        return {
            "ok": True, "path": str(target.relative_to(PROJECT_ROOT)),
            "content": content, "truncated": truncated,
            "returned_chars": len(content), "size_bytes": target.stat().st_size,
        }
    except UnicodeDecodeError:
        return {"ok": False, "error": "file is not UTF-8 text"}
    except OSError as exc:
        return {"ok": False, "error": f"unable to read file: {exc.strerror or type(exc).__name__}"}
