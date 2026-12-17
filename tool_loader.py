"""Discover and validate tools from the local ``tools`` package."""

import importlib
import inspect
import pkgutil
from collections.abc import Callable
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

from watch_notifications import bip_config

TOOLS_DIR = Path(__file__).parent / "tools"


def _validate_tool(schema: Any, execute: Any) -> tuple[str, Callable]:
    if not isinstance(schema, dict) or schema.get("type") != "function":
        raise ValueError("SCHEMA must be a function schema")
    function = schema.get("function")
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        raise ValueError("SCHEMA.function.name must be a string")
    if not isinstance(function.get("parameters"), dict):
        raise ValueError("SCHEMA.function.parameters must be an object")
    if not callable(execute):
        raise ValueError("execute must be callable")
    if any(
        p.kind == inspect.Parameter.POSITIONAL_ONLY
        for p in inspect.signature(execute).parameters.values()
    ):
        raise ValueError("execute cannot use positional-only parameters")
    return function["name"], execute


@lru_cache(maxsize=2)
def _load_tools_cached(diagnostics: bool):
    """Load good tools while isolating import/schema failures."""
    schemas: list[dict] = []
    dispatch: dict[str, Callable] = {}
    modules = sorted(pkgutil.iter_modules([str(TOOLS_DIR)]), key=lambda item: item.name)

    for module_info in modules:
        module_name = module_info.name
        try:
            module = importlib.import_module(f"tools.{module_name}")
            if not hasattr(module, "SCHEMA") or not hasattr(module, "execute"):
                raise ValueError("missing SCHEMA/execute")
            func_name, execute = _validate_tool(module.SCHEMA, module.execute)
            if func_name in dispatch:
                raise ValueError(f"duplicate tool name {func_name!r}")
        except Exception as exc:
            if diagnostics:
                print(f"[tool_loader] skip {module_name}: {exc}")
            continue

        schemas.append(deepcopy(module.SCHEMA))
        dispatch[func_name] = execute

    return schemas, dispatch


def load_tools(*, diagnostics: bool = True, coding_mode: bool = False):
    """Return isolated copies while caching module discovery and validation."""
    schemas, dispatch = _load_tools_cached(diagnostics)
    coding_tools = {'workspace_files', 'page_check'}
    names = coding_tools if coding_mode else set(dispatch) - coding_tools
    if not bip_config():
        names -= {'watch_alarm', 'watch_heart_rate', 'watch_weather'}
    return ([deepcopy(s) for s in schemas if s['function']['name'] in names],
            {name: execute for name, execute in dispatch.items() if name in names})


if __name__ == "__main__":
    schemas, dispatch = load_tools()
    print(f"Найдено тулов: {len(dispatch)}")
    for name in dispatch:
        print(f"  - {name}")
