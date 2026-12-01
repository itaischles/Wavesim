"""Append-only JSONL log of every MCP tool call.

One line per call: ``{ts, tool, args, ok, result, error, duration_ms, project}``.
Calls inside a project go to ``<project>/log/actions.jsonl``; others to the
global ``%APPDATA%\\wavesim-agent\\log\\actions.jsonl`` (``WAVESIM_AGENT_HOME``
overrides the ``wavesim-agent`` folder, used by tests). Long arguments (full
PARAMS.md contents...) are truncated so the log stays readable.
"""

from __future__ import annotations

import datetime as _dt
import functools
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

MAX_ARG_CHARS = 2000
KEEP_ARG_CHARS = 200
MAX_RESULT_CHARS = 500
MAX_ERROR_CHARS = 2000

_LOCK = threading.Lock()


def agent_home() -> Path:
    """``WAVESIM_AGENT_HOME`` or ``%APPDATA%\\wavesim-agent``."""
    env = os.environ.get("WAVESIM_AGENT_HOME")
    if env:
        return Path(env)
    base = os.environ.get("APPDATA") or str(Path.home())
    return Path(base) / "wavesim-agent"


def global_log_path() -> Path:
    return agent_home() / "log" / "actions.jsonl"


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def truncate_args(value: Any) -> Any:
    """Copy of *value* with strings longer than MAX_ARG_CHARS shortened."""
    if isinstance(value, str):
        if len(value) > MAX_ARG_CHARS:
            return "{}... [truncated, {} chars]".format(value[:KEEP_ARG_CHARS], len(value))
        return value
    if isinstance(value, dict):
        return {str(k): truncate_args(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [truncate_args(v) for v in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return truncate_args(str(value))


def short_result(value: Any, limit: int = MAX_RESULT_CHARS) -> str | None:
    """Compact JSON text of *value*, at most *limit* characters."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(value)
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text


def _project_root(project: Any) -> Path | None:
    if project is None:
        return None
    root = getattr(project, "root", project)
    return Path(root)


def log_path_for(project: Any) -> Path:
    root = _project_root(project)
    return root / "log" / "actions.jsonl" if root is not None else global_log_path()


def write_record(path: Path | str, record: dict) -> None:
    """Append one JSON line to *path* (thread-safe)."""
    path = Path(path)
    line = json.dumps(record, default=str, ensure_ascii=False) + "\n"
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line)


def log_action(tool: str, args: Any, ok: bool, result: Any = None, error: Any = None,
               duration_ms: float | None = None, project: Any = None) -> dict:
    """Build and append a record; returns it. *project*: Project, root path or None."""
    root = _project_root(project)
    record = {
        "ts": now_iso(),
        "tool": tool,
        "args": truncate_args(args if args is not None else {}),
        "ok": bool(ok),
        "result": short_result(result),
        "error": None if error is None else short_result(str(error), MAX_ERROR_CHARS),
        "duration_ms": None if duration_ms is None else round(float(duration_ms), 1),
        "project": root.name if root is not None else None,
    }
    write_record(log_path_for(project), record)
    return record


class logged:
    """Context manager logging one tool call.

    ``project_resolver`` is a Project, a path, None, or a callable returning
    one of those; a callable is evaluated on exit, so a call that creates or
    opens a project is logged into that project. Set ``.result`` inside the
    block; an exception marks the call failed and propagates::

        with logged("set_param", args, current_project) as call:
            call.result = do_it()
    """

    def __init__(self, tool: str, args: Any = None,
                 project_resolver: Any = None):
        self.tool = tool
        self.args = args
        self.project_resolver = project_resolver
        self.result: Any = None
        self.record: dict | None = None
        self._t0 = 0.0

    def __enter__(self) -> "logged":
        self._t0 = time.perf_counter()
        return self

    def _project(self):
        pr = self.project_resolver
        if callable(pr):
            try:
                return pr()
            except Exception:  # noqa: BLE001 - logging must never break the tool call
                return None
        return pr

    def __exit__(self, exc_type, exc, tb) -> bool:
        duration = (time.perf_counter() - self._t0) * 1000.0
        error = None
        if exc is not None:
            error = "{}: {}".format(exc_type.__name__, exc)
        try:
            self.record = log_action(self.tool, self.args, exc is None, self.result, error,
                                     duration, self._project())
        except OSError:
            pass
        return False


def log_calls(tool: str | None = None,
              project_resolver: Any = None) -> Callable[[Callable], Callable]:
    """Decorator: log every call of the wrapped function (keyword args recorded)."""

    def deco(fn: Callable) -> Callable:
        name = tool or fn.__name__

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            call_args = dict(kwargs)
            if args:
                call_args["_args"] = list(args)
            with logged(name, call_args, project_resolver) as call:
                call.result = fn(*args, **kwargs)
            return call.result

        return wrapper

    return deco
