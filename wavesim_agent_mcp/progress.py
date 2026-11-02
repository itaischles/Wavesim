# -*- coding: utf-8 -*-
"""Turn a run folder into a progress report the agent can act on.

Everything is derived from files, never from a live handle, so the MCP server can
be restarted mid-run and still report correctly: ``run_state.json`` (ours),
``run.log`` (runner output + ``[wrapper]`` lines), ``exit.json`` (written by the
console wrapper only when the runner exited by itself) and ``summary.json``
(written by the runner).

State rules (see ``BRIEF_harness.md``):

* ``exporting`` in run_state -> ``exporting``;
* ``exit.json`` present -> ``finished`` if returncode 0 and summary ok, else
  ``cancelled`` when a cancel was requested, else ``failed``;
* no ``exit.json``, wrapper alive -> ``running`` once the runner printed any
  PROGRESS/STATUS line, else ``starting``;
* no ``exit.json``, wrapper dead -> ``cancelled`` if a cancel was requested, the
  log has the wrapper's ``cancelled`` marker or there is no traceback (the window
  was closed); ``failed`` if a traceback is in the log.

A terminal state is persisted into ``run_state.json`` (with ``finished_at`` and
``returncode``) the first time it is observed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import runs

TRACEBACK_LINES = 30
_PROGRESS_RE = re.compile(r"^PROGRESS\s+(\d+)\s*/\s*(\d+)\s*$")
_STATUS_RE = re.compile(r"^STATUS\s?(.*)$")
_DONE_RE = re.compile(r"^DONE\s+steps=(\d+)\s+dt=(\S+?)s\s+wall=(\S+?)s\s*$")
_ERROR_RE = re.compile(r"^(\w+\.)*\w*(Error|Exception)\b.*:|^\[wrapper\] error\b")
_SUMMARY_SKIP = ("pml_faces", "pec_faces")


@dataclass
class LogInfo:
    progress_n: int | None = None
    progress_total: int | None = None
    last_status: str | None = None
    done: dict | None = None             # {"steps": int, "dt": float, "wall": float}
    traceback_tail: str | None = None
    cancelled_marker: bool = False       # "[wrapper] cancelled (...)" seen
    runner_output: bool = False          # any PROGRESS/STATUS line from runner.py
    lines: list[str] = field(default_factory=list)


def _float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def parse_log(text: str) -> LogInfo:
    """Parse ``run.log`` text (runner stdout protocol + ``[wrapper]`` lines)."""
    info = LogInfo(lines=text.replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    if info.lines and info.lines[-1] == "":
        info.lines.pop()
    tb_start = None
    for i, line in enumerate(info.lines):
        if line.startswith("[wrapper]"):
            if line.startswith("[wrapper] cancelled"):
                info.cancelled_marker = True
            continue
        m = _PROGRESS_RE.match(line)
        if m:
            info.progress_n, info.progress_total = int(m.group(1)), int(m.group(2))
            info.runner_output = True
            continue
        m = _STATUS_RE.match(line)
        if m:
            info.last_status = m.group(1).replace("\\n", "\n").strip()
            info.runner_output = True
            continue
        m = _DONE_RE.match(line)
        if m:
            info.done = {"steps": int(m.group(1)), "dt": _float(m.group(2)),
                         "wall": _float(m.group(3))}
            continue
        if line.startswith("Traceback (most recent call last)"):
            tb_start = i
    if tb_start is not None:
        tail = [l for l in info.lines[tb_start:] if not l.startswith("[wrapper]")]
        info.traceback_tail = "\n".join(tail[-TRACEBACK_LINES:])
    else:
        for i, line in enumerate(info.lines):
            if _ERROR_RE.search(line):
                tail = [l for l in info.lines[i:] if not l.startswith("[wrapper] runner exited")]
                info.traceback_tail = "\n".join(tail[:TRACEBACK_LINES])
                break
    return info


def read_log(run_dir) -> str:
    try:
        with open(Path(run_dir) / runs.LOG_FILE, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except FileNotFoundError:
        return ""


def _summary(run_dir) -> dict | None:
    data = runs._read_json(Path(run_dir) / runs.SUMMARY_FILE)
    if data is None:
        return None
    return {k: v for k, v in data.items()
            if k not in _SUMMARY_SKIP and (v is None or isinstance(v, (bool, int, float, str)))}


def _seconds(a: datetime | None, b: datetime | None) -> float | None:
    if a is None or b is None:
        return None
    return max(0.0, (b - a).total_seconds())


def get_progress(run_dir, now: datetime | None = None,
                 is_alive: Callable[[int | None, int | None], bool] | None = None) -> dict:
    """Progress report for *run_dir*.

    Returns ``{"run_id", "state", "percent", "progress": [n, N] | None,
    "elapsed_s", "eta_s", "last_status", "error_tail", "returncode",
    "cancel_requested", "summary", "done", "pid", "started_at", "finished_at"}``.
    *now* and *is_alive(pid, pid_created)* are injectable for tests.
    """
    run_dir = Path(run_dir)
    now = now or datetime.now().astimezone()
    alive_fn = is_alive or (lambda pid, created: runs.is_alive(pid, created))
    st = runs.read_state(run_dir)
    exit_info = runs.read_exit(run_dir)
    log = parse_log(read_log(run_dir))
    summary = _summary(run_dir)
    cancel_requested = bool(st.get("cancel_requested"))
    persisted = st.get("state")
    started = runs.parse_iso(st.get("started_at"))
    returncode = exit_info.get("returncode") if exit_info else st.get("returncode")
    error_tail = None

    if persisted in runs.TERMINAL_STATES:
        state = persisted
    elif persisted == "exporting":
        state = "exporting"
    elif exit_info is not None:
        if returncode == 0 and (summary or {}).get("ok", False):
            state = "finished"
        elif cancel_requested:
            state = "cancelled"
        else:
            state = "failed"
    elif not st.get("pid"):
        state = persisted or "starting"
    elif alive_fn(st.get("pid"), st.get("pid_created")):
        state = "running" if log.runner_output else "starting"
    elif cancel_requested or log.cancelled_marker or not log.traceback_tail:
        state = "cancelled"
    else:
        state = "failed"

    if state == "failed":
        error_tail = log.traceback_tail
        if not error_tail and summary and summary.get("error"):
            error_tail = str(summary["error"])
        if not error_tail and exit_info is not None and summary is None:
            error_tail = "runner exited with code {} without writing summary.json".format(
                returncode)

    n, total = log.progress_n, log.progress_total
    percent = None
    if state == "finished":
        percent = 100.0
    elif n is not None and total:
        percent = round(100.0 * min(n, total) / total, 1)

    finished_at = runs.parse_iso(st.get("finished_at"))
    if exit_info is not None:
        finished_at = runs.parse_iso(exit_info.get("finished_at")) or finished_at
    if state in runs.TERMINAL_STATES:
        if exit_info is not None and isinstance(exit_info.get("wall_s"), (int, float)):
            elapsed = float(exit_info["wall_s"])
        else:
            elapsed = _seconds(started, finished_at or now)
    else:
        elapsed = _seconds(started, now)

    eta = None
    if state == "running" and n and total and n < total and elapsed is not None:
        eta = _eta(run_dir, st, n, total, elapsed, now)

    if state in runs.TERMINAL_STATES and persisted != state:
        if finished_at is None:
            finished_at = now
        st = runs.update_state(run_dir, state=state, returncode=returncode,
                               finished_at=finished_at.isoformat(timespec="seconds"))
    elif state == "running" and persisted == "starting":
        st = runs.update_state(run_dir, state="running")

    return {
        "run_id": st.get("run_id"),
        "state": state,
        "percent": percent,
        "progress": [n, total] if n is not None else None,
        "elapsed_s": None if elapsed is None else round(elapsed, 1),
        "eta_s": None if eta is None else round(eta, 1),
        "last_status": log.last_status,
        "error_tail": error_tail,
        "returncode": returncode,
        "cancel_requested": cancel_requested,
        "summary": summary,
        "done": log.done,
        "pid": st.get("pid"),
        "started_at": st.get("started_at"),
        "finished_at": finished_at.isoformat(timespec="seconds") if finished_at else None,
    }


def _eta(run_dir, st: dict, n: int, total: int, elapsed: float, now: datetime) -> float:
    """Linear ETA, measured from the first progress sample this module saw.

    The first stretch of a run is interpreter start + numba JIT, which says
    nothing about the stepping rate; extrapolating from ``started_at`` would
    overestimate the remaining time. So the first ``(time, n)`` observed while
    running is stored in run_state.json and later estimates use the rate since
    then, falling back to ``elapsed * (N - n) / n`` until there is a second sample.
    """
    ref = st.get("progress_ref")
    t_now = now.timestamp()
    if not ref:
        runs.update_state(run_dir, progress_ref={"t": t_now, "n": n})
    elif n > ref.get("n", 0) and t_now > ref.get("t", t_now):
        rate = (n - ref["n"]) / (t_now - ref["t"])
        return (total - n) / rate
    return elapsed * (total - n) / n
