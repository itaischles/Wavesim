# -*- coding: utf-8 -*-
"""Launch, cancel and track Wavesim solver runs in their own console windows.

Imported by the MCP server (harness venv). A run is started as::

    <solver_python> console_wrapper.py --runner runner.py --workdir <run_dir> ...

in a **new console** (the user sees the solver output live). The wrapper puts
``runner.py`` into a kill-on-close Job Object, tees its output into ``run.log``
and writes ``exit.json`` when the runner exits by itself (see
``console_wrapper.py``). This module owns ``run_state.json``: it is only ever
replaced atomically (temp file + ``os.replace``), so a concurrent reader sees the
old or the new state, never half of one.

PIDs are recycled by Windows, so the wrapper's **creation time** is stored next
to its pid and :func:`is_alive` refuses a live process whose creation time
differs -- otherwise a long-dead run could look "running" forever, and
:func:`cancel` could kill an unrelated process.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

STATE_FILE = "run_state.json"
EXIT_FILE = "exit.json"
LOG_FILE = "run.log"
SUMMARY_FILE = "summary.json"

ACTIVE_STATES = ("exporting", "starting", "running")
TERMINAL_STATES = ("finished", "failed", "cancelled")

WRAPPER_PATH = Path(__file__).resolve().with_name("console_wrapper.py")

CREATE_NEW_CONSOLE = 0x00000010
CREATE_BREAKAWAY_FROM_JOB = 0x01000000

_state_lock = threading.RLock()
# Popen objects of launched wrappers: keeps them from being garbage collected
# (Popen.__del__ warns about a still-running child) and lets us reap them.
_launched: dict[int, subprocess.Popen] = {}


def now_iso() -> str:
    """Local time with UTC offset, seconds precision (the format all run files use)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_iso(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        value = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    return value if value.tzinfo else value.astimezone()


# --------------------------------------------------------------------------- #
# run_state.json
# --------------------------------------------------------------------------- #

def _read_json(path: Path) -> dict | None:
    for attempt in range(20):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else None
        except FileNotFoundError:
            return None
        except PermissionError:  # a concurrent os.replace on Windows
            time.sleep(0.05)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
    return None


def write_json_atomic(path: str | os.PathLike, data: dict) -> None:
    """Write *data* to *path* via a temp file in the same folder + ``os.replace``."""
    path = Path(path)
    tmp = path.with_name("{}.{}.tmp".format(path.name, uuid.uuid4().hex[:8]))
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    for attempt in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # target briefly open by a reader
            time.sleep(0.05)
    os.replace(tmp, path)


def read_state(run_dir: str | os.PathLike) -> dict:
    """``run_state.json`` as a dict (empty if missing or unreadable)."""
    return _read_json(Path(run_dir) / STATE_FILE) or {}


def update_state(run_dir: str | os.PathLike, **changes: Any) -> dict:
    """Merge *changes* into ``run_state.json`` atomically and return the new state."""
    with _state_lock:
        state = read_state(run_dir)
        state.update(changes)
        write_json_atomic(Path(run_dir) / STATE_FILE, state)
        return state


def create_state(run_dir: str | os.PathLike, run_id: str, *, kind: str = "run",
                 mode: str = "fdtd", steps: int | None = None,
                 solver: str | None = None) -> dict:
    """Start a fresh ``run_state.json`` in state ``exporting`` (before job export)."""
    os.makedirs(run_dir, exist_ok=True)
    state = {"run_id": run_id, "kind": kind, "state": "exporting", "pid": None,
             "created_at": now_iso(), "started_at": None, "finished_at": None,
             "steps": steps, "mode": mode, "solver": solver, "cancel_requested": False}
    with _state_lock:
        write_json_atomic(Path(run_dir) / STATE_FILE, state)
    return state


def read_exit(run_dir: str | os.PathLike) -> dict | None:
    """``exit.json`` written by the wrapper, or ``None`` while the runner has not exited."""
    return _read_json(Path(run_dir) / EXIT_FILE)


# --------------------------------------------------------------------------- #
# Win32 process helpers (ctypes, no psutil)
# --------------------------------------------------------------------------- #

PROCESS_TERMINATE = 0x0001
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000
WAIT_TIMEOUT = 0x00000102
ERROR_ACCESS_DENIED = 5
TH32CS_SNAPPROCESS = 0x00000002

if sys.platform == "win32":
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _k32.WaitForSingleObject.restype = wintypes.DWORD
    _k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.TerminateProcess.restype = wintypes.BOOL
    _k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    _k32.GetProcessTimes.restype = wintypes.BOOL
    _k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                                wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    _k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    _k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260)]

    _k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    _k32.Process32FirstW.restype = wintypes.BOOL
    _k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    _k32.Process32NextW.restype = wintypes.BOOL
    _INVALID_HANDLE = wintypes.HANDLE(-1).value


def _open(pid: int, access: int):
    if sys.platform != "win32":
        raise OSError("Wavesim runs are Windows-only")
    return _k32.OpenProcess(access, False, int(pid))


def _handle_create_time(handle) -> int | None:
    times = [wintypes.FILETIME() for _ in range(4)]
    if not _k32.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
        return None
    return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime


def _handle_image(handle) -> str | None:
    size = wintypes.DWORD(32768)
    buf = ctypes.create_unicode_buffer(size.value)
    if not _k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
        return None
    return buf.value


def process_create_time(pid: int) -> int | None:
    """Creation time of *pid* as a FILETIME integer, or ``None`` if not accessible."""
    handle = _open(pid, PROCESS_QUERY_LIMITED_INFORMATION)
    if not handle:
        return None
    try:
        return _handle_create_time(handle)
    finally:
        _k32.CloseHandle(handle)


def is_alive(pid: int | None, create_time: int | None = None,
             image_prefix: str | None = "python") -> bool:
    """Is process *pid* running, and is it still *the same* process?

    With *create_time* (as stored in ``run_state.json["pid_created"]``) a recycled
    pid is detected exactly. Without it, the image name must start with
    *image_prefix* (the wrapper runs under ``python.exe``) -- a weaker check.
    """
    if not pid:
        return False
    handle = _open(pid, PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE)
    if not handle:
        # Access denied means "exists but not ours to inspect"; anything else
        # (ERROR_INVALID_PARAMETER) means there is no such process.
        return ctypes.get_last_error() == ERROR_ACCESS_DENIED and create_time is None
    try:
        if _k32.WaitForSingleObject(handle, 0) != WAIT_TIMEOUT:
            return False
        if create_time is not None:
            return _handle_create_time(handle) == int(create_time)
        if image_prefix:
            image = _handle_image(handle)
            if image is not None and not os.path.basename(image).lower().startswith(
                    image_prefix.lower()):
                return False
        return True
    finally:
        _k32.CloseHandle(handle)


def child_pids(pid: int) -> list[int]:
    """Direct children of *pid* (created after it, so not a recycled-pid impostor)."""
    snap = _k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == _INVALID_HANDLE:
        return []
    found = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(entry)
        ok = _k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.th32ParentProcessID == pid and entry.th32ProcessID != pid:
                found.append(int(entry.th32ProcessID))
            ok = _k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        _k32.CloseHandle(snap)
    parent_created = process_create_time(pid)
    if parent_created is None:
        return found
    return [c for c in found
            if (process_create_time(c) or parent_created) >= parent_created]


def _terminate(pid: int, create_time: int | None = None) -> bool:
    handle = _open(pid, PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE)
    if not handle:
        return False
    try:
        if create_time is not None and _handle_create_time(handle) != int(create_time):
            return False
        return bool(_k32.TerminateProcess(handle, 1))
    finally:
        _k32.CloseHandle(handle)


def kill_tree(pid: int, create_time: int | None = None) -> list[int]:
    """Terminate wrapper *pid* and its descendants; returns the pids signalled.

    Terminating the wrapper is enough on its own (its job object kills the
    runner); the descendants are killed explicitly as well so a runner that
    somehow escaped the job cannot survive a cancel.
    """
    if not is_alive(pid, create_time, image_prefix=None):
        return []
    descendants, frontier = [], [pid]
    while frontier:
        kids = [c for p in frontier for c in child_pids(p)]
        descendants.extend(kids)
        frontier = kids
    killed = [pid] if _terminate(pid, create_time) else []
    for child in descendants:
        if _terminate(child):
            killed.append(child)
    return killed


def wait_pid(pid: int, timeout: float, create_time: int | None = None) -> bool:
    """Wait until *pid* has exited; ``True`` if it did within *timeout* seconds."""
    deadline = time.monotonic() + timeout
    while is_alive(pid, create_time, image_prefix=None):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    proc = _launched.pop(int(pid), None)
    if proc is not None:
        proc.poll()
    return True


def run_alive(run_dir: str | os.PathLike, state: dict | None = None) -> bool:
    """Is the console wrapper of this run folder still running?"""
    state = read_state(run_dir) if state is None else state
    return is_alive(state.get("pid"), state.get("pid_created"))


# --------------------------------------------------------------------------- #
# Launch / cancel / wait
# --------------------------------------------------------------------------- #

def wrapper_command(run_dir, solver_python, runner_path, title: str,
                    env: dict[str, str] | None = None,
                    chain: bool = False) -> list[str]:
    """The console-wrapper command line :func:`launch` runs (also used by tests)."""
    cmd = [str(solver_python), str(WRAPPER_PATH), "--runner", str(Path(runner_path).resolve()),
           "--workdir", str(Path(run_dir).resolve()), "--title", title]
    if chain:
        cmd.append("--chain")
    for key, value in (env or {}).items():
        cmd += ["--env", "{}={}".format(key, value)]
    return cmd


def launch(run_dir: str | os.PathLike, solver_python: str | os.PathLike,
           runner_path: str | os.PathLike, title: str,
           env: dict[str, str] | None = None, chain: bool = False) -> int:
    """Start ``runner.py`` on *run_dir* in a new console window; returns the wrapper pid.

    *run_dir* must already hold ``job.json`` (and ``materials.npz`` if any), or
    with *chain* a chain job's ``chain.json`` (``runner.py --chain``). Files
    of a previous attempt in the same folder (``exit.json``, ``run.log``,
    ``summary.json``) are removed so they cannot be mistaken for this run's.
    *env* adds environment variables for the runner (e.g. ``NGSPICE_LIBRARY_PATH``).
    Updates ``run_state.json`` to state ``starting`` with pid, its creation time
    and ``started_at``. Raises ``RuntimeError`` if a run is already active there.
    """
    run_dir = Path(run_dir).resolve()
    job = "chain.json" if chain else "job.json"
    if not (run_dir / job).is_file():
        raise FileNotFoundError("no {} in {}".format(job, run_dir))
    state = read_state(run_dir)
    if state.get("state") == "cancelled" and not state.get("pid"):
        raise RuntimeError("run in {} was cancelled before it started".format(run_dir))
    if state.get("state") in ("starting", "running") and run_alive(run_dir, state):
        raise RuntimeError("a run is already active in {} (pid {})".format(
            run_dir, state.get("pid")))
    for name in (EXIT_FILE, LOG_FILE, SUMMARY_FILE):
        try:
            (run_dir / name).unlink()
        except FileNotFoundError:
            pass

    cmd = wrapper_command(run_dir, solver_python, runner_path, title, env, chain)

    # Break away from the server's own job (if its host put it in one) so a
    # restart of the MCP server does not take a running solve with it. Not every
    # job allows breakaway, hence the retry without it.
    proc = None
    for flags in (CREATE_NEW_CONSOLE | CREATE_BREAKAWAY_FROM_JOB, CREATE_NEW_CONSOLE):
        try:
            proc = subprocess.Popen(cmd, cwd=str(run_dir), creationflags=flags,
                                    close_fds=True)
            break
        except PermissionError:
            if flags == CREATE_NEW_CONSOLE:
                raise
        except OSError as exc:
            if flags == CREATE_NEW_CONSOLE or getattr(exc, "winerror", None) != 5:
                raise
    assert proc is not None
    _launched[proc.pid] = proc
    created = _handle_create_time(int(proc._handle)) if sys.platform == "win32" else None
    update_state(run_dir, state="starting", pid=proc.pid, pid_created=created,
                 started_at=now_iso(), finished_at=None, returncode=None,
                 cancel_requested=False, progress_ref=None)
    return proc.pid


def append_log(run_dir: str | os.PathLike, line: str) -> None:
    with open(Path(run_dir) / LOG_FILE, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(line.rstrip("\n") + "\n")


def cancel(run_dir: str | os.PathLike, timeout: float = 10.0) -> dict:
    """Cancel the run in *run_dir*: flag it, kill the wrapper tree, mark it cancelled.

    Safe to call on a run that is not active (only the flag is set then, unless
    it has not started yet, in which case it becomes ``cancelled``). Returns the
    resulting ``run_state.json``.
    """
    state = update_state(run_dir, cancel_requested=True)
    if state.get("state") in TERMINAL_STATES:
        return state
    pid, created = state.get("pid"), state.get("pid_created")
    if pid and is_alive(pid, created):
        kill_tree(int(pid), created)
        wait_pid(int(pid), timeout, created)
    if read_exit(run_dir) is not None:
        return state  # the runner finished on its own meanwhile; let progress decide
    if pid:
        append_log(run_dir, "[wrapper] cancelled (cancel requested by harness)")
    return update_state(run_dir, state="cancelled", finished_at=now_iso())


def wait(run_dir: str | os.PathLike, timeout: float | None = None,
         poll: float = 1.0) -> dict:
    """Block until the run is finished/failed/cancelled (or *timeout* s elapse).

    Returns the last :func:`progress.get_progress` dict; check its ``state`` to
    tell a timeout from a terminal state. Meant for sequential sweeps.
    """
    from . import progress

    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        info = progress.get_progress(run_dir)
        if info["state"] in TERMINAL_STATES:
            return info
        if deadline is not None and time.monotonic() >= deadline:
            return info
        time.sleep(poll)
