# -*- coding: utf-8 -*-
"""Console wrapper that runs one Wavesim ``runner.py`` job in its own window.

This file is a **standalone script**: the harness launches it with the *Wavesim*
Python (the interpreter that can import numpy/wavesim), not the harness venv, so
it must stay stdlib-only and must not import ``wavesim_agent_mcp``::

    <solver_python> console_wrapper.py --runner <runner.py> --workdir <run_dir>
                                        [--title TEXT] [--env KEY=VAL ...]

Why a wrapper rather than starting ``runner.py`` directly in a new console:

* The user can watch the run live, and the very same lines land in
  ``<run_dir>/run.log`` (flushed per line) for the agent's progress parser.
* The runner is placed in a Windows **Job Object** created with
  ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``, and this wrapper holds the only handle
  to it. Whatever kills the wrapper -- closing the console window, the harness
  cancelling with ``TerminateProcess``, a crash -- closes that handle, and the OS
  then kills the solver too. No orphaned solver keeps a CPU busy for an hour.
* ``exit.json`` is written (atomically) only when the runner exits by itself, so
  its absence plus a dead wrapper reliably means "cancelled / window closed".

The runner is started with ``CREATE_SUSPENDED`` and only resumed once it is in
the job, so not even the interpreter's first instruction runs outside it.
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from datetime import datetime

PREFIX = "[wrapper]"

CREATE_SUSPENDED = 0x00000004
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9

CTRL_EVENT_NAMES = {0: "Ctrl+C", 1: "Ctrl+Break", 2: "window closed", 5: "logoff",
                    6: "shutdown"}


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
ntdll = ctypes.WinDLL("ntdll")

kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
kernel32.CreateJobObjectW.restype = wintypes.HANDLE
kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                             wintypes.DWORD]
kernel32.SetInformationJobObject.restype = wintypes.BOOL
kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
kernel32.TerminateJobObject.restype = wintypes.BOOL
kernel32.SetConsoleTitleW.argtypes = [wintypes.LPCWSTR]
kernel32.SetConsoleTitleW.restype = wintypes.BOOL
ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
ntdll.NtResumeProcess.restype = ctypes.c_long

HANDLER_ROUTINE = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
kernel32.SetConsoleCtrlHandler.argtypes = [HANDLER_ROUTINE, wintypes.BOOL]
kernel32.SetConsoleCtrlHandler.restype = wintypes.BOOL
kernel32.GetConsoleProcessList.argtypes = [ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
kernel32.GetConsoleProcessList.restype = wintypes.DWORD


def _console_attached():
    pids = (wintypes.DWORD * 16)()
    return kernel32.GetConsoleProcessList(pids, 16) > 0


def _now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _win_error(what):
    err = ctypes.get_last_error()
    return OSError("{} failed: {}".format(what, ctypes.FormatError(err).strip()))


def create_kill_on_close_job():
    """A fresh, non-inheritable job handle that kills its processes when closed."""
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise _win_error("CreateJobObjectW")
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                                            ctypes.byref(info), ctypes.sizeof(info)):
        raise _win_error("SetInformationJobObject")
    return job


class RunLog:
    """``run.log`` appender shared by the reader loop and the ctrl handler thread."""

    def __init__(self, path):
        self._lock = threading.Lock()
        self._fh = open(path, "a", encoding="utf-8", newline="\n")

    def write(self, line, echo=True, timeout=-1):
        if echo:
            try:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
            except Exception:
                pass
        if not self._lock.acquire(timeout=timeout):
            return
        try:
            self._fh.write(line + "\n")
            self._fh.flush()
        except Exception:
            pass
        finally:
            self._lock.release()


def _write_json_atomic(path, data):
    tmp = "{}.{}.tmp".format(path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _wait_enter(seconds):
    """Wait for Enter (or any key) for up to *seconds*; no-op without a console."""
    try:
        import msvcrt
    except ImportError:
        return
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if msvcrt.kbhit():
            msvcrt.getwch()
            return
        time.sleep(0.1)


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runner", required=True, help="path to the workbench runner.py")
    ap.add_argument("--workdir", required=True, help="run folder (job.json lives here)")
    ap.add_argument("--chain", action="store_true",
                    help="the folder is a chain run (chain.json): runner.py --chain")
    ap.add_argument("--title", default=None, help="console window title")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VAL",
                    help="extra environment variable for the runner (repeatable)")
    ap.add_argument("--no-wait", action="store_true",
                    help="never wait for Enter on failure (tests)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    workdir = os.path.abspath(args.workdir)
    runner = os.path.abspath(args.runner)
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    if args.title:
        kernel32.SetConsoleTitleW(args.title)

    log = RunLog(os.path.join(workdir, "run.log"))
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep or not key:
            log.write("{} ignoring malformed --env {!r}".format(PREFIX, item))
            continue
        env[key] = value

    state = {"job": None}

    # Runs on a system thread when the console sends a control event. Closing the
    # window gives us ~5 s before the OS kills this process; the job object would
    # take the runner down anyway, but terminating it here first and leaving a
    # marker line lets the progress parser say "cancelled" rather than guess.
    def on_ctrl(event):
        if state.get("finished"):
            os._exit(0)  # exit.json is already written; the run itself is over
        reason = CTRL_EVENT_NAMES.get(event, "console event {}".format(event))
        if state["job"]:
            kernel32.TerminateJobObject(state["job"], 1)
        log.write("{} cancelled ({})".format(PREFIX, reason), echo=False, timeout=1.0)
        os._exit(1)
        return True

    ctrl_handler = HANDLER_ROUTINE(on_ctrl)
    kernel32.SetConsoleCtrlHandler(ctrl_handler, True)

    # If the console host itself disappears (Windows Terminal crashed, conhost
    # killed) no ctrl event arrives and the wrapper would run on headless. A
    # console that was there and now has no process list means it is gone.
    def console_watchdog():
        while True:
            time.sleep(1.0)
            if not _console_attached():
                if state.get("finished"):
                    os._exit(0)
                if state["job"]:
                    kernel32.TerminateJobObject(state["job"], 1)
                log.write("{} cancelled (console lost)".format(PREFIX), echo=False, timeout=1.0)
                os._exit(1)

    if _console_attached():
        threading.Thread(target=console_watchdog, daemon=True).start()

    cmd = [sys.executable, "-u", runner] + (["--chain"] if args.chain else []) \
        + [workdir]
    log.write("{} {} starting runner: {}".format(PREFIX, _now_iso(), subprocess.list2cmdline(cmd)))
    t0 = time.monotonic()
    try:
        job = create_kill_on_close_job()
        state["job"] = job
        proc = subprocess.Popen(cmd, cwd=workdir, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                creationflags=CREATE_SUSPENDED)
    except Exception as exc:
        log.write("{} error: could not start the runner: {}: {}".format(
            PREFIX, type(exc).__name__, exc))
        _write_json_atomic(os.path.join(workdir, "exit.json"),
                           {"returncode": -1, "finished_at": _now_iso(),
                            "wall_s": round(time.monotonic() - t0, 3)})
        if not args.no_wait:
            print("{} press Enter to close (auto-closes in 60 s)".format(PREFIX))
            _wait_enter(60)
        return 1

    handle = int(proc._handle)
    if not kernel32.AssignProcessToJobObject(job, handle):
        err = _win_error("AssignProcessToJobObject")
        proc.kill()
        log.write("{} error: {}".format(PREFIX, err))
        _write_json_atomic(os.path.join(workdir, "exit.json"),
                           {"returncode": -1, "finished_at": _now_iso(),
                            "wall_s": round(time.monotonic() - t0, 3)})
        return 1
    status = ntdll.NtResumeProcess(handle)
    if status != 0:
        proc.kill()
        log.write("{} error: NtResumeProcess failed (NTSTATUS 0x{:08X})".format(
            PREFIX, status & 0xFFFFFFFF))
        _write_json_atomic(os.path.join(workdir, "exit.json"),
                           {"returncode": -1, "finished_at": _now_iso(),
                            "wall_s": round(time.monotonic() - t0, 3)})
        return 1
    log.write("{} runner pid {} (in kill-on-close job; closing this window stops the run)"
              .format(PREFIX, proc.pid))

    for raw in proc.stdout:
        log.write(raw.decode("utf-8", "replace").rstrip("\r\n"))
    returncode = proc.wait()
    wall = time.monotonic() - t0

    _write_json_atomic(os.path.join(workdir, "exit.json"),
                       {"returncode": returncode, "finished_at": _now_iso(),
                        "wall_s": round(wall, 3)})
    state["finished"] = True
    log.write("{} runner exited with code {} after {:.1f} s".format(PREFIX, returncode, wall))
    if returncode != 0 and not args.no_wait:
        print("{} press Enter to close (auto-closes in 60 s)".format(PREFIX))
        sys.stdout.flush()
        _wait_enter(60)
    return 0 if returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
