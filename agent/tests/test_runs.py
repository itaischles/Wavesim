"""Tests for runs.py: run_state.json handling, process liveness, launch/cancel.

The integration tests at the bottom open real console windows and run the real
workbench runner, so they are opt-in: set ``WAVESIM_RUN_INTEGRATION=1``. They
find the Wavesim Python and runner.py through ``WAVESIM_SOLVER_PYTHON`` and
``WAVESIM_RUNNER``, or else the workbench's ``wavesim_settings.json`` and
``Mod\\wavesim`` under ``%APPDATA%\\FreeCAD``.
"""

import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from wavesim_agent_mcp import config, progress, runs

HERE = Path(__file__).parent


@pytest.fixture
def run_dir(tmp_path):
    path = (tmp_path / "run").resolve()
    path.mkdir()
    yield path
    state = runs.read_state(path)
    if state.get("pid"):
        runs.kill_tree(state["pid"], state.get("pid_created"))
        runs.wait_pid(state["pid"], 10, state.get("pid_created"))


# --------------------------------------------------------------------------- state files

def test_read_state_missing_is_empty(run_dir):
    assert runs.read_state(run_dir) == {}


def test_create_and_update_state_atomic(run_dir):
    st = runs.create_state(run_dir, "runs/a", mode="electrostatic", steps=None)
    assert st["state"] == "exporting" and st["cancel_requested"] is False
    new = runs.update_state(run_dir, state="starting", pid=12)
    assert new["run_id"] == "runs/a" and new["pid"] == 12 and new["mode"] == "electrostatic"
    assert runs.read_state(run_dir) == new
    assert [p.name for p in run_dir.iterdir()] == ["run_state.json"]  # no temp files left


def test_cancel_before_launch(run_dir):
    runs.create_state(run_dir, "runs/a")
    st = runs.cancel(run_dir)
    assert st["state"] == "cancelled" and st["cancel_requested"] is True
    (run_dir / "job.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError):
        runs.launch(run_dir, sys.executable, "runner.py", "t")


def test_launch_requires_job_json(run_dir):
    with pytest.raises(FileNotFoundError):
        runs.launch(run_dir, sys.executable, "runner.py", "t")


def test_chain_launch_needs_chain_json_and_passes_the_flag(run_dir):
    (run_dir / "job.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="chain.json"):
        runs.launch(run_dir, sys.executable, "runner.py", "t", chain=True)
    cmd = runs.wrapper_command(run_dir, sys.executable, "runner.py", "t", chain=True)
    assert "--chain" in cmd
    assert "--chain" not in runs.wrapper_command(run_dir, sys.executable,
                                                 "runner.py", "t")


# --------------------------------------------------------------------------- liveness

def test_is_alive_self():
    me = os.getpid()
    created = runs.process_create_time(me)
    assert created
    assert runs.is_alive(me)
    assert runs.is_alive(me, created)
    assert not runs.is_alive(me, created + 1)          # recycled-pid guard
    assert not runs.is_alive(me, image_prefix="definitely-not-this")
    assert not runs.is_alive(None)


def test_is_alive_dead_process():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    created = runs.process_create_time(proc.pid)
    proc.wait()
    assert not runs.is_alive(proc.pid, created)


def test_kill_tree_kills_children():
    code = ("import subprocess, sys, time; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            "time.sleep(60)")
    proc = subprocess.Popen([sys.executable, "-c", code])
    try:
        deadline = time.monotonic() + 15
        kids = []
        while not kids and time.monotonic() < deadline:
            kids = runs.child_pids(proc.pid)
            time.sleep(0.1)
        assert kids
        created = runs.process_create_time(proc.pid)
        killed = runs.kill_tree(proc.pid, created)
        assert proc.pid in killed and kids[0] in killed
        assert runs.wait_pid(kids[0], 5)
        proc.wait(5)
    finally:
        if proc.poll() is None:
            proc.kill()


# --------------------------------------------------------------------------- integration

def _settings():
    for path in glob.glob(os.path.join(os.environ.get("APPDATA", ""), "FreeCAD", "**",
                                       "wavesim_settings.json"), recursive=True):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            continue
    return {}


def _tools():
    s = _settings()
    python = os.environ.get("WAVESIM_SOLVER_PYTHON") or s.get("solver_python")
    runner = os.environ.get("WAVESIM_RUNNER")
    if not runner:
        found = config.find_workbench_runner()
        runner = str(found) if found else None
    if not (python and runner and os.path.isfile(python)):
        return None
    return {"python": os.path.normpath(python), "runner": os.path.normpath(runner)}


integration = pytest.mark.skipif(
    os.environ.get("WAVESIM_RUN_INTEGRATION") != "1" or sys.platform != "win32",
    reason="opens console windows and runs the solver; set WAVESIM_RUN_INTEGRATION=1")


def _job(steps, n):
    dx = 1.0e-3
    return {
        "backend": "numba", "steps": steps,
        "grid": {"Nx": n, "Ny": n, "Nz": n, "dx": dx, "dy": dx, "dz": dx},
        "boundary": {"d_pml": 4, "faces": ["x0", "x1", "y0", "y1", "z0", "z1"],
                     "pec_faces": []},
        "source": {"component": "Ez", "x": n / 2 * dx, "y": n / 2 * dx, "z": n / 2 * dx,
                   "excitation": {"type": "gaussian", "fmax": 30.0e9, "amplitude": 1.0}},
        "monitors": {"energy": {"full": False, "interior": True}},
    }


def _launch(run_dir, steps, n):
    tools = _tools()
    if tools is None:
        pytest.skip("Wavesim Python / runner.py not found")
    runs.create_state(run_dir, "runs/" + run_dir.name, steps=steps)
    (run_dir / "job.json").write_text(json.dumps(_job(steps, n)),
                                      encoding="utf-8")
    return runs.launch(run_dir, tools["python"], tools["runner"], "wavesim test " + run_dir.name)


def _wait_running(run_dir, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        p = progress.get_progress(run_dir)
        if p["state"] == "running" and (p["percent"] or 0) > 0:
            return p
        assert p["state"] in ("starting", "running"), p
        time.sleep(0.5)
    pytest.fail("run never reached running with percent > 0")


def _python_processes_mentioning(text):
    """PIDs of python processes whose command line contains *text* (via CIM)."""
    script = ("Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | "
              "Where-Object { $_.CommandLine -and $_.CommandLine.Contains($env:NEEDLE) } | "
              "ForEach-Object { $_.ProcessId }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True,
                         text=True, env=dict(os.environ, NEEDLE=str(text)), timeout=60)
    return [int(x) for x in out.stdout.split()]


def _runner_child(wrapper_pid):
    kids = runs.child_pids(wrapper_pid)
    pythons = [k for k in kids if runs.is_alive(k)]  # image name starts with "python"
    assert len(pythons) == 1, kids
    return pythons[0]


@integration
def test_integration_cancel_kills_solver(run_dir):
    pid = _launch(run_dir, steps=3000, n=64)
    p = _wait_running(run_dir)
    assert 0 < p["percent"] < 100 and p["pid"] == pid
    child = _runner_child(pid)
    assert _python_processes_mentioning(run_dir)  # sanity: the probe sees the run

    st = runs.cancel(run_dir)
    assert st["state"] == "cancelled" and st["cancel_requested"]
    assert runs.wait_pid(child, 10)
    p = progress.get_progress(run_dir)
    assert p["state"] == "cancelled"
    assert not (run_dir / "exit.json").exists()
    assert "[wrapper] cancelled" in (run_dir / "run.log").read_text(encoding="utf-8")
    assert _python_processes_mentioning(run_dir) == []


@integration
def test_integration_wrapper_death_kills_solver(run_dir):
    """TerminateProcess on the wrapper alone (what closing the window amounts to)."""
    pid = _launch(run_dir, steps=3000, n=64)
    _wait_running(run_dir)
    child = _runner_child(pid)
    created = runs.read_state(run_dir)["pid_created"]

    assert runs._terminate(pid, created)          # the wrapper only, not the tree
    assert runs.wait_pid(pid, 10, created)
    assert runs.wait_pid(child, 10), "runner survived its wrapper: job object not effective"
    assert _python_processes_mentioning(run_dir) == []
    p = progress.get_progress(run_dir)
    assert p["state"] == "cancelled" and not p["cancel_requested"]
    assert not (run_dir / "exit.json").exists()


_CLOSE_HELPER = r"""
import ctypes, sys
k = ctypes.WinDLL("kernel32", use_last_error=True)
u = ctypes.WinDLL("user32", use_last_error=True)
k.GetConsoleWindow.restype = ctypes.c_void_p
u.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
u.GetClassNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
k.FreeConsole()
if not k.AttachConsole(int(sys.argv[1])):
    sys.exit(3)
hwnd = k.GetConsoleWindow()
k.FreeConsole()
if not hwnd:
    sys.exit(4)
name = ctypes.create_unicode_buffer(256)
u.GetClassNameW(hwnd, name, 256)
if name.value != "ConsoleWindowClass":
    sys.exit(6)  # a pseudo-console (Windows Terminal) window ignores WM_CLOSE
sys.exit(0 if u.PostMessageW(hwnd, 0x0010, None, None) else 5)
"""


def _launch_in_conhost(run_dir, steps, n):
    """Like runs.launch, but in an explicit classic conhost window.

    With Windows Terminal as the default terminal, CREATE_NEW_CONSOLE opens a
    tab whose console window is a pseudo window that cannot be closed
    programmatically; ``conhost.exe <cmd>`` gives a real window to WM_CLOSE.
    """
    tools = _tools()
    if tools is None:
        pytest.skip("Wavesim Python / runner.py not found")
    conhost = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "conhost.exe")
    runs.create_state(run_dir, "runs/" + run_dir.name, steps=steps)
    (run_dir / "job.json").write_text(json.dumps(_job(steps, n)),
                                      encoding="utf-8")
    cmd = [conhost] + runs.wrapper_command(run_dir, tools["python"], tools["runner"],
                                           "wavesim close test")
    host = subprocess.Popen(cmd, cwd=str(run_dir))
    deadline = time.monotonic() + 15
    wrappers = []
    while not wrappers and time.monotonic() < deadline:
        wrappers = [k for k in runs.child_pids(host.pid) if runs.is_alive(k)]
        time.sleep(0.1)
    assert len(wrappers) == 1
    pid = wrappers[0]
    runs.update_state(run_dir, state="starting", pid=pid,
                      pid_created=runs.process_create_time(pid), started_at=runs.now_iso(),
                      cancel_requested=False)
    return host, pid


@integration
def test_integration_close_console_window_kills_solver(run_dir):
    """Really close the wrapper's console window (WM_CLOSE -> CTRL_CLOSE_EVENT)."""
    host, pid = _launch_in_conhost(run_dir, steps=3000, n=64)
    _wait_running(run_dir)
    child = _runner_child(pid)
    created = runs.read_state(run_dir)["pid_created"]

    helper = subprocess.run([sys.executable, "-c", _CLOSE_HELPER, str(pid)],
                            creationflags=subprocess.CREATE_NO_WINDOW, timeout=30)
    assert helper.returncode == 0, "could not post WM_CLOSE (code {})".format(helper.returncode)
    assert runs.wait_pid(pid, 15, created), "wrapper survived closing its window"
    assert runs.wait_pid(child, 10), "runner survived closing the window"
    host.wait(10)
    assert _python_processes_mentioning(run_dir) == []
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    assert "[wrapper] cancelled (window closed)" in log
    assert not (run_dir / "exit.json").exists()
    assert progress.get_progress(run_dir)["state"] == "cancelled"


@integration
def test_integration_console_host_lost_kills_solver(run_dir):
    """Kill the console host (conhost/pty) of a runs.launch()ed run: the watchdog stops it."""
    pid = _launch(run_dir, steps=3000, n=64)
    _wait_running(run_dir)
    child = _runner_child(pid)
    created = runs.read_state(run_dir)["pid_created"]
    hosts = []
    for k in runs.child_pids(pid):
        if runs.is_alive(k, image_prefix="conhost"):
            hosts.append(k)
    assert len(hosts) == 1
    assert runs._terminate(hosts[0])
    assert runs.wait_pid(pid, 15, created), "wrapper survived losing its console"
    assert runs.wait_pid(child, 10), "runner survived losing the console"
    assert _python_processes_mentioning(run_dir) == []
    assert "[wrapper] cancelled (console lost)" in (run_dir / "run.log").read_text(
        encoding="utf-8")
    assert progress.get_progress(run_dir)["state"] == "cancelled"


@integration
def test_integration_short_run_finishes(run_dir):
    _launch(run_dir, steps=300, n=16)
    p = runs.wait(run_dir, timeout=180, poll=0.5)
    assert p["state"] == "finished", p
    assert p["percent"] == 100.0 and p["returncode"] == 0
    assert p["summary"]["ok"] is True and p["done"]["steps"] == 300
    exit_info = json.loads((run_dir / "exit.json").read_text(encoding="utf-8"))
    assert exit_info["returncode"] == 0 and exit_info["wall_s"] > 0
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    assert "PROGRESS 150/300" in log and "\nDONE steps=300" in log
    assert "[wrapper] runner exited with code 0" in log
    st = runs.read_state(run_dir)
    assert st["state"] == "finished" and st["finished_at"]
