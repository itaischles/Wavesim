"""Unit tests for progress.parse_log / get_progress over real recorded runner logs.

The logs in tests/data were produced by the real workbench runner.py (see
tests/data/record_runner_logs.py); the run folders around them are synthetic,
and the wrapper's liveness is injected so no process is involved.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from wavesim_agent_mcp import progress, runs

DATA = Path(__file__).parent / "data"
T0 = datetime(2026, 11, 2, 10, 0, 0).astimezone()


def _log(name):
    return (DATA / name).read_text(encoding="utf-8")


@pytest.fixture
def run_dir(tmp_path):
    path = tmp_path / "run"
    path.mkdir()
    return path


def _make(run_dir, *, state="starting", log=None, exit_rc=None, summary=None,
          cancel=False, pid=4242):
    runs.write_json_atomic(run_dir / "run_state.json", {
        "run_id": "runs/x", "kind": "run", "state": state, "pid": pid, "pid_created": 1,
        "created_at": T0.isoformat(), "started_at": T0.isoformat(), "finished_at": None,
        "steps": 300, "mode": "fdtd", "solver": "numba", "cancel_requested": cancel})
    if log is not None:
        (run_dir / "run.log").write_text(log, encoding="utf-8")
    if exit_rc is not None:
        runs.write_json_atomic(run_dir / "exit.json", {
            "returncode": exit_rc, "finished_at": (T0 + timedelta(seconds=12)).isoformat(),
            "wall_s": 12.0})
    if summary is not None:
        (run_dir / "summary.json").write_text(summary, encoding="utf-8")


def alive(pid, created):
    return True


def dead(pid, created):
    return False


# --------------------------------------------------------------------------- parse_log

def test_parse_fdtd_ok():
    info = progress.parse_log(_log("fdtd_ok.log"))
    assert (info.progress_n, info.progress_total) == (300, 300)
    assert info.done["steps"] == 300
    assert info.done["dt"] == pytest.approx(1.907e-12)
    assert info.done["wall"] > 0
    assert info.last_status.startswith("Running FDTD simulation")
    assert info.traceback_tail is None
    assert not info.cancelled_marker
    assert info.runner_output


def test_parse_failure_traceback():
    info = progress.parse_log(_log("fdtd_fail_corrupt_npz.log"))
    assert info.done is None
    tail = info.traceback_tail.splitlines()
    assert tail[0].startswith("Traceback")
    assert tail[-1] == "zipfile.BadZipFile: File is not a zip file"
    assert len(tail) <= progress.TRACEBACK_LINES


def test_parse_electrostatic_thousandths():
    info = progress.parse_log(_log("es_ok.log"))
    assert (info.progress_n, info.progress_total) == (1000, 1000)
    assert info.done["steps"] == 0
    assert info.last_status == "Saving electrostatic results..."


def test_parse_partial_and_wrapper_lines():
    text = "[wrapper] starting runner: x\nSTATUS Loading\nPROGRESS 30/300\n[wrapper] cancelled (window closed)\n"
    info = progress.parse_log(text)
    assert (info.progress_n, info.progress_total) == (30, 300)
    assert info.cancelled_marker
    assert info.traceback_tail is None


def test_parse_error_line_without_traceback():
    info = progress.parse_log("STATUS x\nValueError: bad grid\nmore context\n")
    assert info.traceback_tail.startswith("ValueError: bad grid")


def test_parse_long_traceback_is_capped():
    text = "Traceback (most recent call last)\n" + "".join(
        "  frame {}\n".format(i) for i in range(100)) + "RuntimeError: boom\n"
    tail = progress.parse_log(text).traceback_tail.splitlines()
    assert len(tail) == progress.TRACEBACK_LINES
    assert tail[-1] == "RuntimeError: boom"


# --------------------------------------------------------------------------- get_progress

def test_exporting(run_dir):
    _make(run_dir, state="exporting", pid=None)
    assert progress.get_progress(run_dir, now=T0, is_alive=alive)["state"] == "exporting"


def test_starting_without_runner_output(run_dir):
    _make(run_dir, log="[wrapper] starting runner: x\n")
    p = progress.get_progress(run_dir, now=T0 + timedelta(seconds=2), is_alive=alive)
    assert p["state"] == "starting"
    assert p["percent"] is None and p["elapsed_s"] == 2.0


def test_running_percent_and_eta(run_dir):
    lines = _log("fdtd_ok.log").splitlines()
    partial = "\n".join(lines[:lines.index("PROGRESS 75/300") + 1]) + "\n"
    _make(run_dir, log=partial)
    p = progress.get_progress(run_dir, now=T0 + timedelta(seconds=10), is_alive=alive)
    assert p["state"] == "running"
    assert p["percent"] == 25.0
    assert p["progress"] == [75, 300]
    assert p["eta_s"] == pytest.approx(30.0)  # 10 s for 75 steps -> 30 s for 225
    assert runs.read_state(run_dir)["state"] == "running"
    # A second sample uses the rate since the first one: 75 more steps in 5 s.
    partial2 = "\n".join(lines[:lines.index("PROGRESS 150/300") + 1]) + "\n"
    (run_dir / "run.log").write_text(partial2, encoding="utf-8")
    p = progress.get_progress(run_dir, now=T0 + timedelta(seconds=15), is_alive=alive)
    assert p["percent"] == 50.0
    assert p["eta_s"] == pytest.approx(10.0)


def test_running_electrostatic_percent(run_dir):
    lines = _log("es_ok.log").splitlines()
    _make(run_dir, log="\n".join(lines[:lines.index("PROGRESS 666/1000") + 1]) + "\n")
    p = progress.get_progress(run_dir, now=T0 + timedelta(seconds=3), is_alive=alive)
    assert p["state"] == "running" and p["percent"] == 66.6


def test_finished(run_dir):
    _make(run_dir, state="running", log=_log("fdtd_ok.log"), exit_rc=0,
          summary=(DATA / "fdtd_ok.summary.json").read_text(encoding="utf-8"))
    p = progress.get_progress(run_dir, now=T0 + timedelta(seconds=60), is_alive=dead)
    assert p["state"] == "finished" and p["percent"] == 100.0
    assert p["returncode"] == 0 and p["elapsed_s"] == 12.0
    assert p["summary"]["ok"] is True and p["summary"]["Nx"] == 16
    assert "pml_faces" not in p["summary"]
    assert p["done"]["steps"] == 300
    st = runs.read_state(run_dir)
    assert st["state"] == "finished" and st["returncode"] == 0 and st["finished_at"]


def test_finished_electrostatic(run_dir):
    _make(run_dir, log=_log("es_ok.log"), exit_rc=0,
          summary=(DATA / "es_ok.summary.json").read_text(encoding="utf-8"))
    p = progress.get_progress(run_dir, is_alive=dead)
    assert p["state"] == "finished" and p["progress"] == [1000, 1000]


def test_failed_with_traceback(run_dir):
    _make(run_dir, log=_log("fdtd_fail_corrupt_npz.log"), exit_rc=1,
          summary=(DATA / "fdtd_fail_corrupt_npz.summary.json").read_text(encoding="utf-8"))
    p = progress.get_progress(run_dir, is_alive=dead)
    assert p["state"] == "failed" and p["returncode"] == 1
    assert "BadZipFile" in p["error_tail"]
    assert p["summary"] == {"ok": False, "error": "BadZipFile: File is not a zip file"}
    assert runs.read_state(run_dir)["state"] == "failed"


def test_exit_zero_but_summary_not_ok_is_failed(run_dir):
    _make(run_dir, log="STATUS x\n", exit_rc=0, summary='{"ok": false, "error": "E: x"}')
    p = progress.get_progress(run_dir, is_alive=dead)
    assert p["state"] == "failed" and p["error_tail"] == "E: x"


def test_nonzero_exit_with_cancel_requested_is_cancelled(run_dir):
    _make(run_dir, log=_log("fdtd_fail_corrupt_npz.log"), exit_rc=1, cancel=True)
    assert progress.get_progress(run_dir, is_alive=dead)["state"] == "cancelled"


def test_dead_wrapper_no_exit_no_traceback_is_cancelled(run_dir):
    lines = _log("fdtd_ok.log").splitlines()
    _make(run_dir, log="\n".join(lines[:20]) + "\n")
    p = progress.get_progress(run_dir, now=T0 + timedelta(seconds=5), is_alive=dead)
    assert p["state"] == "cancelled" and p["error_tail"] is None
    st = runs.read_state(run_dir)
    assert st["state"] == "cancelled" and st["finished_at"]


def test_dead_wrapper_with_marker_is_cancelled_even_with_traceback(run_dir):
    _make(run_dir, log=_log("fdtd_fail_corrupt_npz.log") + "[wrapper] cancelled (window closed)\n")
    assert progress.get_progress(run_dir, is_alive=dead)["state"] == "cancelled"


def test_dead_wrapper_with_traceback_is_failed(run_dir):
    _make(run_dir, log=_log("fdtd_fail_corrupt_npz.log"))
    p = progress.get_progress(run_dir, is_alive=dead)
    assert p["state"] == "failed" and p["error_tail"].startswith("Traceback")


def test_persisted_terminal_state_wins(run_dir):
    _make(run_dir, state="cancelled", log="PROGRESS 3/300\n")
    assert progress.get_progress(run_dir, is_alive=alive)["state"] == "cancelled"


def test_missing_folder_contents(run_dir):
    p = progress.get_progress(run_dir, is_alive=dead)
    assert p["state"] == "starting" and p["percent"] is None
