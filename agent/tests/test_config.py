import json
import os
from pathlib import Path

import pytest

from wavesim_agent_mcp import config as C

# A real Wavesim Python + repository for the end-to-end set_config check;
# set WAVESIM_TEST_PYTHON / WAVESIM_TEST_REPO to run it on another machine.
REAL_PY = Path(os.environ.get("WAVESIM_TEST_PYTHON", r"C:\Program Files\Python314\python.exe"))
REAL_WAVESIM = Path(os.environ.get("WAVESIM_TEST_REPO",
                                   str(Path(__file__).resolve().parents[2] / "solver")))


def test_config_path_env(isolated_home):
    assert C.config_path() == isolated_home / "config.json"


def test_find_workbench_runner_prefers_combined_checkout(tmp_path):
    mod = tmp_path / "FreeCAD" / "v1-1" / "Mod"
    legacy = mod / "wavesim-workbench" / "solver" / "runner.py"
    combined = mod / "wavesim" / "solver" / "runner.py"
    legacy.parent.mkdir(parents=True)
    combined.parent.mkdir(parents=True)
    legacy.write_text("", encoding="utf-8")
    combined.write_text("", encoding="utf-8")

    assert C.find_workbench_runner(tmp_path) == combined
    combined.unlink()
    assert C.find_workbench_runner(tmp_path) == legacy


def test_defaults_and_token(isolated_home, tmp_path, monkeypatch):
    cfg = C.load_config()
    assert cfg == C.DEFAULTS
    assert C.get_config()["rpc_token"] == ""       # nothing generated here
    # Empty rpc_token falls back to the workbench's bridge_token.
    wb = tmp_path / "wavesim_settings.json"
    wb.write_text(json.dumps({"bridge_token": "x" * 43, "bridge_port": 9875}))
    monkeypatch.setattr(C, "workbench_settings_path", lambda: wb)
    assert C.effective_token() == "x" * 43
    assert C.set_config("rpc_token", "y" * 20)["ok"]
    assert C.effective_token() == "y" * 20
    saved = json.loads((isolated_home / "config.json").read_text())
    assert set(saved) == set(C.KEYS)


def test_generate_token_unique():
    assert C.generate_token() != C.generate_token()


def test_unknown_key():
    r = C.set_config("nope", 1)
    assert r["ok"] is False and r["key"] == "nope" and "unknown key" in r["message"]


@pytest.mark.parametrize("key,value,ok,norm", [
    ("rpc_host", "127.0.0.1", True, "127.0.0.1"),
    ("rpc_host", "0.0.0.0", False, None),
    ("rpc_port", "9876", True, 9876),
    ("rpc_port", 80, False, None),
    ("rpc_port", 70000, False, None),
    ("rpc_port", "abc", False, None),
    ("backend", "NUMBA", True, "numba"),
    ("backend", "cuda", False, None),
    ("rpc_token", "short", False, None),
])
def test_simple_validation(key, value, ok, norm):
    r = C.set_config(key, value)
    assert r["ok"] is ok, r
    if ok:
        assert C.load_config()[key] == norm


def test_path_validation(tmp_path):
    fc = tmp_path / "fc"
    fc.mkdir()
    assert not C.set_config("freecad_bin", str(fc))["ok"]
    (fc / "freecadcmd.exe").write_text("")
    assert C.set_config("freecad_bin", str(fc))["ok"]

    wb = tmp_path / "wb"
    wb.mkdir()
    assert not C.set_config("workbench_path", str(wb))["ok"]
    (wb / "solver").mkdir()
    (wb / "solver" / "runner.py").write_text("")
    (wb / "wavesim_gui").mkdir()
    assert C.set_config("workbench_path", str(wb))["ok"]

    ws = tmp_path / "ws"
    (ws / "wavesim_solver").mkdir(parents=True)
    assert not C.set_config("solver_path", str(ws))["ok"]
    (ws / "wavesim_solver" / "__init__.py").write_text("")
    assert C.set_config("solver_path", str(ws))["ok"]

    assert not C.set_config("solver_path", str(tmp_path / "missing"))["ok"]
    assert not C.set_config("wavesim_python", str(tmp_path / "python.exe"))["ok"]

    pr = tmp_path / "projects" / "nested"
    r = C.set_config("projects_root", str(pr))
    assert r["ok"] and pr.is_dir() and list(pr.iterdir()) == []

    assert C.set_config("ngspice_dll", "")["ok"]
    assert not C.set_config("ngspice_dll", str(tmp_path / "ngspice.dll"))["ok"]
    cfg = C.load_config()
    assert cfg["freecad_bin"] == str(fc) and cfg["projects_root"] == str(pr)


def test_projects_root_not_writable(tmp_path):
    f = tmp_path / "file"
    f.write_text("x")
    assert not C.set_config("projects_root", str(f / "sub"))["ok"]


@pytest.mark.skipif(not (REAL_PY.is_file() and (REAL_WAVESIM / "wavesim_solver" / "__init__.py")
                         .is_file()), reason="real Wavesim Python not installed")
def test_real_wavesim_python():
    assert C.set_config("solver_path", str(REAL_WAVESIM))["ok"]
    r = C.set_config("wavesim_python", str(REAL_PY))
    assert r["ok"], r
    assert "wavesim" in r["message"] and "numpy" in r["message"]


def test_wavesim_python_import_failure(tmp_path):
    import sys
    ws = tmp_path / "ws"
    (ws / "wavesim_solver").mkdir(parents=True)
    (ws / "wavesim_solver" / "__init__.py").write_text("raise ImportError('broken wavesim_solver')\n")
    assert C.set_config("solver_path", str(ws))["ok"]
    r = C.set_config("wavesim_python", sys.executable)
    assert not r["ok"]
    # numpy is not in the harness venv either; any import failure is reported
    assert "imports failed" in r["message"]


def test_read_workbench_settings_and_compare(tmp_path):
    s = tmp_path / "wavesim_settings.json"
    s.write_text(json.dumps({"wavesim_python": "C:/Program Files/Python314/python.exe",
                             "solver_path": "C:/Users/X/Desktop/Wavesim",
                             "ngspice_dll": "", "backend": "numba", "colormap_bands": 12}))
    ws = C.read_workbench_settings(s)
    assert "colormap_bands" not in ws and ws["backend"] == "numba"
    cfg = dict(C.DEFAULTS, wavesim_python=r"c:\program files\python314\python.exe",
               solver_path=r"C:\Users\X\Desktop\Other", backend="auto",
               ngspice_dll=r"C:\ng.dll")
    diffs = C.compare_with_workbench(cfg, ws)
    assert {d["key"] for d in diffs} == {"solver_path", "backend"}
    assert C.read_workbench_settings(tmp_path / "missing.json") == {}


def test_example_config_has_all_keys():
    example = Path(__file__).resolve().parents[1] / "config.example.json"
    data = json.loads(example.read_text(encoding="utf-8"))
    assert set(data) == set(C.KEYS)
    assert data["rpc_host"] == "127.0.0.1" and data["rpc_port"] == 9875
    assert os.environ["USERNAME"].lower() not in example.read_text().lower() \
        if os.environ.get("USERNAME") else True
