"""``check_environment``: a per-item pass/fail checklist with fix hints."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import config
from .rpc_client import BridgeError, BridgeUnavailable, EXPECTED_API_VERSION, RpcClient

_PROBE = r"""
import importlib, json, sys
p = sys.argv[1] if len(sys.argv) > 1 else ''
if p: sys.path.insert(0, p)
out = {"python": sys.version.split()[0]}
for name in ("wavesim_solver", "numpy", "scipy", "numba", "matplotlib", "PIL", "PySpice"):
    try:
        mod = importlib.import_module(name)
        out[name] = str(getattr(mod, "__version__", "ok"))
    except Exception as exc:
        out[name] = "MISSING: " + type(exc).__name__ + ": " + str(exc)[:120]
print(json.dumps(out))
"""

REQUIRED_MODULES = ("wavesim_solver", "numpy", "scipy", "numba", "matplotlib", "PIL")


def _item(name, ok, detail, fix="", optional=False):
    return {"item": name, "ok": bool(ok), "optional": optional, "detail": detail,
            "fix": "" if ok else fix}


def _workbench_version(path: Path) -> str | None:
    try:
        text = (path / "wavesim_gui" / "__init__.py").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)", text)
    return m.group(1) if m else None


def check_environment() -> dict:
    cfg = config.get_config()
    items = []
    fc = Path(cfg.get("freecad_bin") or "")
    fc_ok = bool(cfg.get("freecad_bin")) and ((fc / "FreeCAD.exe").is_file()
                                              or (fc / "freecad.exe").is_file())
    items.append(_item("FreeCAD found", fc_ok, str(fc) if cfg.get("freecad_bin") else "not set",
                       "set_config('freecad_bin', '<FreeCAD 1.1>\\bin')"))

    wb = Path(cfg.get("workbench_path") or "")
    wb_ok = bool(cfg.get("workbench_path")) and (wb / "solver" / "runner.py").is_file()
    version = _workbench_version(wb) if wb_ok else None
    has_bridge = wb_ok and (wb / "wavesim_gui" / "bridge.py").is_file() and \
        (wb / "solver" / "exporter.py").is_file()
    items.append(_item(
        "Workbench found (with Agent bridge)", wb_ok and has_bridge,
        "{} (version {})".format(wb, version) if wb_ok else "not set or no solver/runner.py",
        "set_config('workbench_path', '%APPDATA%\\FreeCAD\\v1-1\\Mod\\wavesim') "
        "(legacy Mod\\wavesim-workbench remains supported; needs bridge.py and exporter.py)"))

    token = config.effective_token(cfg)
    port = config.effective_port(cfg)
    if not token:
        items.append(_item("Agent bridge reachable", False, "no token",
                           "In FreeCAD: Wavesim -> Agent Bridge On/Off (generates the token); "
                           "or set_config('rpc_token', ...) from Wavesim -> Settings"))
    else:
        try:
            info = RpcClient("127.0.0.1", port, token).check_versions()
            items.append(_item("Agent bridge reachable, token valid, versions match", True,
                               "127.0.0.1:{} workbench {} API {} FreeCAD {}".format(
                                   port, info.get("workbench_version"),
                                   info.get("api_version"), info.get("freecad_version"))))
        except BridgeUnavailable as exc:
            items.append(_item("Agent bridge reachable", False, str(exc).split(".")[0],
                               "Start FreeCAD and switch on Wavesim -> Agent Bridge On/Off; "
                               "check rpc_port matches Wavesim -> Settings"))
        except BridgeError as exc:
            fix = ("Copy the token from Wavesim -> Settings into set_config('rpc_token', ...)"
                   if exc.error_type == "AuthError" else
                   "Update the workbench/harness so both use API {}".format(
                       EXPECTED_API_VERSION))
            items.append(_item("Agent bridge token/version", False, str(exc), fix))

    py = cfg.get("wavesim_python") or ""
    probe = {}
    if py and Path(py).is_file():
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        try:
            proc = subprocess.run([py, "-c", _PROBE, cfg.get("solver_path") or ""],
                                  capture_output=True, text=True, timeout=120,
                                  creationflags=flags)
            import json
            probe = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception as exc:  # noqa: BLE001
            probe = {"error": str(exc)}
    for mod in REQUIRED_MODULES:
        value = probe.get(mod, "not checked (wavesim_python not set)" if not py else
                          probe.get("error", "?"))
        ok = bool(value) and not str(value).startswith(("MISSING", "not checked", "?"))
        fix = ("set_config('wavesim_python', ...) and set_config('solver_path', ...)"
               if mod == "wavesim_solver" else
               '"{}" -m pip install --user {}'.format(
                   py or "<wavesim python>", "pillow" if mod == "PIL" else mod))
        items.append(_item("Wavesim Python imports {}".format(mod), ok, value, fix))
    if probe.get("python"):
        items.append(_item("Wavesim Python version", True, probe["python"]))

    items.append(_item("CUDA backend", True,
                       "not applicable: Wavesim has no CUDA backend (numba/numpy only)",
                       optional=True))
    pyspice = probe.get("PySpice", "")
    ngspice = cfg.get("ngspice_dll") or ""
    items.append(_item("SPICE co-simulation (PySpice + ngspice)",
                       bool(pyspice) and not str(pyspice).startswith("MISSING")
                       and (not ngspice or Path(ngspice).is_file()),
                       "PySpice: {}; ngspice_dll: {}".format(pyspice or "?", ngspice or "unset"),
                       "Only needed for SPICE ports: pip install PySpice in the Wavesim Python "
                       "and set_config('ngspice_dll', ...)", optional=True))
    ff = shutil.which("ffmpeg")
    items.append(_item("ffmpeg (MP4 animations)", bool(ff), ff or "not on PATH",
                       "Optional: install ffmpeg and put it on PATH; GIFs work without it",
                       optional=True))

    root = cfg.get("projects_root") or ""
    if root:
        res = config.validate_value("projects_root", root, cfg)
        items.append(_item("Projects root writable", res["ok"], res["value"], res["message"]))
    else:
        items.append(_item("Projects root writable", False, "not set",
                           "set_config('projects_root', '<folder for agent projects>')"))

    disagreements = config.compare_with_workbench(cfg)
    items.append(_item("Agent config agrees with workbench settings", not disagreements,
                       disagreements or "consistent",
                       "Align the values (set_config here or Wavesim -> Settings in FreeCAD); "
                       "the agent never changes FreeCAD's settings itself"))

    required_failed = [i["item"] for i in items if not i["ok"] and not i["optional"]]
    return {"ok": not required_failed, "failed": required_failed, "items": items,
            "config_path": str(config.config_path())}
