# -*- coding: utf-8 -*-
"""Re-record the runner outputs that ``tests/test_progress.py`` parses.

The progress parser is only as good as the logs it was tested against, so these
are *real* ``runner.py`` outputs rather than hand-written imitations. Run under
the **Wavesim Python** (it needs numpy to write ``materials.npz``)::

    <wavesim_python> tests/data/record_runner_logs.py [--runner PATH] [--wavesim-path DIR]

Both paths default to the workbench's own ``wavesim_settings.json`` (found under
``%APPDATA%\\FreeCAD``), so no machine-specific path lives here. For each case it
writes ``<case>.log`` (stdout+stderr merged, as ``run.log`` holds them),
``<case>.summary.json`` and ``<case>.returncode`` next to this file.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DX = 1.0e-3


def _settings():
    appdata = os.environ.get("APPDATA", "")
    for path in glob.glob(os.path.join(appdata, "FreeCAD", "**", "wavesim_settings.json"),
                          recursive=True):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            continue
    return {}


def fdtd_job(steps, n=16):
    """A small PML-bounded vacuum box with a Gaussian point source."""
    return {
        "backend": "numba",
        "steps": steps,
        "grid": {"Nx": n, "Ny": n, "Nz": n, "dx": DX, "dy": DX, "dz": DX},
        "boundary": {"d_pml": 4, "faces": ["x0", "x1", "y0", "y1", "z0", "z1"],
                     "pec_faces": []},
        "source": {"component": "Ez", "x": n / 2 * DX, "y": n / 2 * DX, "z": n / 2 * DX,
                   "excitation": {"type": "gaussian", "fmax": 30.0e9, "amplitude": 1.0}},
        "monitors": {"energy": {"full": False, "interior": True}},
    }


def _es_job_and_materials(n=16):
    shape = (n, n, n)
    pec = np.zeros(shape, dtype=bool)
    pec_id = np.zeros(shape, dtype=np.int32)
    pec[5:7, 5:11, 5:11] = True
    pec_id[5:7, 5:11, 5:11] = 1
    pec[9:11, 5:11, 5:11] = True
    pec_id[9:11, 5:11, 5:11] = 2
    ones = np.ones(shape, dtype=np.float64)
    materials = {"eps_x": ones, "eps_y": ones, "eps_z": ones,
                 "mu_x": ones, "mu_y": ones, "mu_z": ones,
                 "pec_mask": pec, "pec_id": pec_id}
    job = {
        "backend": "numba",
        "mode": "electrostatic",
        "steps": 0,
        "pec_names": {"plate_a": 1, "plate_b": 2},
        "grid": {"Nx": n, "Ny": n, "Nz": n, "dx": DX, "dy": DX, "dz": DX},
        "boundary": None,
        "source": None,
        "electrostatic": {"potentials": {"plate_a": 1.0, "plate_b": 0.0},
                          "boundary": "ground", "capacitance": True, "method": "auto"},
        "monitors": {},
    }
    return job, materials


def _run(case, job, python, runner, wavesim_path, materials=None, corrupt_npz=False):
    work = os.path.join(HERE, "_work", case)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    job["wavesim_path"] = wavesim_path
    with open(os.path.join(work, "job.json"), "w", encoding="utf-8") as fh:
        json.dump(job, fh, indent=2)
    if materials is not None:
        np.savez(os.path.join(work, "materials.npz"), **materials)
    if corrupt_npz:
        with open(os.path.join(work, "materials.npz"), "wb") as fh:
            fh.write(b"PK\x03\x04 this is not a zip archive")
    proc = subprocess.run([python, "-u", runner, work], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, cwd=work)
    # Strip the machine-specific workdir so the committed logs carry no local paths.
    text = proc.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    for path in (work, wavesim_path, os.path.dirname(runner), sys.base_prefix,
                 os.path.expanduser("~")):
        text = text.replace(path, "<path>").replace(path.replace("\\", "/"), "<path>")
    with open(os.path.join(HERE, case + ".log"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    with open(os.path.join(HERE, case + ".returncode"), "w", encoding="utf-8") as fh:
        fh.write(str(proc.returncode))
    summary_path = os.path.join(work, "summary.json")
    if os.path.isfile(summary_path):
        shutil.copyfile(summary_path, os.path.join(HERE, case + ".summary.json"))
    print("{}: returncode {}, {} log lines".format(case, proc.returncode,
                                                  len(text.splitlines())))


def main():
    settings = _settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", default=None)
    ap.add_argument("--wavesim-path", default=settings.get("wavesim_path"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--cases", nargs="*", default=["fdtd_ok", "fdtd_fail_corrupt_npz", "es_ok"])
    args = ap.parse_args()
    runner = args.runner
    if runner is None:
        root = os.path.join(os.environ.get("APPDATA", ""), "FreeCAD")
        hits = []
        for folder in ("wavesim", "wavesim-workbench"):
            hits.extend(glob.glob(os.path.join(root, "*", "Mod", folder, "runner.py")))
        if not hits:
            sys.exit("runner.py not found; pass --runner")
        runner = hits[0]
    if not args.wavesim_path:
        sys.exit("wavesim repo not found; pass --wavesim-path")
    wavesim_path = os.path.normpath(args.wavesim_path)

    if "fdtd_ok" in args.cases:
        _run("fdtd_ok", fdtd_job(300), args.python, runner, wavesim_path)
    if "fdtd_fail_corrupt_npz" in args.cases:
        _run("fdtd_fail_corrupt_npz", fdtd_job(300), args.python, runner, wavesim_path,
             corrupt_npz=True)
    if "es_ok" in args.cases:
        job, materials = _es_job_and_materials()
        _run("es_ok", job, args.python, runner, wavesim_path, materials=materials)
    shutil.rmtree(os.path.join(HERE, "_work"), ignore_errors=True)


if __name__ == "__main__":
    main()
