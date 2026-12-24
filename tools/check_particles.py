# -*- coding: utf-8 -*-
"""Gate: the ``particles`` job mode, job.json to results.npz, end to end.

Run under the **solver Python** (it needs numpy + ``wavesim_solver``)::

    <solver-python> tools/check_particles.py

Two jobs are written into scratch directories and run with ``runner.run_job``:

* a planar diode -- a cathode and an anode the full width of a box with Neumann
  side walls, so the problem is one-dimensional -- with a space-charge-limited
  emitter on the cathode face. The emitted current must be the Child-Langmuir
  current (within 2 %: on this 0.5 mm mesh it reads -1.0 %, converging as the
  mesh is refined, -1.5 / -1.0 / -0.65 % at 1 / 0.5 / 0.25 mm), all of it
  must arrive on the anode, and a monitor plane half way must see all of it;
* the same diode with a fixed-current emitter, no space charge and an external
  magnetic field from a current loop, which must run the magnetostatic solve
  and still deliver ``I·V`` to the anode.

Both check the results.npz layout the workbench reads: ragged trajectories
(``traj_offsets``), hit records and monitor crossings.
"""

import json
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))  # the repository root
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "solver"))  # runner.py

import numpy as np

import runner
import wavesim_solver as ws
from wavesim_solver import particles as wp

DZ = 0.5e-3
GAP = 12e-3
VOLTS = 1000.0
AREA = 9e-6


def _arrays():
    """Diode geometry: cathode (top at z = 1 mm), anode (bottom at 13 mm)."""
    nz = int(round((GAP + 2e-3) / DZ))
    axis = np.arange(5) * 1e-3
    g = ws.set_vacuum(ws.create_grid_rectilinear(axis, axis,
                                                 np.arange(nz + 1) * DZ))
    ws.set_box(g, 0, 4e-3, 0, 4e-3, 0, 1e-3, 1.0, pec=True, name="cathode")
    ws.set_box(g, 0, 4e-3, 0, 4e-3, 1e-3 + GAP, 2e-3 + GAP, 1.0, pec=True,
               name="anode")
    arrays = {k: getattr(g, k) for k in ("eps_x", "eps_y", "eps_z", "mu_x",
                                         "mu_y", "mu_z", "pec_mask", "pec_id")}
    grid = {"Nx": g.Nx, "Ny": g.Ny, "Nz": g.Nz, "dx": 1e-3, "dy": 1e-3,
            "dz": DZ, "x": g.x.tolist(), "y": g.y.tolist(), "z": g.z.tolist()}
    return grid, arrays, dict(g.pec_names)


def _cathode_points(n=12):
    """A 3 x 3 mm patch of the cathode face at z = 1 mm, as n x n start
    points at the centres of equal squares."""
    c = (np.arange(n) + 0.5) * 3e-3 / n
    xs, ys = np.meshgrid(c, c)
    pts = np.column_stack([xs.ravel(), ys.ravel(), np.full(n * n, 1e-3)])
    return {"points": pts.tolist(), "normals": [[0, 0, 1]] * (n * n),
            "areas": [AREA / (n * n)] * (n * n)}


def _job(grid, names, emitter, space_charge, loops=()):
    job = {
        "backend": "numba", "mode": "particles", "steps": 0, "grid": grid,
        "boundary": None, "monitors": {}, "pec_names": names,
        "electrostatic": {"potentials": {"cathode": 0.0, "anode": VOLTS},
                          "boundary": "neumann",
                          "slices": [{"name": "phi", "field": "phi",
                                      "normal": "x", "position": 1.5e-3}]},
        "particles": {
            "emitters": [dict(name="cathode face", species={
                                  "name": "electron",
                                  "charge": wp.ELECTRON.charge,
                                  "mass": wp.ELECTRON.mass},
                              **_cathode_points(), **emitter)],
            "monitors": [{"name": "mid", "origin": [0, 0, 7e-3],
                          "normal": [0, 0, 1], "radius": None}],
            "space_charge": space_charge, "self_magnetic": False,
            "max_iterations": 60, "max_tracks": 20,
        },
    }
    if loops:
        job["magnetostatic"] = {"boundary": "flux_wall", "loops": list(loops)}
    return job


def _run(name, job, arrays):
    workdir = os.path.join(tempfile.gettempdir(), "wavesim_particles_gate", name)
    os.makedirs(workdir, exist_ok=True)
    with open(os.path.join(workdir, "job.json"), "w", encoding="utf-8") as fh:
        json.dump(job, fh, indent=2)
    np.savez_compressed(os.path.join(workdir, "materials.npz"), **arrays)
    summary = runner.run_job(workdir)
    return summary, np.load(os.path.join(workdir, "results.npz"))


def _check(label, ok, detail=""):
    print("  {:44s} {}  {}".format(label, "OK  " if ok else "FAIL", detail))
    return ok


def _layout(data, summary):
    """The ragged trajectories and hit/monitor arrays are consistent."""
    offsets = data["traj_offsets"]
    p = summary["particles"]
    return bool(offsets[0] == 0 and offsets[-1] == data["traj_x"].size
                and np.all(np.diff(offsets) >= 1)
                and data["traj_ids"].size == p["n_recorded"] == offsets.size - 1
                and data["hit_weight"].size == p["n_trajectories"]
                and "pmon_0_ekin_eV" in data.files
                and any(k.startswith("snapshot_") for k in data.files)
                and len(summary.get("snapshots") or []) == 1)


def main():
    grid, arrays, names = _arrays()
    ok = True

    print("\nparticles gate: space-charge-limited planar diode")
    summary, data = _run("scl", _job(grid, names, {"model": "space_charge_limited"},
                                     True), arrays)
    p = summary["particles"]
    i_cl = float(wp.child_langmuir(wp.ELECTRON, VOLTS, GAP)) * AREA
    ok &= _check("converged", p["converged"], "{} iterations".format(p["iterations"]))
    ok &= _check("emitted current = Child-Langmuir (2 %)",
                 abs(p["emitted_current"] / i_cl - 1.0) < 2e-2,
                 "{:.5g} A vs {:.5g} A".format(p["emitted_current"], i_cl))
    ok &= _check("all of it on the anode",
                 abs(p["current_by_target"].get("anode", 0.0)
                     / p["emitted_current"] - 1.0) < 1e-12)
    ok &= _check("monitor sees the whole beam",
                 abs(p["monitors"][0]["net_current"] / p["emitted_current"] - 1.0)
                 < 1e-12)
    ok &= _check("results.npz layout", _layout(data, summary))

    print("\nparticles gate: fixed emitter in an external magnetic field")
    loop = {"name": "coil", "current": 100.0,
            "path": [[1e-3, 1e-3, 7e-3], [2e-3, 1e-3, 7e-3],
                     [2e-3, 2e-3, 7e-3], [1e-3, 2e-3, 7e-3]]}
    summary, data = _run("fixed", _job(grid, names, {"model": "fixed",
                                                     "current": 1e-6},
                                       False, [loop]), arrays)
    p = summary["particles"]
    ok &= _check("magnetic field solved",
                 "magnetostatic_field" in summary)
    ok &= _check("fixed current emitted", abs(p["emitted_current"] - 1e-6) < 1e-18)
    power = p["power_by_target"].get("anode", 0.0)
    ok &= _check("anode power = I * V (0.1 %)",
                 abs(power / (1e-6 * VOLTS) - 1.0) < 1e-3,
                 "{:.6g} W".format(power))
    ok &= _check("trajectories recorded and limited",
                 data["traj_ids"].size == 20)

    print("\nparticles gate: {}".format("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
