"""Run a benchmark case through the ``wavesim_solver`` API over its mesh sweep.

    <solver-python> -m benchmarks.run_wavesim es_01a_spheres [more ids | all-es]
        [--geometry staircase|conformal] [--max-levels N]

Run from ``solver/``. Writes ``<workdir>/wavesim/<id>.wavesim.json`` (see
``schema.py``). No FreeCAD, workbench or ``runner.py`` is involved.
"""

import argparse
import platform
import subprocess
import sys
import time
import warnings

import numpy as np
from scipy.interpolate import RegularGridInterpolator

import wavesim_solver as ws
from wavesim_solver.electrostatics import Electrostatics

from . import geometry, schema, workdir

BOUNDARY = {"ground": "ground", "symmetry": "neumann"}


def _boundary(case):
    return {face: BOUNDARY[v] for face, v in case["domain"]["boundary"].items()}


def _drive(grid, case, driven=None):
    """An ``Electrostatics`` set up for the case drive, or, with ``driven``,
    for one capacitance column (that terminal at 1 V, the others at 0 V,
    floating conductors uncharged)."""
    es = Electrostatics(grid)
    for c in case["conductors"]:
        if c["role"] == "terminal":
            v = c["drive_V"] if driven is None else float(c["name"] == driven)
            es.set_potential(c["name"], v)
        elif c["role"] == "ground":
            es.ground(c["name"])
        else:
            es.set_floating(c["name"], c.get("charge_C", 0.0) if driven is None else 0.0)
    return es


def _capacitance(grid, case, solve_kw):
    names = schema.terminals(case)
    bc = _boundary(case)
    if not schema.floating(case):
        cm = ws.capacitance_matrix(grid, names=names, boundary=bc, **solve_kw)
        return names, cm.maxwell
    C = np.zeros((len(names), len(names)))
    for j, driven in enumerate(names):
        sol = _drive(grid, case, driven).solve(boundary=bc, **solve_kw)
        for i, n in enumerate(names):
            C[i, j] = sol.charge(n)
    return names, C


def _node_axes(grid, case):
    nodes = geometry.world_nodes(grid, case)
    return [n[:N] for n, N in zip(nodes, (grid.Nx, grid.Ny, grid.Nz))]


def sample_line(sol, grid, case, line):
    """Field along a case line: phi trilinear on nodes, each E component
    trilinear on its own Yee edge positions."""
    _, pts = schema.line_points(line)
    axes = _node_axes(grid, case)
    if line["field"] == "phi":
        f = RegularGridInterpolator(axes, sol.phi, bounds_error=False, fill_value=np.nan)
        return {"phi_V": f(pts).tolist()}
    comps = []
    for a, E in enumerate(sol.E):
        ax = list(axes)
        ax[a] = 0.5 * (axes[a][:-1] + axes[a][1:])     # edge midpoints, N-1 of them
        sl = [slice(None)] * 3
        sl[a] = slice(0, -1)
        f = RegularGridInterpolator(ax, E[tuple(sl)], bounds_error=False,
                                    fill_value=np.nan)
        comps.append(f(pts))
    return {"E_V_per_m": np.stack(comps, axis=1).tolist()}


def run_level(case, h, geom, log=print):
    cfg = case["wavesim"]
    solve_kw = {"method": cfg.get("method", "auto"), "rtol": cfg.get("rtol", 1e-10)}
    out = case.get("outputs", {})
    t0 = time.perf_counter()
    grid = geometry.build_grid(case, h, geom)
    t_build = time.perf_counter() - t0

    q = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t1 = time.perf_counter()
        if out.get("capacitance"):
            names, C = _capacitance(grid, case, solve_kw)
            q["capacitance"] = {"names": list(names), "maxwell_F": np.asarray(C).tolist()}
        t2 = time.perf_counter()
        sol = _drive(grid, case).solve(boundary=_boundary(case), **solve_kw)
        t3 = time.perf_counter()
    if out.get("energy"):
        q["energy_J"] = float(sol.energy)
    if out.get("floating_potentials") and schema.floating(case):
        q["floating_V"] = {n: sol.potential_of(n) for n in schema.floating(case)}
    if out.get("lines"):
        q["lines"] = {line["name"]: sample_line(sol, grid, case, line)
                      for line in out["lines"]}

    wall = time.perf_counter() - t0
    log(f"  {geom:9s} h={h * 1e3:8.4f} mm cells={grid.Nx}x{grid.Ny}x{grid.Nz} "
        f"unknowns={sol.n_unknowns} build={t_build:.1f}s C={t2 - t1:.1f}s "
        f"drive={t3 - t2:.1f}s total={wall:.1f}s")
    return {"label": f"{geom} h={h * 1e3:.4g}mm", "geometry": geom, "h_m": h,
            "cells": [grid.Nx, grid.Ny, grid.Nz], "unknowns": int(sol.n_unknowns),
            "method": sol.method, "wall_s": wall,
            "timing_s": {"build": t_build, "capacitance": t2 - t1, "drive": t3 - t2},
            "quantities": q}


def _git_rev():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=workdir.REPO_ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def run_case(case_id, geometries=None, max_levels=None, log=print):
    case = schema.load_case(case_id)
    geoms = geometries or case["wavesim"].get("geometries", ["conformal"])
    hs = geometry.mesh_spacings(case)
    if max_levels:
        hs = hs[:max_levels]
    res = schema.new_result(case, {
        "name": "wavesim", "version": _git_rev(), "python": platform.python_version(),
        "numpy": np.__version__, "machine": platform.processor() or platform.machine()})
    log(f"{case['id']}: {len(hs)} levels x {geoms}")
    if case["physics"] == "fullwave":
        from . import fullwave
        for h in hs:
            res["runs"].append(fullwave.run_level(case, h, log))
        path = schema.write_result(workdir.wavesim_result(case["id"]), res)
        log(f"  -> {path}")
        return res
    for geom in geoms:
        for h in hs:
            res["runs"].append(run_level(case, h, geom, log))
    path = schema.write_result(workdir.wavesim_result(case["id"]), res)
    log(f"  -> {path}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="+", help="case ids, or all-es")
    ap.add_argument("--geometry", choices=("staircase", "conformal"), action="append")
    ap.add_argument("--max-levels", type=int)
    args = ap.parse_args(argv)
    ids = []
    for c in args.cases:
        ids += workdir.all_case_ids(c[4:] + "_") if c.startswith("all-") else [c]
    for cid in ids:
        run_case(cid, args.geometry, args.max_levels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
