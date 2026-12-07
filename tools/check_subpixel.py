# -*- coding: utf-8 -*-
"""Gate: the workbench's subpixel port must answer exactly as the solver's.

:mod:`wavesim_workbench.subpixel` carries a verbatim copy of the Yee-box
smoothing block of ``wavesim_solver.subpixel`` (``E_DUAL`` down to
``yee_fill_fractions_cells``), because FreeCAD's bundled Python cannot import
the solver package and the voxeliser owns the CAD geometry the fine field is
sampled from. The two must stay in step: a box placed half a cell off on one
side is invisible in a picture of ``eps_x`` and shows up only as a first-order
error in a resonance or an S11 phase.

Run under the **solver's** Python, the only one that can import both::

    <solver-python> tools\\check_subpixel.py

It checks that

* the shared block's source text is identical in both modules;
* the shared functions return bit-identical arrays on a random graded lattice
  (primary and dual boxes, every component of E and H);
* the solver's ``smooth_shape_region`` equals a re-implementation that uses
  only the workbench functions, the way the voxeliser calls them, for a
  sphere on a graded grid;
* each component's box is where the Yee grid puts it: a slab whose faces sit
  on grid planes gives the tangential components exactly half the fill on the
  boundary nodes and the normal component exactly the fill in its cells.
"""

import importlib
import inspect
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "solver"))

import numpy as np  # noqa: E402

try:
    ref = importlib.import_module("wavesim_solver.subpixel")
    ws = importlib.import_module("wavesim_solver")
except ImportError as exc:  # pragma: no cover - environment problem
    print("SKIP: cannot import the solver package ({}).".format(exc))
    print("      Run this under the solver Python.")
    raise SystemExit(2)
port = importlib.import_module("wavesim_workbench.subpixel")

SHARED = ("even_triplet", "lattice_nodes", "lattice_axis", "box_mean",
          "component_fill", "kottke_blend", "yee_fill_fractions_cells")
failures = []


def check(cond, what):
    print(("  ok    " if cond else "  FAIL  ") + what)
    if not cond:
        failures.append(what)


print("Shared source text")
for name in SHARED + ("E_DUAL", "H_DUAL"):
    a, b = getattr(ref, name), getattr(port, name)
    same = (a == b) if not callable(a) else inspect.getsource(a) == inspect.getsource(b)
    check(same, name)

print("Shared functions, random graded lattice")
rng = np.random.default_rng(1)
os_ = (4, 6, 2)
widths = [rng.uniform(0.5, 1.5, n) for n in (7, 5, 6)]     # cells a-1 .. b-1
inside = rng.random(tuple(w.size * o for w, o in zip(widths, os_))) < 0.5
for dual in ref.E_DUAL + ref.H_DUAL + ((False, False, False),):
    for axis in (None, 0, 1, 2):
        fa, na = ref.component_fill(inside, os_, widths, dual, axis)
        fb, nb = port.component_fill(inside, os_, widths, dual, axis)
        check(np.array_equal(fa, fb) and (na is None and nb is None or np.array_equal(na, nb)),
              f"component_fill dual={dual} axis={axis}")
cells = rng.random((6, 5, 4))
cw = [rng.uniform(0.5, 1.5, n) for n in cells.shape]
ea, ha = ref.yee_fill_fractions_cells(cells, cw)
eb, hb = port.yee_fill_fractions_cells(cells, cw)
check(all(np.array_equal(x, y) for x, y in zip(ea + ha, eb + hb)), "yee_fill_fractions_cells")

print("Solver smooth_shape_region against the workbench functions (graded grid)")
nodes = [np.cumsum(np.r_[0.0, rng.uniform(0.4e-3, 0.7e-3, n)]) for n in (24, 22, 20)]
grid = ws.set_vacuum(ws.create_grid_rectilinear(*nodes))
c, r, er, mr = np.array([5.1e-3, 6.2e-3, 5.3e-3]), 3.1e-3, 3.7, 2.9


def ball(X, Y, Z):
    return (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 <= r * r


ref.smooth_shape_region(grid, ball, er, (c[0] - r, c[0] + r), (c[1] - r, c[1] + r),
                        (c[2] - r, c[2] + r), oversample=4, mu_r=mr)
span = [ref._cell_span(n, cc - r, cc + r, len(n) - 1) for n, cc in zip(nodes, c)]
os4 = port.even_triplet(4)
w = [np.diff(port.lattice_nodes(n, a, b)) for n, (a, b) in zip(nodes, span)]
X, Y, Z = np.meshgrid(*(port.lattice_axis(n, o, a, b) for n, o, (a, b) in zip(nodes, os4, span)),
                      indexing="ij")
ins = ball(X, Y, Z)
block = tuple(slice(a, b) for a, b in span)
for keys, dual, fill in ((("eps_x", "eps_y", "eps_z"), port.E_DUAL, er),
                         (("mu_x", "mu_y", "mu_z"), port.H_DUAL, mr)):
    for axis, key in enumerate(keys):
        mine = np.ones((grid.Nx, grid.Ny, grid.Nz))
        f, n2 = port.component_fill(ins, os4, w, dual[axis], axis)
        sub = mine[block]
        hit = f > 0
        sub[hit] = port.kottke_blend(f[hit], n2[hit], fill, sub[hit])
        check(np.array_equal(mine, getattr(grid, key)), f"{key} identical")

print("Yee box positions, slab z in [4, 8] mm on a 0.5 mm grid")
g = ws.set_vacuum(ws.create_grid(8, 8, 24, 0.5e-3))
ws.set_box(g, -1, 1, -1, 1, 4e-3, 8e-3, 4.0, subpixel=True)
k_lo, k_hi = 8, 16                                    # nodes on the slab faces
check(np.allclose(g.eps_x[:, :, k_lo], 2.5) and np.allclose(g.eps_x[:, :, k_hi], 2.5),
      "Ex on the face nodes: half filled, arithmetic mean 2.5")
check(np.allclose(g.eps_x[:, :, k_lo + 1:k_hi], 4.0) and np.allclose(g.eps_x[:, :, k_lo - 1], 1.0),
      "Ex inside 4.0, outside 1.0")
check(np.allclose(g.eps_z[:, :, k_lo:k_hi], 4.0) and np.allclose(g.eps_z[:, :, k_lo - 1], 1.0)
      and np.allclose(g.eps_z[:, :, k_hi], 1.0), "Ez cells: exactly the fill inside, 1.0 outside")

print("PASS" if not failures else f"FAIL ({len(failures)})")
raise SystemExit(1 if failures else 0)
