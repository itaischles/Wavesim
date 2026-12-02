# -*- coding: utf-8 -*-
"""Gate: a magnetostatic run built from the workbench gives the physics.

Run under **FreeCAD's bundled Python** (it builds geometry); it then runs the
real runner under the solver's conda Python, exactly as a Run does::

    "%LOCALAPPDATA%\\Programs\\FreeCAD 1.1\\bin\\freecadcmd.exe" \\
        tools/check_magnetostatic.py

What it checks, and why each one is a wiring check rather than a solver test
------------------------------------------------------------------------------
The solver has its own tests. What can go wrong *here* is everything between
the CAD model and the solver call: units (mm to m), the path's direction and
the ``Reverse`` flag, the frame origin, which object the current goes on, the
probe quadrature lent the static H, the single-source shortcut, the inductance
matrix's assembly into ``summary.json``. So:

1. **Two coaxial square filament loops** (half-side ``A_MM``, ``D_MM``
   apart, built with the scripting API, every corner on a grid node). Their
   mutual inductance must **bracket** the free-space value, the Neumann double
   integral evaluated numerically: run once in a box of flux walls, which pull
   M down (opposite-sign images), and once in a box of symmetry walls, which
   push it up (same-sign images). The bracket is physics, not a tuned
   tolerance -- a unit slip (x1000) or a direction slip (sign) cannot land
   inside it. Each run must also lie within ``M_TOL`` of the value, which
   catches a factor-of-two slip the bracket alone would not.

   Squares, not circles, because a filament off the grid is carried on the
   nearest-node staircase, which loses 1-3 % of a circle's area at this
   resolution and lowers M in *both* runs -- enough to sink the symmetry run
   below the free-space value and break the bracket for a reason that has
   nothing to do with the wiring. A square on the nodes is carried exactly,
   so only the walls separate the runs from the reference.
2. **Inductance matrix**: symmetric, and the field energy equals
   ``0.5 I^T L I`` for the currents the loops carry. On a solver with
   ``inductance_matrix(..., return_solution=True)`` the run takes two solves,
   not three, and that field is the superposition of the unit solves -- so
   the energy check, and the exact probe below, are checks on the sum.
3. **Current Monitors.** A rectangle in the plane y = (a cell centre) with its
   corners at cell centres walks exactly the dual edges, so the probe's H
   quadrature is the discrete circulation and must read +I1 to the solver's
   tolerance (``EXACT_TOL``) -- discrete Ampere's law. That pins the static H
   lent to the probe, its face staggering and the sign. A circle around the
   same wire (``add_current_monitor``, counter-clockwise about +y where loop 1
   runs +y) reads +I1 to the accuracy of an off-grid quadrature
   (``PROBE_TOL``), and one linking nothing reads ~0 to the same accuracy.
4. **Reverse**: the job written for a loop with ``Reverse`` is the same polygon
   in the opposite order, with the same current.
5. **Current Port on a closed coax.** One PEC solid: a can (cavity radius
   ``COAX_B``, length ``COAX_LEN``) whose inner rod (radius ``COAX_A``) is cut
   by a ``COAX_GAP`` gap halfway along; the port sits across the gap, its two
   faces picked with the API's face selectors. Current crosses the gap, runs
   along the rod, and returns through the can, so the field lives only in
   the cavity and the box walls do not matter. The inductance is the coax
   formula over the whole length plus the gap's own internal part (the
   channel carries the current as a uniform volume current, not on a PEC
   surface): ``mu0/2pi ln(b/a) len + mu0/8pi gap``, conformal on, within
   ``COAX_TOL``. Also: no resistance (an all-PEC circuit), the energy is
   ``0.5 L I^2``, a circle around the rod reads +I (the sign, A to B along
   +z) and one around the whole can reads ~0 (the return current cancels
   it).
6. **The same coax with a sigma rod** (copper, set to *Conductor*; the can
   stays PEC). The terminals now sit on sigma bodies, not PEC, and the DC
   current fills the rod instead of riding its surface, which adds the
   rod's internal inductance: ``L_sigma - L_PEC = mu0/8pi (len - gap)``,
   within ``INTERNAL_TOL``. That part converges slowly, roughly as the
   square root of the cell size, and always from below (measured 2026-11-19:
   -21 %, -14 %, -10 % at 2, 4 and 8 cells of rod radius). The gate runs at
   4, so the tolerance is loose; what it catches is a wiring slip -- a
   missing conductor mask gives no internal part at all, a unit slip
   misses by orders. The port reports a resistance, the rods'
   ``(len - gap) / (sigma pi a^2)`` on the staircased section.

``freecadcmd`` swallows ``stdout``, so the report is also written to
``workbench/tools/magnetostatic.txt``. Exits non-zero on any failure.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import FreeCAD

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools")
WB = os.path.dirname(HERE)
sys.path.insert(0, WB)

try:                                                           # noqa: E402
    import FreeCADGui
    if not hasattr(FreeCADGui, "addCommand"):
        FreeCADGui.addCommand = lambda *a, **k: None
except ImportError:
    pass

import wavesim_settings                                        # noqa: E402
from wavesim_gui import api                                    # noqa: E402
from wavesim_gui import job as job_mod                         # noqa: E402
from wavesim_gui import voxelize as vox_mod                    # noqa: E402

REPORT = os.environ.get("MAGNETOSTATIC_REPORT",
                        os.path.join(HERE, "magnetostatic.txt"))

A_MM = 4.0            # loop radius
D_MM = 4.0            # loop separation along z
I1, I2 = 2.0, 1.0     # amperes
CELL_MM = 0.5
SPACING_MM = 12.0
M_TOL = 0.15          # relative, see the module docstring
PROBE_TOL = 0.03      # off-grid circle, 6 cells in radius
EXACT_TOL = 1.0e-6    # grid-aligned rectangle, relative to I1
MU0 = 4.0e-7 * math.pi

COAX_A, COAX_B, COAX_WALL = 1.0, 3.0, 1.0    # mm
COAX_LEN, COAX_GAP = 10.0, 0.5               # mm, cavity length and rod gap
COAX_CELL = 0.25
COAX_I = 3.0                                 # A
COAX_TOL = 0.02
COAX_SIGMA = 5.8e7                           # S/m, the sigma rod
INTERNAL_TOL = 0.16

_lines = []
_fail = []


def say(text=""):
    _lines.append(str(text))
    print(text)


def check(ok, what):
    say(("ok   " if ok else "FAIL ") + what)
    if not ok:
        _fail.append(what)


def _ellip_KE(k):
    """Complete elliptic integrals K(k), E(k) by the AGM (no scipy here)."""
    a, b = 1.0, math.sqrt(1.0 - k * k)
    c = k
    total = 0.5 * c * c
    power = 0.5
    while abs(c) > 1e-15:
        a, b, c = 0.5 * (a + b), math.sqrt(a * b), 0.5 * (a - b)
        power *= 2.0
        total += power * c * c
    K = math.pi / (2.0 * a)
    return K, K * (1.0 - total)


def neumann_mutual(a, b, d):
    """Mutual inductance (H) of two coaxial circles, radii a, b, distance d."""
    k = math.sqrt(4.0 * a * b / ((a + b) ** 2 + d * d))
    K, E = _ellip_KE(k)
    return MU0 * math.sqrt(a * b) * ((2.0 / k - k) * K - (2.0 / k) * E)


def _square(half, z):
    """Corners of a square counter-clockwise about +z (runs +y at x = +half)."""
    return [(half, -half, z), (half, half, z), (-half, half, z),
            (-half, -half, z)]


def polygon_mutual(p, q, n=100):
    """Free-space mutual inductance (H) of two closed polygons (metres).

    The Neumann double integral mu0/4pi * sum dl1.dl2/|r1 - r2|, midpoint
    rule on *n* pieces per side. The loops here never come closer than D_MM,
    many pieces apart, so the rule is far more accurate than the gate needs.
    """
    def pieces(poly):
        out = []
        for a, b in zip(poly, poly[1:] + poly[:1]):
            d = [(b[i] - a[i]) / n for i in range(3)]
            for s in range(n):
                mid = [a[i] + (s + 0.5) * d[i] for i in range(3)]
                out.append((mid, d))
        return out

    total = 0.0
    qs = pieces(q)
    for m1, d1 in pieces(p):
        for m2, d2 in qs:
            r = math.sqrt(sum((m1[i] - m2[i]) ** 2 for i in range(3)))
            total += (d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / r
    return MU0 / (4.0 * math.pi) * total


def _circle(doc, name, radius, centre, rotation=None):
    obj = doc.addObject("Part::Circle", name)
    obj.Radius = radius
    obj.Placement = FreeCAD.Placement(FreeCAD.Vector(*centre),
                                      rotation or FreeCAD.Rotation())
    return obj


def build(doc):
    sim = api.new_simulation(doc, mode="magnetostatic")
    # One assigned body, so the document has geometry to voxelise; vacuum in
    # vacuum changes nothing about the field.
    box = doc.addObject("Part::Box", "Anchor")
    box.Length = box.Width = box.Height = 1.0
    box.Placement.Base = FreeCAD.Vector(-0.5, -0.5, -0.5)
    doc.recompute()
    api.assign_material(sim, bodies=[box], material="Vacuum")
    c1 = doc.addObject("Part::Polygon", "Loop1")
    c1.Nodes = [FreeCAD.Vector(*p) for p in _square(A_MM, 0.0)]
    c1.Close = True
    c2 = doc.addObject("Part::Polygon", "Loop2")
    c2.Nodes = [FreeCAD.Vector(*p) for p in _square(A_MM, D_MM)]
    c2.Close = True
    doc.recompute()
    api.add_current_loop(sim, curve=c1, current=I1, label="L1")
    api.add_current_loop(sim, curve=c2, current=I2, label="L2")
    api.add_current_monitor(sim, label="Around L1", circle={
        "center": [A_MM, 0, 0], "radius": 3.0, "normal": "y"})
    api.add_current_monitor(sim, label="Linking nothing", circle={
        "center": [0, 0, -3.0], "radius": 1.0, "normal": "y"})
    api.set_domain(sim, spacing=SPACING_MM, ms_boundaries="flux wall")
    api.set_mesh(sim, cell_size=CELL_MM)
    doc.recompute()
    return sim


def run_job(spec, arrays):
    workdir = tempfile.mkdtemp(prefix="ws_ms_gate_")
    job_mod.write_job(workdir, spec)
    vox_mod.write_materials(workdir, arrays)
    env = dict(os.environ)
    env["WAVESIM_PATH"] = wavesim_settings.get_wavesim_path()
    proc = subprocess.run(
        [wavesim_settings.get_wavesim_python(), os.path.join(WB, "runner.py"),
         workdir], env=env, capture_output=True, text=True)
    summary_path = os.path.join(workdir, "summary.json")
    if proc.returncode != 0 or not os.path.exists(summary_path):
        say(proc.stdout[-2000:])
        say(proc.stderr[-2000:])
        raise RuntimeError("runner failed")
    with open(summary_path, encoding="utf-8") as handle:
        summary = json.load(handle)
    return workdir, summary


def _nearest_centre(nodes_m, origin, target_mm):
    """World mm of the cell centre nearest *target_mm* on one axis."""
    centres = [(a + b) / 2.0 + origin for a, b in zip(nodes_m[:-1], nodes_m[1:])]
    best = min(centres, key=lambda c: abs(c * 1000.0 - target_mm))
    return best * 1000.0


def add_dual_rectangle(sim, spec):
    """A probe on the dual grid around loop 1's crossing of the y = 0 plane."""
    g, o = spec["grid"], spec["origin_m"]
    y = _nearest_centre(g["y"], o[1], 0.0)
    x0 = _nearest_centre(g["x"], o[0], A_MM - 1.75)
    x1 = _nearest_centre(g["x"], o[0], A_MM + 1.75)
    z0 = _nearest_centre(g["z"], o[2], -1.75)
    z1 = _nearest_centre(g["z"], o[2], 1.75)
    # Counter-clockwise about +y seen from +y: x -> z -> -x -> -z, i.e. the
    # order (x0,z0) -> (x0,z1) -> (x1,z1) -> (x1,z0), since z x x = +y.
    api.add_current_monitor(sim, label="Dual rectangle", path=[
        [x0, y, z0], [x0, y, z1], [x1, y, z1], [x1, y, z0]])


def build_coax(doc, rod_sigma=None):
    """The closed coax with a gap in its rod, and a Current Port across it.

    With *rod_sigma* the two rod halves are their own bodies of that
    conductivity (set to carry current) and only the can is PEC.
    """
    import Part

    r_out = COAX_B + COAX_WALL
    can = Part.makeCylinder(r_out, COAX_LEN + 2 * COAX_WALL,
                            FreeCAD.Vector(0, 0, -COAX_WALL))
    can = can.cut(Part.makeCylinder(COAX_B, COAX_LEN))
    z_gap = 0.5 * (COAX_LEN - COAX_GAP)
    rod1 = Part.makeCylinder(COAX_A, z_gap)
    rod2 = Part.makeCylinder(COAX_A, z_gap,
                             FreeCAD.Vector(0, 0, z_gap + COAX_GAP))
    coax = doc.addObject("Part::Feature", "Coax")
    rods = []
    if rod_sigma is None:
        coax.Shape = can.fuse([rod1, rod2]).removeSplitter()
        ends = ("Coax", "Coax")
    else:
        coax.Shape = can
        for name, shape in (("Rod1", rod1), ("Rod2", rod2)):
            rod = doc.addObject("Part::Feature", name)
            rod.Shape = shape
            rods.append(rod)
        ends = ("Rod1", "Rod2")
    doc.recompute()
    sim = api.new_simulation(doc, mode="magnetostatic")
    api.assign_material(sim, bodies=[coax], material="PEC")
    if rods:
        api.create_material(sim, label="Copper", sigma=rod_sigma,
                            carries_current="conductor", bodies=rods)
    api.set_run_settings(sim, conformal_pec=True)
    port = api.add_current_port(
        sim, current=COAX_I, label="Gap",
        terminal_a={"object": ends[0],
                    "face": {"normal": "+z", "at_z": z_gap}},
        terminal_b={"object": ends[1],
                    "face": {"normal": "-z", "at_z": z_gap + COAX_GAP}})
    zc = 0.25 * COAX_LEN
    api.add_current_monitor(sim, label="Around rod", circle={
        "center": [0, 0, zc], "radius": 0.5 * (COAX_A + COAX_B),
        "normal": "z"})
    api.add_current_monitor(sim, label="Around can", circle={
        "center": [0, 0, zc], "radius": r_out + 0.6, "normal": "z"})
    api.set_domain(sim, spacing=1.0, ms_boundaries="flux wall")
    api.set_mesh(sim, cell_size=COAX_CELL)
    doc.recompute()
    return sim, port


def check_coax():
    doc = FreeCAD.newDocument("ws_ms_coax")
    try:
        sim, port = build_coax(doc)
        spec, arrays = vox_mod.build_job_from_document(doc, reuse=False)
        ports = spec["magnetostatic"]["ports"]
        check(len(ports) == 1 and ports[0]["name"] == "Gap",
              "job carries the Current Port")
        p = ports[0]
        n_a = p["terminals"]["a"]["normal"]
        n_b = p["terminals"]["b"]["normal"]
        check(n_a[2] > 0.999 and n_b[2] < -0.999,
              "terminal A faces +z, terminal B faces -z")
        ideal = math.pi * (COAX_A / COAX_CELL) ** 2 * (COAX_GAP / COAX_CELL)
        cells = p["channel"]["cells"]
        check(0.8 * ideal < cells < 1.2 * ideal,
              "the gap is {} cells (a {:.0f}-cell cylinder)".format(
                  cells, ideal))
        check(abs(p["gap_m"] - COAX_GAP / 1000.0) < 1e-12,
              "gap recorded as {} mm".format(COAX_GAP))

        workdir, summary = run_job(spec, arrays)
        m = summary["magnetostatic"]
        say("coax run ({} x {} x {} cells, {:.1f} s, conformal {})".format(
            summary["Nx"], summary["Ny"], summary["Nz"],
            summary["wall_time_s"], summary["conformal_pec"]))
        src = m["sources"]["Gap"]
        check(all(n > 0 for n in src["terminal_nodes"]),
              "both terminals found on the grid ({} / {} nodes)".format(
                  *src["terminal_nodes"]))
        check(src.get("resistance") is None,
              "all-PEC circuit has no resistance")
        L = m["inductance"]["matrix"][0][0]
        exact = (MU0 / (2 * math.pi) * math.log(COAX_B / COAX_A) * COAX_LEN
                 + MU0 / (8 * math.pi) * COAX_GAP) / 1000.0
        rel = (L - exact) / exact
        check(abs(rel) < COAX_TOL,
              "coax L {:.6g} H vs {:.6g} H ({:+.2%}, tol {:.0%})".format(
                  L, exact, rel, COAX_TOL))
        w = 0.5 * L * COAX_I ** 2
        check(abs(w - m["energy"]) <= 1e-6 * w,
              "energy {:.6g} J = 0.5 L I^2 {:.6g} J".format(m["energy"], w))
        rod = m["currents"].get("Around rod")
        check(rod is not None and abs(rod - COAX_I) <= PROBE_TOL * COAX_I,
              "circle around the rod reads {:.6g} A (expect +{} A)".format(
                  rod if rod is not None else float("nan"), COAX_I))
        out = m["currents"].get("Around can")
        check(out is not None and abs(out) <= PROBE_TOL * COAX_I,
              "circle around the whole can reads {:.3g} A".format(
                  out if out is not None else float("nan")))
        shutil.rmtree(workdir, ignore_errors=True)
        return L
    finally:
        FreeCAD.closeDocument(doc.Name)


def check_coax_sigma(L_pec):
    """Case 6: the sigma rod adds its internal inductance."""
    doc = FreeCAD.newDocument("ws_ms_coax_sigma")
    try:
        build_coax(doc, rod_sigma=COAX_SIGMA)
        spec, arrays = vox_mod.build_job_from_document(doc, reuse=False)
        workdir, summary = run_job(spec, arrays)
        m = summary["magnetostatic"]
        src = m["sources"]["Gap"]
        check(all(n > 0 for n in src["terminal_nodes"]),
              "sigma rod: both terminals found on sigma bodies ({} / {} "
              "nodes)".format(*src["terminal_nodes"]))
        R = src.get("resistance")
        rod_len = (COAX_LEN - COAX_GAP) / 1000.0
        R_est = rod_len / (COAX_SIGMA * math.pi * (COAX_A / 1000.0) ** 2)
        check(R is not None and 0.8 * R_est < R < 1.25 * R_est
              and src.get("inductance_kind") == "dc",
              "sigma rod: R {} ohm (round rod {:.4g} ohm; staircased), "
              "labelled DC".format("None" if R is None else
                                   "{:.4g}".format(R), R_est))
        L = m["inductance"]["matrix"][0][0]
        d_exact = MU0 / (8 * math.pi) * rod_len
        rel = (L - L_pec - d_exact) / d_exact
        check(abs(rel) < INTERNAL_TOL,
              "sigma rod adds {:.5g} H over PEC vs internal mu0/8pi len "
              "{:.5g} H ({:+.1%}, tol {:.0%})".format(
                  L - L_pec, d_exact, rel, INTERNAL_TOL))
        shutil.rmtree(workdir, ignore_errors=True)
    finally:
        FreeCAD.closeDocument(doc.Name)


def main():
    doc = FreeCAD.newDocument("ws_ms_gate")
    try:
        sim = build(doc)
        spec, _ = vox_mod.build_job_from_document(doc, reuse=False)
        add_dual_rectangle(sim, spec)
        doc.recompute()
        spec, arrays = vox_mod.build_job_from_document(doc, reuse=False)
        ms = spec["magnetostatic"]
        loops = {lp["name"]: lp for lp in ms["loops"]}
        check(sorted(loops) == ["L1", "L2"], "job carries both loops")
        origin = spec["origin_m"]
        r1 = [max(abs(p[0] + origin[0]), abs(p[1] + origin[1]))
              for p in loops["L1"]["path"]]
        check(all(abs(r - A_MM / 1000.0) < 1e-9 for r in r1),
              "L1 path is the {} mm square in world metres (got "
              "{:.6g}..{:.6g} m)".format(2 * A_MM, min(r1), max(r1)))
        nodes_x = [x + origin[0] for x in spec["grid"]["x"]]
        on_node = all(min(abs(n - c) for n in nodes_x) < 1e-12
                      for c in (A_MM / 1000.0, -A_MM / 1000.0))
        check(on_node, "the square's sides lie on grid nodes")
        check(loops["L1"]["current"] == I1 and loops["L2"]["current"] == I2,
              "currents written as given")

        # Reverse: same polygon, opposite order.
        loop2 = [o for o in sim.Document.Objects if o.Label == "L2"][0]
        loop2.Reverse = True
        doc.recompute()
        spec_r, _ = vox_mod.build_job_from_document(doc, reuse=False)
        rev = {lp["name"]: lp for lp in spec_r["magnetostatic"]["loops"]}
        check(rev["L2"]["path"] == list(reversed(loops["L2"]["path"])),
              "Reverse writes the same polygon in the opposite order")
        loop2.Reverse = False
        doc.recompute()

        workdir, summary = run_job(spec, arrays)
        say("run in {} ({} x {} x {} cells, {:.1f} s)".format(
            workdir, summary["Nx"], summary["Ny"], summary["Nz"],
            summary["wall_time_s"]))
        m = summary["magnetostatic"]
        ind = m["inductance"]
        names = ind["names"]
        L = ind["matrix"]
        i1, i2 = names.index("L1"), names.index("L2")
        M12, M21 = L[i1][i2], L[i2][i1]
        check(abs(M12 - M21) <= 1e-6 * abs(M12),
              "L symmetric (M12 {:.6g}, M21 {:.6g})".format(M12, M21))
        exact = polygon_mutual(
            [tuple(v / 1000.0 for v in p) for p in _square(A_MM, 0.0)],
            [tuple(v / 1000.0 for v in p) for p in _square(A_MM, D_MM)])
        rel = (M12 - exact) / exact
        check(M12 > 0 and abs(rel) < M_TOL,
              "flux walls: M12 {:.6g} H vs free space {:.6g} H ({:+.2%}, tol "
              "{:.0%})".format(M12, exact, rel, M_TOL))
        cur = [0.0] * len(names)
        cur[i1], cur[i2] = I1, I2
        w = 0.5 * sum(cur[i] * L[i][j] * cur[j]
                      for i in range(len(names)) for j in range(len(names)))
        check(abs(w - m["energy"]) <= 1e-6 * abs(w),
              "energy {:.6g} J = 0.5 I^T L I {:.6g} J".format(m["energy"], w))
        check(m.get("solves") == 2,
              "two sources with the matrix: {} solves (expect 2 -- the field "
              "is superposed from the extraction)".format(m.get("solves")))
        check(sorted(ind.get("filaments", [])) == ["L1", "L2"],
              "both loops flagged as filaments (mesh-dependent diagonal)")
        dual = m["currents"].get("Dual rectangle")
        check(dual is not None and abs(dual - I1) <= EXACT_TOL * I1,
              "dual-grid rectangle around L1's wire reads {:.10g} A (expect "
              "+{} A exactly)".format(
                  dual if dual is not None else float("nan"), I1))
        probe = m["currents"].get("Around L1")
        check(probe is not None and abs(probe - I1) <= PROBE_TOL * I1,
              "circle around L1's wire reads {:.6g} A (expect +{} A, tol "
              "{:.0%})".format(probe if probe is not None else float("nan"),
                               I1, PROBE_TOL))
        far = m["currents"].get("Linking nothing")
        check(far is not None and abs(far) <= PROBE_TOL * I1,
              "circle linking nothing reads {:.3g} A".format(
                  far if far is not None else float("nan")))
        shutil.rmtree(workdir, ignore_errors=True)

        # The other side of the bracket: symmetry walls raise M.
        api.set_domain(sim, ms_boundaries="symmetry")
        doc.recompute()
        spec_s, arrays_s = vox_mod.build_job_from_document(doc, reuse=False)
        workdir, summary_s = run_job(spec_s, arrays_s)
        Ls = summary_s["magnetostatic"]["inductance"]
        ns = Ls["names"]
        M_sym = Ls["matrix"][ns.index("L1")][ns.index("L2")]
        rel_s = (M_sym - exact) / exact
        check(abs(rel_s) < M_TOL,
              "symmetry walls: M12 {:.6g} H ({:+.2%}, tol {:.0%})".format(
                  M_sym, rel_s, M_TOL))
        check(M12 < exact < M_sym,
              "free space {:.6g} H lies between flux-wall {:.6g} and symmetry "
              "{:.6g}".format(exact, M12, M_sym))
        shutil.rmtree(workdir, ignore_errors=True)
    except Exception as exc:                                   # noqa: BLE001
        import traceback
        say(traceback.format_exc())
        _fail.append("exception: {}".format(exc))
    finally:
        FreeCAD.closeDocument(doc.Name)
    try:
        L_pec = check_coax()
        check_coax_sigma(L_pec)
    except Exception as exc:                                   # noqa: BLE001
        import traceback
        say(traceback.format_exc())
        _fail.append("exception: {}".format(exc))
    say("FAILED ({})".format(len(_fail)) if _fail else "PASS")
    with open(REPORT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(_lines) + "\n")
    sys.stdout.flush()
    return bool(_fail)


if main():
    os._exit(1)
