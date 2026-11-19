# -*- coding: utf-8 -*-
"""Gate: sigma conductors, resistors and voltage drive in magnetostatics.

Run under **FreeCAD's bundled Python**; it runs the real runner under the
solver's conda Python, as a Run does::

    "%LOCALAPPDATA%\\Programs\\FreeCAD 1.1\\bin\\freecadcmd.exe" \\
        tools/check_ms_conductors.py

The model is the user's case from the plan: a square PEC ring (bars of
``BAR`` x ``BAR`` mm section) with two gaps. A Current Port sits across one
(``PORT_GAP``, on the left side); a resistor block fills the other
(``RES_LEN`` long, on the right side), its material set to *Conductor*. All
of it lies on grid nodes, so the discrete R of the block is its continuum
``l / (sigma A)``.

1. **Any sigma carries the current** (1e-3, 1 and 1e6 S/m): R = l/(sigma A)
   within ``R_TOL``; the inductance is the same for all three to
   ``SAME_TOL`` (the current in the block spreads the same way whatever
   sigma is -- uniform -- so the field is the same); and a probe around the
   block reads the port's current (the sign: A to B runs +y on the left, so
   the block carries it -y).
2. **Voltage drive, alone**: V on the port gives I = V/R, and every saved
   array equals that of the same model driven by current at I = V/R (one
   solve, rescaled -- the user's idea, checked array for array).
3. **Voltage drive with another source** (a Set Current loop): without the
   matrix it takes two solves; with it, the extraction supplies R and it
   takes the usual N + 1. Both drive I = V/R.
4. **Insulator**: the block set to *Insulator* leaves the port with no return
   path; the run refuses with the solver's KCL message, and the workbench
   said so first.
5. **High contrast**: the ring itself as a sigma copper conductor (5.8e7 S/m)
   in series with a ``CONTRAST_BLOCK`` block -- the flow solve's
   conditioning case. R is the block's plus the ring's. The same ring with a
   1 S/m block (contrast 5.8e7) is past what the solver's flow solve can do
   today; it is reported as KNOWN, not failed, and turns into a failure
   asking to be promoted once it runs.
6. **Voltage on an all-PEC circuit** (no block: PEC fills the gap) is refused
   with the workbench's own message, not a division by zero.

``freecadcmd`` swallows ``stdout``, so the report is also written to
``tools/ms_conductors.txt``. Exits non-zero on any failure.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

import FreeCAD

HERE = os.path.dirname(os.path.abspath(__file__))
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

REPORT = os.environ.get("MS_CONDUCTORS_REPORT",
                        os.path.join(HERE, "ms_conductors.txt"))

SIDE, BAR = 20.0, 2.0          # mm: ring outer side, bar section
PORT_Y = (9.0, 10.0)           # left gap (port)
RES_Y = (8.0, 12.0)            # right gap (resistor block)
RES_LEN = RES_Y[1] - RES_Y[0]
CELL = 0.5
I_PORT = 2.0
R_TOL = 0.01
SAME_TOL = 1e-6
ARRAY_TOL = 1e-8
PROBE_TOL = 0.03
CONTRAST_BLOCK = 1.0e3         # S/m, against the copper ring's 5.8e7

_lines = []
_fail = []


def say(text=""):
    _lines.append(str(text))
    print(text)


def check(ok, what):
    say(("ok   " if ok else "FAIL ") + what)
    if not ok:
        _fail.append(what)


def r_block(sigma):
    """Ohms: l / (sigma A) of the block, in SI."""
    return (RES_LEN / 1000.0) / (sigma * (BAR / 1000.0) ** 2)


def build(doc, sigma, block=True, ring_sigma=None, mode="conductor",
          voltage=None, current=I_PORT, loop=False, inductance=True):
    """The ring, its resistor block and the port; returns the Simulation."""
    import Part

    def box(x0, y0, x1, y1):
        return Part.makeBox(x1 - x0, y1 - y0, BAR, FreeCAD.Vector(x0, y0, 0))

    s, b = SIDE, BAR
    pieces = [box(0, 0, s, b), box(0, s - b, s, s),
              box(0, b, b, PORT_Y[0]), box(0, PORT_Y[1], b, s - b),
              box(s - b, b, s, RES_Y[0]), box(s - b, RES_Y[1], s, s - b)]
    if not block:
        pieces.append(box(s - b, RES_Y[0], s, RES_Y[1]))  # PEC fills it
    ring = doc.addObject("Part::Feature", "Ring")
    ring.Shape = pieces[0].fuse(pieces[1:]).removeSplitter()
    doc.recompute()
    sim = api.new_simulation(doc, mode="magnetostatic")
    if ring_sigma is None:
        api.assign_material(sim, bodies=[ring], material="PEC")
    else:
        api.create_material(sim, label="Copper", sigma=ring_sigma,
                            carries_current="conductor", bodies=[ring])
    if block:
        res = doc.addObject("Part::Feature", "Resistor")
        res.Shape = box(s - b, RES_Y[0], s, RES_Y[1])
        doc.recompute()
        api.create_material(sim, label="Res", sigma=sigma,
                            carries_current=mode, bodies=[res])
    kw = {"voltage": voltage} if voltage is not None else {"current": current}
    api.add_current_port(
        sim, label="Port",
        terminal_a={"object": "Ring", "face": {"normal": "+y",
                                               "at_y": PORT_Y[0]}},
        terminal_b={"object": "Ring", "face": {"normal": "-y",
                                               "at_y": PORT_Y[1]}}, **kw)
    if loop:
        c = doc.addObject("Part::Polygon", "LoopCurve")
        c.Nodes = [FreeCAD.Vector(*p) for p in
                   [(7, 7, 4), (13, 7, 4), (13, 13, 4), (7, 13, 4)]]
        c.Close = True
        doc.recompute()
        api.add_current_loop(sim, curve=c, current=1.0, label="Loop")
    api.add_current_monitor(sim, label="Around block", circle={
        "center": [s - b / 2, 0.5 * (RES_Y[0] + RES_Y[1]), b / 2],
        "radius": 2.5, "normal": "y"})
    api.add_snapshot(sim, label="B mid", field="B", normal="z", offset=1.0)
    api.set_solver_mode(sim, "magnetostatic", extract_inductance=inductance)
    api.set_domain(sim, spacing=3.0, ms_boundaries="flux wall")
    api.set_mesh(sim, cell_size=CELL)
    doc.recompute()
    return sim


def run(name, **kw):
    """Build *name*'s document and run it: ``(spec, summary|None, workdir, log)``."""
    doc = FreeCAD.newDocument(name)
    warnings = []
    real = FreeCAD.Console.PrintWarning
    FreeCAD.Console.PrintWarning = lambda s: (warnings.append(s), real(s))
    try:
        build(doc, **kw)
        spec, arrays = vox_mod.build_job_from_document(doc, reuse=False)
    finally:
        FreeCAD.Console.PrintWarning = real
        FreeCAD.closeDocument(doc.Name)
    workdir = tempfile.mkdtemp(prefix="ws_msc_")
    job_mod.write_job(workdir, spec)
    vox_mod.write_materials(workdir, arrays)
    env = dict(os.environ)
    env["WAVESIM_PATH"] = wavesim_settings.get_wavesim_path()
    proc = subprocess.run(
        [wavesim_settings.get_wavesim_python(), os.path.join(WB, "runner.py"),
         workdir], env=env, capture_output=True, text=True)
    path = os.path.join(workdir, "summary.json")
    summary = None
    if proc.returncode == 0 and os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            summary = json.load(handle)
    return spec, summary, workdir, {"warnings": "".join(warnings),
                                    "stderr": proc.stderr,
                                    "stdout": proc.stdout}


def arrays_of(workdir):
    import numpy as np
    with np.load(os.path.join(workdir, "results.npz")) as data:
        return {k: np.array(data[k]) for k in data.files}


def main():
    import numpy as np

    # 1. any sigma ------------------------------------------------------ #
    Ls = {}
    for sigma in (1e-3, 1.0, 1e6):
        spec, s, wd, log = run("msc_{:g}".format(sigma).replace(".", "_"),
                               sigma=sigma)
        if s is None:
            say(log["stderr"][-1500:])
            check(False, "sigma {:g}: run failed".format(sigma))
            continue
        if sigma == 1e-3:
            check("ms_conductor" in arrays_of_npz_keys(wd),
                  "materials.npz carries the ms_conductor mask")
            check(log["warnings"].count("conducts but no Current Port") == 0,
                  "no 'unreached conductor' warning for a block in series")
        m = s["magnetostatic"]
        src = m["sources"]["Port"]
        R = src.get("resistance")
        rel = (R - r_block(sigma)) / r_block(sigma) if R else float("nan")
        check(R is not None and abs(rel) < R_TOL,
              "sigma {:g}: R {} ohm vs l/(sigma A) {:.6g} ({:+.3%})".format(
                  sigma, "None" if R is None else "{:.6g}".format(R),
                  r_block(sigma), rel))
        Ls[sigma] = m["inductance"]["matrix"][0][0]
        check(src.get("inductance_kind") == "dc",
              "sigma {:g}: the inductance is labelled DC".format(sigma))
        probe = m["currents"].get("Around block")
        check(probe is not None and abs(probe + I_PORT) <= PROBE_TOL * I_PORT,
              "sigma {:g}: probe around the block reads {:.5g} A (expect "
              "-{} A: the block carries it -y)".format(
                  sigma, probe if probe is not None else float("nan"),
                  I_PORT))
        shutil.rmtree(wd, ignore_errors=True)
    if len(Ls) == 3:
        ref = Ls[1.0]
        spread = max(abs(v - ref) / ref for v in Ls.values())
        check(spread < SAME_TOL,
              "L is the same at every sigma ({:.6g} H, spread {:.2g})".format(
                  ref, spread))

    # 2. voltage drive, alone ------------------------------------------ #
    V = 3.0
    spec_v, sv, wd_v, log = run("msc_volt", sigma=1.0, voltage=V)
    if sv is None:
        say(log["stderr"][-1500:])
        check(False, "voltage drive: run failed")
    else:
        src = sv["magnetostatic"]["sources"]["Port"]
        R = src["resistance"]
        check(spec_v["magnetostatic"]["ports"][0]["drive"] == "voltage",
              "job records the voltage drive")
        check(abs(src["current"] - V / R) <= 1e-12 * V / R
              and src.get("voltage") == V,
              "{} V drives I = V/R = {:.6g} A (R {:.6g} ohm)".format(
                  V, src["current"], R))
        check(sv["magnetostatic"]["solves"] == 1,
              "a lone voltage port takes one solve")
        spec_i, si, wd_i, log = run("msc_volt_ref", sigma=1.0,
                                    current=src["current"])
        if si is None:
            check(False, "current-driven reference: run failed")
        else:
            a, b = arrays_of(wd_v), arrays_of(wd_i)
            worst = 0.0
            for key in sorted(set(a) | set(b)):
                if key not in a or key not in b:
                    worst = float("inf")
                    say("     only in one run: " + key)
                    continue
                scale = max(float(np.max(np.abs(b[key]))), 1e-300)
                worst = max(worst, float(np.max(np.abs(a[key] - b[key])))
                            / scale)
            check(worst < ARRAY_TOL,
                  "every saved array equals the current-driven run's "
                  "(worst {:.2g} of the array's peak)".format(worst))
            ea, eb = sv["magnetostatic"]["energy"], si["magnetostatic"]["energy"]
            check(abs(ea - eb) <= ARRAY_TOL * eb,
                  "energy {:.6g} J = {:.6g} J (scaled by k squared)".format(
                      ea, eb))
            pa = sv["magnetostatic"]["currents"]["Around block"]
            pb = si["magnetostatic"]["currents"]["Around block"]
            check(abs(pa - pb) <= ARRAY_TOL * abs(pb),
                  "probe {:.6g} A = {:.6g} A".format(pa, pb))
            shutil.rmtree(wd_i, ignore_errors=True)
        shutil.rmtree(wd_v, ignore_errors=True)

    # 3. voltage drive with another source ----------------------------- #
    for inductance, solves in ((False, 2), (True, 3)):
        spec, s, wd, log = run("msc_volt_multi", sigma=1.0, voltage=V,
                               loop=True, inductance=inductance)
        tag = "with" if inductance else "without"
        if s is None:
            say(log["stderr"][-1500:])
            check(False, "voltage + loop, {} matrix: run failed".format(tag))
            continue
        m = s["magnetostatic"]
        src = m["sources"]["Port"]
        check(abs(src["current"] - V / src["resistance"])
              <= 1e-12 * src["current"] and m["solves"] == solves,
              "voltage + loop, {} the matrix: I = V/R = {:.6g} A in {} "
              "solves (expect {})".format(tag, src["current"], m["solves"],
                                          solves))
        check("needs one extra solve" in log["warnings"],
              "the extra solve was announced before the run")
        shutil.rmtree(wd, ignore_errors=True)

    # 4. insulator ------------------------------------------------------ #
    spec, s, wd, log = run("msc_ins", sigma=1.0, mode="insulator")
    check(s is None and "no return path" in log["stderr"],
          "an Insulator block leaves no return path: the solver refuses")
    check("do not touch each other" in log["warnings"],
          "...and the workbench warned first")
    shutil.rmtree(wd, ignore_errors=True)

    # 5. high contrast -------------------------------------------------- #
    # A contrast of 5.8e4 (copper ring, 1e3 S/m block) is the gate. Past
    # ~1e6 the solver's flow solve misses its own KCL check (measured
    # 2026-11-19: 5.8e6 -> 5.6e-8 A, 5.8e7 -> 8.0e-7 A against 1e-9 A); that
    # is a solver request, reported here as KNOWN until it is fixed.
    spec, s, wd, log = run("msc_cu", sigma=CONTRAST_BLOCK, ring_sigma=5.8e7)
    if s is None:
        say(log["stderr"][-1500:])
        check(False, "copper ring + {:g} S/m block: run failed".format(
            CONTRAST_BLOCK))
    else:
        R = s["magnetostatic"]["sources"]["Port"]["resistance"]
        rel = (R - r_block(CONTRAST_BLOCK)) / r_block(CONTRAST_BLOCK)
        check(abs(rel) < R_TOL,
              "copper ring + {:g} S/m block: R {:.6g} ohm vs block {:.6g} "
              "({:+.3%}; the ring adds ~0.3 mohm)".format(
                  CONTRAST_BLOCK, R, r_block(CONTRAST_BLOCK), rel))
        check("timestep" not in log["warnings"].lower(),
              "no full-wave timestep warning for copper in magnetostatics")
    shutil.rmtree(wd, ignore_errors=True)
    spec, s, wd, log = run("msc_cu1", sigma=1.0, ring_sigma=5.8e7,
                           inductance=False)
    if s is None and "discrete divergence" in log["stderr"]:
        say("KNOWN copper ring + 1 S/m block (contrast 5.8e7): the solver's "
            "flow solve misses its KCL check -- solver request pending")
    else:
        ok = s is not None and abs(
            s["magnetostatic"]["sources"]["Port"]["resistance"]
            - r_block(1.0)) < R_TOL * r_block(1.0)
        check(ok, "copper ring + 1 S/m block now runs (the solver request "
              "has landed: make it a gate)")
    shutil.rmtree(wd, ignore_errors=True)

    # 6. voltage on an all-PEC circuit ---------------------------------- #
    spec, s, wd, log = run("msc_pecv", sigma=1.0, block=False, voltage=V)
    check(s is None and "no resistance" in log["stderr"]
          and "I = V/R" in log["stderr"],
          "voltage drive on an all-PEC circuit is refused by name")
    check("PEC alone joins its two terminals" in log["warnings"],
          "...and the workbench warned first")
    shutil.rmtree(wd, ignore_errors=True)


def arrays_of_npz_keys(workdir):
    import numpy as np
    with np.load(os.path.join(workdir, "materials.npz")) as data:
        return list(data.files)


try:
    main()
except Exception as exc:                                       # noqa: BLE001
    import traceback
    say(traceback.format_exc())
    _fail.append("exception: {}".format(exc))
say("FAILED ({})".format(len(_fail)) if _fail else "PASS")
with open(REPORT, "w", encoding="utf-8") as handle:
    handle.write("\n".join(_lines) + "\n")
sys.stdout.flush()
if _fail:
    os._exit(1)
