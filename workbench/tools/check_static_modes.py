# -*- coding: utf-8 -*-
"""Gate: adding a solver mode changes nothing about the existing two.

Run under **FreeCAD's bundled Python** (it needs ``Part``)::

    "%LOCALAPPDATA%\\Programs\\FreeCAD 1.1\\bin\\freecadcmd.exe" \\
        tools/check_static_modes.py

Why this is a gate
------------------
The magnetostatic mode splits what ``is_electrostatic`` used to answer into two
questions -- "is there no time axis?" (``is_static``: no PML, cell size from the
geometry, sources greyed out) and "is this electrostatics specifically?". Getting
one call site on the wrong side of that split changes a full-wave or an
electrostatic job silently: a PML shell appears or vanishes, the cell size is
taken from the other driver, a key goes missing from ``job.json``.

So the gate is V2-style **byte identity**. Every listed test document is built in
full-wave *and* in electrostatic mode (switching the mode in memory, the way the
Simulation panel does, and never saving), and the canonical ``job.json`` plus a
hash of every ``materials.npz`` array plus the Domain's stored properties are
written to a record. ``WS_STATIC_RECORD=<file>`` with no baseline present
records; with a baseline present it compares and exits non-zero on any
difference, naming the document, the mode and the first differing key.

One allowance: a Domain property that did not exist when the baseline was
recorded (a new mode's boundary set, say) is listed but not failed. A new
property is not a behaviour change of the old modes; ``job.json`` and every
array still have to match to the byte.

Each document is also built in **magnetostatic** mode and checked against that
mode's own contract (no baseline: the mode is new): the ``magnetostatic`` block
with a six-face boundary, no absorber, the conductor labels a static job
carries, and only fields the mode can draw on its slices.

Voxelisations are built with ``reuse=False``: a cache hit would compare the cache
with itself.

``freecadcmd`` swallows ``stdout``, so the report is also written to
``workbench/tools/static_modes.txt`` (override with ``STATIC_MODES_REPORT``).
"""

import hashlib
import json
import os
import sys

import FreeCAD

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

try:                                                           # noqa: E402
    import FreeCADGui
    if not hasattr(FreeCADGui, "addCommand"):
        FreeCADGui.addCommand = lambda *a, **k: None
except ImportError:
    pass

from wavesim_gui import commands as cmd                        # noqa: E402
from wavesim_gui import domain as domain_mod                   # noqa: E402
from wavesim_gui import voxelize as vox_mod                    # noqa: E402

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools")
DOC_DIR = os.environ.get("WS_TEST_DOCS",
                         os.path.expanduser("~/Desktop/wavesim-test"))
DOCS = ["coaxial_line", "capacitor_es", "resistor_cap", "microstrip_line",
        "floating_shield_on_unshielded_coax_in_a_box_es"]
# The two pre-existing modes, by their panel labels.
MODES = {"fdtd": "Full wave (FDTD)", "electrostatic": "Electrostatic"}
MS_LABEL = "Magnetostatic"

RECORD = os.environ.get("WS_STATIC_RECORD",
                        os.path.join(HERE, "static_modes_baseline.json"))
REPORT = os.environ.get("STATIC_MODES_REPORT",
                        os.path.join(HERE, "static_modes.txt"))

_lines = []


def say(text=""):
    _lines.append(str(text))
    print(text)


def _plain(value):
    """A JSON-able, comparable form of a document property value."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "Value") and hasattr(value, "Unit"):      # Quantity
        return float(value.Value)
    if hasattr(value, "x") and hasattr(value, "y") and hasattr(value, "z"):
        return [float(value.x), float(value.y), float(value.z)]
    return None                    # links, shapes: not part of the contract


def _domain_props(dom):
    out = {}
    for name in dom.PropertiesList:
        if name in ("Label", "Label2", "ExpressionEngine", "Visibility"):
            continue
        try:
            value = _plain(getattr(dom, name))
        except Exception:                                      # noqa: BLE001
            continue
        if value is not None:
            out[name] = value
    return out


def _arrays_digest(arrays):
    import numpy as np

    out = {}
    for key in sorted(arrays or {}):
        arr = np.ascontiguousarray(arrays[key])
        h = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
        out[key] = "{} {} {}".format(arr.dtype, list(arr.shape), h)
    return out


def snapshot(doc, sim):
    dom = domain_mod.find_domain(sim)
    spec, arrays = vox_mod.build_job_from_document(doc, reuse=False)
    return {
        "job": json.loads(json.dumps(spec, sort_keys=True, default=repr)),
        "arrays": _arrays_digest(arrays),
        "domain": _domain_props(dom) if dom is not None else None,
    }


def check_magnetostatic(name, spec, arrays):
    """The new mode's own contract; returns a list of failures."""
    bad = []
    if spec is None:
        return ["no job built"]
    if spec.get("mode") != "magnetostatic":
        bad.append("mode is {!r}".format(spec.get("mode")))
    ms = spec.get("magnetostatic") or {}
    faces = {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"}
    bnd = ms.get("boundary") or {}
    if set(bnd) != faces or not set(bnd.values()) <= {"flux_wall",
                                                        "symmetry"}:
        bad.append("boundary {!r}".format(bnd))
    if (spec.get("pml") or {}).get("faces"):
        bad.append("absorber faces {!r}".format(spec["pml"]["faces"]))
    for key in ("loops", "ports", "slices", "inductance"):
        if key not in ms:
            bad.append("magnetostatic.{} missing".format(key))
    for s in ms.get("slices") or []:
        if s.get("field") not in ("A", "B", "H", "J"):
            bad.append("slice {!r} field {!r}".format(s.get("name"),
                                                      s.get("field")))
    if "pec_id" in (arrays or {}) and not spec.get("pec_names"):
        bad.append("pec_id written without pec_names")
    return bad


def build_all():
    record = {}
    ms_failures = []
    for name in DOCS:
        path = os.path.join(DOC_DIR, name + ".FCStd")
        if not os.path.exists(path):
            say("SKIP {} (not found)".format(path))
            continue
        doc = FreeCAD.openDocument(path)
        try:
            sim = cmd.active_simulation(doc)
            cmd.apply_simulation_settings(sim, solver_mode_label=MS_LABEL)
            dom = domain_mod.find_domain(sim)
            if dom is not None:
                dom.touch()
            doc.recompute()
            spec, arrays = vox_mod.build_job_from_document(doc, reuse=False)
            bad = check_magnetostatic(name, spec, arrays)
            for item in bad:
                ms_failures.append("{}/magnetostatic: {}".format(name, item))
            say("{} {}/magnetostatic".format("FAIL" if bad else "ok  ", name))
        finally:
            FreeCAD.closeDocument(doc.Name)
        for mode, label in MODES.items():
            doc = FreeCAD.openDocument(path)
            try:
                sim = cmd.active_simulation(doc)
                cmd.apply_simulation_settings(sim, solver_mode_label=label)
                dom = domain_mod.find_domain(sim)
                if dom is not None:
                    dom.touch()
                doc.recompute()
                record["{}/{}".format(name, mode)] = snapshot(doc, sim)
                say("built {}/{}".format(name, mode))
            finally:
                FreeCAD.closeDocument(doc.Name)
    return record, ms_failures


def first_difference(a, b, where=""):
    if type(a) is not type(b):
        return where or "<root>", a, b
    if isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return "{}.{}".format(where, key), a.get(key, "<absent>"), \
                    b.get(key, "<absent>")
            diff = first_difference(a[key], b[key], "{}.{}".format(where, key))
            if diff:
                return diff
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return "{} (length)".format(where), len(a), len(b)
        for i, (x, y) in enumerate(zip(a, b)):
            diff = first_difference(x, y, "{}[{}]".format(where, i))
            if diff:
                return diff
        return None
    return None if a == b else (where, a, b)


def main():
    record, ms_failures = build_all()
    failed = bool(ms_failures)
    for item in ms_failures:
        say("FAIL " + item)
    if not os.path.exists(RECORD):
        with open(RECORD, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=1, sort_keys=True)
        say("RECORDED baseline: {} builds -> {}".format(len(record), RECORD))
    else:
        with open(RECORD, encoding="utf-8") as handle:
            base = json.load(handle)
        for key in sorted(set(base) | set(record)):
            if key not in record or key not in base:
                say("FAIL {}: present on one side only".format(key))
                failed = True
                continue
            # New Domain properties are allowed (listed, not failed); every
            # property the baseline had must still match.
            new_dom = record[key].get("domain") or {}
            old_dom = base[key].get("domain") or {}
            added = sorted(set(new_dom) - set(old_dom))
            if added:
                say("     {}: new Domain properties {}".format(key, added))
                record[key]["domain"] = {k: v for k, v in new_dom.items()
                                         if k in old_dom}
            diff = first_difference(base[key], record[key])
            if diff:
                where, old, new = diff
                say("FAIL {}: {}\n     was {!r}\n     now {!r}".format(
                    key, where, old, new))
                failed = True
            else:
                say("ok   {}".format(key))
        say("FAILED" if failed else "PASS: {} builds identical".format(
            len(record)))
    with open(REPORT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(_lines) + "\n")
    sys.stdout.flush()
    return failed


_failed = main()
if _failed:
    os._exit(1)
