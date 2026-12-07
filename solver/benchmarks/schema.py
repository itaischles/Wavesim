"""The two neutral file formats every benchmark side reads and writes.

A **case** (``cases/<id>.json``) describes one problem in SI units, solver-
neutrally: each solver rebuilds the geometry from it. A **result**
(``<workdir>/{wavesim,refs}/<id>.<solver>.json``) holds what a solver computed
for it. ``compare.py`` sees results only through this format, so it never
reads a solver's own files.

Case, schema ``wavesim-bench-case/1``::

    {"schema": "wavesim-bench-case/1", "id": "es_01a_spheres", "title": "...",
     "short": "...",          # one line for the report index
     "physics": "electrostatic", "description": "...",
     "notes": "...",          # optional findings, printed in the report
     "domain": {"min": [x, y, z], "max": [x, y, z],          # metres
                "boundary": {"xmin": "ground"|"symmetry", ... all six}},
     "background_eps_r": 1.0,
     "dielectrics": [{"name": .., "label": .., "eps_r": .., "shape": SHAPE}],  # disjoint
     "conductors":  [{"name": .., "label": .., "shape": SHAPE,                  # disjoint
                      "role": "terminal"|"ground"|"floating",
                      "drive_V": 1.0,        # terminal: potential in the drive
                      "charge_C": 0.0}],     # floating: charge it holds
     "outputs": {"capacitance": true, "energy": true,
                 "floating_potentials": true,
                 "lines": [{"name": .., "label": .., "field": "phi"|"E",
                            "start": [x, y, z], "end": [x, y, z], "n": 41}]},
     "wavesim": {"mesh": {"cells_across": [16, 24, ..], "axis": "x"},
                 "geometries": ["staircase", "conformal"],
                 "method": "auto", "rtol": 1e-10, "face_subsamples": 16,
                 "eps_smoothing": "subpixel"|"none", "eps_oversample": 4}}

``SHAPE`` is one of::

    {"type": "box", "min": [..], "max": [..]}
    {"type": "sphere", "center": [..], "radius": r}
    {"type": "cylinder", "axis": "x"|"y"|"z", "center": [..], "radius": r,
     "length": L}                                   # centre = mid-axis point
    {"type": "difference", "base": SHAPE, "minus": [SHAPE, ..]}
                                                    # minus parts disjoint

The **drive** is one solve: terminals at ``drive_V``, ``ground`` conductors and
grounded box faces at 0 V, floating conductors holding ``charge_C``. Energy,
floating potentials and line fields come from it. The capacitance matrix is the
Maxwell (short-circuit) matrix over the terminals, in case order, with every
other conductor as in the drive.

Result, schema ``wavesim-bench-result/1``::

    {"schema": "wavesim-bench-result/1", "case": id, "case_sha256": ..,
     "solver": {"name": "wavesim"|"cst", "version": .., ...},
     "created": ISO-8601,
     "runs": [{"label": .., "geometry": "staircase"|"conformal"|"tetrahedral",
               "h_m": float|null, "cells": [nx, ny, nz]|null,
               "unknowns": int|null, "wall_s": float,
               "quantities": {
                   "capacitance": {"names": [..], "maxwell_F": [[..]]},
                   "energy_J": float,
                   "floating_V": {name: float},
                   "lines": {name: {"phi_V": [..]} | {"E_V_per_m": [[ex, ey, ez], ..]}}}}],
     "reference_run": label | null}

Quantities a case does not request are omitted.

Full-wave cases (``"physics": "fullwave"``) carry no conductor roles and add::

    "fullwave": {"kind": "sparams", "axis": "z", "fmin": .., "fmax": .., "n_freq": 96}
        # two-port: port 1 (driven) on the axis-min face, port 2 on the axis-max
        # face, each a TEM waveguide port referenced to its own line impedance
    "fullwave": {"kind": "resonance", "fmin": .., "fmax": .., "n_modes": 4,
                 "source": [x, y, z], "probe": [x, y, z], "duration_s": ..}
        # closed metal box (the domain); resonant frequencies

with result quantities ``{"freq_Hz": [..], "S11": [[re, im], ..], "S21": [..]}``
or ``{"modes_Hz": [..]}``.
"""

import datetime
import hashlib
import json
import pathlib

from . import workdir

CASE_SCHEMA = "wavesim-bench-case/1"
RESULT_SCHEMA = "wavesim-bench-result/1"

FACES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
BOUNDARIES = ("ground", "symmetry")
ROLES = ("terminal", "ground", "floating")
SHAPES = ("box", "sphere", "cylinder", "difference")
PHYSICS = ("electrostatic", "fullwave")
FULLWAVE_KINDS = ("sparams", "resonance")


class SchemaError(ValueError):
    pass


def _require(cond, msg):
    if not cond:
        raise SchemaError(msg)


def _vec3(v, what):
    _require(isinstance(v, (list, tuple)) and len(v) == 3
             and all(isinstance(c, (int, float)) for c in v),
             f"{what}: expected [x, y, z], got {v!r}")


def validate_shape(s, what="shape"):
    _require(isinstance(s, dict) and s.get("type") in SHAPES,
             f"{what}: type must be one of {SHAPES}, got {s!r}")
    t = s["type"]
    if t == "box":
        _vec3(s.get("min"), f"{what}.min")
        _vec3(s.get("max"), f"{what}.max")
        _require(all(a < b for a, b in zip(s["min"], s["max"])),
                 f"{what}: min must be below max on every axis")
    elif t == "sphere":
        _vec3(s.get("center"), f"{what}.center")
        _require(s.get("radius", 0) > 0, f"{what}.radius must be positive")
    elif t == "cylinder":
        _require(s.get("axis") in ("x", "y", "z"), f"{what}.axis must be x|y|z")
        _vec3(s.get("center"), f"{what}.center")
        _require(s.get("radius", 0) > 0, f"{what}.radius must be positive")
        _require(s.get("length", 0) > 0, f"{what}.length must be positive")
    else:
        validate_shape(s.get("base"), f"{what}.base")
        _require(isinstance(s.get("minus"), list) and s["minus"],
                 f"{what}.minus must be a non-empty list")
        for k, m in enumerate(s["minus"]):
            validate_shape(m, f"{what}.minus[{k}]")


def validate_case(case: dict) -> dict:
    _require(case.get("schema") == CASE_SCHEMA,
             f"case schema must be {CASE_SCHEMA!r}, got {case.get('schema')!r}")
    _require(isinstance(case.get("id"), str) and case["id"], "case.id missing")
    _require(case.get("physics") in PHYSICS, f"physics must be one of {PHYSICS}")
    es = case["physics"] == "electrostatic"

    dom = case.get("domain") or {}
    _vec3(dom.get("min"), "domain.min")
    _vec3(dom.get("max"), "domain.max")
    _require(all(a < b for a, b in zip(dom["min"], dom["max"])),
             "domain: min must be below max")
    bnd = dom.get("boundary") or {}
    _require(set(bnd) == set(FACES), f"domain.boundary needs exactly {FACES}")
    _require(all(v in BOUNDARIES for v in bnd.values()),
             f"domain.boundary values must be in {BOUNDARIES}")

    names = set()
    for group in ("dielectrics", "conductors"):
        for k, item in enumerate(case.get(group, [])):
            what = f"{group}[{k}]"
            _require(isinstance(item.get("name"), str) and item["name"],
                     f"{what}.name missing")
            _require(item["name"] not in names,
                     f"{what}: duplicate name {item['name']!r}")
            names.add(item["name"])
            validate_shape(item.get("shape"), f"{what}.shape")
            if group == "dielectrics":
                _require(item.get("eps_r", 0) >= 1.0, f"{what}.eps_r must be >= 1")
            elif es:
                _require(item.get("role") in ROLES, f"{what}.role must be in {ROLES}")
                if item["role"] == "terminal":
                    _require(isinstance(item.get("drive_V"), (int, float)),
                             f"{what}: a terminal needs drive_V")
    if es:
        _require(any(c["role"] == "terminal" for c in case.get("conductors", [])),
                 "an electrostatic case needs at least one terminal conductor")
    else:
        fw = case.get("fullwave") or {}
        _require(fw.get("kind") in FULLWAVE_KINDS,
                 f"fullwave.kind must be one of {FULLWAVE_KINDS}")
        _require(0 <= fw.get("fmin", -1) < fw.get("fmax", 0), "fullwave needs 0 <= fmin < fmax")
        if fw["kind"] == "sparams":
            _require(fw.get("axis") in ("x", "y", "z"), "fullwave.axis must be x|y|z")
        else:
            _vec3(fw.get("source"), "fullwave.source")
            _vec3(fw.get("probe"), "fullwave.probe")

    out = case.get("outputs") or {}
    for k, line in enumerate(out.get("lines", [])):
        what = f"outputs.lines[{k}]"
        _require(line.get("field") in ("phi", "E"), f"{what}.field must be phi|E")
        _vec3(line.get("start"), f"{what}.start")
        _vec3(line.get("end"), f"{what}.end")
        _require(isinstance(line.get("n"), int) and line["n"] >= 2,
                 f"{what}.n must be an integer >= 2")

    mesh = (case.get("wavesim") or {}).get("mesh") or {}
    _require(isinstance(mesh.get("cells_across"), list) and mesh["cells_across"],
             "wavesim.mesh.cells_across must be a non-empty list")
    _require(mesh.get("axis") in ("x", "y", "z"), "wavesim.mesh.axis must be x|y|z")
    return case


def terminals(case: dict) -> list:
    return [c["name"] for c in case["conductors"] if c["role"] == "terminal"]


def floating(case: dict) -> list:
    return [c["name"] for c in case["conductors"] if c["role"] == "floating"]


def line_points(line: dict):
    """``(s, points)``: arc length in metres and the (n, 3) sample points."""
    import numpy as np
    a = np.asarray(line["start"], float)
    b = np.asarray(line["end"], float)
    t = np.linspace(0.0, 1.0, line["n"])
    return t * np.linalg.norm(b - a), a[None, :] + t[:, None] * (b - a)[None, :]


def case_path(case_id_or_path) -> pathlib.Path:
    p = pathlib.Path(case_id_or_path)
    return p if p.suffix == ".json" else workdir.case_file(str(case_id_or_path))


def load_case(case_id_or_path) -> dict:
    path = case_path(case_id_or_path)
    case = json.loads(path.read_text(encoding="utf-8"))
    validate_case(case)
    case["_sha256"] = physics_sha256(case)
    return case


# Wording only: editing these must not make stored results stale.
PRESENTATION_KEYS = {"title", "description", "short", "notes", "label"}


def physics_sha256(case: dict) -> str:
    """Hash of everything in a case except its wording (``PRESENTATION_KEYS``)."""
    def strip(v):
        if isinstance(v, dict):
            return {k: strip(x) for k, x in v.items()
                    if k not in PRESENTATION_KEYS and not k.startswith("_")}
        if isinstance(v, list):
            return [strip(x) for x in v]
        return v
    blob = json.dumps(strip(case), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def validate_result(res: dict) -> dict:
    _require(res.get("schema") == RESULT_SCHEMA,
             f"result schema must be {RESULT_SCHEMA!r}, got {res.get('schema')!r}")
    _require(isinstance(res.get("case"), str), "result.case missing")
    _require(isinstance(res.get("solver"), dict) and res["solver"].get("name"),
             "result.solver.name missing")
    runs = res.get("runs")
    _require(isinstance(runs, list) and runs, "result.runs must be non-empty")
    labels = [r.get("label") for r in runs]
    _require(len(set(labels)) == len(labels) and all(labels),
             "result.runs need unique, non-empty labels")
    for r in runs:
        q = r.get("quantities")
        _require(isinstance(q, dict), f"run {r['label']!r}: quantities missing")
        cap = q.get("capacitance")
        if cap is not None:
            n = len(cap["names"])
            _require(len(cap["maxwell_F"]) == n
                     and all(len(row) == n for row in cap["maxwell_F"]),
                     f"run {r['label']!r}: capacitance must be {n}x{n}")
    ref = res.get("reference_run")
    _require(ref is None or ref in labels, "result.reference_run is not a run label")
    return res


def new_result(case: dict, solver: dict) -> dict:
    return {"schema": RESULT_SCHEMA, "case": case["id"],
            "case_sha256": case.get("_sha256"), "solver": solver,
            "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "runs": [], "reference_run": None}


def write_result(path, res: dict) -> pathlib.Path:
    validate_result(res)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return path


def read_result(path) -> dict:
    return validate_result(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))
