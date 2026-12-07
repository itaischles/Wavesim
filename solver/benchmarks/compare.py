"""Compare a Wavesim benchmark result with its references and write the report.

    <solver-python> -m benchmarks.compare es_01a_spheres [more ids | all-es]

Run from ``solver/``. Reads ``<workdir>/wavesim/<id>.wavesim.json``,
``<workdir>/refs/<id>.cst.json`` and the case's analytic model (if any), and
writes ``docs/solver/cst_benchmark/<id>.md`` (+ ``img/<id>_*.png``) and the
index ``docs/solver/cst_benchmark/README.md``.

The reports are written for a Wavesim *user*: every quantity, line and check is
named in words (from the case's ``label`` fields). Reports carry no case ids,
file names or paths, and say nothing about where files are kept.

What is judged (``docs/solver/CST_BENCHMARK_PLAN.md`` section 6):

* scalars (capacitance entries, energy, floating potentials): the Richardson-
  extrapolated Wavesim value against each reference at 1x tolerance, and the
  finest grid at 2x;
* line fields: the finest grid, leaving out points within two finest cells of
  a conductor (field singularities and the staircase/cut-cell surface layer)
  and, for E, of a dielectric interface (normal E is discontinuous there);
* convergence: the conformal error falls at least first order with h, or is
  already ten times inside tolerance, and is never above staircase at equal h;
* the reference itself: where an analytic model exists, CST must meet the
  analytic tolerances before any Wavesim number is judged against it.

The conformal path gates the case. Staircase is reported for comparison only.
"""

import argparse
import datetime
import json
import math
import re
import sys

import numpy as np

from . import analytic, geometry, schema, workdir

TOL = {  # (vs CST, vs exact)
    "C_diag": (0.01, 0.005),
    "energy": (0.01, 0.005),
}
TOL_C_OFF_REL, TOL_C_OFF_OF_DIAG = 0.02, 0.002
TOL_FLOAT_OF_DRIVE = 0.01
TOL_PHI_RMS_OF_DRIVE = 0.01
TOL_E_RMS_OF_MAX = 0.03
EXCLUDE_CELLS = 2.0
GATE = "conformal"

REF_NAME = {"CST": "CST", "analytic": "the exact solution"}
GEOM_NAME = {"conformal": "Wavesim conformal", "staircase": "Wavesim staircase"}

TERMS = """\
- **Conformal / staircase.** Two ways Wavesim represents a curved metal
  surface on its grid of cubic cells. *Staircase* treats each cell as all metal
  or all empty, so a sphere becomes a stack of blocks. *Conformal* (cut-cell)
  accounts for the exact fraction of each cell edge and face that lies in the
  metal. Conformal is Wavesim's normal mode and is what this benchmark judges;
  staircase is shown only for comparison.
- **Cell size h.** The edge length of Wavesim's cubic grid cells. Each test is
  solved on several grids, each 1.5 times finer than the last.
- **Finest grid.** The smallest cell size run.
- **Extrapolated value.** The value Wavesim would reach with infinitely small
  cells, estimated from the three finest grids (Richardson extrapolation).
  It is only possible when the error shrinks smoothly as the cells shrink.
- **Order of convergence.** How fast the error shrinks as the cells shrink.
  Order 1: halving the cell size halves the error (error ∝ h). Order 2:
  halving the cell size quarters it (error ∝ h²).
- **Exact solution.** A closed-form textbook result, where the geometry has one.
- **CST.** CST Studio Suite 2026's electrostatic solver, run on its Cartesian
  (hexahedral) mesh on exactly the same grids as Wavesim. Metal cut by the grid
  is handled by CST's own cut-cell method (Perfect Boundary Approximation). CST
  is the reference wherever there is no exact solution, and it is itself
  checked against the exact solution where there is one.
- **Capacitance matrix.** The *Maxwell* (short-circuit) form, as measured by
  field solvers: entry (A, A) is the charge on conductor A per volt on A with
  every other conductor at 0 V; entry (A, B) is the charge on A per volt on B,
  which is negative.
- **RMS difference along a line.** The root-mean-square difference between
  two field curves, sampled at evenly spaced points. Points next to metal (and,
  for the electric field, next to a dielectric boundary, where the field jumps)
  are left out, because there the value depends on exactly where a sample
  lands rather than on solver accuracy."""


# ---------------------------------------------------------------------- #
# Words
# ---------------------------------------------------------------------- #

def _mm(v):
    return f"{v * 1e3:.4g}"


def _pt(p):
    return "(" + ", ".join(_mm(c) for c in p) + ") mm"


def describe_shape(s):
    t = s["type"]
    if t == "sphere":
        return f"sphere of radius {_mm(s['radius'])} mm centred at {_pt(s['center'])}"
    if t == "box":
        size = " × ".join(_mm(b - a) for a, b in zip(s["min"], s["max"]))
        return f"{size} mm box from {_pt(s['min'])} to {_pt(s['max'])}"
    if t == "cylinder":
        return (f"cylinder along {s['axis']}, radius {_mm(s['radius'])} mm, length "
                f"{_mm(s['length'])} mm, centred at {_pt(s['center'])}")
    return (describe_shape(s["base"]) + " with a "
            + " and a ".join(describe_shape(m) for m in s["minus"]) + " removed")


def cond_label(case, name):
    for c in case["conductors"]:
        if c["name"] == name:
            return c.get("label", name)
    return name


def role_words(c):
    if c["role"] == "terminal":
        return f"driven at {c['drive_V']:g} V"
    if c["role"] == "ground":
        return "grounded at 0 V"
    q = c.get("charge_C", 0.0)
    return "floating, uncharged" if q == 0 else f"floating, holding {q:g} C"


def boundary_words(case):
    b = case["domain"]["boundary"]
    kinds = set(b.values())
    if kinds == {"ground"}:
        return "all six faces grounded (held at 0 V)"
    if kinds == {"symmetry"}:
        return "all six faces are symmetry planes (no field crosses them)"
    g = [f for f, v in b.items() if v == "ground"]
    s = [f for f, v in b.items() if v == "symmetry"]
    return (f"{', '.join(g)} grounded (0 V); {', '.join(s)} symmetry planes "
            "(no field crosses them)")


def line_label(line):
    if line.get("label"):
        return line["label"]
    what = "Potential" if line["field"] == "phi" else "Electric field (component along the line)"
    return f"{what} from {_pt(line['start'])} to {_pt(line['end'])}"


def parse_key(key):
    m = re.fullmatch(r"C\[(.+),(.+)\]", key)
    if m:
        return ("C", m.group(1), m.group(2))
    m = re.fullmatch(r"V\[(.+)\]", key)
    if m:
        return ("V", m.group(1), None)
    return (key, None, None)


def qty_label(case, key):
    k, a, b = parse_key(key)
    if k == "C" and a == b:
        others = [c for c in case["conductors"] if c["name"] != a]
        rest = " (all other conductors at 0 V)" if len(others) > 1 else ""
        return f"Capacitance of the {cond_label(case, a)}{rest}"
    if k == "C":
        return (f"Coupling capacitance, charge on the {cond_label(case, a)} per volt on the "
                f"{cond_label(case, b)}")
    if k == "V":
        return f"Potential of the floating {cond_label(case, a)}"
    if key == "energy":
        return "Stored electric energy with the drive applied"
    return key


# ---------------------------------------------------------------------- #
# Quantities
# ---------------------------------------------------------------------- #

def scalars(q):
    """Flatten the scalar quantities of one run into ``{key: (kind, value)}``."""
    out = {}
    cap = q.get("capacitance")
    if cap:
        n = cap["names"]
        for i, a in enumerate(n):
            for j, b in enumerate(n):
                kind = "C_diag" if i == j else "C_off"
                out[f"C[{a},{b}]"] = (kind, float(cap["maxwell_F"][i][j]))
    if "energy_J" in q:
        out["energy"] = ("energy", float(q["energy_J"]))
    for name, v in (q.get("floating_V") or {}).items():
        out[f"V[{name}]"] = ("float_V", float(v))
    return out


def unit(kind):
    return {"C_diag": "pF", "C_off": "pF", "energy": "pJ", "float_V": "V"}[kind]


def scale(kind):
    return {"C_diag": 1e12, "C_off": 1e12, "energy": 1e12, "float_V": 1.0}[kind]


def richardson(hs, fs):
    """Extrapolate the three finest levels. Returns ``(value, order)`` or
    ``(None, order-or-None)`` when the sequence is not in its asymptotic range."""
    if len(hs) < 3:
        return None, None
    (h1, h2, h3), (f1, f2, f3) = hs[-3:], fs[-3:]
    r = h1 / h2
    if abs(h2 / h3 - r) > 1e-6 * r:
        return None, None
    d1, d2 = f1 - f2, f2 - f3
    if d1 == 0 or d2 == 0 or d1 * d2 < 0:
        return None, None
    p = math.log(d1 / d2) / math.log(r)
    if not 0.5 <= p <= 4.0:
        return None, p
    return f3 + (f3 - f2) / (r ** p - 1.0), p


def drive_scale(case):
    return max(abs(c["drive_V"]) for c in case["conductors"] if c["role"] == "terminal")


def tolerance(kind, which, ref_value, C_ref_maxdiag, vdrive):
    """Absolute tolerance for one scalar against one reference."""
    k = 0 if which == "CST" else 1
    if kind in TOL:
        return TOL[kind][k] * abs(ref_value)
    if kind == "C_off":
        return max(TOL_C_OFF_REL * abs(ref_value), TOL_C_OFF_OF_DIAG * C_ref_maxdiag)
    if kind == "float_V":
        return TOL_FLOAT_OF_DRIVE * vdrive
    raise KeyError(kind)


def _err_text(kind, err, ref):
    if kind == "float_V":
        return f"{err * 1e3:+.2f} mV"
    return f"{100 * err / abs(ref):+.3f}%"


def _tol_text(kind, tol, ref):
    if kind == "float_V":
        return f"±{tol * 1e3:.3g} mV"
    return f"±{100 * tol / abs(ref):.2g}%"


# ---------------------------------------------------------------------- #
# Lines
# ---------------------------------------------------------------------- #

_DIRS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                  if (i, j, k) != (0, 0, 0)], float)
_DIRS /= np.linalg.norm(_DIRS, axis=1)[:, None]


def line_mask(case, line, dist):
    """Points of ``line`` further than ``dist`` from every conductor and, for an
    E line, from every dielectric interface, across which normal E jumps."""
    _, pts = schema.line_points(line)
    probe = np.concatenate([pts[:, None, :], pts[:, None, :] + dist * _DIRS[None]], axis=1)
    near = np.zeros(len(pts), bool)
    for c in case["conductors"]:
        near |= geometry.inside(c["shape"], probe[..., 0], probe[..., 1], probe[..., 2]).any(axis=1)
    if line["field"] == "E":
        for d in case.get("dielectrics", []):
            ins = geometry.inside(d["shape"], probe[..., 0], probe[..., 1], probe[..., 2])
            near |= ins.any(axis=1) & ~ins.all(axis=1)
    return ~near


def line_metric(case, line, got, ref, keep):
    """``(metric, limit, n_used)``: RMS phi error / drive, or RMS |dE| / max|E_ref|."""
    if line["field"] == "phi":
        g, r = np.asarray(got["phi_V"], float), np.asarray(ref["phi_V"], float)
        ok = keep & np.isfinite(g) & np.isfinite(r)
        if not ok.any():
            return None, TOL_PHI_RMS_OF_DRIVE, 0
        return (float(np.sqrt(np.mean((g[ok] - r[ok]) ** 2)) / drive_scale(case)),
                TOL_PHI_RMS_OF_DRIVE, int(ok.sum()))
    g, r = np.asarray(got["E_V_per_m"], float), np.asarray(ref["E_V_per_m"], float)
    ok = keep & np.isfinite(g).all(1) & np.isfinite(r).all(1)
    if not ok.any():
        return None, TOL_E_RMS_OF_MAX, 0
    err = np.linalg.norm(g[ok] - r[ok], axis=1)
    return (float(np.sqrt(np.mean(err ** 2)) / np.linalg.norm(r[ok], axis=1).max()),
            TOL_E_RMS_OF_MAX, int(ok.sum()))


def line_values(line, q):
    """Plot values along a line: phi, or E projected on the line direction."""
    d = np.asarray(line["end"], float) - np.asarray(line["start"], float)
    d /= np.linalg.norm(d)
    if line["field"] == "phi":
        return np.asarray(q["phi_V"], float)
    return np.asarray(q["E_V_per_m"], float) @ d


def _line_basis(line):
    return "% of the drive voltage" if line["field"] == "phi" else "% of the peak field on the line"


# ---------------------------------------------------------------------- #
# Analysis
# ---------------------------------------------------------------------- #

class Check:
    def __init__(self, group, what, measured, allowed, ok, gating=True, note="",
                 qty=None, ref=None, stage=None):
        self.group, self.what, self.measured, self.allowed = group, what, measured, allowed
        self.ok, self.gating, self.note = ok, gating, note
        self.qty, self.ref, self.stage = qty, ref, stage


def _set_scalar(q, key, value):
    k, a, b = parse_key(key)
    if k == "C":
        cap = q["capacitance"]
        cap["maxwell_F"][cap["names"].index(a)][cap["names"].index(b)] = value
    elif k == "V":
        q["floating_V"][a] = value
    elif key == "energy":
        q["energy_J"] = value


def cst_reference(cst):
    """The CST reference quantities and, for a grid sweep, the per-grid series.

    A sweep (several runs with a cell size) gives each scalar as CST's own
    zero-cell-size extrapolation, or its finest grid where that is not
    possible; fields along lines always come from the finest grid."""
    import copy
    sweep = sorted((r for r in cst["runs"] if r.get("h_m")), key=lambda r: -r["h_m"])
    if len(sweep) < 2:
        run = next(r for r in cst["runs"] if r["label"] == cst["reference_run"])
        return run["quantities"], None
    q = copy.deepcopy(sweep[-1]["quantities"])
    hs = [r["h_m"] for r in sweep]
    series = {}
    for key, (kind, _) in scalars(q).items():
        fs = [scalars(r["quantities"])[key][1] for r in sweep]
        ext, p = richardson(hs, fs)
        series[key] = {"kind": kind, "h": hs, "series": fs, "extrap": ext, "order": p,
                       "finest": fs[-1], "wall": [r["wall_s"] for r in sweep],
                       "cells": [r.get("mesh_cells") for r in sweep]}
        if ext is not None:
            _set_scalar(q, key, ext)
    return q, series


def analyse(case, ws, cst, ana):
    refs = {}
    cst_series = None
    if cst is not None:
        refs["CST"], cst_series = cst_reference(cst)
    if ana is not None:
        refs["analytic"] = ana
    vdrive = drive_scale(case)
    checks = []

    def C_maxdiag(q):
        cap = q.get("capacitance")
        return max(abs(cap["maxwell_F"][i][i]) for i in range(len(cap["names"]))) if cap else 0.0

    if "CST" in refs and "analytic" in refs:
        sc, sa = scalars(refs["CST"]), scalars(refs["analytic"])
        for key in sorted(set(sc) & set(sa)):
            kind, vc = sc[key]
            va = sa[key][1]
            tol = tolerance(kind, "analytic", va, C_maxdiag(refs["analytic"]), vdrive)
            checks.append(Check("reference", f"{qty_label(case, key)}: CST vs the exact solution",
                                _err_text(kind, vc - va, va), _tol_text(kind, tol, va),
                                abs(vc - va) <= tol, qty=qty_label(case, key)))

    groups = {}
    for r in ws["runs"]:
        groups.setdefault(r["geometry"], []).append(r)
    for g in groups.values():
        g.sort(key=lambda r: -r["h_m"])

    table = {}
    for geom, runs in groups.items():
        hs = [r["h_m"] for r in runs]
        series = {}
        for r in runs:
            for key, (kind, v) in scalars(r["quantities"]).items():
                series.setdefault(key, (kind, []))[1].append(v)
        for key, (kind, fs) in series.items():
            ext, p = richardson(hs, fs)
            row = table.setdefault(key, {"kind": kind})
            row[geom] = {"finest": fs[-1], "extrap": ext, "order": p, "series": fs, "h": hs}
    for key, row in table.items():
        for name, q in refs.items():
            s = scalars(q)
            if key in s:
                row[name] = s[key][1]

    for key, row in sorted(table.items()):
        kind = row["kind"]
        for geom in groups:
            if geom not in row:
                continue
            d = row[geom]
            for name in refs:
                if name not in row:
                    continue
                ref = row[name]
                tol = tolerance(kind, name, ref, C_maxdiag(refs[name]), vdrive)
                gating = geom == GATE
                what = f"{qty_label(case, key)}: {GEOM_NAME[geom]}"
                tags = {"qty": qty_label(case, key), "ref": name}
                if d["extrap"] is not None:
                    checks.append(Check("scalar", f"{what}, extrapolated to zero cell size, vs "
                                        f"{REF_NAME[name]}", _err_text(kind, d["extrap"] - ref, ref),
                                        _tol_text(kind, tol, ref), abs(d["extrap"] - ref) <= tol,
                                        gating, f"convergence order {d['order']:.2f}",
                                        stage="extrap", **tags))
                else:
                    checks.append(Check(
                        "scalar", f"{what}, extrapolated to zero cell size, vs {REF_NAME[name]}",
                        "not possible", _tol_text(kind, tol, ref), False, gating,
                        "the error does not shrink smoothly enough with the cell size to "
                        "extrapolate" + (f" (apparent order {d['order']:.2f})" if d["order"] else ""),
                        stage="extrap", **tags))
                checks.append(Check("scalar", f"{what}, finest grid ({_mm(d['h'][-1])} mm cells), "
                                    f"vs {REF_NAME[name]}", _err_text(kind, d["finest"] - ref, ref),
                                    _tol_text(kind, 2 * tol, ref),
                                    abs(d["finest"] - ref) <= 2 * tol, gating,
                                    "twice the extrapolated limit", stage="finest", **tags))

    best = "analytic" if "analytic" in refs else ("CST" if "CST" in refs else None)
    conv = {}
    if best:
        for key, row in table.items():
            if row["kind"] != "C_diag" or best not in row:
                continue
            ref = row[best]
            errs = {g: np.abs(np.asarray(row[g]["series"]) - ref) / abs(ref)
                    for g in groups if g in row}
            conv[key] = errs
            if GATE in errs:
                e = errs[GATE]
                h = np.asarray(row[GATE]["h"])
                good = e > 0
                slope = (np.polyfit(np.log(h[good]), np.log(e[good]), 1)[0]
                         if good.sum() >= 2 else float("nan"))
                floor = 0.1 * TOL[row["kind"]][1 if best == "analytic" else 0]
                ok = slope >= 1.0 or e[-1] <= floor
                note = ("" if slope >= 1.0 else
                        f"allowed because the finest-grid error ({100 * e[-1]:.3f}%) is already "
                        "ten times inside the limit" if ok else
                        "the error shrinks more slowly than the cell size")
                checks.append(Check("convergence", f"{qty_label(case, key)}: rate at which the "
                                    "Wavesim conformal error shrinks with the cell size (order)",
                                    f"{slope:.2f}", "at least 1", ok, note=note))
                if "staircase" in errs and len(errs["staircase"]) == len(e):
                    worse = [_mm(hh) for hh, ec, es in zip(h, e, errs["staircase"]) if ec > es]
                    checks.append(Check("convergence", f"{qty_label(case, key)}: conformal at least "
                                        "as accurate as staircase on every grid",
                                        "yes" if not worse else "no", "yes", not worse,
                                        note=("less accurate at h = " + ", ".join(worse) + " mm")
                                        if worse else ""))

    h_fine = min(r["h_m"] for r in ws["runs"])
    lines = []
    for line in case.get("outputs", {}).get("lines", []):
        keep = line_mask(case, line, EXCLUDE_CELLS * h_fine)
        row = {"line": line, "ref_check": None, "cells": {}}
        if "CST" in refs and "analytic" in refs:
            m, lim, n = line_metric(case, line, refs["CST"]["lines"][line["name"]],
                                    refs["analytic"]["lines"][line["name"]], keep)
            row["ref_check"] = m
            checks.append(Check("reference", f"{line_label(line)}: CST vs the exact solution "
                                f"(RMS difference, {_line_basis(line)})",
                                "n/a" if m is None else f"{100 * m:.2f}%", f"{100 * lim:.0f}%",
                                m is not None and m <= lim, note=f"{n} points",
                                qty=line_label(line), stage=line["field"]))
        for geom, runs in groups.items():
            fin = runs[-1]["quantities"]["lines"][line["name"]]
            for name in refs:
                m, lim, n = line_metric(case, line, fin, refs[name]["lines"][line["name"]], keep)
                row["cells"][(geom, name)] = m
                checks.append(Check("line", f"{line_label(line)}: {GEOM_NAME[geom]} (finest grid) vs "
                                    f"{REF_NAME[name]} (RMS difference, {_line_basis(line)})",
                                    "n/a" if m is None else f"{100 * m:.2f}%", f"{100 * lim:.0f}%",
                                    m is not None and m <= lim, geom == GATE, f"{n} points",
                                    qty=line_label(line), ref=name, stage=line["field"]))
        lines.append(row)
    return {"refs": refs, "groups": groups, "table": table, "checks": checks, "conv": conv,
            "best": best, "h_fine": h_fine, "lines": lines, "cst_series": cst_series}


# ---------------------------------------------------------------------- #
# Plots
# ---------------------------------------------------------------------- #

def plots(case, A, img_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    if A["conv"]:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        many = len(A["conv"]) > 1
        for key, errs in A["conv"].items():
            tag = f" — {cond_label(case, parse_key(key)[1])}" if many else ""
            for geom, e in errs.items():
                h = np.asarray(A["table"][key][geom]["h"]) * 1e3
                ax.loglog(h, np.maximum(e, 1e-7) * 100, "o-" if geom == GATE else "s--",
                          label=GEOM_NAME[geom] + tag)
            if A["best"] == "analytic" and "CST" in A["table"][key]:
                ref = A["table"][key]["analytic"]
                cs = (A["cst_series"] or {}).get(key)
                if cs:
                    ax.loglog(np.asarray(cs["h"]) * 1e3,
                              np.maximum(np.abs(np.asarray(cs["series"]) - ref) / abs(ref), 1e-7) * 100,
                              "r^:", label="CST, same grids" + tag)
                else:
                    ax.axhline(abs(A["table"][key]["CST"] - ref) / abs(ref) * 100, color="r",
                               ls=":", label="CST" + tag)
        if GATE in A["groups"]:
            h = np.asarray(sorted(r["h_m"] for r in A["groups"][GATE])) * 1e3
            ax.loglog(h, 1.0 * (h / h[0]), color="0.6", lw=0.8,
                      label="slope of order 1 (error ∝ h)")
            ax.loglog(h, 1.0 * (h / h[0]) ** 2, color="0.6", lw=0.8, ls="--",
                      label="slope of order 2 (error ∝ h²)")
        ax.set_xlabel("cell size h [mm]")
        ax.set_ylabel("capacitance error vs "
                      + ("exact solution" if A["best"] == "analytic" else "CST") + " [%]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_title("Capacitance error as the grid is refined")
        fig.tight_layout()
        f = img_dir / f"{case['id']}_convergence.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files["convergence"] = f

    lines = case.get("outputs", {}).get("lines", [])
    if lines:
        fig, axes = plt.subplots(len(lines), 1, figsize=(6.6, 2.8 * len(lines)), squeeze=False)
        for ax, line in zip(axes[:, 0], lines):
            s, _ = schema.line_points(line)
            s = s * 1e3
            keep = line_mask(case, line, EXCLUDE_CELLS * A["h_fine"])
            if (~keep).any():
                ds = 0.5 * (s[1] - s[0])
                for k, x in enumerate(s[~keep]):
                    ax.axvspan(x - ds, x + ds, color="0.9", lw=0,
                               label="left out of the comparison" if k == 0 else None)
            if "analytic" in A["refs"]:
                ax.plot(s, line_values(line, A["refs"]["analytic"]["lines"][line["name"]]),
                        "k-", lw=1.4, label="exact solution")
            if "CST" in A["refs"]:
                ax.plot(s, line_values(line, A["refs"]["CST"]["lines"][line["name"]]),
                        "r--", lw=1.2, label="CST")
            for geom, runs in A["groups"].items():
                ax.plot(s, line_values(line, runs[-1]["quantities"]["lines"][line["name"]]),
                        "o" if geom == GATE else "x", ms=3, label=f"{GEOM_NAME[geom]}, finest grid")
            ax.set_xlabel("distance along the line [mm]")
            ax.set_ylabel("potential [V]" if line["field"] == "phi" else "E along the line [V/m]")
            ax.set_title(line_label(line), fontsize=8.5, wrap=True)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        f = img_dir / f"{case['id']}_lines.png"
        fig.savefig(f, dpi=100)
        plt.close(fig)
        files["lines"] = f
    return files


# ---------------------------------------------------------------------- #
# Report
# ---------------------------------------------------------------------- #

def _val(v, kind):
    return "" if v is None else f"{v * scale(kind):.6g}"


def _rel(v, ref, kind):
    if v is None or ref is None:
        return ""
    if kind == "float_V":
        return f" ({(v - ref) * 1e3:+.2f} mV)"
    return f" ({100 * (v - ref) / abs(ref):+.3f}%)"


def headline(case, A, passed, cst, stale):
    best = A["best"]
    gate_runs = A["groups"].get(GATE, [])
    finest = gate_runs[-1] if gate_runs else None
    out = []
    for key, row in sorted(A["table"].items()):
        if row["kind"] != "C_diag" or best not in row or GATE not in row:
            continue
        e = 100 * (row[GATE]["finest"] - row[best]) / abs(row[best])
        s = (f"On its finest grid ({_mm(finest['h_m'])} mm cells, {finest['unknowns']:,} unknowns, "
             f"{finest['wall_s']:.0f} s), Wavesim's result for the "
             f"{qty_label(case, key)[0].lower() + qty_label(case, key)[1:]} differs from "
             + ("the exact value" if best == "analytic" else "CST") + f" by {e:+.3f}%")
        if best == "analytic" and "CST" in row:
            cs = (A.get("cst_series") or {}).get(key)
            cv = cs["finest"] if cs else row["CST"]
            s += (f"; CST's{' on the same grid' if cs else ''} differs by "
                  f"{100 * (cv - row[best]) / abs(row[best]):+.3f}%")
        out.append(s + ".")
        break
    if stale:
        out.append("The stored results were made for an older version of this test and must be "
                   "re-run before this report counts.")
    elif cst is None:
        out.append("There is no CST result for this test yet.")
    elif passed:
        out.append("Every check passes.")
    else:
        failed = [c for c in A["checks"] if c.gating and not c.ok]
        reasons = sorted({c.group for c in failed})
        why = {"scalar": "the computed values are not close enough to the reference or cannot be "
                         "extrapolated to zero cell size",
               "convergence": "the error does not shrink fast enough as the grid is refined",
               "line": "the fields along the sample lines differ too much",
               "reference": "the CST reference itself disagrees with the exact solution"}
        n = len(failed)
        out.append(f"{n} check{'s' if n != 1 else ''} fail{'' if n != 1 else 's'}: "
                   + "; ".join(why[r] for r in reasons)
                   + ". See *All checks* below" + (" and the *Notes*." if case.get("notes") else "."))
    return " ".join(out)


def report(case, ws, cst, A, stale):
    gating = [c for c in A["checks"] if c.gating]
    passed = bool(gating) and all(c.ok for c in gating) and not stale and cst is not None
    imgs = plots(case, A, workdir.REPORTS_DIR / "img")
    L = [f"# {case['title']}", "",
         f"**Result: {'PASS' if passed else 'FAIL'}.** " + headline(case, A, passed, cst, stale), "",
         "This is one of the tests that compare Wavesim with the commercial solver CST Studio "
         "Suite 2026 and, where possible, with an exact textbook solution. The "
         "[overview](README.md) explains the approach. The terms used are explained at the "
         "end of this page.", ""]

    # What is tested
    dom = case["domain"]
    size = " × ".join(_mm(b - a) for a, b in zip(dom["min"], dom["max"]))
    L += ["## What is tested", "", case.get("description", ""), "",
          f"- **Simulation box:** {size} mm, {boundary_words(case)}.",
          f"- **Background:** {'vacuum' if case.get('background_eps_r', 1.0) == 1.0 else 'relative permittivity ' + format(case['background_eps_r'], 'g')}."]
    for c in case["conductors"]:
        L.append(f"- **{c.get('label', c['name']).capitalize()}** (perfect conductor, {role_words(c)}): "
                 f"{describe_shape(c['shape'])}.")
    for d in case.get("dielectrics", []):
        L.append(f"- **{d.get('label', d['name']).capitalize()}** (dielectric, relative "
                 f"permittivity {d['eps_r']:g}): {describe_shape(d['shape'])}.")
    out = case.get("outputs", {})
    compared = []
    if out.get("capacitance"):
        compared.append("the capacitance")
    if out.get("energy"):
        compared.append("the stored electric energy")
    if out.get("floating_potentials") and schema.floating(case):
        compared.append("the potential the floating conductor settles at")
    if out.get("lines"):
        compared.append(f"the potential and electric field along {len(out['lines'])} lines "
                        "through the gap")
    L += [f"- **Compared:** {', '.join(compared[:-1]) + ' and ' + compared[-1] if len(compared) > 1 else compared[0]}.",
          ""]
    ana_txt = ("an exact (closed-form) solution and " if A["refs"].get("analytic") else "")
    L += [f"Wavesim solves the problem on {len(A['groups'].get(GATE, []))} grids, each 1.5 times "
          f"finer than the last, with both its conformal (cut-cell) and its staircase treatment of "
          f"the metal. The results are compared with {ana_txt}CST.", ""]

    # Results
    L += ["## Results", "",
          "| quantity | exact | CST | Wavesim conformal, finest grid | Wavesim conformal, "
          "extrapolated to zero cell size | Wavesim staircase, finest grid |",
          "|---|---|---|---|---|---|"]
    for key, row in sorted(A["table"].items()):
        kind = row["kind"]
        ref = row.get("analytic", row.get("CST"))
        cells = [f"{qty_label(case, key)} [{unit(kind)}]", _val(row.get("analytic"), kind),
                 _val(row.get("CST"), kind) + (_rel(row.get("CST"), ref, kind) if "analytic" in row else "")]
        c, s = row.get("conformal"), row.get("staircase")
        cells.append(_val(c["finest"], kind) + _rel(c["finest"], ref, kind) if c else "")
        cells.append(("not possible" if c["extrap"] is None else
                      _val(c["extrap"], kind) + _rel(c["extrap"], ref, kind)) if c else "")
        cells.append(_val(s["finest"], kind) + _rel(s["finest"], ref, kind) if s else "")
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "Differences in brackets are against the exact solution where there is one, "
          "otherwise against CST. The CST column is CST's own estimate for zero cell size from "
          "the same grids Wavesim used (see *Wavesim and CST on the same grids*), or its finest "
          "grid where that estimate is not possible.", ""]

    if A["lines"]:
        L += ["### Fields along lines", "",
              "RMS difference between the curves, on Wavesim's finest grid. Limits: "
              f"{100 * TOL_PHI_RMS_OF_DRIVE:.0f}% of the drive voltage for the potential, "
              f"{100 * TOL_E_RMS_OF_MAX:.0f}% of the peak field for the electric field.", "",
              "| line | Wavesim conformal vs exact | Wavesim conformal vs CST | CST vs exact | "
              "Wavesim staircase vs exact |", "|---|---|---|---|---|"]

        def pc(v):
            return "" if v is None else f"{100 * v:.2f}%"
        for row in A["lines"]:
            cc = row["cells"]
            L.append(f"| {line_label(row['line'])} | {pc(cc.get(('conformal', 'analytic')))} | "
                     f"{pc(cc.get(('conformal', 'CST')))} | {pc(row['ref_check'])} | "
                     f"{pc(cc.get(('staircase', 'analytic')))} |")
        L.append("")
        if "lines" in imgs:
            L += [f"![Potential and field along the sample lines](img/{imgs['lines'].name})", "",
                  f"Grey bands mark points closer than two of Wavesim's finest cells "
                  f"({_mm(EXCLUDE_CELLS * A['h_fine'])} mm) to metal or, for the field, to a "
                  "dielectric boundary. They are left out of the comparison.", ""]

    # Convergence
    L += ["## How the result improves as the grid is refined", ""]
    if "convergence" in imgs:
        L += [f"![Capacitance error against cell size](img/{imgs['convergence'].name})", "",
              "Both axes are logarithmic. A line parallel to the grey *order 1* line means the "
              "error halves each time the cell size halves; parallel to *order 2*, it quarters.",
              ""]
    keys = list(A["conv"])
    L += ["| method | cell size [mm] | grid [cells] | unknowns | run time [s] | "
          + " | ".join(f"capacitance error vs {'exact' if A['best'] == 'analytic' else 'CST'}"
                       + (f" ({cond_label(case, parse_key(k)[1])})" if len(keys) > 1 else "")
                       for k in keys) + " |",
          "|---|---|---|---|---|" + "---|" * len(keys)]
    for geom, runs in A["groups"].items():
        for i, r in enumerate(runs):
            errs = [f"{100 * A['conv'][k][geom][i]:.3f}%" for k in keys if geom in A["conv"][k]]
            L.append(f"| {GEOM_NAME[geom]} | {_mm(r['h_m'])} | {' × '.join(map(str, r['cells']))} | "
                     f"{r['unknowns']:,} | {r['wall_s']:.1f} | " + " | ".join(errs) + " |")
    L.append("")
    cs_all = A.get("cst_series") or {}
    if cst and cs_all:
        same = ["## Wavesim and CST on the same grids", "",
                "CST's electrostatic solver was run on its Cartesian (hexahedral) mesh, on exactly "
                "the same uniform grids as Wavesim: same cell size, same grid lines, no local "
                "refinement. CST treats cells cut by metal with its own cut-cell method (Perfect "
                "Boundary Approximation), so this compares the two solvers like for like at each "
                "resolution.", ""]
        for key, cs in sorted(cs_all.items()):
            row = A["table"].get(key, {})
            w = row.get(GATE)
            if not w or len(w["h"]) != len(cs["h"]):
                continue
            kind = cs["kind"]
            exact = row.get("analytic")
            hdr = (f"**{qty_label(case, key)} [{unit(kind)}]**", "",
                   "| cell size [mm] | Wavesim conformal | CST | Wavesim − CST"
                   + (" | Wavesim vs exact | CST vs exact" if exact is not None else "")
                   + " | CST run time [s] |",
                   "|---|---|---|---" + ("|---|---" if exact is not None else "") + "|---|")
            same += list(hdr)
            for i, h in enumerate(cs["h"]):
                wv, cv = w["series"][i], cs["series"][i]
                cells = [_mm(h), _val(wv, kind), _val(cv, kind),
                         _err_text(kind, wv - cv, cv)]
                if exact is not None:
                    cells += [_err_text(kind, wv - exact, exact), _err_text(kind, cv - exact, exact)]
                cells.append(f"{cs['wall'][i]:.0f}")
                same.append("| " + " | ".join(cells) + " |")
            ext = ("not possible" if cs["extrap"] is None else
                   _val(cs["extrap"], kind) + (_rel(cs["extrap"], exact, kind) if exact is not None else ""))
            same += ["", f"CST's own estimate for zero cell size: {ext}"
                     + ("" if cs["extrap"] is None else f" (convergence order {cs['order']:.2f})")
                     + (". Where it is not possible, CST's finest grid is used as the reference."
                        if cs["extrap"] is None else "."), ""]
        L += same

    if case.get("notes"):
        L += ["## Notes", "", case["notes"], ""]

    # Checks
    L += ["## All checks", "",
          "The test passes when every check below passes. Only Wavesim's conformal method is "
          "judged; the staircase results in the tables above are there for comparison.", ""]

    def res(ok):
        return "pass" if ok else "**FAIL**"
    ref_rows = [c for c in A["checks"] if c.group == "reference"]
    if ref_rows:
        L += ["**Is the CST reference accurate?** CST must agree with the exact solution before "
              "it is used to judge Wavesim.", "",
              "| quantity | CST vs exact | allowed | result |", "|---|---|---|---|"]
        for c in ref_rows:
            basis = "" if c.stage is None else f" (RMS, {_line_basis({'field': c.stage})})"
            L.append(f"| {c.qty}{basis} | {c.measured} | {c.allowed} | {res(c.ok)} |")
        L.append("")

    val = [c for c in A["checks"] if c.group == "scalar" and c.gating]
    if val:
        L += ["**Values.** Wavesim's estimate for zero cell size must be within the limit; its "
              "finest grid must be within twice the limit.", "",
              "| quantity | compared with | Wavesim at zero cell size | allowed | Wavesim on "
              "finest grid | allowed | result |", "|---|---|---|---|---|---|---|"]
        notes = []
        pairs = {}
        for c in val:
            pairs.setdefault((c.qty, c.ref), {})[c.stage] = c
        for (qty, ref), p in pairs.items():
            e, f = p.get("extrap"), p.get("finest")
            L.append(f"| {qty} | {REF_NAME[ref]} | {e.measured} | {e.allowed} | {f.measured} | "
                     f"{f.allowed} | {res(e.ok and f.ok)} |")
            if e.measured == "not possible" and e.note not in notes:
                notes.append(e.note)
        L.append("")
        for n in notes:
            L += [f"*Not possible:* {n}.", ""]

    conv = [c for c in A["checks"] if c.group == "convergence"]
    if conv:
        L += ["**Convergence.**", "", "| check | measured | required | result | note |",
              "|---|---|---|---|---|"]
        for c in conv:
            L.append(f"| {c.what} | {c.measured} | {c.allowed} | {res(c.ok)} | {c.note} |")
        L.append("")

    ln = [c for c in A["checks"] if c.group == "line" and c.gating]
    if ln:
        L += ["**Fields along lines.** RMS difference on Wavesim's finest grid, as a percentage "
              "of the drive voltage (potential) or of the peak field on the line (electric field).",
              "", "| line | compared with | RMS difference | allowed | result |",
              "|---|---|---|---|---|"]
        for c in ln:
            L.append(f"| {c.qty} | {REF_NAME[c.ref]} | {c.measured} | {c.allowed} | {res(c.ok)} |")
        L.append("")

    terms = TERMS
    if len(schema.terminals(case)) < 2:
        terms = re.sub(r"- \*\*Capacitance matrix\.\*\*.*?(?=\n- )", "", terms, flags=re.S)
    L += ["## Terms used", "", terms, ""]

    summary = {"case": case["id"], "title": case["title"], "status": "PASS" if passed else "FAIL",
               "generated": datetime.date.today().isoformat(),
               "failed": [c.what for c in gating if not c.ok], "short": case.get("short", "")}
    for key, row in sorted(A["table"].items()):
        if row["kind"] == "C_diag" and A["best"] in row and GATE in row:
            ref = row[A["best"]]
            summary["C_err_finest"] = round(100 * (row[GATE]["finest"] - ref) / abs(ref), 4)
            summary["C_err_ref"] = A["best"]
            if A["best"] == "analytic" and "CST" in row:
                summary["C_err_cst"] = round(100 * (row["CST"] - ref) / abs(ref), 4)
            break
    L += [f"<!-- summary: {json.dumps(summary)} -->", ""]
    return "\n".join(L), summary


INDEX_INTRO = """\
# How accurate is Wavesim? A comparison with CST Studio Suite 2026

These reports test Wavesim's solvers against **CST Studio Suite 2026**, a
widely used commercial electromagnetic solver, and, where the geometry allows
it, against **exact textbook solutions**. Each test is a small, well-defined
problem. Wavesim solves it on a series of ever finer grids, and CST solves it
on exactly the same grids with its Cartesian (hexahedral) mesh, so the reports
compare the two solvers like for like at each resolution, and show how each
one's accuracy improves as the grid is refined.

So far the tests cover the **electrostatic solver**: conductors held at fixed
voltages, and the capacitance, stored energy and fields that result. Tests of
the magnetostatic and full-wave (time-domain) solvers will follow.

## How to read a report

Each report starts with a one-line result and the headline number, then
describes the problem in words and gives the results:

- **Results:** each computed quantity from the exact solution, from CST and
  from Wavesim. Differences are given in percent.
- **Fields along lines:** plots of the potential and the electric field along
  straight lines through the problem, with their RMS differences.
- **How the result improves as the grid is refined:** the error at each grid
  size. This shows how much grid resolution a given accuracy needs.
- **Wavesim and CST on the same grids:** the two solvers' values side by side
  for each grid size.
- **All checks:** every pass/fail criterion with its measured value and its
  limit.

Wavesim is judged on its **conformal** (cut-cell) treatment of metal, which it
uses by default. Its simpler **staircase** treatment is shown alongside to show
what the conformal method gains. The pass limits are **1%** from CST and
**0.5%** from the exact solution for capacitance and energy, using Wavesim's
estimate for an infinitely fine grid; twice that for the finest grid actually
run. CST's reference value is its own estimate for an infinitely fine grid
from the same grids, and it is first checked against the exact solution, so a
test only counts when the reference is right.

## Results
"""


def write_index():
    rows = []
    for f in sorted(workdir.REPORTS_DIR.glob("*.md")):
        if f.name == "README.md":
            continue
        m = re.search(r"<!-- summary: (\{.*\}) -->", f.read_text(encoding="utf-8"))
        if m:
            rows.append(json.loads(m.group(1)))
    out = [INDEX_INTRO,
           "| test | result | Wavesim capacitance error, finest grid | CST capacitance error | "
           "what it shows |", "|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["title"].split(":")[0].replace("-", "~")):
        ref = {"analytic": "vs exact", "CST": "vs CST"}.get(r.get("C_err_ref"), "")
        w = f"{r['C_err_finest']:+.3f}% {ref}" if "C_err_finest" in r else ""
        c = f"{r['C_err_cst']:+.3f}% vs exact" if "C_err_cst" in r else ""
        out.append(f"| [{r['title']}]({r['case']}.md) | {r['status']} | {w} | {c} | "
                   f"{r.get('short', '')} |")
    out.append("")
    (workdir.REPORTS_DIR / "README.md").write_text("\n".join(out), encoding="utf-8")


def compare(case_id, log=print):
    case = schema.load_case(case_id)
    ws = schema.read_result(workdir.wavesim_result(case["id"]))
    ref_path = workdir.reference_result(case["id"])
    cst = schema.read_result(ref_path) if ref_path.exists() else None
    ana = analytic.quantities(case)
    stale = [r["solver"]["name"] for r in (ws, cst) if r and r.get("case_sha256") != case["_sha256"]]
    A = analyse(case, ws, cst, ana)
    text, summary = report(case, ws, cst, A, stale)
    workdir.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = workdir.REPORTS_DIR / f"{case['id']}.md"
    out.write_text(text, encoding="utf-8")
    write_index()
    log(f"{case['id']}: {summary['status']}"
        + (f" (stale: {', '.join(stale)})" if stale else "")
        + "".join(f"\n  FAIL {w}" for w in summary["failed"]) + f"\n  -> {out}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="+", help="case ids, or all-es")
    args = ap.parse_args(argv)
    ids = []
    for c in args.cases:
        ids += workdir.all_case_ids("es_") if c == "all-es" else [c]
    results = [compare(cid)["status"] for cid in ids]
    return 0 if all(s == "PASS" for s in results) else 1


if __name__ == "__main__":
    sys.exit(main())
