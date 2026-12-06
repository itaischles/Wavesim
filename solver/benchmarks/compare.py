"""Compare a Wavesim benchmark result with its references and write the report.

    <solver-python> -m benchmarks.compare es_01a_spheres [more ids | all-es]

Run from ``solver/``. Reads ``<workdir>/wavesim/<id>.wavesim.json``,
``<workdir>/refs/<id>.cst.json`` and the case's analytic model (if any), and
writes ``docs/solver/cst_benchmark/<id>.md`` (+ ``img/<id>_*.png``) and the
index ``docs/solver/cst_benchmark/README.md``.

What is judged (``docs/solver/CST_BENCHMARK_PLAN.md`` section 6):

* scalars (capacitance entries, energy, floating potentials): the Richardson-
  extrapolated Wavesim value against each reference at 1x tolerance, and the
  finest mesh at 2x;
* line fields: the finest mesh, leaving out points within two finest cells of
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

TOL = {  # (vs CST, vs analytic)
    "C_diag": (0.01, 0.005),
    "energy": (0.01, 0.005),
}
TOL_C_OFF_REL, TOL_C_OFF_OF_DIAG = 0.02, 0.002
TOL_FLOAT_OF_DRIVE = 0.01
TOL_PHI_RMS_OF_DRIVE = 0.01
TOL_E_RMS_OF_MAX = 0.03
EXCLUDE_CELLS = 2.0
GATE = "conformal"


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


# ---------------------------------------------------------------------- #
# Analysis
# ---------------------------------------------------------------------- #

class Check:
    def __init__(self, what, value, limit, ok, gating=True, note=""):
        self.what, self.value, self.limit, self.ok = what, value, limit, ok
        self.gating, self.note = gating, note


def analyse(case, ws, cst, ana):
    refs = {}
    if cst is not None:
        refs["CST"] = next(r for r in cst["runs"] if r["label"] == cst["reference_run"])["quantities"]
    if ana is not None:
        refs["analytic"] = ana
    vdrive = drive_scale(case)
    checks = []

    def C_maxdiag(q):
        cap = q.get("capacitance")
        return max(abs(cap["maxwell_F"][i][i]) for i in range(len(cap["names"]))) if cap else 0.0

    # Is the reference itself right?
    if "CST" in refs and "analytic" in refs:
        sc, sa = scalars(refs["CST"]), scalars(refs["analytic"])
        for key in sorted(set(sc) & set(sa)):
            kind, vc = sc[key]
            va = sa[key][1]
            tol = tolerance(kind, "analytic", va, C_maxdiag(refs["analytic"]), vdrive)
            checks.append(Check(f"reference: CST {key} vs analytic", vc - va, tol,
                                abs(vc - va) <= tol, note="CST accepted as reference"))

    groups = {}
    for r in ws["runs"]:
        groups.setdefault(r["geometry"], []).append(r)
    for g in groups.values():
        g.sort(key=lambda r: -r["h_m"])

    table = {}   # key -> {"kind", refname: value, geom: {"finest", "extrap", "order", "series"}}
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
                if d["extrap"] is not None:
                    checks.append(Check(f"{geom} {key} extrapolated vs {name}",
                                        d["extrap"] - ref, tol, abs(d["extrap"] - ref) <= tol,
                                        gating, f"order {d['order']:.2f}"))
                else:
                    checks.append(Check(f"{geom} {key} extrapolated vs {name}", None, tol,
                                        False, gating,
                                        "not in the asymptotic range"
                                        + (f" (order {d['order']:.2f})" if d["order"] else "")))
                checks.append(Check(f"{geom} {key} finest (h = {d['h'][-1] * 1e3:.4g} mm) vs {name}",
                                    d["finest"] - ref, 2 * tol, abs(d["finest"] - ref) <= 2 * tol,
                                    gating))

    # Convergence of the gating path against the best reference.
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
                checks.append(Check(f"conformal {key} convergence order vs {best}", slope, 1.0, ok,
                                    note="" if slope >= 1.0 else
                                    f"finest error {e[-1]:.2e} <= floor {floor:.0e}" if ok else ""))
                if "staircase" in errs and len(errs["staircase"]) == len(e):
                    worse = [f"{hh * 1e3:.4g}" for hh, ec, es in zip(h, e, errs["staircase"]) if ec > es]
                    checks.append(Check(f"conformal {key} never worse than staircase",
                                        len(worse), 0, not worse,
                                        note=("worse at h = " + ", ".join(worse) + " mm") if worse else ""))

    # Lines, finest run per geometry.
    lines_out = []
    h_fine = min(r["h_m"] for r in ws["runs"])
    for line in case.get("outputs", {}).get("lines", []):
        keep = line_mask(case, line, EXCLUDE_CELLS * h_fine)
        if "CST" in refs and "analytic" in refs:
            m, lim, n = line_metric(case, line, refs["CST"]["lines"][line["name"]],
                                    refs["analytic"]["lines"][line["name"]], keep)
            checks.append(Check(f"reference: CST line {line['name']} vs analytic", m, lim,
                                m is not None and m <= lim, note=f"{n} points"))
        for geom, runs in groups.items():
            fin = runs[-1]["quantities"]["lines"][line["name"]]
            for name in refs:
                m, lim, n = line_metric(case, line, fin, refs[name]["lines"][line["name"]], keep)
                checks.append(Check(f"{geom} line {line['name']} vs {name}", m, lim,
                                    m is not None and m <= lim, geom == GATE, f"{n} points"))
                lines_out.append((line["name"], geom, name, m, lim, n))
    return {"refs": refs, "groups": groups, "table": table, "checks": checks, "conv": conv,
            "best": best, "h_fine": h_fine}


# ---------------------------------------------------------------------- #
# Plots
# ---------------------------------------------------------------------- #

def plots(case, A, img_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_dir.mkdir(parents=True, exist_ok=True)
    files = []
    if A["conv"]:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for key, errs in A["conv"].items():
            for geom, e in errs.items():
                h = np.asarray(A["table"][key][geom]["h"]) * 1e3
                ax.loglog(h, np.maximum(e, 1e-7) * 100, "o-" if geom == GATE else "s--",
                          label=f"{geom} {key}")
            if A["best"] == "analytic" and "CST" in A["table"][key]:
                ref = A["table"][key]["analytic"]
                ax.axhline(abs(A["table"][key]["CST"] - ref) / abs(ref) * 100, color="k",
                           ls=":", label=f"CST {key}")
        h = np.asarray(sorted(r["h_m"] for r in A["groups"][GATE])) * 1e3 if GATE in A["groups"] else None
        if h is not None:
            ax.loglog(h, 1.0 * (h / h[-1]), color="0.7", lw=0.8, label="order 1")
            ax.loglog(h, 1.0 * (h / h[-1]) ** 2, color="0.7", lw=0.8, ls="--", label="order 2")
        ax.set_xlabel("cell size h [mm]")
        ax.set_ylabel(f"|error| vs {A['best']} [%]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_title(f"{case['id']}: capacitance convergence")
        fig.tight_layout()
        f = img_dir / f"{case['id']}_convergence.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(f)

    lines = case.get("outputs", {}).get("lines", [])
    if lines:
        fig, axes = plt.subplots(len(lines), 1, figsize=(6.4, 2.6 * len(lines)), squeeze=False)
        for ax, line in zip(axes[:, 0], lines):
            s, _ = schema.line_points(line)
            s = s * 1e3
            keep = line_mask(case, line, EXCLUDE_CELLS * A["h_fine"])
            for name, q in A["refs"].items():
                ax.plot(s, line_values(line, q["lines"][line["name"]]),
                        "k-" if name == "analytic" else "r-", lw=1.2, label=name)
            for geom, runs in A["groups"].items():
                ax.plot(s, line_values(line, runs[-1]["quantities"]["lines"][line["name"]]),
                        "o" if geom == GATE else "x", ms=3, label=f"{geom} finest")
            if (~keep).any():
                for x in s[~keep]:
                    ax.axvspan(x - 0.5 * (s[1] - s[0]), x + 0.5 * (s[1] - s[0]),
                               color="0.9", lw=0)
            ax.set_xlabel("distance along line [mm]")
            ax.set_ylabel("phi [V]" if line["field"] == "phi" else "E along line [V/m]")
            ax.set_title(line["name"], fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        f = img_dir / f"{case['id']}_lines.png"
        fig.savefig(f, dpi=100)
        plt.close(fig)
        files.append(f)
    return files


# ---------------------------------------------------------------------- #
# Report
# ---------------------------------------------------------------------- #

def _pct(err, ref):
    return "" if err is None or ref in (None, 0) else f"{100 * err / abs(ref):+.3f}%"


def _fmtv(v, kind):
    return "" if v is None else f"{v * scale(kind):.6g}"


def report(case, ws, cst, A, stale):
    gating = [c for c in A["checks"] if c.gating]
    passed = bool(gating) and all(c.ok for c in gating) and not stale and cst is not None
    lines = [f"# {case['title']}", "",
             f"**Status: {'PASS' if passed else 'FAIL'}**"
             + (" (results are stale: re-run both sides)" if stale else "")
             + ("" if cst is not None else " (no CST reference yet)"), "",
             case.get("description", ""), "",
             f"Case `{case['id']}` ([definition](../../../solver/benchmarks/cases/{case['id']}.json)). "
             f"Wavesim `{ws['solver'].get('version')}` run {ws['created']}"
             + (f"; CST run {cst['created']}" if cst else "") + ".", ""]

    if cst:
        st = cst["solver"].get("settings", {})
        run = cst["runs"][0]
        hist = cst["solver"].get("adaptive_history", {})
        passes = len(hist.get("Energy", {}).get("y", [])) or "?"
        lines += ["## Reference", "",
                  f"CST Studio Suite 2026, electrostatic solver, tetrahedral mesh of order "
                  f"{st.get('order')}, adaptive refinement until the energy changes by less than "
                  f"{st.get('accuracy')} between passes ({passes} passes, "
                  f"{run.get('tetrahedra')} tetrahedra, {run['wall_s']:.0f} s wall including "
                  f"start-up).", ""]

    lines += ["## Checks", "",
              "Conformal checks gate the case; staircase rows are for comparison. "
              "Errors are Wavesim (or CST) minus the reference.", "",
              "| check | value | limit | result | note |", "|---|---|---|---|---|"]
    for c in A["checks"]:
        if c.value is None:
            val = "n/a"
        elif "line" in c.what:
            val = f"{100 * c.value:.3f}%"
        elif "order" in c.what or "never worse" in c.what:
            val = f"{c.value:.2f}" if isinstance(c.value, float) else str(c.value)
        else:
            val = f"{c.value:.4g}"
        lim = (f"{100 * c.limit:.1f}%" if "line" in c.what else
               f"{c.limit:.2f}" if "order" in c.what else
               str(c.limit) if "never worse" in c.what else f"±{c.limit:.3g}")
        res = ("pass" if c.ok else "**FAIL**") if c.gating else ("ok" if c.ok else "over")
        lines.append(f"| {c.what} | {val} | {lim} | {res} | {c.note} |")
    lines.append("")

    lines += ["## Scalars", "",
              "| quantity | unit | analytic | CST | conformal extrap. (order) | conformal finest "
              "| staircase extrap. (order) | staircase finest |", "|---|---|---|---|---|---|---|---|"]
    for key, row in sorted(A["table"].items()):
        kind = row["kind"]
        ref = row.get("analytic", row.get("CST"))
        cells = [key, unit(kind), _fmtv(row.get("analytic"), kind), _fmtv(row.get("CST"), kind)]
        for geom in ("conformal", "staircase"):
            d = row.get(geom)
            if not d:
                cells += ["", ""]
                continue
            ext = ("n/a" if d["extrap"] is None else
                   f"{_fmtv(d['extrap'], kind)} ({_pct(d['extrap'] - ref, ref)}, p={d['order']:.2f})")
            cells += [ext, f"{_fmtv(d['finest'], kind)} ({_pct(d['finest'] - ref, ref)})"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Percentages are against the analytic value where there is one, else CST.", ""]

    lines += ["## Mesh sweep", "", "| geometry | h [mm] | cells | unknowns | wall [s] | "
              + " | ".join(f"{k} err vs {A['best']}" for k in A["conv"]) + " |",
              "|---|---|---|---|---|" + "---|" * len(A["conv"])]
    for geom, runs in A["groups"].items():
        for i, r in enumerate(runs):
            errs = [f"{100 * A['conv'][k][geom][i]:.3f}%" for k in A["conv"] if geom in A["conv"][k]]
            lines.append(f"| {geom} | {r['h_m'] * 1e3:.4g} | {'x'.join(map(str, r['cells']))} | "
                         f"{r['unknowns']} | {r['wall_s']:.1f} | " + " | ".join(errs) + " |")
    lines.append("")

    imgs = plots(case, A, workdir.REPORTS_DIR / "img")
    if imgs:
        lines += ["## Plots", ""]
        for f in imgs:
            lines += [f"![{f.stem}](img/{f.name})", ""]
        lines += [f"Grey bands on the line plots mark points within {EXCLUDE_CELLS:g} finest "
                  f"cells ({EXCLUDE_CELLS * A['h_fine'] * 1e3:.3g} mm) of a conductor (and, on E "
                  "lines, of a dielectric interface), which the line checks leave out.", ""]

    summary = {"case": case["id"], "title": case["title"], "status": "PASS" if passed else "FAIL",
               "generated": datetime.date.today().isoformat(),
               "failed": [c.what for c in gating if not c.ok]}
    for key, row in sorted(A["table"].items()):
        if row["kind"] == "C_diag" and "CST" in row and row.get(GATE, {}).get("extrap") is not None:
            summary.setdefault("C_err_vs_CST", {})[key] = round(
                100 * (row[GATE]["extrap"] - row["CST"]) / row["CST"], 4)
    lines += [f"<!-- summary: {json.dumps(summary)} -->", ""]
    return "\n".join(lines), summary


def write_index():
    rows = []
    for f in sorted(workdir.REPORTS_DIR.glob("*.md")):
        if f.name == "README.md":
            continue
        m = re.search(r"<!-- summary: (\{.*\}) -->", f.read_text(encoding="utf-8"))
        if m:
            rows.append(json.loads(m.group(1)))
    out = ["# Wavesim vs CST Studio Suite 2026: comparison reports", "",
           "Generated by `solver/benchmarks/compare.py`; plan in "
           "[CST_BENCHMARK_PLAN.md](../CST_BENCHMARK_PLAN.md). Only these reports are kept in "
           "the repository: CST projects, scripts and raw results stay outside it.", "",
           "| case | status | conformal C (extrapolated) vs CST | failed checks | date |",
           "|---|---|---|---|---|"]
    for r in rows:
        cerr = ", ".join(f"{k} {v:+.3f}%" for k, v in (r.get("C_err_vs_CST") or {}).items())
        out.append(f"| [{r['title']}]({r['case']}.md) | {r['status']} | {cerr} | "
                   f"{len(r['failed'])} | {r['generated']} |")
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
    ok = all(compare(cid)["status"] == "PASS" for cid in ids)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
