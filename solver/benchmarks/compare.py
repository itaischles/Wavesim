"""Compare Wavesim with CST for every benchmark case and write one results page.

    <solver-python> -m benchmarks.compare            # all cases

Run from ``solver/``. Reads ``<workdir>/wavesim/<id>.wavesim.json`` and
``<workdir>/refs/<id>.cst.json`` for each case and writes
``docs/solver/cst_benchmark/CST_COMPARISON.md`` plus one figure per case in ``img/``.

The reference is CST's adaptive tetrahedral solve. CST's hexahedral solver on
exactly Wavesim's grids is shown alongside. Nothing is judged; the page reports
how far each solver is from the reference.
"""

import sys

import numpy as np

from . import geometry, schema, workdir

EXCLUDE_CELLS = 2.0
SECTIONS = {"electrostatic": "Electrostatics", "magnetostatic": "Magnetostatics",
            "fullwave": "Full wave (FDTD)"}


# ---------------------------------------------------------------------- #
# Quantities
# ---------------------------------------------------------------------- #

def capacitances(q):
    """``{(a, b): value}`` for the upper triangle of the Maxwell matrix."""
    cap = q.get("capacitance")
    if not cap:
        return {}
    n = cap["names"]
    return {(a, b): float(cap["maxwell_F"][i][j])
            for i, a in enumerate(n) for j, b in enumerate(n) if j >= i}


def inductances(case, q):
    """``{(a, b): value}`` for the compared part of the inductance matrix's
    upper triangle (only the mutuals when a loop's self term is mesh-bound)."""
    ind = q.get("inductance")
    if not ind:
        return {}
    n = ind["names"]
    mutual_only = "mutual" in case.get("outputs", {}).get("compare", [])
    return {(a, b): float(ind["L_H"][i][j])
            for i, a in enumerate(n) for j, b in enumerate(n)
            if j > i or (j == i and not mutual_only)}


def matrix_entries(case, q):
    return inductances(case, q) if case["physics"] == "magnetostatic" else capacitances(q)


def label(case, name):
    src = case.get("magnetostatic") or {}
    items = case["conductors"] + src.get("loops", []) + src.get("ports", [])
    return next((c.get("label", name) for c in items if c["name"] == name), name)


def cap_label(case, a, b):
    if case["physics"] == "magnetostatic":
        return f"L({label(case, a)})" if a == b else f"M({label(case, a)}, {label(case, b)})"
    if a == b:
        return f"C({label(case, a)})"
    return f"C({label(case, a)}, {label(case, b)})"


def line_points(line):
    return schema.line_points(line)


_DIRS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                  if (i, j, k) != (0, 0, 0)], float)
_DIRS /= np.linalg.norm(_DIRS, axis=1)[:, None]


def line_mask(case, line, dist):
    """Points away from metal (and, for E, from dielectric boundaries; for B,
    from permeable-body boundaries and current loops)."""
    _, pts = line_points(line)
    probe = np.concatenate([pts[:, None, :], pts[:, None, :] + dist * _DIRS[None]], axis=1)
    near = np.zeros(len(pts), bool)
    for c in case["conductors"]:
        near |= geometry.inside(c["shape"], *probe.transpose(2, 0, 1)).any(axis=1)
    bodies = {"E": case.get("dielectrics", []), "B": case.get("magnetics", [])}.get(line["field"], [])
    for d in bodies:
        ins = geometry.inside(d["shape"], *probe.transpose(2, 0, 1))
        near |= ins.any(axis=1) & ~ins.all(axis=1)
    if line["field"] == "B":
        for lp in (case.get("magnetostatic") or {}).get("loops", []):
            wire = schema.loop_points(lp)
            d = np.linalg.norm(pts[:, None, :] - wire[None], axis=2).min(axis=1)
            near |= d < dist
    return ~near


def line_values(line, q):
    if line["field"] == "phi":
        return np.asarray(q["phi_V"], float)
    if line["field"] == "B":
        return np.linalg.norm(np.asarray(q["B_T"], float), axis=1) * 1e3      # |B| in mT
    d = np.asarray(line["end"], float) - np.asarray(line["start"], float)
    d /= np.linalg.norm(d)
    return np.asarray(q["E_V_per_m"], float) @ d


def rms(case, line, got, ref, keep):
    g, r = line_values(line, got), line_values(line, ref)
    ok = keep & np.isfinite(g) & np.isfinite(r)
    scale = (max(abs(c["drive_V"]) for c in case["conductors"] if c["role"] == "terminal")
             if line["field"] == "phi" else np.abs(r[ok]).max())
    return float(np.sqrt(np.mean((g[ok] - r[ok]) ** 2)) / scale)


# ---------------------------------------------------------------------- #
# One case
# ---------------------------------------------------------------------- #

def load(case_id):
    case = schema.load_case(case_id)
    ws = schema.read_result(workdir.wavesim_result(case["id"]))
    cst = schema.read_result(workdir.reference_result(case["id"]))
    wruns = sorted((r for r in ws["runs"] if r["geometry"] == "conformal"), key=lambda r: -r["h_m"])
    hruns = sorted((r for r in cst["runs"] if r.get("h_m")), key=lambda r: -r["h_m"])
    tet = next((r for r in cst["runs"] if r["geometry"] == "tetrahedral"), None)
    stale = any(r.get("case_sha256") != case["_sha256"] for r in (ws, cst))
    return case, wruns, hruns, tet, stale


def figure(case, wruns, hruns, tet, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = tet["quantities"] if tet else hruns[-1]["quantities"]
    lines = case.get("outputs", {}).get("lines", [])
    fig, axes = plt.subplots(1, 1 + len(lines), figsize=(4.2 * (1 + len(lines)), 3.4),
                             squeeze=False)
    ax = axes[0, 0]
    cref = matrix_entries(case, ref)
    for k, (key, c0) in enumerate(cref.items()):
        col = f"C{k}"
        for runs, style, who in ((wruns, "o-", "Wavesim"), (hruns, "^--", "CST hex")):
            if len(runs) != 0:
                h = [r["h_m"] * 1e3 for r in runs]
                e = [abs(matrix_entries(case, r["quantities"])[key] / c0 - 1) * 100 for r in runs]
                ax.loglog(h, np.maximum(e, 1e-4), style, color=col,
                          label=f"{who}, {cap_label(case, *key)}")
    hs = [r["h_m"] * 1e3 for r in wruns]
    ax.set_xticks(hs)
    ax.set_xticks([], minor=True)
    ax.set_xticklabels([f"{h:.3g}" for h in hs])
    ax.set_xlabel("cell size [mm]")
    ax.set_ylabel("|error| vs CST tetrahedral [%]")
    ax.set_title("Inductance" if case["physics"] == "magnetostatic" else "Capacitance", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=6.5)

    h_fine = wruns[-1]["h_m"]
    banded = False
    for ax, line in zip(axes[0, 1:], lines):
        s, _ = line_points(line)
        s = s * 1e3
        keep = line_mask(case, line, EXCLUDE_CELLS * h_fine)
        banded = banded or not keep.all()
        ds = 0.5 * (s[1] - s[0])
        for x in s[~keep]:
            ax.axvspan(x - ds, x + ds, color="0.9", lw=0)
        name = line["name"]
        ax.plot(s, line_values(line, ref["lines"][name]), "k-", lw=1.3, label="CST tetrahedral")
        ax.plot(s, line_values(line, hruns[-1]["quantities"]["lines"][name]), "r--", lw=1,
                label=f"CST hex, {h_fine * 1e3:.3g} mm, RMS diff "
                      f"{100 * rms(case, line, hruns[-1]['quantities']['lines'][name], ref['lines'][name], keep):.2f}%")
        ax.plot(s, line_values(line, wruns[-1]["quantities"]["lines"][name]), "o", ms=2.5,
                color="C1", label=f"Wavesim, {h_fine * 1e3:.3g} mm, RMS diff "
                f"{100 * rms(case, line, wruns[-1]['quantities']['lines'][name], ref['lines'][name], keep):.2f}%")
        ax.set_xlabel("distance along line [mm]")
        ax.set_ylabel({"phi": "potential [V]", "B": "|B| [mT]"}.get(line["field"], "E along line [V/m]"))
        ax.set_title(line.get("label", name), fontsize=8.5)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return banded


def rows(case, wruns, hruns, tet, stale):
    ref = matrix_entries(case, (tet or hruns[-1])["quantities"])
    w = matrix_entries(case, wruns[-1]["quantities"])
    c = matrix_entries(case, hruns[-1]["quantities"])
    unit, scale = ("nH", 1e9) if case["physics"] == "magnetostatic" else ("pF", 1e12)
    out = []
    for key, r in ref.items():
        out.append(f"| {case['title'].split(':')[0]} | {cap_label(case, *key)} | "
                   f"{r * scale:.5g} {unit} | {wruns[-1]['h_m'] * 1e3:.3g} mm | "
                   f"{100 * (w[key] / r - 1):+.2f}% | {100 * (c[key] / r - 1):+.2f}%"
                   + (" (out of date)" if stale else "") + " |")
    return out


# ---------------------------------------------------------------------- #
# Full wave
# ---------------------------------------------------------------------- #

def _cplx(q, k):
    return np.asarray(q[k], float) @ np.array([1, 1j])


def match_modes(ref, got, fmin, fmax, tol=0.02):
    """Nearest peak in ``got`` for every reference mode in band; a peak claimed
    by two modes stays with the closer one (the other is "not resolved")."""
    ref = [f for f in ref if fmin <= f <= fmax]
    got = np.asarray(got, float)
    pairs = {}
    for i, f in enumerate(ref):
        if got.size == 0:
            continue
        j = int(np.argmin(np.abs(got - f)))
        if abs(got[j] / f - 1) <= tol and (j not in pairs or
                                           abs(got[j] - f) < abs(got[j] - ref[pairs[j]])):
            pairs[j] = i
    out = [None] * len(ref)
    for j, i in pairs.items():
        out[i] = float(got[j])
    return ref, out


def fd_metric(case, run, ref):
    """S-params: max |dS11|, |dS21| over the band. Resonances: max |df|/f (%)."""
    fw = case["fullwave"]
    if fw["kind"] == "sparams":
        return {k: float(np.abs(_cplx(run, k) - _cplx(ref, k)).max()) for k in ("S11", "S21")}
    r, g = match_modes(ref["modes_Hz"], run["modes_Hz"], fw["fmin"], fw["fmax"])
    errs = [abs(x / f - 1) * 100 for f, x in zip(r, g) if x is not None]
    return {"modes": max(errs) if errs else float("nan")}


def fd_figure(case, wruns, hruns, tet, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fw = case["fullwave"]
    ref = (tet or hruns[-1])["quantities"]
    hw, hc = wruns[-1]["quantities"], hruns[-1]["quantities"]
    hmm = wruns[-1]["h_m"] * 1e3
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.4))
    if fw["kind"] == "sparams":
        f = np.asarray(ref["freq_Hz"]) / 1e9
        ax = axes[0]
        for k, col in (("S11", "C0"), ("S21", "C2")):
            db = lambda q: 20 * np.log10(np.abs(_cplx(q, k)))
            ax.plot(f, db(ref), "k-", lw=1.3, label="CST tetrahedral" if k == "S11" else None)
            ax.plot(f, db(hc), "r--", lw=1, label=f"CST hex, {hmm:.3g} mm" if k == "S11" else None)
            ax.plot(f, db(hw), "o", ms=2.5, color=col, label=f"Wavesim {k}, {hmm:.3g} mm")
        ax.set_ylabel("|S| [dB]")
        ax.set_title("|S11| and |S21|", fontsize=9)
        ax = axes[1]
        for k, col in (("S11", "C0"), ("S21", "C2")):
            ax.plot(f, np.abs(_cplx(hw, k) - _cplx(ref, k)), "-", color=col, label=f"Wavesim {k}")
            ax.plot(f, np.abs(_cplx(hc, k) - _cplx(ref, k)), "--", color=col, label=f"CST hex {k}")
        ax.set_ylabel("|S - S_ref|")
        ax.set_title(f"Complex error on the finest grid ({hmm:.3g} mm)", fontsize=9)
        for ax in axes[:2]:
            ax.set_xlabel("frequency [GHz]")
        keys = ("S11", "S21")
        ylab = "max |S - S_ref| over the band"
    else:
        r, gw = match_modes(ref["modes_Hz"], hw["modes_Hz"], fw["fmin"], fw["fmax"])
        _, gc = match_modes(ref["modes_Hz"], hc["modes_Hz"], fw["fmin"], fw["fmax"])
        x = np.asarray(r) / 1e9
        ew = [np.nan if g is None else (g / f - 1) * 100 for f, g in zip(r, gw)]
        ec = [np.nan if g is None else (g / f - 1) * 100 for f, g in zip(r, gc)]
        ax = axes[0]
        ax.axhline(0, color="k", lw=0.8)
        ax.plot(x, ew, "o", color="C1", label=f"Wavesim, {hmm:.3g} mm")
        ax.plot(x, ec, "^", color="r", label=f"CST hex, {hmm:.3g} mm")
        miss = [xi for xi, e in zip(x, ew) if np.isnan(e)]
        if miss:
            ax.plot(miss, [0.0] * len(miss), "x", color="C1", ms=7, label="Wavesim: not found")
        ax.set_xlabel("CST tetrahedral resonance [GHz]")
        ax.set_ylabel("frequency error [%]")
        ax.set_title("Resonances on the finest grid", fontsize=9)
        axes[1].axis("off")
        lines = [f"{'CST tet':>7}  {'Wavesim':>8}  {'CST hex':>8}  [GHz]"]
        for f, a_, b_ in zip(r, gw, gc):
            lines.append(f"{f / 1e9:7.3f}  " + "  ".join(
                f"{'--':>8}" if v is None else f"{v / 1e9:8.4f}" for v in (a_, b_)))
        axes[1].text(0, 1, "\n".join(lines), family="monospace", fontsize=7.5, va="top")
        keys = ("modes",)
        ylab = "max |frequency error| [%]"
    ax = axes[2]
    for k, col in zip(keys, ("C0", "C2")):
        for runs, style, who in ((wruns, "o-", "Wavesim"), (hruns, "^--", "CST hex")):
            h = [r["h_m"] * 1e3 for r in runs]
            v = [fd_metric(case, r["quantities"], ref)[k] for r in runs]
            ax.loglog(h, v, style, color=col if k != "modes" else ("C1" if who == "Wavesim" else "r"),
                      label=f"{who}" + (f" {k}" if k != "modes" else ""))
    hs = [r["h_m"] * 1e3 for r in wruns]
    ax.set_xticks(hs)
    ax.set_xticks([], minor=True)
    ax.set_xticklabels([f"{h:.3g}" for h in hs])
    ax.set_xlabel("cell size [mm]")
    ax.set_ylabel(ylab)
    ax.set_title("Error vs CST tetrahedral", fontsize=9)
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fd_rows(case, wruns, hruns, tet, stale):
    fw = case["fullwave"]
    ref = (tet or hruns[-1])["quantities"]
    mw, mc = fd_metric(case, wruns[-1]["quantities"], ref), fd_metric(case, hruns[-1]["quantities"], ref)
    band = f"{fw['fmin'] / 1e9:g}\u2013{fw['fmax'] / 1e9:g} GHz"
    h = f"{wruns[-1]['h_m'] * 1e3:.3g} mm"
    tag = " (out of date)" if stale else ""
    test = case["title"].split(":")[0]
    if fw["kind"] == "sparams":
        return [f"| {test} | {k}: max complex error, {band} | {h} | {mw[k]:.3f} | {mc[k]:.3f}{tag} |"
                for k in ("S11", "S21")]
    n = len([f for f in ref["modes_Hz"] if fw["fmin"] <= f <= fw["fmax"]])

    def found(run):
        _, g = match_modes(ref["modes_Hz"], run["quantities"]["modes_Hz"], fw["fmin"], fw["fmax"])
        k = sum(x is not None for x in g)
        return "" if k == n else f" ({k} of {n} found)"
    return [f"| {test} | {n} resonances, {band}: max frequency error | {h} | "
            f"{mw['modes']:.2f}%{found(wruns[-1])} | {mc['modes']:.2f}%{found(hruns[-1])}{tag} |"]


# ---------------------------------------------------------------------- #
# Page
# ---------------------------------------------------------------------- #

INTRO = """\
# Wavesim compared with CST Studio Suite 2026

A few small problems, each exercising a different part of Wavesim, solved by
Wavesim and by CST. The **reference** is CST's adaptive tetrahedral solve.
Wavesim (conformal cut cells) and CST's Cartesian (hexahedral) solver run on
**the same three uniform grids**, each 1.5 times finer than the last, so the
graphs show how each solver approaches the reference as the grid is refined.
"""


def main(argv=None):
    ids = (argv or sys.argv[1:]) or workdir.all_case_ids()
    data = [load(cid) for cid in ids]
    img = workdir.REPORTS_DIR / "img"
    out = [INTRO]
    for physics, title in SECTIONS.items():
        cases = [d for d in data if d[0]["physics"] == physics]
        if not cases:
            continue
        if physics in ("electrostatic", "magnetostatic"):
            what = "Capacitance" if physics == "electrostatic" else "Inductance"
            out += [f"## {title}", "",
                    f"{what} error against CST tetrahedral, on each test's finest grid.", "",
                    "| test | quantity | CST tetrahedral | finest cell | Wavesim | CST hex, same grid |",
                    "|---|---|---|---|---|---|"]
            for d in cases:
                out += rows(*d)
        else:
            out += [f"## {title}", "",
                    "Error against CST's tetrahedral reference (frequency-domain solver for "
                    "S-parameters, eigenmode solver for resonances), on each test's finest grid. "
                    "CST hex is CST's time-domain or eigenmode solver on the same grid.", "",
                    "| test | quantity | finest cell | Wavesim | CST hex, same grid |",
                    "|---|---|---|---|---|"]
            for d in cases:
                out += fd_rows(*d)
        out.append("")
        for case, wruns, hruns, tet, stale in cases:
            f = img / f"{case['id']}.png"
            banded = (fd_figure if physics == "fullwave" else figure)(
                case, wruns, hruns, tet, f)
            wt = sum(r["wall_s"] for r in wruns)
            ct = sum(r["wall_s"] for r in hruns) + (tet["wall_s"] if tet else 0)
            out += [f"### {case['title']}", "",
                    f"{case['description']} *Exercises:* {case['short']}. Finest cell "
                    f"{wruns[-1]['h_m'] * 1e3:.3g} mm. Total run time for the three grids: "
                    f"Wavesim {wt:.0f} s, CST {ct:.0f} s (including its tetrahedral reference).",
                    "", f"![{case['title']}](img/{f.name})", ""]
            if banded:
                near = {"electrostatic": "metal (or, for the electric field, of a dielectric "
                                         "boundary)",
                        "magnetostatic": "metal, a current loop or the surface of a "
                                         "magnetic body"}[physics]
                out += [f"Grey bands on the line plots: points within two cells of {near}, "
                        "left out of the RMS difference.", ""]
            if case.get("notes"):
                out += [case["notes"], ""]
    path = workdir.REPORTS_DIR / "CST_COMPARISON.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"{len(data)} cases -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
