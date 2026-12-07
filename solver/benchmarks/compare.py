"""Compare Wavesim with CST for every benchmark case and write one results page.

    <solver-python> -m benchmarks.compare            # all cases

Run from ``solver/``. Reads ``<workdir>/wavesim/<id>.wavesim.json`` and
``<workdir>/refs/<id>.cst.json`` for each case and writes
``docs/solver/cst_benchmark/README.md`` plus one figure per case in ``img/``.

The reference is CST's adaptive tetrahedral solve. CST's hexahedral solver on
exactly Wavesim's grids is shown alongside. Nothing is judged; the page reports
how far each solver is from the reference.
"""

import sys

import numpy as np

from . import geometry, schema, workdir

EXCLUDE_CELLS = 2.0
SECTIONS = {"electrostatic": "Electrostatics"}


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


def label(case, name):
    return next((c.get("label", name) for c in case["conductors"] if c["name"] == name), name)


def cap_label(case, a, b):
    if a == b:
        return f"C({label(case, a)})"
    return f"C({label(case, a)}, {label(case, b)})"


def line_points(line):
    return schema.line_points(line)


_DIRS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                  if (i, j, k) != (0, 0, 0)], float)
_DIRS /= np.linalg.norm(_DIRS, axis=1)[:, None]


def line_mask(case, line, dist):
    """Points away from metal (and, for E, from dielectric boundaries)."""
    _, pts = line_points(line)
    probe = np.concatenate([pts[:, None, :], pts[:, None, :] + dist * _DIRS[None]], axis=1)
    near = np.zeros(len(pts), bool)
    for c in case["conductors"]:
        near |= geometry.inside(c["shape"], *probe.transpose(2, 0, 1)).any(axis=1)
    if line["field"] == "E":
        for d in case.get("dielectrics", []):
            ins = geometry.inside(d["shape"], *probe.transpose(2, 0, 1))
            near |= ins.any(axis=1) & ~ins.all(axis=1)
    return ~near


def line_values(line, q):
    d = np.asarray(line["end"], float) - np.asarray(line["start"], float)
    d /= np.linalg.norm(d)
    if line["field"] == "phi":
        return np.asarray(q["phi_V"], float)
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
    cref = capacitances(ref)
    for k, (key, c0) in enumerate(cref.items()):
        col = f"C{k}"
        for runs, style, who in ((wruns, "o-", "Wavesim"), (hruns, "^--", "CST hex")):
            if len(runs) != 0:
                h = [r["h_m"] * 1e3 for r in runs]
                e = [abs(capacitances(r["quantities"])[key] / c0 - 1) * 100 for r in runs]
                ax.loglog(h, np.maximum(e, 1e-4), style, color=col,
                          label=f"{who}, {cap_label(case, *key)}")
    hs = [r["h_m"] * 1e3 for r in wruns]
    ax.set_xticks(hs)
    ax.set_xticks([], minor=True)
    ax.set_xticklabels([f"{h:.3g}" for h in hs])
    ax.set_xlabel("cell size [mm]")
    ax.set_ylabel("|error| vs CST tetrahedral [%]")
    ax.set_title("Capacitance", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=6.5)

    h_fine = wruns[-1]["h_m"]
    for ax, line in zip(axes[0, 1:], lines):
        s, _ = line_points(line)
        s = s * 1e3
        keep = line_mask(case, line, EXCLUDE_CELLS * h_fine)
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
        ax.set_ylabel("potential [V]" if line["field"] == "phi" else "E along line [V/m]")
        ax.set_title(line.get("label", name), fontsize=8.5)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def rows(case, wruns, hruns, tet, stale):
    ref = capacitances((tet or hruns[-1])["quantities"])
    w, c = capacitances(wruns[-1]["quantities"]), capacitances(hruns[-1]["quantities"])
    out = []
    for key, r in ref.items():
        out.append(f"| {case['title'].split(':')[0]} | {cap_label(case, *key)} | "
                   f"{r * 1e12:.5g} pF | {wruns[-1]['h_m'] * 1e3:.3g} mm | "
                   f"{100 * (w[key] / r - 1):+.2f}% | {100 * (c[key] / r - 1):+.2f}%"
                   + (" (out of date)" if stale else "") + " |")
    return out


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
        out += [f"## {title}", "",
                "Capacitance error against CST tetrahedral, on each test's finest grid.", "",
                "| test | quantity | CST tetrahedral | finest cell | Wavesim | CST hex, same grid |",
                "|---|---|---|---|---|---|"]
        for d in cases:
            out += rows(*d)
        out.append("")
        for case, wruns, hruns, tet, stale in cases:
            f = img / f"{case['id']}.png"
            figure(case, wruns, hruns, tet, f)
            wt = sum(r["wall_s"] for r in wruns)
            ct = sum(r["wall_s"] for r in hruns) + (tet["wall_s"] if tet else 0)
            out += [f"### {case['title']}", "",
                    f"{case['description']} *Exercises:* {case['short']}. Finest cell "
                    f"{wruns[-1]['h_m'] * 1e3:.3g} mm; run time Wavesim {wt:.0f} s, CST {ct:.0f} s.",
                    "", f"![{case['title']}](img/{f.name})", ""]
            if case.get("notes"):
                out += [case["notes"], ""]
    out += ["Grey bands on the line plots: points within two cells of metal (or, for the "
            "electric field, of a dielectric boundary), left out of the RMS difference.", ""]
    path = workdir.REPORTS_DIR / "README.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"{len(data)} cases -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
