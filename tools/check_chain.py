# -*- coding: utf-8 -*-
"""Gate: chained simulations through ``runner.py --chain``, end to end.

Run under the **solver Python** (numpy + ``wavesim_solver``)::

    <solver-python> tools/check_chain.py [--quick]

Every member is an ordinary job folder (``job.json`` + ``materials.npz``) built
here analytically, so the gate needs no FreeCAD. Two parts:

**Contract** (always). A vacuum box and a finer one (so a shorter CFL step),
each with a lumped chain port, joined through a series resistor, plus a coax
whose waveguide chain port is terminated by a resistor in the same netlist:

* the chain folder and every member folder get their results, the members run
  on the smallest step and say which step they asked for;
* the chain's interface records are the members' own port records;
* the series resistor's law holds every step: ``I_A = -I_B`` and
  ``V_A - V_B = -R*I_A`` on the mid-step terminal voltages, which are also the
  recorded node voltages;
* the coax sees the resistor's reflection ``(R - Z_ref)/(R + Z_ref)``;
* run on its own, a member's chain ports are open (lumped, still recording
  its voltage) / matched (waveguide).

**Coax T-junction** (skipped with ``--quick``). Coax arms, each its own
member, joined at a junction:

* *circuit T* -- three arms meet at one netlist node. A pulse from the source
  arm reflects ``-1/3`` and transmits ``2/3`` into each matched arm, as
  transmission-line theory says for three equal lines in parallel. The third
  arm's far end is then made open, shorted and ``3*Z_ref`` through the
  netlist; its echo comes back through the junction as ``(2/3)*G*(2/3)``
  with ``G = +1, -1, 1/2``, exactly one round trip later (an interface adds
  no delay). The short is the case that needs the waveguide port's
  same-step circuit solve: this mesh has ``c*dt/dx ≈ 0.57``.
* *3D hub* -- a T-shaped coax junction member with three waveguide chain
  ports, an arm on each, against the same T built as one monolithic grid.
  The two matched far ends must read the same pulse, up to the interfaces'
  own steps.
"""

import json
import os
import shutil
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "solver"))  # runner.py

import numpy as np

import runner

DX = 1.0e-3           # coax cell
A_IN, B_OUT = 3e-3, 8e-3
CROSS = 18            # coax cross-section, cells (centre on a node)
ARM = 40              # arm length, cells
FMAX = 6e9
R_SERIES = 25.0


# --------------------------------------------------------------------------- #
# Member builders
# --------------------------------------------------------------------------- #

def _centres(n, d):
    return (np.arange(n) + 0.5) * d


def _materials(pec):
    ones = np.ones(pec.shape)
    return {"eps_x": ones, "eps_y": ones, "eps_z": ones,
            "mu_x": ones, "mu_y": ones, "mu_z": ones, "pec_mask": pec}


def _coax_x(nx):
    """A coax along x: (inner | outside the shield) is PEC."""
    yc = zc = 0.5 * CROSS * DX
    y = _centres(CROSS, DX)[None, :, None]
    z = _centres(CROSS, DX)[None, None, :]
    r2 = (y - yc) ** 2 + (z - zc) ** 2
    pec = (r2 < A_IN ** 2) | (r2 >= B_OUT ** 2)
    return np.broadcast_to(pec, (nx, CROSS, CROSS)).copy()


def _tee(nx, ny, xc):
    """A coax along x at y = z = CROSS/2, with a branch from x = xc to +y."""
    yc = zc = 0.5 * CROSS * DX
    x = _centres(nx, DX)[:, None, None]
    y = _centres(ny, DX)[None, :, None]
    z = _centres(CROSS, DX)[None, None, :]
    r_main = (y - yc) ** 2 + (z - zc) ** 2
    r_branch = (x - xc) ** 2 + (z - zc) ** 2
    up = y >= yc
    inner = (r_main < A_IN ** 2) | ((r_branch < A_IN ** 2) & up)
    fill = (r_main < B_OUT ** 2) | ((r_branch < B_OUT ** 2) & up)
    return np.broadcast_to(inner | ~fill, (nx, ny, CROSS)).copy()


def _wg(name, normal, face, n, drive, amplitude=0.0, interface=None):
    entry = {"name": name, "normal": normal, "face": face,
             "position": 0.0 if face.endswith("0") else n * DX}
    if drive == "chain":
        entry.update(drive="chain", interface=interface or name)
    else:
        entry.update(drive="waveform", excitation={
            "type": "gaussian", "fmax": FMAX, "amplitude": amplitude})
    return entry


def _write(folder, job, arrays=None):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "job.json"), "w", encoding="utf-8") as fh:
        json.dump(job, fh, indent=2)
    if arrays is not None:
        np.savez(os.path.join(folder, "materials.npz"), **arrays)


def _coax_job(nx, ports, pec_faces=("y0", "y1", "z0", "z1"), ny=CROSS):
    return {"backend": "numba", "steps": 10,
            "grid": {"Nx": nx, "Ny": ny, "Nz": CROSS,
                     "dx": DX, "dy": DX, "dz": DX},
            "boundary": {"d_pml": 0, "faces": [], "pec_faces": list(pec_faces)},
            "source": None, "waveguide_ports": ports, "monitors": {}}


def _arm(folder, near, far, far_amplitude=0.0):
    """A coax arm: a chain port *near* on x0, and on x1 either a waveform port
    (launch / absorber) or, with ``far='chain:<name>'``, a second chain port."""
    ports = [_wg(near, "x", "x0", ARM, "chain")]
    if far.startswith("chain:"):
        ports.append(_wg(far[6:], "x", "x1", ARM, "chain"))
    else:
        ports.append(_wg(far, "x", "x1", ARM, "waveform", far_amplitude))
    _write(folder, _coax_job(ARM, ports), _materials(_coax_x(ARM)))


def _box_job(dx, steps=10):
    n = 20
    c = 10 * dx
    return {"backend": "numba", "steps": steps,
            "grid": {"Nx": n, "Ny": n, "Nz": n, "dx": dx, "dy": dx, "dz": dx},
            "boundary": {"d_pml": 5, "faces": ["x0", "x1", "y0", "y1",
                                               "z0", "z1"], "pec_faces": []},
            "source": {"component": "Ez", "x": c, "y": c, "z": c,
                       "excitation": {"type": "gaussian", "fmax": 40e9,
                                      "amplitude": 1.0}},
            "lumped_ports": [{"name": "L", "drive": "chain", "interface": "L",
                              "p0": [7 * dx, 10 * dx, 10 * dx],
                              "p1": [7 * dx, 10 * dx, 11 * dx]}],
            "monitors": {}}


def _chain(folder, members, netlist, ports, **extra):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "circuit.cir"), "w", encoding="utf-8") as fh:
        fh.write("* chain gate\n" + netlist + ".end\n")
    spec = {"chain_version": 1, "netlist": "circuit.cir",
            "members": [{"name": m, "workdir": m} for m in members],
            "ports": [{"member": m, "interface": i, "plus": p, "minus": n}
                      for m, i, p, n in ports]}
    spec.update(extra)
    with open(os.path.join(folder, "chain.json"), "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)


def _load(folder):
    with open(os.path.join(folder, "summary.json"), encoding="utf-8") as fh:
        summary = json.load(fh)
    return summary, np.load(os.path.join(folder, "results.npz"))


def _waves(data, key, z_ref):
    v = data[key + "v_values"]
    zi = z_ref * data[key + "i_values"]
    return 0.5 * (v + zi), 0.5 * (v - zi)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

_FAILS = []


def _check(label, ok, detail=""):
    print("  [{}] {}{}".format("ok" if ok else "FAIL", label,
                               " -- " + detail if detail else ""))
    if not ok:
        _FAILS.append(label)


# --------------------------------------------------------------------------- #
# Part 1: contract
# --------------------------------------------------------------------------- #

def contract(root):
    print("\ncontract")
    top = os.path.join(root, "contract")
    _write(os.path.join(top, "boxA"), _box_job(0.5e-3))
    _write(os.path.join(top, "boxB"), _box_job(0.4e-3))
    _arm(os.path.join(top, "coax"), "W", "far", far_amplitude=1.0)
    r_term = 176.0

    # Standalone first (a chain run would overwrite these results).
    solo = os.path.join(root, "solo")
    shutil.copytree(top, solo)
    box = runner.run_job(os.path.join(solo, "boxA"))
    lumped = box.get("lumped_ports") or [{}]
    _sb, d_box = _load(os.path.join(solo, "boxA"))
    _check("standalone lumped chain port is an open circuit",
           lumped[0].get("drive") == "chain"
           and lumped[0].get("chained") is False
           and not np.any(d_box["lumped_0i_values"])
           and np.any(d_box["lumped_0v_values"]))
    coax = runner.run_job(os.path.join(solo, "coax"))
    near = [p for p in coax.get("ports", []) if p["name"] == "W"]
    _check("standalone waveguide chain port is a matched absorber",
           bool(near) and near[0]["drive"] == "chain"
           and near[0]["chained"] is False)

    _chain(top, ["boxA", "boxB", "coax"],
           "R1 a b {}\nRw w 0 {}\n".format(R_SERIES, r_term),
           [("boxA", "L", "a", "0"), ("boxB", "L", "b", "0"),
            ("coax", "W", "w", "0")],
           max_time=0.6e-9, save_nodes=["a", "b"])
    chain = runner.run_chain(top)
    s_a, d_a = _load(os.path.join(top, "boxA"))
    s_b, d_b = _load(os.path.join(top, "boxB"))
    s_c, d_c = _load(os.path.join(top, "coax"))
    s, d = _load(top)

    own = [m["dt_requested"] for m in chain["members"]]
    _check("shared dt is the smallest member's",
           chain["dt"] == min(own) == s_b["dt"] == s_a["dt"] == s_c["dt"]
           and own[1] < own[0], "dt = {:.4g} s".format(chain["dt"]))
    _check("member summaries name the chain",
           s_a["chain"]["member"] == "boxA" and s_a["dt_requested"] == own[0])
    _check("steps cover max_time",
           chain["steps"] * chain["dt"] >= 0.6e-9 > (chain["steps"] - 1)
           * chain["dt"])
    same = all(np.array_equal(d["lumped_{}{}_values".format(k, q)],
                              src[key + q + "_values"])
               for k, (src, key) in enumerate(
                   [(d_a, "lumped_0"), (d_b, "lumped_0"), (d_c, "port_0")])
               for q in "vi")
    _check("interface records are the members' port records", same)

    va, ia = d_a["lumped_0v_values"], d_a["lumped_0i_values"]
    vb, ib = d_b["lumped_0v_values"], d_b["lumped_0i_values"]
    mid_a = 0.5 * (va + np.concatenate(([0.0], va[:-1])))
    mid_b = 0.5 * (vb + np.concatenate(([0.0], vb[:-1])))
    scale_i = np.max(np.abs(ia))
    scale_v = np.max(np.abs(mid_a))
    _check("series R: I_A = -I_B",
           scale_i > 0 and np.max(np.abs(ia + ib)) <= 1e-12 * scale_i,
           "peak I = {:.3g} A".format(scale_i))
    _check("series R: V_A - V_B = -R*I_A",
           np.max(np.abs(mid_a - mid_b + R_SERIES * ia)) <= 1e-9 * scale_v)
    names = [n["node"] for n in s["voltages"]]
    node_a = d["voltage_{}_values".format(names.index("a"))]
    _check("recorded node voltage is the terminal voltage",
           np.max(np.abs(node_a - mid_a)) <= 1e-9 * scale_v)

    z_ref = [p for p in s_c["ports"] if p["name"] == "W"][0]["reference_impedance"]
    k = [p["name"] for p in s_c["ports"]].index("W")
    a, b = _waves(d_c, "port_{}".format(k), z_ref)
    peak = int(np.argmax(np.abs(b)))
    gamma = (r_term - z_ref) / (r_term + z_ref)
    got = a[peak + 1] / b[peak]
    _check("coax sees the netlist resistor's reflection",
           abs(got - gamma) < 0.03,
           "{:.4f} vs (R - Z_ref)/(R + Z_ref) = {:.4f}".format(got, gamma))


# --------------------------------------------------------------------------- #
# Part 2: coax T-junction
# --------------------------------------------------------------------------- #

def _port_key(summary, name):
    ports = summary["ports"]
    k = [p["name"] for p in ports].index(name)
    return "port_{}".format(ports[k]["source_index"]), ports[k]["reference_impedance"]


def circuit_tee(root, far_end, label):
    """Three arms on one node; arm 3's far end ends in *far_end* (netlist)."""
    top = os.path.join(root, "ctee_" + label)
    _arm(os.path.join(top, "src"), "near", "launch", far_amplitude=1.0)
    _arm(os.path.join(top, "arm2"), "near", "far")
    _arm(os.path.join(top, "arm3"), "near", "chain:far")
    _chain(top, ["src", "arm2", "arm3"], far_end,
           [("src", "near", "j", "0"), ("arm2", "near", "j", "0"),
            ("arm3", "near", "j", "0"), ("arm3", "far", "e", "0")],
           max_time=1.1e-9)
    runner.run_chain(top)
    s_src, d_src = _load(os.path.join(top, "src"))
    s_2, d_2 = _load(os.path.join(top, "arm2"))
    s_3, _d3 = _load(os.path.join(top, "arm3"))
    key, z_src = _port_key(s_src, "near")
    a, b = _waves(d_src, key, z_src)
    key2, z_2 = _port_key(s_2, "near")
    a2, _b2 = _waves(d_2, key2, z_2)
    _key3f, z_3f = _port_key(s_3, "far")
    return a, b, a2, z_3f, s_src["dt"]


def check_circuit_tee(root):
    print("\ncoax T-junction, circuit T (three arms on one netlist node)")
    # Matched: arm 3's far end is a resistor of Z_ref, so no echo returns.
    # Z_ref is known only after a run; the first run (open far end) gives it.
    a, b, a2, z_far, dt = circuit_tee(root, "", "open")
    peak = int(np.argmax(np.abs(b)))
    inc = b[peak]
    refl, trans = a[peak + 1] / inc, a2[peak + 1] / inc
    _check("junction reflection -1/3", abs(refl + 1.0 / 3.0) < 0.03,
           "{:.4f}".format(refl))
    _check("junction transmission 2/3", abs(trans - 2.0 / 3.0) < 0.03,
           "{:.4f}".format(trans))

    trip = int(round(2 * (ARM - 2) * DX / 2.998e8 / dt))

    def echo(a_wave):
        lo = peak + trip // 2
        window = a_wave[lo:lo + trip]
        k = int(np.argmax(np.abs(window)))
        return window[k] / inc, lo + k - (peak + 1)

    cases = [("open", "", 1.0),
             ("short", "Rs e 0 1e-6\n", -1.0),
             ("3*Z_ref", "Rt e 0 {!r}\n".format(3.0 * z_far), 0.5)]
    for label, deck, g_end in cases:
        if label == "open":
            got, delay = echo(a)
        else:
            a_c, _b, _a2, _z, _dt = circuit_tee(root, deck,
                                               label.replace("*", "x"))
            got, delay = echo(a_c)
        want = (2.0 / 3.0) * g_end * (2.0 / 3.0)
        _check("far end {}: echo {:+.3f}".format(label, want),
               abs(got - want) < 0.05 and abs(delay - trip) <= 2,
               "{:+.4f} after {} steps (round trip {})".format(got, delay,
                                                                trip))


HUB_STUB = 30          # junction centre to each hub port plane, cells


def _hub(folder, chain_ports):
    """The T: main coax along x, branch to +y; ports on x0, x1, y1.

    The port planes sit ``HUB_STUB`` cells from the junction centre: a
    waveguide port carries the TEM mode only, so it has to be where the
    junction's evanescent (non-TEM) fields have died out.
    """
    nx, ny = 2 * HUB_STUB, CROSS // 2 + HUB_STUB
    ports = [_wg(n, normal, face, nx if normal == "x" else ny, "chain")
             for n, normal, face in chain_ports]
    job = _coax_job(nx, ports, pec_faces=("y0", "z0", "z1"), ny=ny)
    _write(folder, job, _materials(_tee(nx, ny, HUB_STUB * DX)))
    return nx, ny


def check_hub(root):
    print("\ncoax T-junction, 3D hub (chained vs one monolithic grid)")
    max_time = 1.0e-9
    top = os.path.join(root, "hub")
    nx_h, ny_h = _hub(os.path.join(top, "hub"),
                      [("L", "x", "x0"), ("R", "x", "x1"), ("U", "y", "y1")])
    _arm(os.path.join(top, "src"), "near", "launch", far_amplitude=1.0)
    _arm(os.path.join(top, "right"), "near", "far")
    _arm(os.path.join(top, "up"), "near", "far")
    _chain(top, ["hub", "src", "right", "up"], "",
           [("hub", "L", "l", "0"), ("src", "near", "l", "0"),
            ("hub", "R", "r", "0"), ("right", "near", "r", "0"),
            ("hub", "U", "u", "0"), ("up", "near", "u", "0")],
           max_time=max_time)
    chain = runner.run_chain(top)

    # The same T in one grid: every arm's plane-to-plane length kept.
    mono = os.path.join(root, "mono")
    nx = 2 * ARM + nx_h - 4
    ny = ny_h + ARM - 2
    xc = (ARM - 2 + HUB_STUB) * DX
    ports = [_wg("launch", "x", "x0", nx, "waveform", 1.0),
             _wg("right", "x", "x1", nx, "waveform"),
             _wg("up", "y", "y1", ny, "waveform")]
    job = _coax_job(nx, ports, pec_faces=("y0", "z0", "z1"), ny=ny)
    job["steps"] = int(np.ceil(max_time / chain["dt"]))
    _write(mono, job, _materials(_tee(nx, ny, xc)))
    s_m = runner.run_job(mono)
    _check("monolithic and chained share dt", s_m["dt"] == chain["dt"])
    _sm, d_m = _load(mono)

    for arm, mono_name in (("right", "right"), ("up", "up")):
        s_arm, d_arm = _load(os.path.join(top, arm))
        key, _z = _port_key(s_arm, "far")
        v_chain = d_arm[key + "v_values"]
        key_m, _zm = _port_key(s_m, mono_name)
        v_mono = d_m[key_m + "v_values"]
        peak = np.max(np.abs(v_mono))
        k_peak = int(np.argmax(np.abs(v_mono)))
        pulse = slice(max(0, k_peak - 60), k_peak + 60)
        n = len(v_mono) - 8

        def error(lag, window):
            diff = np.abs(v_chain[lag:lag + n] - v_mono[:n])[window]
            return float(np.max(diff)) / peak

        # The cut planes shift the arrival by about a step; align on the main
        # pulse, then judge the pulse and the whole record. The tail's few per
        # cent are the staircased T's own slow ringing, which the monolithic
        # grid has too, sampled slightly differently.
        lag = min(range(0, 8), key=lambda l: error(l, pulse))
        err_pulse, err_all = error(lag, pulse), error(lag, slice(None))
        _check("{} arm far end matches the monolithic T".format(arm),
               lag <= 6 and err_pulse < 0.03 and err_all < 0.08,
               "peak {:.3f} V, lag {} steps, main pulse within {:.1%}, whole "
               "record within {:.1%} of peak".format(peak, lag, err_pulse,
                                                     err_all))


def main(argv):
    quick = "--quick" in argv
    root = tempfile.mkdtemp(prefix="wavesim_chain_gate_")
    try:
        contract(root)
        if not quick:
            check_circuit_tee(root)
            check_hub(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("\nCHECK CHAIN:", "PASS" if not _FAILS else
          "FAIL ({})".format(", ".join(_FAILS)))
    return 1 if _FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
