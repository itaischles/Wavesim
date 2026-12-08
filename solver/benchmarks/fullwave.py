"""Full-wave (FDTD) benchmark runs through the ``wavesim_solver`` API.

Two kinds of case (see ``schema.py``):

``sparams``
    A two-port with TEM :class:`~wavesim_solver.WaveguidePort` s on the two faces
    normal to ``axis``: port 1 launches a Gaussian pulse, port 2 absorbs. Each
    port's record gives wave amplitudes referenced to its own line impedance,
    ``a = (V + Z I)/2``, ``b = (V - Z I)/2``, and
    ``S11 = B1/A1``, ``S21 = B2/A1 * sqrt(Z1/Z2)`` from their DFTs.
``resonance``
    The domain is a closed metal box. Three point sources (Ex, Ey, Ez) at one
    point ring it with a sine-modulated Gaussian; three probes at another
    point record the ringing. Resonant frequencies are the peaks of the
    windowed spectrum.
"""

import time
import warnings

import numpy as np

import wavesim_solver as ws
from wavesim_solver.constants import C0

from . import geometry

AXES = "xyz"


def _dft(x, t, f):
    return np.exp(-2j * np.pi * np.outer(f, t)) @ np.asarray(x, float)


def frequencies(fw):
    return np.linspace(fw["fmin"], fw["fmax"], int(fw.get("n_freq", 96)))


# ---------------------------------------------------------------------- #
# S-parameters
# ---------------------------------------------------------------------- #

def run_sparams(case, h, log=print):
    fw = case["fullwave"]
    a = AXES.index(fw["axis"])
    pad = tuple(1 if i == a else 0 for i in range(3))
    t0 = time.perf_counter()
    grid = geometry.build_grid(case, h, "conformal", pad_lo=pad, pad_hi=pad)
    coords = (grid.x, grid.y, grid.z)[a]
    n_along = (grid.Nx, grid.Ny, grid.Nz)[a]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m1 = ws.solve_tem_modes(grid, normal=fw["axis"], position=float(coords[1]))[0]
        m2 = ws.solve_tem_modes(grid, normal=fw["axis"], position=float(coords[n_along - 1]))[0]
    wave = ws.GaussianPulse.for_fmax(1.25 * fw["fmax"])
    p1 = ws.WaveguidePort(m1, amplitude=1.0, waveform=wave, face=fw["axis"] + "0")
    p2 = ws.WaveguidePort(m2, face=fw["axis"] + "1")
    pec = tuple(f"{c}{s}" for c in AXES if c != fw["axis"] for s in "01")
    sim = ws.Simulation(grid, pec_faces=pec, backend="numba")
    sim.add_boundary(p1)
    sim.add_boundary(p2)

    length = case["domain"]["max"][a] - case["domain"]["min"][a]
    min_steps = int((2 * wave.t0 + 4 * length / C0) / grid.dt)
    limit = 10 ** (fw.get("decay_db", -60) / 20)
    chunk, steps = 200, 0
    while True:
        sim.run(chunk)
        steps += chunk
        if steps < min_steps:
            continue
        b = [np.abs(np.asarray(p.voltages[-chunk:]) - p.reference_impedance
                    * np.asarray(p.currents[-chunk:])) for p in (p1, p2)]
        peak = max(np.abs(np.asarray(p1.voltages)).max(), 1e-300)
        if max(x.max() for x in b) < limit * peak or steps > 50 * min_steps:
            break

    f = frequencies(fw)
    waves = []
    for p in (p1, p2):
        V, I = np.asarray(p.voltages), np.asarray(p.currents)
        t = np.asarray(p.times)
        Z = p.reference_impedance
        waves.append((_dft(0.5 * (V + Z * I), t, f), _dft(0.5 * (V - Z * I), t, f), Z))
    (A1, B1, Z1), (_, B2, Z2) = waves
    S11, S21 = B1 / A1, B2 / A1 * np.sqrt(Z1 / Z2)
    wall = time.perf_counter() - t0
    log(f"  sparams h={h * 1e3:.4f} mm cells={grid.Nx}x{grid.Ny}x{grid.Nz} steps={steps} "
        f"Z0={Z1:.2f} ohm {wall:.1f}s")
    return {"label": f"conformal h={h * 1e3:.4g}mm", "geometry": "conformal", "h_m": h,
            "cells": [grid.Nx, grid.Ny, grid.Nz], "unknowns": int(grid.Nx * grid.Ny * grid.Nz),
            "steps": steps, "wall_s": wall,
            "quantities": {"freq_Hz": f.tolist(), "Z0_ohm": float(Z1),
                           "S11": np.c_[S11.real, S11.imag].tolist(),
                           "S21": np.c_[S21.real, S21.imag].tolist()}}


# ---------------------------------------------------------------------- #
# Resonances
# ---------------------------------------------------------------------- #

def modulated_gaussian(fmin, fmax):
    fc, bw = 0.5 * (fmin + fmax), fmax - fmin
    tau = 3.0 / (np.pi * bw)
    t0 = 4.0 * tau

    def w(t):
        return np.sin(2 * np.pi * fc * (t - t0)) * np.exp(-((t - t0) / tau) ** 2)
    w.t_end = 2 * t0
    return w


def spectral_peaks(t, signals, fmin, fmax, t_start, rel=1e-3, pad=16):
    """Peak frequencies of the summed power spectrum after ``t_start``."""
    t = np.asarray(t)
    keep = t >= t_start
    dt = t[1] - t[0]
    n = keep.sum()
    win = np.hanning(n)
    nfft = int(2 ** np.ceil(np.log2(n * pad)))
    P = sum(np.abs(np.fft.rfft(np.asarray(s)[keep] * win, nfft)) ** 2 for s in signals)
    f = np.fft.rfftfreq(nfft, dt)
    band = (f >= fmin) & (f <= fmax)
    idx = np.nonzero(band)[0]
    L = np.log(P + 1e-300)
    peaks = []
    for i in idx[1:-1]:
        if P[i] > P[i - 1] and P[i] >= P[i + 1] and P[i] > rel * P[band].max():
            d = 0.5 * (L[i - 1] - L[i + 1]) / (L[i - 1] - 2 * L[i] + L[i + 1])
            peaks.append((f[i] + d * (f[1] - f[0]), P[i]))
    peaks.sort()
    return [p[0] for p in peaks], [p[1] / P[band].max() for p in peaks]


def run_resonance(case, h, log=print):
    fw = case["fullwave"]
    t0 = time.perf_counter()
    geom = "conformal" if case.get("conductors") else "staircase"
    # pec_faces puts the high-side walls on node N-1, so the box needs one
    # cell beyond its far corner for the walls to land on the domain faces.
    grid = geometry.build_grid(case, h, geom, pad_lo=(0, 0, 0), pad_hi=(1, 1, 1))
    o = np.asarray(grid.bench_origin)
    w = modulated_gaussian(fw["fmin"], fw["fmax"])
    src = np.asarray(fw["source"], float) - o
    prb = np.asarray(fw["probe"], float) - o
    probes = [ws.FieldProbe(c, *prb) for c in ("Ex", "Ey", "Ez")]
    sim = ws.Simulation(grid, sources=[ws.PointSource(c, *src, w) for c in ("Ex", "Ey", "Ez")],
                        monitors=probes, backend="numba",
                        pec_faces=("x0", "x1", "y0", "y1", "z0", "z1"))
    steps = int(fw.get("duration_s", 20e-9) / grid.dt)
    sim.run(steps)
    freqs, amps = spectral_peaks(probes[0].times, [p.values for p in probes],
                                 fw["fmin"], fw["fmax"], w.t_end)
    wall = time.perf_counter() - t0
    log(f"  resonance h={h * 1e3:.4f} mm cells={grid.Nx}x{grid.Ny}x{grid.Nz} steps={steps} "
        f"peaks(GHz)={[round(x / 1e9, 4) for x in freqs]} {wall:.1f}s")
    return {"label": f"{geom} h={h * 1e3:.4g}mm", "geometry": "conformal", "h_m": h,
            "cells": [grid.Nx, grid.Ny, grid.Nz], "unknowns": int(grid.Nx * grid.Ny * grid.Nz),
            "steps": steps, "wall_s": wall,
            "quantities": {"modes_Hz": freqs, "peak_rel": amps}}


def run_level(case, h, log=print):
    kind = case["fullwave"]["kind"]
    return (run_sparams if kind == "sparams" else run_resonance)(case, h, log)
