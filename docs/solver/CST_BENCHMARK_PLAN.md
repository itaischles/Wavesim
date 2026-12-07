# CST benchmark plan

Goal: a quick, honest check that Wavesim agrees with CST Studio Suite 2026, using
a few small problems that each exercise a different solver mode. Wavesim's
exact-solution tests already live in `solver/tests`, so this benchmark compares
only with CST and gives no pass/fail verdicts.

## Rules

- No CST file in the repository: no projects, exports or driver scripts. They
  live in a scratch folder (`%USERPROFILE%\wavesim_cst_bench`, or
  `$WAVESIM_CST_BENCH`).
- The repository keeps the case definitions (`solver/benchmarks/cases`), the
  Wavesim-side code (`solver/benchmarks`) and **one results page**
  (`docs/solver/cst_benchmark/CST_COMPARISON.md`, plus one figure per case).
- Wavesim runs through the solver API only, not through FreeCAD or `runner.py`.
- Keep it fast: 3 grids per case and a few minutes of CST time per case.

## Method

- **Case:** a JSON file in SI units (schema in `schema.py`). Both sides
  rebuild the geometry from it.
- **Wavesim:** its conformal (cut-cell) method on 3 uniform grids, each 1.5
  times finer than the last.
- **CST, hexahedral:** CST's Cartesian (hexahedral FIT with PBA) solver on
  exactly the same grids, with snapping, refinement and adaption switched off.
  The CST script checks that the grid is uniform.
- **CST, tetrahedral:** the **reference**. Electrostatics uses an adaptive
  second-order solve, refined until the energy changes by less than 0.1%.
  S-parameters use the adaptive frequency-domain solver, and resonances the
  eigenmode solver.
- **CST, hexahedral solver for full-wave cases:** the time-domain solver for
  S-parameters, the eigenmode solver for resonances.
- **Report:** per case, capacitance error against the reference for every
  grid (one graph), and fields along a few lines on the finest grid (graphs
  with RMS differences).

## Running

```powershell
cd solver
<solver-python> -m benchmarks.run_wavesim all-es all-fd    # seconds
<cst-python> %USERPROFILE%\wavesim_cst_bench\cst\scripts\build_es_case.py <repo>\solver\benchmarks\cases\es_<..>.json
<cst-python> %USERPROFILE%\wavesim_cst_bench\cst\scripts\build_fd_case.py <repo>\solver\benchmarks\cases\fd_<..>.json
<solver-python> -m benchmarks.compare                      # writes the results page
```

`<cst-python>` is the Python bundled with CST 2026
(`C:\Program Files\CST Studio Suite 2026\Python\python.exe`). Notes on the CST
API (hexahedral grid control, result names) are in the scratch folder's
`cst\scripts\README.txt`.

## Cases

| Mode | Case | Exercises | Status |
|---|---|---|---|
| ES | ES-1 sphere in a shell with a dielectric layer | curved metal, curved dielectric boundary | done |
| ES | ES-2 parallel plates with fringing | sharp edges, 2 × 2 capacitance matrix | done |
| FDTD | FD-1 coax with a dielectric bead | TEM ports, S-parameters | done |
| FDTD | FD-2 cavity with a dielectric sphere | resonant frequencies | done |
| MS | MS-1 two coils on a μr = 100 rod | current loops, mutual inductance, μr | done |
| MS | MS-2 PEC loop driven by a current port | current port, PEC inductance | done |

CST side (`build_ms_case.py`, outside the repo): loops are current paths on
the case's own polygon; a port is a stranded coil segment filling the gap
(tetrahedral) or parallel current paths on grid lines across it
(hexahedral, which takes no coil segments). Current paths add hexahedral mesh
lines at their extents, so every source extent sits on a grid line shared
by all three grids.

## Findings so far

- On a uniform grid, Wavesim's conformal method is more accurate than CST's
  hexahedral solver at every grid size tried.
- A curved dielectric boundary converges at roughly first order in both
  solvers.
- The full-wave and electrostatic cases exposed three Wavesim bugs, all
  fixed and merged into `master`:
  - ε was set per cell, so dielectric boundaries sat half a cell off for
    the field components crossing them. Each component now averages over
    its own Yee box.
  - TEM ports read current half a cell from voltage, a false reflection
    of k·h/4 and a half-cell S21 phase shift.
  - Conformal cut faces were clamped at 40% of a face for stability, which
    made waves along round conductors run ~1% slow. The clamp is now 10%
    and the solver shortens the time step instead (runs take ~1.2–1.4×
    the steps).
- Effect: FD-1 S11 error 0.035 → 0.002 and S21 0.008 → 0.003 (CST hex
  0.002 on the same grids); FD-2 resonances 0.26% → 0.15% from CST.
- Open: merging sliver cut cells into their neighbours would remove the
  need for both the clamp and the shorter step. Not done yet.
- Magnetostatics: a PEC loop's inductance agrees within 0.5% of the
  reference for both grid solvers. The μr rod case exposed a fourth
  Wavesim issue, now fixed: subpixel smoothing averaged μ by volume in
  every direction, which overstates it for flux crossing a magnetic
  surface (mutual inductance up to 20% high). μ is now smoothed like ε
  (Kottke); Wavesim and CST hex then agree within 0.6% on the finest grid.
  CST's tetrahedral reference for wire loops cannot converge, so MS-1's
  reference is weak.
- Wavesim runs each case in under 30 s; CST takes 2–30 min.
