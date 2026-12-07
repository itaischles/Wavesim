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
  (`docs/solver/cst_benchmark/README.md`, plus one figure per case).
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
| MS | 2–3 cases (e.g. coax current port, loop pair, μr core) | inductance, μr materials | next |

MS needs its own CST driver script. Wavesim's magnetostatic solver
gives external inductance only (PEC excludes the field), so the CST models must
use PEC conductors.

## Findings so far

- On a uniform grid, Wavesim's conformal method is more accurate than CST's
  hexahedral solver at every grid size tried.
- A curved dielectric boundary converges at roughly first order in both
  solvers.
- The benchmark exposed a Wavesim bug: ε was set per cell, so every
  dielectric boundary sat half a cell off for the field components that
  cross it. Fixed on `fix/permittivity` (each component now averages over
  its own Yee box). Effect here: FD-2 resonances 0.26% → 0.15% from CST,
  FD-1 S11 0.035 → 0.023 (phase error at 10 GHz 3.7° → 0.2°).
- FD-1 S21 moved from 0.008 to 0.022 because the old bead shift had been
  cancelling an offset in Wavesim's TEM ports. An air line alone shows
  |S11| ≈ 0.013 and an S21 phase offset of about 0.06 mm. That port
  error is the largest one left in the full-wave tests.
- Wavesim runs each case in under 20 s; CST takes 2–4 min.
