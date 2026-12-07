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
- **CST, tetrahedral:** an adaptive solve with second-order elements,
  refined until the energy changes by less than 0.01%. This is the
  **reference**.
- **Report:** per case, capacitance error against the reference for every
  grid (one graph), and fields along a few lines on the finest grid (graphs
  with RMS differences).

## Running

```powershell
cd solver
<solver-python> -m benchmarks.run_wavesim all-es           # seconds
<cst-python> %USERPROFILE%\wavesim_cst_bench\cst\scripts\build_es_case.py <repo>\solver\benchmarks\cases\<case>.json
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
| MS | 2–3 cases (e.g. coax current port, loop pair, μr core) | inductance, μr materials | next |
| FDTD | 2–3 cases (e.g. coax with modal ports, cavity resonance) | S-parameters, resonances | next |

MS and FDTD need their own CST driver scripts. Wavesim's magnetostatic solver
gives external inductance only (PEC excludes the field), so the CST models must
use PEC conductors.

## Findings so far

- On a uniform grid, Wavesim's conformal method is more accurate than CST's
  hexahedral solver at every grid size tried.
- A curved dielectric boundary converges at roughly first order in both
  solvers. Wavesim's subpixel smoothing puts ε at cell centres rather than on
  cell edges, which limits it to a few tenths of a percent at practical
  resolutions.
