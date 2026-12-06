# ES-1b-ns: As ES-1b, with the dielectric not smoothed

**Result: FAIL.** On its finest grid (0.2716 mm cells, 1,462,286 unknowns, 39 s), Wavesim's result for the capacitance of the inner sphere differs from the exact value by +0.364%; CST's differs by +0.009%. 4 checks fail: the computed values are not close enough to the reference or cannot be extrapolated to zero cell size. See *All checks* below and the *Notes*.

This is one of the tests that compare Wavesim with the commercial solver CST Studio Suite 2026 and, where possible, with an exact textbook solution. The [overview](README.md) explains the approach. The terms used are explained at the end of this page.

## What is tested

A metal sphere of radius 10 mm, held at 1 V, sits at the centre of a grounded metal shell whose inner surface is a sphere of radius 20 mm. It is the classic spherical capacitor, with an exact solution, C = 4πε₀·ab/(b − a) in vacuum. Both metal surfaces are curved everywhere, so the test shows how well each solver represents curved conductors on its mesh. As in ES-1b, the inner half of the gap (10 mm < r < 15 mm) is filled with a dielectric of relative permittivity 4. Unlike ES-1b, Wavesim makes each cell wholly dielectric or wholly vacuum, depending on where the cell's centre lies, instead of smoothing cells cut by the boundary. The metal is still treated conformally.

- **Simulation box:** 44 × 44 × 44 mm, all six faces grounded (held at 0 V).
- **Background:** vacuum.
- **Inner sphere** (perfect conductor, driven at 1 V): sphere of radius 10 mm centred at (0, 0, 0) mm.
- **Outer shell** (perfect conductor, grounded at 0 V): 44 × 44 × 44 mm box from (-22, -22, -22) mm to (22, 22, 22) mm with a sphere of radius 20 mm centred at (0, 0, 0) mm removed.
- **Dielectric layer** (dielectric, relative permittivity 4): sphere of radius 15 mm centred at (0, 0, 0) mm with a sphere of radius 10 mm centred at (0, 0, 0) mm removed.
- **Compared:** the capacitance, the stored electric energy and the potential and electric field along 4 lines through the gap.

Wavesim solves the problem on 5 grids, each 1.5 times finer than the last, with both its conformal (cut-cell) and its staircase treatment of the metal. The results are compared with an exact (closed-form) solution and CST.

## Results

| quantity | exact | CST | Wavesim conformal, finest grid | Wavesim conformal, extrapolated to zero cell size | Wavesim staircase, finest grid |
|---|---|---|---|---|---|
| Capacitance of the inner sphere [pF] | 4.4506 | 4.451 (+0.009%) | 4.46681 (+0.364%) | not possible | 4.5827 (+2.968%) |
| Stored electric energy with the drive applied [pJ] | 2.2253 | 2.2255 (+0.009%) | 2.23341 (+0.364%) | not possible | 2.29135 (+2.968%) |

Differences in brackets are against the exact solution where there is one, otherwise against CST.

### Fields along lines

RMS difference between the curves, on Wavesim's finest grid. Limits: 1% of the drive voltage for the potential, 3% of the peak field for the electric field.

| line | Wavesim conformal vs exact | Wavesim conformal vs CST | CST vs exact | Wavesim staircase vs exact |
|---|---|---|---|---|
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) | 0.17% | 0.18% | 0.03% | 0.50% |
| Radial electric field along the x axis, from the inner sphere to the outer shell | 0.58% | 0.97% | 0.68% | 1.02% |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell | 0.61% | 0.57% | 0.13% | 1.26% |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) | 1.30% | 2.10% | 1.04% | 1.38% |

![Potential and field along the sample lines](img/es_01b_ns_spheres_layered_no_smoothing_lines.png)

Grey bands mark points closer than two of Wavesim's finest cells (0.5432 mm) to metal or, for the field, to a dielectric boundary. They are left out of the comparison.

## How the result improves as the grid is refined

![Capacitance error against cell size](img/es_01b_ns_spheres_layered_no_smoothing_convergence.png)

Both axes are logarithmic. A line parallel to the grey *order 1* line means the error halves each time the cell size halves; parallel to *order 2*, it quarters.

| method | cell size [mm] | grid [cells] | unknowns | run time [s] | capacitance error vs exact |
|---|---|---|---|---|---|
| Wavesim staircase | 1.375 | 33 × 33 × 33 | 8,802 | 0.0 | 17.933% |
| Wavesim staircase | 0.9167 | 49 × 49 × 49 | 32,436 | 0.3 | 10.925% |
| Wavesim staircase | 0.6111 | 73 × 73 × 73 | 116,256 | 1.0 | 6.232% |
| Wavesim staircase | 0.4074 | 109 × 109 × 109 | 406,094 | 6.0 | 4.222% |
| Wavesim staircase | 0.2716 | 163 × 163 × 163 | 1,399,140 | 26.3 | 2.968% |
| Wavesim conformal | 1.375 | 33 × 33 × 33 | 11,286 | 0.1 | 2.428% |
| Wavesim conformal | 0.9167 | 49 × 49 × 49 | 38,026 | 0.4 | 0.934% |
| Wavesim conformal | 0.6111 | 73 × 73 × 73 | 128,264 | 1.7 | 0.408% |
| Wavesim conformal | 0.4074 | 109 × 109 × 109 | 432,610 | 8.4 | 0.584% |
| Wavesim conformal | 0.2716 | 163 × 163 × 163 | 1,462,286 | 38.6 | 0.364% |

For comparison, CST refined its own tetrahedral mesh 5 times, stopping when the stored energy changed by less than 0.01% between refinements. It ended with 10,068 second-order tetrahedra and took 49 s including start-up.

## Notes

**What this shows.** Without smoothing the capacitance error jumps around as the grid is refined (2.43%, 0.93%, 0.41%, 0.58%, 0.36%), because the blocky dielectric boundary changes shape from one grid to the next. With smoothing (ES-1b) the error falls steadily and is smaller on every grid (0.83% … 0.25%). Smoothing is the better choice, but it does not remove the dielectric boundary error altogether; see the notes in ES-1b.

## All checks

The test passes when every check below passes. Only Wavesim's conformal method is judged; the staircase results in the tables above are there for comparison.

**Is the CST reference accurate?** CST must agree with the exact solution before it is used to judge Wavesim.

| quantity | CST vs exact | allowed | result |
|---|---|---|---|
| Capacitance of the inner sphere | +0.009% | ±0.5% | pass |
| Stored electric energy with the drive applied | +0.009% | ±0.5% | pass |
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) (RMS, % of the drive voltage) | 0.03% | 1% | pass |
| Radial electric field along the x axis, from the inner sphere to the outer shell (RMS, % of the peak field on the line) | 0.68% | 3% | pass |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell (RMS, % of the drive voltage) | 0.13% | 1% | pass |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) (RMS, % of the peak field on the line) | 1.04% | 3% | pass |

**Values.** Wavesim's estimate for zero cell size must be within the limit; its finest grid must be within twice the limit.

| quantity | compared with | Wavesim at zero cell size | allowed | Wavesim on finest grid | allowed | result |
|---|---|---|---|---|---|---|
| Capacitance of the inner sphere | CST | not possible | ±1% | +0.355% | ±2% | **FAIL** |
| Capacitance of the inner sphere | the exact solution | not possible | ±0.5% | +0.364% | ±1% | **FAIL** |
| Stored electric energy with the drive applied | CST | not possible | ±1% | +0.355% | ±2% | **FAIL** |
| Stored electric energy with the drive applied | the exact solution | not possible | ±0.5% | +0.364% | ±1% | **FAIL** |

*Not possible:* the error does not shrink smoothly enough with the cell size to extrapolate.

**Convergence.**

| check | measured | required | result | note |
|---|---|---|---|---|
| Capacitance of the inner sphere: rate at which the Wavesim conformal error shrinks with the cell size (order) | 1.05 | at least 1 | pass |  |
| Capacitance of the inner sphere: conformal at least as accurate as staircase on every grid | yes | yes | pass |  |

**Fields along lines.** RMS difference on Wavesim's finest grid, as a percentage of the drive voltage (potential) or of the peak field on the line (electric field).

| line | compared with | RMS difference | allowed | result |
|---|---|---|---|---|
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) | CST | 0.18% | 1% | pass |
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) | the exact solution | 0.17% | 1% | pass |
| Radial electric field along the x axis, from the inner sphere to the outer shell | CST | 0.97% | 3% | pass |
| Radial electric field along the x axis, from the inner sphere to the outer shell | the exact solution | 0.58% | 3% | pass |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell | CST | 0.57% | 1% | pass |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell | the exact solution | 0.61% | 1% | pass |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) | CST | 2.10% | 3% | pass |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) | the exact solution | 1.30% | 3% | pass |

## Terms used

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
- **CST.** CST Studio Suite 2026's electrostatic solver on a tetrahedral mesh
  that it refines automatically until the stored energy stops changing. It is
  the reference wherever there is no exact solution, and it is itself checked
  against the exact solution where there is one.

- **RMS difference along a line.** The root-mean-square difference between
  two field curves, sampled at evenly spaced points. Points next to metal (and,
  for the electric field, next to a dielectric boundary, where the field jumps)
  are left out, because there the value depends on exactly where a sample
  lands rather than on solver accuracy.

## Reproducing

Test id `es_01b_ns_spheres_layered_no_smoothing`, defined in [solver/benchmarks/cases/es_01b_ns_spheres_layered_no_smoothing.json](../../../solver/benchmarks/cases/es_01b_ns_spheres_layered_no_smoothing.json). Wavesim git commit `23d8861`, run 2026-12-06T16:12:35+02:00; CST run 2026-12-06T16:15:47+02:00. See [CST_BENCHMARK_PLAN.md](../CST_BENCHMARK_PLAN.md) for how to re-run.

<!-- summary: {"case": "es_01b_ns_spheres_layered_no_smoothing", "title": "ES-1b-ns: As ES-1b, with the dielectric not smoothed", "status": "FAIL", "generated": "2026-12-06", "failed": ["Capacitance of the inner sphere: Wavesim conformal, extrapolated to zero cell size, vs CST", "Capacitance of the inner sphere: Wavesim conformal, extrapolated to zero cell size, vs the exact solution", "Stored electric energy with the drive applied: Wavesim conformal, extrapolated to zero cell size, vs CST", "Stored electric energy with the drive applied: Wavesim conformal, extrapolated to zero cell size, vs the exact solution"], "short": "ES-1b with each cell wholly dielectric or wholly vacuum; shows what smoothing gains.", "C_err_finest": 0.3643, "C_err_ref": "analytic", "C_err_cst": 0.009} -->
