# ES-1b: Sphere inside a grounded spherical shell, with a dielectric layer

**Result: FAIL.** On its finest grid (0.2716 mm cells, 1,462,286 unknowns, 43 s), Wavesim's result for the capacitance of the inner sphere differs from the exact value by +0.247%; CST's on the same grid differs by +0.394%. 5 checks fail: the error does not shrink fast enough as the grid is refined; the computed values are not close enough to the reference or cannot be extrapolated to zero cell size. See *All checks* below and the *Notes*.

This is one of the tests that compare Wavesim with the commercial solver CST Studio Suite 2026 and, where possible, with an exact textbook solution. The [overview](README.md) explains the approach. The terms used are explained at the end of this page.

## What is tested

A metal sphere of radius 10 mm, held at 1 V, sits at the centre of a grounded metal shell whose inner surface is a sphere of radius 20 mm. It is the classic spherical capacitor, with an exact solution, C = 4πε₀·ab/(b − a) in vacuum. Both metal surfaces are curved everywhere, so the test shows how well each solver represents curved conductors on its mesh. Here the inner half of the gap (10 mm < r < 15 mm) is filled with a dielectric of relative permittivity 4, so the test also covers a curved boundary between two materials. Wavesim smooths the permittivity of cells cut by that boundary (subpixel smoothing), as it does by default.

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
| Capacitance of the inner sphere [pF] | 4.4506 | 4.46812 (+0.394%) | 4.46161 (+0.247%) | not possible | 4.58367 (+2.990%) |
| Stored electric energy with the drive applied [pJ] | 2.2253 | 2.23406 (+0.394%) | 2.23081 (+0.247%) | not possible | 2.29184 (+2.990%) |

Differences in brackets are against the exact solution where there is one, otherwise against CST. The CST column is CST's own estimate for zero cell size from the same grids Wavesim used (see *Wavesim and CST on the same grids*), or its finest grid where that estimate is not possible.

### Fields along lines

RMS difference between the curves, on Wavesim's finest grid. Limits: 1% of the drive voltage for the potential, 3% of the peak field for the electric field.

| line | Wavesim conformal vs exact | Wavesim conformal vs CST | CST vs exact | Wavesim staircase vs exact |
|---|---|---|---|---|
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) | 0.14% | 0.29% | 0.21% | 0.51% |
| Radial electric field along the x axis, from the inner sphere to the outer shell | 0.43% | 0.84% | 0.54% | 1.29% |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell | 0.52% | 0.61% | 0.18% | 1.19% |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) | 1.09% | 1.41% | 0.33% | 1.41% |

![Potential and field along the sample lines](img/es_01b_spheres_layered_lines.png)

Grey bands mark points closer than two of Wavesim's finest cells (0.5432 mm) to metal or, for the field, to a dielectric boundary. They are left out of the comparison.

## How the result improves as the grid is refined

![Capacitance error against cell size](img/es_01b_spheres_layered_convergence.png)

Both axes are logarithmic. A line parallel to the grey *order 1* line means the error halves each time the cell size halves; parallel to *order 2*, it quarters.

| method | cell size [mm] | grid [cells] | unknowns | run time [s] | capacitance error vs exact |
|---|---|---|---|---|---|
| Wavesim staircase | 1.375 | 33 × 33 × 33 | 8,802 | 0.2 | 16.235% |
| Wavesim staircase | 0.9167 | 49 × 49 × 49 | 32,436 | 0.6 | 10.950% |
| Wavesim staircase | 0.6111 | 73 × 73 × 73 | 116,256 | 2.2 | 6.644% |
| Wavesim staircase | 0.4074 | 109 × 109 × 109 | 406,094 | 8.7 | 4.231% |
| Wavesim staircase | 0.2716 | 163 × 163 × 163 | 1,399,140 | 38.2 | 2.990% |
| Wavesim conformal | 1.375 | 33 × 33 × 33 | 11,286 | 0.3 | 0.831% |
| Wavesim conformal | 0.9167 | 49 × 49 × 49 | 38,026 | 0.8 | 0.676% |
| Wavesim conformal | 0.6111 | 73 × 73 × 73 | 128,264 | 3.3 | 0.461% |
| Wavesim conformal | 0.4074 | 109 × 109 × 109 | 432,610 | 11.2 | 0.367% |
| Wavesim conformal | 0.2716 | 163 × 163 × 163 | 1,462,286 | 43.4 | 0.247% |

## Wavesim and CST on the same grids

CST's electrostatic solver was run on its Cartesian (hexahedral) mesh, on exactly the same uniform grids as Wavesim: same cell size, same grid lines, no local refinement. CST treats cells cut by metal with its own cut-cell method (Perfect Boundary Approximation), so this compares the two solvers like for like at each resolution.

**Capacitance of the inner sphere [pF]**

| cell size [mm] | Wavesim conformal | CST | Wavesim − CST | Wavesim vs exact | CST vs exact | CST run time [s] |
|---|---|---|---|---|---|---|
| 1.375 | 4.48758 | 4.57194 | -1.845% | +0.831% | +2.726% | 43 |
| 0.9167 | 4.48066 | 4.51538 | -0.769% | +0.676% | +1.456% | 47 |
| 0.6111 | 4.47114 | 4.48782 | -0.372% | +0.461% | +0.836% | 83 |
| 0.4074 | 4.46694 | 4.47706 | -0.226% | +0.367% | +0.595% | 141 |
| 0.2716 | 4.46161 | 4.46812 | -0.146% | +0.247% | +0.394% | 277 |

CST's own estimate for zero cell size: not possible. Where it is not possible, CST's finest grid is used as the reference.

**Stored electric energy with the drive applied [pJ]**

| cell size [mm] | Wavesim conformal | CST | Wavesim − CST | Wavesim vs exact | CST vs exact | CST run time [s] |
|---|---|---|---|---|---|---|
| 1.375 | 2.24379 | 2.28597 | -1.845% | +0.831% | +2.726% | 43 |
| 0.9167 | 2.24033 | 2.25769 | -0.769% | +0.676% | +1.456% | 47 |
| 0.6111 | 2.23557 | 2.24391 | -0.372% | +0.461% | +0.836% | 83 |
| 0.4074 | 2.23347 | 2.23853 | -0.226% | +0.367% | +0.595% | 141 |
| 0.2716 | 2.23081 | 2.23406 | -0.146% | +0.247% | +0.394% | 277 |

CST's own estimate for zero cell size: not possible. Where it is not possible, CST's finest grid is used as the reference.

## Notes

**Why this test fails.** The same conductors without the dielectric (ES-1a) are accurate to 0.007%, so the remaining error comes from the curved dielectric boundary. The error falls from 0.83% to 0.25% over the five grids. That is roughly first order, but too uneven for an extrapolation to zero cell size, which is what the pass criterion requires.

**CST behaves the same way.** On exactly the same grids, CST's Cartesian solver goes from +2.73% to +0.39%, also roughly first order and also too uneven to extrapolate, and it is less accurate than Wavesim on every grid. Slow convergence at a curved dielectric boundary is therefore typical of Cartesian-grid solvers, not a defect peculiar to Wavesim.

**What limits Wavesim.** Sampling the dielectric more finely within each cell barely changes the result (0.367% ? 0.357% at 0.41 mm cells). Wavesim's smoothing keeps one permittivity per axis and places it at the cell centre, not on the cell edges where the electrostatic solver uses it. In practice, expect capacitance errors of a few tenths of a percent at this resolution when curved dielectric boundaries are present. ES-1b-ns repeats this test without smoothing.

## All checks

The test passes when every check below passes. Only Wavesim's conformal method is judged; the staircase results in the tables above are there for comparison.

**Is the CST reference accurate?** CST must agree with the exact solution before it is used to judge Wavesim.

| quantity | CST vs exact | allowed | result |
|---|---|---|---|
| Capacitance of the inner sphere | +0.394% | ±0.5% | pass |
| Stored electric energy with the drive applied | +0.394% | ±0.5% | pass |
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) (RMS, % of the drive voltage) | 0.21% | 1% | pass |
| Radial electric field along the x axis, from the inner sphere to the outer shell (RMS, % of the peak field on the line) | 0.54% | 3% | pass |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell (RMS, % of the drive voltage) | 0.18% | 1% | pass |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) (RMS, % of the peak field on the line) | 0.33% | 3% | pass |

**Values.** Wavesim's estimate for zero cell size must be within the limit; its finest grid must be within twice the limit.

| quantity | compared with | Wavesim at zero cell size | allowed | Wavesim on finest grid | allowed | result |
|---|---|---|---|---|---|---|
| Capacitance of the inner sphere | CST | not possible | ±1% | -0.146% | ±2% | **FAIL** |
| Capacitance of the inner sphere | the exact solution | not possible | ±0.5% | +0.247% | ±1% | **FAIL** |
| Stored electric energy with the drive applied | CST | not possible | ±1% | -0.146% | ±2% | **FAIL** |
| Stored electric energy with the drive applied | the exact solution | not possible | ±0.5% | +0.247% | ±1% | **FAIL** |

*Not possible:* the error does not shrink smoothly enough with the cell size to extrapolate (apparent order -0.58).

**Convergence.**

| check | measured | required | result | note |
|---|---|---|---|---|
| Capacitance of the inner sphere: rate at which the Wavesim conformal error shrinks with the cell size (order) | 0.75 | at least 1 | **FAIL** | the error shrinks more slowly than the cell size |
| Capacitance of the inner sphere: conformal at least as accurate as staircase on every grid | yes | yes | pass |  |

**Fields along lines.** RMS difference on Wavesim's finest grid, as a percentage of the drive voltage (potential) or of the peak field on the line (electric field).

| line | compared with | RMS difference | allowed | result |
|---|---|---|---|---|
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) | CST | 0.29% | 1% | pass |
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) | the exact solution | 0.14% | 1% | pass |
| Radial electric field along the x axis, from the inner sphere to the outer shell | CST | 0.84% | 3% | pass |
| Radial electric field along the x axis, from the inner sphere to the outer shell | the exact solution | 0.43% | 3% | pass |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell | CST | 0.61% | 1% | pass |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell | the exact solution | 0.52% | 1% | pass |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) | CST | 1.41% | 3% | pass |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) | the exact solution | 1.09% | 3% | pass |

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
- **CST.** CST Studio Suite 2026's electrostatic solver, run on its Cartesian
  (hexahedral) mesh on exactly the same grids as Wavesim. Metal cut by the grid
  is handled by CST's own cut-cell method (Perfect Boundary Approximation). CST
  is the reference wherever there is no exact solution, and it is itself
  checked against the exact solution where there is one.

- **RMS difference along a line.** The root-mean-square difference between
  two field curves, sampled at evenly spaced points. Points next to metal (and,
  for the electric field, next to a dielectric boundary, where the field jumps)
  are left out, because there the value depends on exactly where a sample
  lands rather than on solver accuracy.

<!-- summary: {"case": "es_01b_spheres_layered", "title": "ES-1b: Sphere inside a grounded spherical shell, with a dielectric layer", "status": "FAIL", "generated": "2026-12-07", "failed": ["Capacitance of the inner sphere: Wavesim conformal, extrapolated to zero cell size, vs CST", "Capacitance of the inner sphere: Wavesim conformal, extrapolated to zero cell size, vs the exact solution", "Stored electric energy with the drive applied: Wavesim conformal, extrapolated to zero cell size, vs CST", "Stored electric energy with the drive applied: Wavesim conformal, extrapolated to zero cell size, vs the exact solution", "Capacitance of the inner sphere: rate at which the Wavesim conformal error shrinks with the cell size (order)"], "short": "As ES-1a with a curved dielectric layer (\u03b5r = 4); exact solution available.", "C_err_finest": 0.2474, "C_err_ref": "analytic", "C_err_cst": 0.3936} -->
