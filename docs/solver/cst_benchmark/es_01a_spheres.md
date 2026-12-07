# ES-1a: Sphere inside a grounded spherical shell, vacuum

**Result: PASS.** On its finest grid (0.2716 mm cells, 1,462,286 unknowns, 29 s), Wavesim's result for the capacitance of the inner sphere differs from the exact value by -0.007%; CST's on the same grid differs by -0.142%. Every check passes.

This is one of the tests that compare Wavesim with the commercial solver CST Studio Suite 2026 and, where possible, with an exact textbook solution. The [overview](README.md) explains the approach. The terms used are explained at the end of this page.

## What is tested

A metal sphere of radius 10 mm, held at 1 V, sits at the centre of a grounded metal shell whose inner surface is a sphere of radius 20 mm. It is the classic spherical capacitor, with an exact solution, C = 4πε₀·ab/(b − a) in vacuum. Both metal surfaces are curved everywhere, so the test shows how well each solver represents curved conductors on its mesh. The gap between them is empty (vacuum).

- **Simulation box:** 44 × 44 × 44 mm, all six faces grounded (held at 0 V).
- **Background:** vacuum.
- **Inner sphere** (perfect conductor, driven at 1 V): sphere of radius 10 mm centred at (0, 0, 0) mm.
- **Outer shell** (perfect conductor, grounded at 0 V): 44 × 44 × 44 mm box from (-22, -22, -22) mm to (22, 22, 22) mm with a sphere of radius 20 mm centred at (0, 0, 0) mm removed.
- **Compared:** the capacitance, the stored electric energy and the potential and electric field along 4 lines through the gap.

Wavesim solves the problem on 5 grids, each 1.5 times finer than the last, with both its conformal (cut-cell) and its staircase treatment of the metal. The results are compared with an exact (closed-form) solution and CST.

## Results

| quantity | exact | CST | Wavesim conformal, finest grid | Wavesim conformal, extrapolated to zero cell size | Wavesim staircase, finest grid |
|---|---|---|---|---|---|
| Capacitance of the inner sphere [pF] | 2.2253 | 2.22601 (+0.032%) | 2.22515 (-0.007%) | 2.22538 (+0.004%) | 2.29392 (+3.084%) |
| Stored electric energy with the drive applied [pJ] | 1.11265 | 1.113 (+0.032%) | 1.11258 (-0.007%) | 1.11269 (+0.004%) | 1.14696 (+3.084%) |

Differences in brackets are against the exact solution where there is one, otherwise against CST. The CST column is CST's own estimate for zero cell size from the same grids Wavesim used (see *Wavesim and CST on the same grids*), or its finest grid where that estimate is not possible.

### Fields along lines

RMS difference between the curves, on Wavesim's finest grid. Limits: 1% of the drive voltage for the potential, 3% of the peak field for the electric field.

| line | Wavesim conformal vs exact | Wavesim conformal vs CST | CST vs exact | Wavesim staircase vs exact |
|---|---|---|---|---|
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) | 0.01% | 0.11% | 0.11% | 0.64% |
| Radial electric field along the x axis, from the inner sphere to the outer shell | 0.01% | 0.07% | 0.06% | 1.10% |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell | 0.01% | 0.10% | 0.11% | 1.21% |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) | 0.01% | 0.09% | 0.10% | 3.06% |

![Potential and field along the sample lines](img/es_01a_spheres_lines.png)

Grey bands mark points closer than two of Wavesim's finest cells (0.5432 mm) to metal or, for the field, to a dielectric boundary. They are left out of the comparison.

## How the result improves as the grid is refined

![Capacitance error against cell size](img/es_01a_spheres_convergence.png)

Both axes are logarithmic. A line parallel to the grey *order 1* line means the error halves each time the cell size halves; parallel to *order 2*, it quarters.

| method | cell size [mm] | grid [cells] | unknowns | run time [s] | capacitance error vs exact |
|---|---|---|---|---|---|
| Wavesim staircase | 1.375 | 33 × 33 × 33 | 8,802 | 0.0 | 17.317% |
| Wavesim staircase | 0.9167 | 49 × 49 × 49 | 32,436 | 0.2 | 11.805% |
| Wavesim staircase | 0.6111 | 73 × 73 × 73 | 116,256 | 0.7 | 6.879% |
| Wavesim staircase | 0.4074 | 109 × 109 × 109 | 406,094 | 4.6 | 4.234% |
| Wavesim staircase | 0.2716 | 163 × 163 × 163 | 1,399,140 | 20.3 | 3.084% |
| Wavesim conformal | 1.375 | 33 × 33 × 33 | 11,286 | 0.2 | 0.139% |
| Wavesim conformal | 0.9167 | 49 × 49 × 49 | 38,026 | 0.4 | 0.098% |
| Wavesim conformal | 0.6111 | 73 × 73 × 73 | 128,264 | 1.5 | 0.038% |
| Wavesim conformal | 0.4074 | 109 × 109 × 109 | 432,610 | 6.7 | 0.017% |
| Wavesim conformal | 0.2716 | 163 × 163 × 163 | 1,462,286 | 28.8 | 0.007% |

## Wavesim and CST on the same grids

CST's electrostatic solver was run on its Cartesian (hexahedral) mesh, on exactly the same uniform grids as Wavesim: same cell size, same grid lines, no local refinement. CST treats cells cut by metal with its own cut-cell method (Perfect Boundary Approximation), so this compares the two solvers like for like at each resolution.

**Capacitance of the inner sphere [pF]**

| cell size [mm] | Wavesim conformal | CST | Wavesim − CST | Wavesim vs exact | CST vs exact | CST run time [s] |
|---|---|---|---|---|---|---|
| 1.375 | 2.22222 | 2.22098 | +0.056% | -0.139% | -0.194% | 37 |
| 0.9167 | 2.22312 | 2.22159 | +0.069% | -0.098% | -0.167% | 41 |
| 0.6111 | 2.22446 | 2.21798 | +0.292% | -0.038% | -0.329% | 72 |
| 0.4074 | 2.22492 | 2.22044 | +0.202% | -0.017% | -0.218% | 124 |
| 0.2716 | 2.22515 | 2.22215 | +0.135% | -0.007% | -0.142% | 271 |

CST's own estimate for zero cell size: 2.22601 (+0.032%) (convergence order 0.90).

**Stored electric energy with the drive applied [pJ]**

| cell size [mm] | Wavesim conformal | CST | Wavesim − CST | Wavesim vs exact | CST vs exact | CST run time [s] |
|---|---|---|---|---|---|---|
| 1.375 | 1.11111 | 1.11049 | +0.056% | -0.139% | -0.194% | 37 |
| 0.9167 | 1.11156 | 1.1108 | +0.069% | -0.098% | -0.167% | 41 |
| 0.6111 | 1.11223 | 1.10899 | +0.292% | -0.038% | -0.329% | 72 |
| 0.4074 | 1.11246 | 1.11022 | +0.202% | -0.017% | -0.218% | 124 |
| 0.2716 | 1.11258 | 1.11107 | +0.135% | -0.007% | -0.142% | 271 |

CST's own estimate for zero cell size: 1.113 (+0.032%) (convergence order 0.90).

## All checks

The test passes when every check below passes. Only Wavesim's conformal method is judged; the staircase results in the tables above are there for comparison.

**Is the CST reference accurate?** CST must agree with the exact solution before it is used to judge Wavesim.

| quantity | CST vs exact | allowed | result |
|---|---|---|---|
| Capacitance of the inner sphere | +0.032% | ±0.5% | pass |
| Stored electric energy with the drive applied | +0.032% | ±0.5% | pass |
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) (RMS, % of the drive voltage) | 0.11% | 1% | pass |
| Radial electric field along the x axis, from the inner sphere to the outer shell (RMS, % of the peak field on the line) | 0.06% | 3% | pass |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell (RMS, % of the drive voltage) | 0.11% | 1% | pass |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) (RMS, % of the peak field on the line) | 0.10% | 3% | pass |

**Values.** Wavesim's estimate for zero cell size must be within the limit; its finest grid must be within twice the limit.

| quantity | compared with | Wavesim at zero cell size | allowed | Wavesim on finest grid | allowed | result |
|---|---|---|---|---|---|---|
| Capacitance of the inner sphere | CST | -0.028% | ±1% | -0.038% | ±2% | pass |
| Capacitance of the inner sphere | the exact solution | +0.004% | ±0.5% | -0.007% | ±1% | pass |
| Stored electric energy with the drive applied | CST | -0.028% | ±1% | -0.038% | ±2% | pass |
| Stored electric energy with the drive applied | the exact solution | +0.004% | ±0.5% | -0.007% | ±1% | pass |

**Convergence.**

| check | measured | required | result | note |
|---|---|---|---|---|
| Capacitance of the inner sphere: rate at which the Wavesim conformal error shrinks with the cell size (order) | 1.94 | at least 1 | pass |  |
| Capacitance of the inner sphere: conformal at least as accurate as staircase on every grid | yes | yes | pass |  |

**Fields along lines.** RMS difference on Wavesim's finest grid, as a percentage of the drive voltage (potential) or of the peak field on the line (electric field).

| line | compared with | RMS difference | allowed | result |
|---|---|---|---|---|
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) | CST | 0.11% | 1% | pass |
| Potential along the x axis, from the inner sphere (r = 10 mm) to the outer shell (r = 20 mm) | the exact solution | 0.01% | 1% | pass |
| Radial electric field along the x axis, from the inner sphere to the outer shell | CST | 0.07% | 3% | pass |
| Radial electric field along the x axis, from the inner sphere to the outer shell | the exact solution | 0.01% | 3% | pass |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell | CST | 0.10% | 1% | pass |
| Potential along the diagonal x = y = z (at 45° to the grid), from the inner sphere to the outer shell | the exact solution | 0.01% | 1% | pass |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) | CST | 0.09% | 3% | pass |
| Radial electric field along the diagonal x = y = z (at 45° to the grid) | the exact solution | 0.01% | 3% | pass |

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

<!-- summary: {"case": "es_01a_spheres", "title": "ES-1a: Sphere inside a grounded spherical shell, vacuum", "status": "PASS", "generated": "2026-12-07", "failed": [], "short": "Curved metal surfaces in vacuum; exact solution available.", "C_err_finest": -0.0066, "C_err_ref": "analytic", "C_err_cst": 0.0318} -->
