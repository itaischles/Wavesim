# ES-1b Concentric spheres, two-layer dielectric

**Status: FAIL**

ES-1a with an eps_r = 4 shell filling 10 mm < r < 15 mm and vacuum from 15 to 20 mm. Adds a curved dielectric interface normal to the field (subpixel smoothing); closed-form C from the series layer formula.

Case `es_01b_spheres_layered` ([definition](../../../solver/benchmarks/cases/es_01b_spheres_layered.json)). Wavesim `a8138b2` run 2026-12-06T15:47:14+02:00; CST run 2026-12-06T15:49:52+02:00.

## Reference

CST Studio Suite 2026, electrostatic solver, tetrahedral mesh of order 2, adaptive refinement until the energy changes by less than 0.0001 between passes (5 passes, 10068 tetrahedra, 44 s wall including start-up).

## Checks

Conformal checks gate the case; staircase rows are for comparison. Errors are Wavesim (or CST) minus the reference.

| check | value | limit | result | note |
|---|---|---|---|---|
| reference: CST C[inner,inner] vs analytic | 4.024e-16 | ±2.23e-14 | pass | CST accepted as reference |
| reference: CST energy vs analytic | 2.012e-16 | ±1.11e-14 | pass | CST accepted as reference |
| staircase C[inner,inner] extrapolated vs CST | 7.411e-14 | ±4.45e-14 | over | order 1.64 |
| staircase C[inner,inner] finest (h = 0.2716 mm) vs CST | 1.327e-13 | ±8.9e-14 | over |  |
| staircase C[inner,inner] extrapolated vs analytic | 7.451e-14 | ±2.23e-14 | over | order 1.64 |
| staircase C[inner,inner] finest (h = 0.2716 mm) vs analytic | 1.331e-13 | ±4.45e-14 | over |  |
| conformal C[inner,inner] extrapolated vs CST | n/a | ±4.45e-14 | **FAIL** | not in the asymptotic range (order -0.58) |
| conformal C[inner,inner] finest (h = 0.2716 mm) vs CST | 1.061e-14 | ±8.9e-14 | pass |  |
| conformal C[inner,inner] extrapolated vs analytic | n/a | ±2.23e-14 | **FAIL** | not in the asymptotic range (order -0.58) |
| conformal C[inner,inner] finest (h = 0.2716 mm) vs analytic | 1.101e-14 | ±4.45e-14 | pass |  |
| staircase energy extrapolated vs CST | 3.705e-14 | ±2.23e-14 | over | order 1.64 |
| staircase energy finest (h = 0.2716 mm) vs CST | 6.633e-14 | ±4.45e-14 | over |  |
| staircase energy extrapolated vs analytic | 3.726e-14 | ±1.11e-14 | over | order 1.64 |
| staircase energy finest (h = 0.2716 mm) vs analytic | 6.654e-14 | ±2.23e-14 | over |  |
| conformal energy extrapolated vs CST | n/a | ±2.23e-14 | **FAIL** | not in the asymptotic range (order -0.58) |
| conformal energy finest (h = 0.2716 mm) vs CST | 5.305e-15 | ±4.45e-14 | pass |  |
| conformal energy extrapolated vs analytic | n/a | ±1.11e-14 | **FAIL** | not in the asymptotic range (order -0.58) |
| conformal energy finest (h = 0.2716 mm) vs analytic | 5.506e-15 | ±2.23e-14 | pass |  |
| conformal C[inner,inner] convergence order vs analytic | 0.75 | 1.00 | **FAIL** |  |
| conformal C[inner,inner] never worse than staircase | 0 | 0 | pass |  |
| reference: CST line phi_x vs analytic | 0.035% | 1.0% | pass | 35 points |
| staircase line phi_x vs CST | 0.508% | 1.0% | ok | 35 points |
| staircase line phi_x vs analytic | 0.512% | 1.0% | ok | 35 points |
| conformal line phi_x vs CST | 0.145% | 1.0% | pass | 35 points |
| conformal line phi_x vs analytic | 0.142% | 1.0% | pass | 35 points |
| reference: CST line E_x vs analytic | 0.681% | 3.0% | pass | 30 points |
| staircase line E_x vs CST | 1.219% | 3.0% | ok | 30 points |
| staircase line E_x vs analytic | 1.291% | 3.0% | ok | 30 points |
| conformal line E_x vs CST | 0.661% | 3.0% | pass | 30 points |
| conformal line E_x vs analytic | 0.427% | 3.0% | pass | 30 points |
| reference: CST line phi_diag vs analytic | 0.131% | 1.0% | pass | 35 points |
| staircase line phi_diag vs CST | 1.125% | 1.0% | over | 35 points |
| staircase line phi_diag vs analytic | 1.193% | 1.0% | over | 35 points |
| conformal line phi_diag vs CST | 0.477% | 1.0% | pass | 35 points |
| conformal line phi_diag vs analytic | 0.518% | 1.0% | pass | 35 points |
| reference: CST line E_diag vs analytic | 1.043% | 3.0% | pass | 30 points |
| staircase line E_diag vs CST | 1.360% | 3.0% | ok | 30 points |
| staircase line E_diag vs analytic | 1.415% | 3.0% | ok | 30 points |
| conformal line E_diag vs CST | 1.908% | 3.0% | pass | 30 points |
| conformal line E_diag vs analytic | 1.091% | 3.0% | pass | 30 points |

## Scalars

| quantity | unit | analytic | CST | conformal extrap. (order) | conformal finest | staircase extrap. (order) | staircase finest |
|---|---|---|---|---|---|---|---|
| C[inner,inner] | pF | 4.4506 | 4.451 | n/a | 4.46161 (+0.247%) | 4.52511 (+1.674%, p=1.64) | 4.58367 (+2.990%) |
| energy | pJ | 2.2253 | 2.2255 | n/a | 2.23081 (+0.247%) | 2.26256 (+1.674%, p=1.64) | 2.29184 (+2.990%) |

Percentages are against the analytic value where there is one, else CST.

## Mesh sweep

| geometry | h [mm] | cells | unknowns | wall [s] | C[inner,inner] err vs analytic |
|---|---|---|---|---|---|
| staircase | 1.375 | 33x33x33 | 8802 | 0.2 | 16.235% |
| staircase | 0.9167 | 49x49x49 | 32436 | 0.5 | 10.950% |
| staircase | 0.6111 | 73x73x73 | 116256 | 2.0 | 6.644% |
| staircase | 0.4074 | 109x109x109 | 406094 | 9.8 | 4.231% |
| staircase | 0.2716 | 163x163x163 | 1399140 | 41.6 | 2.990% |
| conformal | 1.375 | 33x33x33 | 11286 | 0.2 | 0.831% |
| conformal | 0.9167 | 49x49x49 | 38026 | 0.7 | 0.676% |
| conformal | 0.6111 | 73x73x73 | 128264 | 2.4 | 0.461% |
| conformal | 0.4074 | 109x109x109 | 432610 | 10.4 | 0.367% |
| conformal | 0.2716 | 163x163x163 | 1462286 | 39.0 | 0.247% |

## Plots

![es_01b_spheres_layered_convergence](img/es_01b_spheres_layered_convergence.png)

![es_01b_spheres_layered_lines](img/es_01b_spheres_layered_lines.png)

Grey bands on the line plots mark points within 2 finest cells (0.543 mm) of a conductor (and, on E lines, of a dielectric interface), which the line checks leave out.

<!-- summary: {"case": "es_01b_spheres_layered", "title": "ES-1b Concentric spheres, two-layer dielectric", "status": "FAIL", "generated": "2026-12-06", "failed": ["conformal C[inner,inner] extrapolated vs CST", "conformal C[inner,inner] extrapolated vs analytic", "conformal energy extrapolated vs CST", "conformal energy extrapolated vs analytic", "conformal C[inner,inner] convergence order vs analytic"]} -->
