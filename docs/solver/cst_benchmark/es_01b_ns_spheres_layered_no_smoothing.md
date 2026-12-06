# ES-1b-ns Concentric spheres, two-layer dielectric, no eps smoothing

**Status: FAIL**

ES-1a with an eps_r = 4 shell filling 10 mm < r < 15 mm and vacuum from 15 to 20 mm. Adds a curved dielectric interface normal to the field (subpixel smoothing); closed-form C from the series layer formula. Same as ES-1b but Wavesim places the dielectric by cell centre (no subpixel smoothing).

Case `es_01b_ns_spheres_layered_no_smoothing` ([definition](../../../solver/benchmarks/cases/es_01b_ns_spheres_layered_no_smoothing.json)). Wavesim `555bb92` run 2026-12-06T16:00:20+02:00; CST run 2026-12-06T16:01:32+02:00.

## Reference

CST Studio Suite 2026, electrostatic solver, tetrahedral mesh of order 2, adaptive refinement until the energy changes by less than 0.0001 between passes (5 passes, 10068 tetrahedra, 72 s wall including start-up).

## Checks

Conformal checks gate the case; staircase rows are for comparison. Errors are Wavesim (or CST) minus the reference.

| check | value | limit | result | note |
|---|---|---|---|---|
| reference: CST C[inner,inner] vs analytic | 4.024e-16 | ±2.23e-14 | pass | CST accepted as reference |
| reference: CST energy vs analytic | 2.012e-16 | ±1.11e-14 | pass | CST accepted as reference |
| staircase C[inner,inner] extrapolated vs CST | 3.908e-14 | ±4.45e-14 | ok | order 1.16 |
| staircase C[inner,inner] finest (h = 0.2716 mm) vs CST | 1.317e-13 | ±8.9e-14 | over |  |
| staircase C[inner,inner] extrapolated vs analytic | 3.948e-14 | ±2.23e-14 | over | order 1.16 |
| staircase C[inner,inner] finest (h = 0.2716 mm) vs analytic | 1.321e-13 | ±4.45e-14 | over |  |
| conformal C[inner,inner] extrapolated vs CST | n/a | ±4.45e-14 | **FAIL** | not in the asymptotic range |
| conformal C[inner,inner] finest (h = 0.2716 mm) vs CST | 1.581e-14 | ±8.9e-14 | pass |  |
| conformal C[inner,inner] extrapolated vs analytic | n/a | ±2.23e-14 | **FAIL** | not in the asymptotic range |
| conformal C[inner,inner] finest (h = 0.2716 mm) vs analytic | 1.621e-14 | ±4.45e-14 | pass |  |
| staircase energy extrapolated vs CST | 1.954e-14 | ±2.23e-14 | ok | order 1.16 |
| staircase energy finest (h = 0.2716 mm) vs CST | 6.585e-14 | ±4.45e-14 | over |  |
| staircase energy extrapolated vs analytic | 1.974e-14 | ±1.11e-14 | over | order 1.16 |
| staircase energy finest (h = 0.2716 mm) vs analytic | 6.605e-14 | ±2.23e-14 | over |  |
| conformal energy extrapolated vs CST | n/a | ±2.23e-14 | **FAIL** | not in the asymptotic range |
| conformal energy finest (h = 0.2716 mm) vs CST | 7.905e-15 | ±4.45e-14 | pass |  |
| conformal energy extrapolated vs analytic | n/a | ±1.11e-14 | **FAIL** | not in the asymptotic range |
| conformal energy finest (h = 0.2716 mm) vs analytic | 8.106e-15 | ±2.23e-14 | pass |  |
| conformal C[inner,inner] convergence order vs analytic | 1.05 | 1.00 | pass |  |
| conformal C[inner,inner] never worse than staircase | 0 | 0 | pass |  |
| reference: CST line phi_x vs analytic | 0.035% | 1.0% | pass | 35 points |
| staircase line phi_x vs CST | 0.502% | 1.0% | ok | 35 points |
| staircase line phi_x vs analytic | 0.504% | 1.0% | ok | 35 points |
| conformal line phi_x vs CST | 0.176% | 1.0% | pass | 35 points |
| conformal line phi_x vs analytic | 0.168% | 1.0% | pass | 35 points |
| reference: CST line E_x vs analytic | 0.681% | 3.0% | pass | 30 points |
| staircase line E_x vs CST | 1.120% | 3.0% | ok | 30 points |
| staircase line E_x vs analytic | 1.024% | 3.0% | ok | 30 points |
| conformal line E_x vs CST | 0.974% | 3.0% | pass | 30 points |
| conformal line E_x vs analytic | 0.575% | 3.0% | pass | 30 points |
| reference: CST line phi_diag vs analytic | 0.131% | 1.0% | pass | 35 points |
| staircase line phi_diag vs CST | 1.191% | 1.0% | over | 35 points |
| staircase line phi_diag vs analytic | 1.259% | 1.0% | over | 35 points |
| conformal line phi_diag vs CST | 0.568% | 1.0% | pass | 35 points |
| conformal line phi_diag vs analytic | 0.612% | 1.0% | pass | 35 points |
| reference: CST line E_diag vs analytic | 1.043% | 3.0% | pass | 30 points |
| staircase line E_diag vs CST | 1.436% | 3.0% | ok | 30 points |
| staircase line E_diag vs analytic | 1.382% | 3.0% | ok | 30 points |
| conformal line E_diag vs CST | 2.099% | 3.0% | pass | 30 points |
| conformal line E_diag vs analytic | 1.297% | 3.0% | pass | 30 points |

## Scalars

| quantity | unit | analytic | CST | conformal extrap. (order) | conformal finest | staircase extrap. (order) | staircase finest |
|---|---|---|---|---|---|---|---|
| C[inner,inner] | pF | 4.4506 | 4.451 | n/a | 4.46681 (+0.364%) | 4.49008 (+0.887%, p=1.16) | 4.5827 (+2.968%) |
| energy | pJ | 2.2253 | 2.2255 | n/a | 2.23341 (+0.364%) | 2.24504 (+0.887%, p=1.16) | 2.29135 (+2.968%) |

Percentages are against the analytic value where there is one, else CST.

## Mesh sweep

| geometry | h [mm] | cells | unknowns | wall [s] | C[inner,inner] err vs analytic |
|---|---|---|---|---|---|
| staircase | 1.375 | 33x33x33 | 8802 | 0.0 | 17.933% |
| staircase | 0.9167 | 49x49x49 | 32436 | 0.2 | 10.925% |
| staircase | 0.6111 | 73x73x73 | 116256 | 0.9 | 6.232% |
| staircase | 0.4074 | 109x109x109 | 406094 | 5.8 | 4.222% |
| staircase | 0.2716 | 163x163x163 | 1399140 | 25.7 | 2.968% |
| conformal | 1.375 | 33x33x33 | 11286 | 0.1 | 2.428% |
| conformal | 0.9167 | 49x49x49 | 38026 | 0.4 | 0.934% |
| conformal | 0.6111 | 73x73x73 | 128264 | 1.9 | 0.408% |
| conformal | 0.4074 | 109x109x109 | 432610 | 9.2 | 0.584% |
| conformal | 0.2716 | 163x163x163 | 1462286 | 33.1 | 0.364% |

## Plots

![es_01b_ns_spheres_layered_no_smoothing_convergence](img/es_01b_ns_spheres_layered_no_smoothing_convergence.png)

![es_01b_ns_spheres_layered_no_smoothing_lines](img/es_01b_ns_spheres_layered_no_smoothing_lines.png)

Grey bands on the line plots mark points within 2 finest cells (0.543 mm) of a conductor (and, on E lines, of a dielectric interface), which the line checks leave out.

<!-- summary: {"case": "es_01b_ns_spheres_layered_no_smoothing", "title": "ES-1b-ns Concentric spheres, two-layer dielectric, no eps smoothing", "status": "FAIL", "generated": "2026-12-06", "failed": ["conformal C[inner,inner] extrapolated vs CST", "conformal C[inner,inner] extrapolated vs analytic", "conformal energy extrapolated vs CST", "conformal energy extrapolated vs analytic"]} -->
