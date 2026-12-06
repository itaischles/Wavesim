# ES-1a Concentric spheres, vacuum

**Status: PASS**

Sphere a = 10 mm at 1 V inside a grounded spherical shell b = 20 mm (the outer conductor fills the 44 mm box outside r = b). Curved conductors on both surfaces; closed-form C = 4 pi eps0 a b / (b - a).

Case `es_01a_spheres` ([definition](../../../solver/benchmarks/cases/es_01a_spheres.json)). Wavesim `a8138b2` run 2026-12-06T15:46:19+02:00; CST run 2026-12-06T15:48:07+02:00.

## Reference

CST Studio Suite 2026, electrostatic solver, tetrahedral mesh of order 2, adaptive refinement until the energy changes by less than 0.0001 between passes (6 passes, 12601 tetrahedra, 50 s wall including start-up).

## Checks

Conformal checks gate the case; staircase rows are for comparison. Errors are Wavesim (or CST) minus the reference.

| check | value | limit | result | note |
|---|---|---|---|---|
| reference: CST C[inner,inner] vs analytic | 2.702e-16 | ±1.11e-14 | pass | CST accepted as reference |
| reference: CST energy vs analytic | 1.351e-16 | ±5.56e-15 | pass | CST accepted as reference |
| staircase C[inner,inner] extrapolated vs CST | 4.867e-14 | ±2.23e-14 | over | order 2.05 |
| staircase C[inner,inner] finest (h = 0.2716 mm) vs CST | 6.835e-14 | ±4.45e-14 | over |  |
| staircase C[inner,inner] extrapolated vs analytic | 4.894e-14 | ±1.11e-14 | over | order 2.05 |
| staircase C[inner,inner] finest (h = 0.2716 mm) vs analytic | 6.862e-14 | ±2.23e-14 | over |  |
| conformal C[inner,inner] extrapolated vs CST | -1.922e-16 | ±2.23e-14 | pass | order 1.74 |
| conformal C[inner,inner] finest (h = 0.2716 mm) vs CST | -4.161e-16 | ±4.45e-14 | pass |  |
| conformal C[inner,inner] extrapolated vs analytic | 7.808e-17 | ±1.11e-14 | pass | order 1.74 |
| conformal C[inner,inner] finest (h = 0.2716 mm) vs analytic | -1.459e-16 | ±2.23e-14 | pass |  |
| staircase energy extrapolated vs CST | 2.433e-14 | ±1.11e-14 | over | order 2.05 |
| staircase energy finest (h = 0.2716 mm) vs CST | 3.418e-14 | ±2.23e-14 | over |  |
| staircase energy extrapolated vs analytic | 2.447e-14 | ±5.56e-15 | over | order 2.05 |
| staircase energy finest (h = 0.2716 mm) vs analytic | 3.431e-14 | ±1.11e-14 | over |  |
| conformal energy extrapolated vs CST | -9.608e-17 | ±1.11e-14 | pass | order 1.74 |
| conformal energy finest (h = 0.2716 mm) vs CST | -2.08e-16 | ±2.23e-14 | pass |  |
| conformal energy extrapolated vs analytic | 3.904e-17 | ±5.56e-15 | pass | order 1.74 |
| conformal energy finest (h = 0.2716 mm) vs analytic | -7.293e-17 | ±1.11e-14 | pass |  |
| conformal C[inner,inner] convergence order vs analytic | 1.94 | 1.00 | pass |  |
| conformal C[inner,inner] never worse than staircase | 0 | 0 | pass |  |
| reference: CST line phi_x vs analytic | 0.037% | 1.0% | pass | 35 points |
| staircase line phi_x vs CST | 0.629% | 1.0% | ok | 35 points |
| staircase line phi_x vs analytic | 0.640% | 1.0% | ok | 35 points |
| conformal line phi_x vs CST | 0.035% | 1.0% | pass | 35 points |
| conformal line phi_x vs analytic | 0.007% | 1.0% | pass | 35 points |
| reference: CST line E_x vs analytic | 0.924% | 3.0% | pass | 35 points |
| staircase line E_x vs CST | 1.143% | 3.0% | ok | 35 points |
| staircase line E_x vs analytic | 1.105% | 3.0% | ok | 35 points |
| conformal line E_x vs CST | 0.916% | 3.0% | pass | 35 points |
| conformal line E_x vs analytic | 0.013% | 3.0% | pass | 35 points |
| reference: CST line phi_diag vs analytic | 0.042% | 1.0% | pass | 35 points |
| staircase line phi_diag vs CST | 1.203% | 1.0% | over | 35 points |
| staircase line phi_diag vs analytic | 1.211% | 1.0% | over | 35 points |
| conformal line phi_diag vs CST | 0.042% | 1.0% | pass | 35 points |
| conformal line phi_diag vs analytic | 0.005% | 1.0% | pass | 35 points |
| reference: CST line E_diag vs analytic | 0.891% | 3.0% | pass | 35 points |
| staircase line E_diag vs CST | 2.885% | 3.0% | ok | 35 points |
| staircase line E_diag vs analytic | 3.061% | 3.0% | over | 35 points |
| conformal line E_diag vs CST | 0.878% | 3.0% | pass | 35 points |
| conformal line E_diag vs analytic | 0.011% | 3.0% | pass | 35 points |

## Scalars

| quantity | unit | analytic | CST | conformal extrap. (order) | conformal finest | staircase extrap. (order) | staircase finest |
|---|---|---|---|---|---|---|---|
| C[inner,inner] | pF | 2.2253 | 2.22557 | 2.22538 (+0.004%, p=1.74) | 2.22515 (-0.007%) | 2.27424 (+2.199%, p=2.05) | 2.29392 (+3.084%) |
| energy | pJ | 1.11265 | 1.11279 | 1.11269 (+0.004%, p=1.74) | 1.11258 (-0.007%) | 1.13712 (+2.199%, p=2.05) | 1.14696 (+3.084%) |

Percentages are against the analytic value where there is one, else CST.

## Mesh sweep

| geometry | h [mm] | cells | unknowns | wall [s] | C[inner,inner] err vs analytic |
|---|---|---|---|---|---|
| staircase | 1.375 | 33x33x33 | 8802 | 0.0 | 17.317% |
| staircase | 0.9167 | 49x49x49 | 32436 | 0.2 | 11.805% |
| staircase | 0.6111 | 73x73x73 | 116256 | 0.8 | 6.879% |
| staircase | 0.4074 | 109x109x109 | 406094 | 3.8 | 4.234% |
| staircase | 0.2716 | 163x163x163 | 1399140 | 17.7 | 3.084% |
| conformal | 1.375 | 33x33x33 | 11286 | 0.1 | 0.139% |
| conformal | 0.9167 | 49x49x49 | 38026 | 0.3 | 0.098% |
| conformal | 0.6111 | 73x73x73 | 128264 | 1.3 | 0.038% |
| conformal | 0.4074 | 109x109x109 | 432610 | 6.1 | 0.017% |
| conformal | 0.2716 | 163x163x163 | 1462286 | 24.6 | 0.007% |

## Plots

![es_01a_spheres_convergence](img/es_01a_spheres_convergence.png)

![es_01a_spheres_lines](img/es_01a_spheres_lines.png)

Grey bands on the line plots mark points within 2 finest cells (0.543 mm) of a conductor (and, on E lines, of a dielectric interface), which the line checks leave out.

<!-- summary: {"case": "es_01a_spheres", "title": "ES-1a Concentric spheres, vacuum", "status": "PASS", "generated": "2026-12-06", "failed": [], "C_err_vs_CST": {"C[inner,inner]": -0.0086}} -->
