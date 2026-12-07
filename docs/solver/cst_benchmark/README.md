# How accurate is Wavesim? A comparison with CST Studio Suite 2026

These reports test Wavesim's solvers against **CST Studio Suite 2026**, a
widely used commercial electromagnetic solver, and, where the geometry allows
it, against **exact textbook solutions**. Each test is a small, well-defined
problem. Wavesim solves it on a series of ever finer grids, so the reports show
both how close Wavesim gets and how its accuracy improves with grid
resolution.

So far the tests cover the **electrostatic solver**: conductors held at fixed
voltages, and the capacitance, stored energy and fields that result. Tests of
the magnetostatic and full-wave (time-domain) solvers will follow.

## How to read a report

Each report starts with a one-line result and the headline number, then
describes the problem in words and gives the results:

- **Results:** each computed quantity from the exact solution, from CST and
  from Wavesim. Differences are given in percent.
- **Fields along lines:** plots of the potential and the electric field along
  straight lines through the problem, with their RMS differences.
- **How the result improves as the grid is refined:** the error at each grid
  size. This shows how much grid resolution a given accuracy needs.
- **All checks:** every pass/fail criterion with its measured value and its
  limit.

Wavesim is judged on its **conformal** (cut-cell) treatment of metal, which it
uses by default. Its simpler **staircase** treatment is shown alongside to show
what the conformal method gains. The pass limits are **1%** from CST and
**0.5%** from the exact solution for capacitance and energy, using Wavesim's
estimate for an infinitely fine grid; twice that for the finest grid actually
run. CST's own result is first checked against the exact solution, so a test
only counts when the reference is right.

## Results

| test | result | Wavesim capacitance error, finest grid | CST capacitance error | what it shows |
|---|---|---|---|---|
| [ES-1a: Sphere inside a grounded spherical shell, vacuum](es_01a_spheres.md) | PASS | -0.007% vs exact | +0.012% vs exact | Curved metal surfaces in vacuum; exact solution available. |
| [ES-1b: Sphere inside a grounded spherical shell, with a dielectric layer](es_01b_spheres_layered.md) | FAIL | +0.247% vs exact | +0.009% vs exact | As ES-1a with a curved dielectric layer (εr = 4); exact solution available. |
| [ES-1b-ns: As ES-1b, with the dielectric not smoothed](es_01b_ns_spheres_layered_no_smoothing.md) | FAIL | +0.364% vs exact | +0.009% vs exact | ES-1b with each cell wholly dielectric or wholly vacuum; shows what smoothing gains. |
