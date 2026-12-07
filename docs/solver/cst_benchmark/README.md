# How accurate is Wavesim? A comparison with CST Studio Suite 2026

These reports test Wavesim's solvers against **CST Studio Suite 2026**, a
widely used commercial electromagnetic solver, and, where the geometry allows
it, against **exact textbook solutions**. Each test is a small, well-defined
problem. Wavesim solves it on a series of ever finer grids, and CST solves it
on exactly the same grids with its Cartesian (hexahedral) mesh, so the reports
compare the two solvers like for like at each resolution, and show how each
one's accuracy improves as the grid is refined.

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
- **Wavesim and CST on the same grids:** the two solvers' values side by side
  for each grid size.
- **Checks against the exact solution:** the pass/fail criteria, with their
  measured values and limits (only for tests that have an exact solution).
- **Findings:** comparisons with CST and observations on convergence, reported
  without a verdict.

Wavesim is judged on its **conformal** (cut-cell) treatment of metal, which it
uses by default. Its simpler **staircase** treatment is shown alongside to show
what the conformal method gains.

**PASS and FAIL are given only against exact solutions.** Capacitance and
energy must be within **0.5%** of the exact value for Wavesim's estimate for
an infinitely fine grid, and within 1% on the finest grid actually run (where
no such estimate is possible, the finest grid decides). Fields along lines
must be within 1% of the drive voltage (potential) or 3% of the peak field
(electric field), RMS. Comparisons with CST are reported as findings and are
never judged. A test with no exact solution therefore has no pass or fail; for
those tests CST also runs a high-accuracy adaptive tetrahedral solve, to
give a precise value to compare with.

## Results

| test | result | Wavesim capacitance error, finest grid | CST capacitance error, same grid | what it shows |
|---|---|---|---|---|
| [ES-1a: Sphere inside a grounded spherical shell, vacuum](es_01a_spheres.md) | PASS | -0.007% vs exact | -0.142% vs exact | Curved metal surfaces in vacuum; exact solution available. |
| [ES-1b: Sphere inside a grounded spherical shell, with a dielectric layer](es_01b_spheres_layered.md) | PASS | +0.247% vs exact | +0.394% vs exact | As ES-1a with a curved dielectric layer (εr = 4); exact solution available. |
| [ES-1b-ns: As ES-1b, with the dielectric not smoothed](es_01b_ns_spheres_layered_no_smoothing.md) | PASS | +0.364% vs exact | +0.394% vs exact | ES-1b with each cell wholly dielectric or wholly vacuum; shows what smoothing gains. |
