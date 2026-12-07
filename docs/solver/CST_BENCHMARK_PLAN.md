# Benchmarking the Wavesim solver against CST Studio Suite 2026

Status: **Phase 0 done** (setup + ES-1 dry run); ES-2 to ES-5 not started.
Branch: `CST-benchmark`.

## 1. Goal and scope

Measure the accuracy of the `wavesim_solver` numerics against CST Studio
Suite 2026, used as an independent reference, and against analytical results
where they exist.

- **Under test:** the solver only (`solver/wavesim_solver`), driven through its
  Python API in the solver Python. The FreeCAD workbench, voxeliser, runner and
  agent are **not** under test and are not used. This is the fastest route and
  keeps geometry errors from the CAD path out of the numbers.
- **Order:** electrostatics (ES) first. Magnetostatics (MS) and full-wave
  (FDTD) start **only after the ES pipeline is green** (section 8). Their
  outline in section 9 is kept for later and will be detailed then.

## 2. Ground rules

1. **No CST-related file is kept in the repository.** This covers CST
   projects, CST result folders and exports, CST reference data files, and the
   Python scripts that drive CST. They all live in the scratch workdir
   (section 3). `.gitignore` gets defensive entries (`*.cst`, CST result
   folders) so that none can be added by accident.
2. **The repository keeps only comparison reports** (Markdown plus small PNG
   plots), the Wavesim-side benchmark code, and the neutral case definitions.
   A report may quote CST numbers in its tables. That is the comparison itself,
   not a CST file.
3. Wavesim runs through the solver API, never through FreeCAD or `runner.py`.
4. Both sides start from **one neutral case definition** (JSON, SI units).
   Geometry is rebuilt parametrically on each side; no STEP files are
   exchanged.
5. Both sides write results in **one neutral result schema** (section 5.3).
   `compare.py` sees only that schema, so it never reads a CST file format.
6. The benchmark code sits outside `wavesim_solver` and the solver never
   imports it. The import rules in `solver/tests/test_boundaries.py` still
   hold.

## 3. Layout

### In the repository (branch `CST-benchmark`)

```
docs/solver/CST_BENCHMARK_PLAN.md        this plan
docs/solver/cst_benchmark/               comparison reports (committed)
    README.md                            index + overall pass/fail table
    es_01_spheres.md, es_01_*.png, ...   one report per case
solver/benchmarks/                       Wavesim-side benchmark code
    __init__.py
    cases/es_01_spheres.json ...         neutral case definitions
    geometry.py                          analytic shapes -> PEC mask, conformal
                                         open fractions, subpixel eps
    run_wavesim.py                       case JSON -> mesh sweep -> result JSON
    analytic.py                          closed-form references (where they exist)
    schema.py                            neutral result schema: write/read/validate
    compare.py                           wavesim + reference results -> report
    workdir.py                           locates the scratch workdir
solver/tests/test_benchmark_geometry.py  fast unit tests for geometry.py/schema.py
```

### Outside the repository (scratch workdir, never committed)

`%USERPROFILE%\wavesim_cst_bench\`, overridable with the
`WAVESIM_CST_BENCH` environment variable.

```
cst\scripts\cst_common.py                CST session, units, boundaries, export
cst\scripts\build_es_case.py             case JSON -> CST model -> solve -> ref JSON
cst\projects\<case>\<case>_<mesh>.cst    CST projects (+ result folders)
refs\<case>.cst.json                     CST results in the neutral schema
wavesim\<case>.wavesim.json              Wavesim results in the neutral schema
logs\                                    run logs from both sides
```

The CST scripts read the case JSON **directly from the repository checkout**,
so there is a single source of truth for every geometry parameter.

## 4. Phase 0: setup

0.1 **Solver Python.** Find the solver interpreter (numpy, scipy, numba) and
    confirm that `solver\tests` passes as the baseline:
    `cd solver; <solver-python> -m pytest -q`.

0.2 **CST Python API discovery** (the installer is still running):
- Locate the bundled libraries
  (`C:\Program Files\CST Studio Suite 2026\AMD64\python_cst_libraries` or
  similar) and the Python versions they support. Pick an interpreter for them:
  CST's bundled Python if there is one, otherwise a dedicated venv in the
  workdir. It is separate from the solver Python.
- Smoke test: `cst.interface.DesignEnvironment()`, create a new project, add
  a brick through `model3d.add_to_history`, save, close.
- Find out how the CST 2026 electrostatic solver is set up and how its results
  are read. Record the API path for each of these:
  - project type and selecting the ES solver
  - boundary types: electric (Et = 0, potential 0) and magnetic (Dn = 0)
  - potential and floating conductors
  - tetrahedral mesh with adaptive refinement, and its stopping tolerance
  - reading the capacitance matrix: Maxwell or mutual form, and its sign
    convention
  - reading the total energy
  - reading φ and E along a polyline (as a curve, or by exporting field values
    at points)
- Record the findings in the workdir's `cst\scripts\README.txt`. It stays out
  of git.

0.3 **Neutral formats:**
- Write the case JSON schema and the result schema (`schema.py`), with a
  validator that both sides call.
- The case JSON holds: geometry primitives (box, sphere, spherical shell,
  cylinder; position and size in metres), dielectric regions (ε_r), conductors
  (name, primitive, potential in V or `floating` with charge in C), box
  boundaries per face (`ground`/`symmetry`), requested outputs (C matrix,
  energy, line samples with point lists, floating potentials), the Wavesim mesh
  sweep. CST uses the same sweep.

0.4 **`geometry.py`.** Turns the analytic primitives into:
- the staircase `pec_mask` with named parts (`parts.name_pec_region`);
- the six conformal open-fraction arrays, by closed form where possible (the
  axis-aligned box is exact) and otherwise by sub-sampling (sphere, cylinder).
  This is the same contract as `solver/tests/conformal_shapes.py`;
- dielectric fills through `subpixel.smooth_shape_region` (subpixel ε), or
  `set_box` for axis-aligned slabs.

Unit tests check:
- the volume and area of each fraction set against the exact values;
- a box that sits on grid lines gives fractions of exactly 0 and 1;
- the staircase and conformal masks agree on which cells are fully inside.

0.5 **`run_wavesim.py`.** For each case and each mesh level, and for staircase
and conformal both, it:
- builds the grid with `create_grid` (or `create_grid_rectilinear`);
- runs `capacitance_matrix(...)` and/or `Electrostatics(...).solve(...)`;
- samples φ and E at the requested points (`potential_at`, interpolating
  `E_nodes`);
- records energy, floating potentials, cell count, wall time and solve method.

Its output is `wavesim\<case>.wavesim.json`, holding every mesh level plus a
Richardson-extrapolated estimate (the observed order is fitted from the three
finest levels).

0.6 **`build_es_case.py`** (workdir, CST side). Reads the case JSON, builds
the model through the API and runs the ES solver on CST's **hexahedral (FIT +
PBA) mesh, once per Wavesim grid size, on the identical uniform grid**: lines
from the domain minimum every h, no snapping to geometry, no local refinement,
no adaption. The script checks that CST's minimum and maximum edge both equal
h. It writes `refs\<case>.cst.json` with one run per grid. CST's reference
value is its own Richardson estimate from those grids, using the same rule as
Wavesim's, or its finest grid if that estimate isn't possible.

How the uniform grid is set up (the `Mesh` object controls only the legacy
mesher; the current hex mesher reads `MeshSettings`):
- `Mesh.MeshType "HexahedralFIT"` and `Mesh.Automesh "False"`;
- global `MeshSettings`: `StepsPerBoxNear/Far` = cells across the box,
  `UseMaxStepAbsolute "1"`, `MaxStepNear/Far` = h, `UseRatioLimitGeometry "0"`;
- for every solid, `ItemMeshSettings`: `UseForSnapping 0`,
  `UseEdgeRefinement 0`, `Fixpoints 0`, `UseDielectrics 0`.

`--mesh tet` still runs the original single adaptive tetrahedral solve.

0.7 **`compare.py`.** Reads the Wavesim result, the CST result and the
analytical value (if any) and writes `docs/solver/cst_benchmark/<case>.md`
with these sections:
- case summary;
- a table of results (value, error against CST, error against analytic) for
  every quantity, at every mesh level and for the extrapolated value;
- a convergence plot (error against cell size, log-log, staircase and
  conformal);
- line plots of φ and E, overlaid, with their difference;
- pass/fail against section 6.

It also updates `docs/solver/cst_benchmark/README.md`. Reports carry no
machine-local paths. They are written for a Wavesim user who has not seen the
benchmark files: quantities, conductors and lines are named in words (the
case's `label`, `short` and `notes` fields), and every report explains its
terms. Reports contain no test ids, file names or paths, and nothing about
where files are kept. Wording
fields are left out of the case hash, so rewording a case does not make its
stored results stale.

0.8 **Pipeline dry run.** Run ES-1 end to end before writing the other cases.

### Phase 0 outcome

- **Interpreters.** Solver side: `C:\Program Files\Python314\python.exe`; the
  baseline `solver\tests` gave 569 passed. CST side: the Python 3.12 bundled
  with CST 2026, which imports `cst` directly. The API findings are in the
  workdir's `cst\scripts\README.txt`.
- **ES-1 was split** into ES-1a (vacuum) and ES-1b (ε_r = 4 shell from 10 to
  15 mm). Wavesim sweeps 32, 48, 72, 108 and 162 cells across the 44 mm box
  (ratio 1.5, so Richardson extrapolation applies). The finest level has
  1.46 M unknowns and takes 25–40 s. CST runs 4–5 adaptive passes, about
  10–13 k second-order tetrahedra, about 15 s per solve.
- **CST is a valid reference.** C is +0.012% from analytic (ES-1a) and
  +0.009% (ES-1b). φ along lines is within 0.13% RMS, and E within about 1% RMS.
- **ES-1a passes.**
  - Conformal: C −0.007% at the finest mesh, +0.004% extrapolated, observed
    order 1.7.
  - Staircase: +3.1% at the finest mesh.
- **ES-1b fails on a real solver limitation.**
  - Conformal C is +0.25% at the finest mesh. That is within the 2× finest
    tolerance, but the error falls at an irregular order of about 0.75, so it
    can't be extrapolated and fails the order ≥ 1 check.
  - The source is the subpixel dielectric. ES-1a, with the same conductors,
    reaches 0.007%. Raising `eps_oversample` from 4 to 8 changes the error
    only from 0.367% to 0.357% at 108 cells across.
  - `wavesim_solver/subpixel.py` documents the approximation: a
    diagonal-only tensor, with all three components at the **cell centre**
    rather than on their Yee edges, which the ES operator reads. This
    needs a decision before ES-2, which also has a dielectric.
- **Method change found by the dry run:** E-line checks also leave out
  points within 2 cells of a **dielectric interface**, where normal E is
  discontinuous. Before this change even CST missed the analytic E by 13% RMS
  there.
- **ES-1b-ns** is ES-1b with the dielectric placed by cell centre
  (`eps_smoothing: "none"`), against the same CST reference. It is **worse**,
  and erratic:
  - Conformal C error by level: +2.43, +0.93, +0.41, +0.58, +0.36% (finest).
    With subpixel smoothing the same levels give +0.83, +0.68, +0.46, +0.37,
    +0.25%.
  - So subpixel smoothing helps, but a residual error of about first order
    from the dielectric interface remains on both paths. The order is
    limited by the interface itself, not only by the smoothing.
  - Open decision before ES-2: either accept dielectric cases judged at the
    finest mesh, or improve how ε enters the ES operator (per-edge ε
    placement) and re-run ES-1b.

### Switch of the CST reference to the hexahedral mesh

At the user's request CST now runs on its Cartesian (hexahedral FIT + PBA)
mesh, on the same uniform grids as Wavesim (section 0.6), replacing the single
adaptive tetrahedral solve. Each case takes about 10 min of CST time; the
finest grid (4.25 M cells) takes about 4.5 min.

Capacitance error against the exact value, per grid (1.375 → 0.272 mm):

| case | CST hex | Wavesim conformal |
|---|---|---|
| ES-1a (vacuum) | −0.19, −0.17, −0.33, −0.22, −0.14% | −0.14, −0.10, −0.04, −0.02, −0.007% |
| ES-1b (εr = 4 layer) | +2.73, +1.46, +0.84, +0.59, +0.39% | +0.83, +0.68, +0.46, +0.37, +0.25% |

- **Wavesim is closer to the exact value than CST on every grid**, in both
  cases.
- In vacuum, CST's hex solver levels off at about 0.2% and does not converge
  steadily. The adaptive tetrahedral solve reached 0.012%. CST's hex value is
  therefore a weaker reference than its tetrahedral one, although it is still
  well inside the 0.5% check against the exact value.
- With the dielectric layer, CST converges at roughly first order and too
  unevenly to extrapolate, just like Wavesim. Slow convergence at a curved
  dielectric boundary is typical of Cartesian-grid solvers.
- Under the verdict rule of section 6 (exact solutions only, finest grid
  deciding where extrapolation is impossible) ES-1a, ES-1b and ES-1b-ns all
  pass; their slow, uneven convergence is reported as a finding.

## 5. ES cases

All cases use vacuum unless stated, potentials of 1 V, and **Wavesim sweeps of
at least 4 cell sizes** (each level halving or ×1.5 refining the previous),
both staircase and conformal. Final dimensions are fixed in the case JSONs
during Phase 0. The numbers below are starting values.

| ID | Case | Purpose | Reference | Quantities |
|---|---|---|---|---|
| **ES-1** | Concentric spheres, a = 10 mm and b = 20 mm. Inner at 1 V, outer shell grounded. (a) vacuum; (b) two-layer dielectric, ε_r = 4 for a < r < 15 mm and 1 beyond. | Curved conductors, conformal path, dielectric interface | Analytic (C = 4πε₀ab/(b−a), and the layered formula) **and** CST | C, energy, φ(r) and E(r) along a radius |
| **ES-2** | Parallel plates 20×20×1 mm with a 2 mm gap, in a grounded 60 mm box. (a) vacuum; (b) ε_r = 4 slab filling the lower half of the gap. | Fringing, edges, a dielectric interface across the field | CST (the ideal-plate formula for information only) | 2×2 Maxwell C (box = ground), energy, E along the gap axis and along a line across the plate edge |
| **ES-3** | Microstrip: substrate h = 1.6 mm with ε_r = 4.4, trace w = 3 mm and t = 0.2 mm, length 40 mm. Ground plane = bottom box face; **symmetry** on both end faces to emulate an infinite line; ground on the top and side faces at ≥ 10h. | Thin conductor over dielectric, mixed boundaries | CST (Hammerstad–Jensen for information only) | C per unit length, φ along a vertical line through the trace centre |
| **ES-4** | Three coupled traces (same stack-up as ES-3, 1 mm spacing) plus an uncharged **floating** metal bar above them, all in a grounded box. | Full Maxwell matrix, mutual terms, floating conductor | CST | 3×3 Maxwell C (mutual terms included), the bar's floating potential with trace 1 at 1 V and the others at 0 V |
| **ES-5** | ES-2a, half model, cut by a **symmetry** plane perpendicular to the plates through their centres. | `symmetry` boundary against CST's magnetic boundary; consistency of the half and full models | CST half model, and ES-2a full (2·C_half = C_full) | C, energy |

Notes:
- **Edge singularities.** Line comparisons leave out points within 2 cells
  (both solvers use the same grid) of a metal edge or corner. E lines also
  leave out points within 2 cells of a dielectric interface.
- **Maxwell matrix convention.** Both sides report the Maxwell (short-circuit)
  matrix, with positive diagonal terms and negative off-diagonal terms.
  `schema.py` converts if CST returns the mutual form.
- **Box ground.** Wavesim's `ground` face (φ = 0) maps to CST's electric
  boundary at potential 0. Its `symmetry` face (∂φ/∂n = 0) maps to CST's
  magnetic boundary. Phase 0.2 confirms both.

## 6. Pass criteria (ES)

**PASS and FAIL are assigned only against exact (analytic) solutions**, and
only to Wavesim's conformal method. Comparisons with CST are reported as
findings and never judged. A case without an exact solution gets no verdict
("Compared with CST"), and for such cases CST also runs its adaptive
tetrahedral solve as a high-accuracy check, alongside the same-grid hexahedral
sweep.

| Quantity (against the exact solution) | Tolerance |
|---|---|
| C diagonal, C per unit length, energy | ? 0.5% extrapolated to zero cell size; ? 1% on the finest grid |
| C off-diagonal | ? 2%, or ? 0.2% of the larger diagonal term, whichever is larger (?2 on the finest grid) |
| Floating potential | ? 1% of the 1 V drive (?2 on the finest grid) |
| ? along lines | ? 1% of the drive, RMS, finest grid |
| E along lines (excluding edges) | ? 3% RMS relative to the line maximum, finest grid |

Where Wavesim's values cannot be extrapolated to zero cell size, the finest
grid decides. Whether extrapolation is possible, the observed convergence
order, conformal against staircase, and CST's own accuracy are all reported
as findings, not judged. This applies in particular to dielectric cases,
where both solvers converge at roughly first order and unevenly (ES-1b).

## 7. Running the pipeline

```powershell
# Wavesim side (solver Python, from solver\)
<solver-python> -m benchmarks.run_wavesim es_01a_spheres     # or: all-es

# CST side (CST Python, workdir)
<cst-python> %USERPROFILE%\wavesim_cst_bench\cst\scripts\build_es_case.py <repo>\solver\benchmarks\cases\es_01a_spheres.json
#   hexahedral sweep on Wavesim's grids; adds the adaptive tetrahedral check
#   automatically when the case has no exact solution (--with-tet / --no-tet)

# Comparison (solver Python, from solver\)
<solver-python> -m benchmarks.compare es_01a_spheres          # or: all-es
```

## 8. ES gate: "green" before MS/FDTD

All of the following must hold:
1. Each ES case runs end to end with one command per side, with no manual
   steps in CST.
2. Reports for ES-1 to ES-5 are committed under `docs/solver/cst_benchmark/`.
3. Every case with an exact solution passes section 6, or any failure is
   explained (a solver bug to fix, or a modelling limit) and you have
   explicitly accepted it. Cases without an exact solution only need a
   complete report.
4. `git ls-files` contains no CST file, and the new geometry/schema unit tests
   pass with the rest of `solver\tests`.

I stop at the gate and report before starting MS or FDTD.

## 9. Later phases (outline only, detailed after the ES gate)

**MS.** The cases are:
- coax with a current port (L′ = μ₀/2π·ln(b/a));
- one circular loop and a pair of loops (L, M);
- a toroid with a μr core;
- a ring with a resistor (J and L);
- a study of box size under `flux_wall` and under `symmetry`.

Open issue: Wavesim's PEC gives *external* inductance only. The CST model has
to keep the field out of the conductors, either with PEC conductors or with
CST's low-frequency solver run well into the skin-effect regime.

**FDTD.** The cases are:
- a PEC cavity, empty and with dielectric (resonances, Q with a lossy fill);
- coax with modal ports (Z0, S11/S21);
- a microstrip step or stub (two-port S);
- a line with a lumped RLC load (Z_in);
- a lossy parallel-plate TEM section;
- a patch antenna (S11 only).

The comparison uses only quantities normalised by the source spectrum
(S/Z/Y, resonant frequencies), with a 50 Ω reference on both sides.

Out of scope: dispersive materials, far fields, plane-wave and periodic
setups, non-TEM port modes.

## 10. Commits

The work goes in small commits on `CST-benchmark`, in this order:
1. this plan;
2. `.gitignore` guards and the `solver/benchmarks/` skeleton with `schema.py`
   and `workdir.py`;
3. `geometry.py` and its tests;
4. `run_wavesim.py` and `analytic.py`;
5. `compare.py`;
6. one commit per ES case: the case JSON plus its report.

The CST scripts are never committed.
