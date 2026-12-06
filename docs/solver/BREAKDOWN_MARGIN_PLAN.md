# Breakdown-margin post-processor: design and implementation plan

Status: **plan approved, ready for implementation** (decisions recorded in §9,
2026-12-06). Numbers marked **UNVERIFIED** ship as defaults with
`verified: false` and a visible `UNVERIFIED_CONSTANT` flag on every result that
uses them. Each should still be checked against its cited source and the flag
cleared once verified.

## 1. Summary and scope

The breakdown-margin post-processor takes an electrostatic solution and a
voltage waveform V(t). For each named surface or volume it reports how close the
design is to electrical breakdown:

- a deterministic **margin**: the peak voltage (or field) that would reach a
  reference failure probability, divided by the design value
- a **per-shot failure probability** `P_fail`, plus the number of shots to 1%
- a **map** showing where failure is most likely: hazard density and margin
  fields

It is a post-processor on the static field. It is **not** a discharge, plasma
or streamer-propagation solver.

### Core model

The engine uses only the **local field**. Each surface element (or volume
element, or length element) `i` contributes a hazard

    h_i = (ΔM_i / M0) · (E_i / F0)^m · (t_eff / t0)^γ,     H = Σ h_i,
    P_fail = 1 − exp(−H)

where `ΔM` is area, volume or length depending on the failure mode, and `M0`
is 1 cm², 1 cm³ or 1 cm. For a waveform `V(t) = V_p · v(t)` with `|v| ≤ 1`, the
field scales linearly, `E_i(t) = V(t) · e_i`, with `e_i` the field per volt from
one solve. The effective time is waveform-weighted (default, §4.4):

    t_eff = ∫ |v(t)|^(m/γ) dt

For a flat-top pulse of duration τ this gives `t_eff = τ` for any exponent. The
non-uniform-field area is always the numerical sum

    A_eff = Σ ΔA_i (E_i / E_max)^m

Martin's "area above 90% of E_max" rule is **not** implemented and is not
compared against.

Empirical laws (J.C. Martin, Stygar, T.H. Martin) are **calibration sources**.
They are never formulas applied to the design. A law `F · t_eff^a · A^b = k`
gives `m = 1/b` and `γ = m·a`. The scale `F0` comes from re-solving the law's
own reference geometry and reference waveform in Wavesim, running the same
engine, and choosing `F0` so that `P_fail` equals the law's reference
probability at the law's breakdown condition (§4).

### In scope

- Local-field Weibull engine for surface, volume and length (triple-junction or
  circumference) hazards, with an optional 3-parameter threshold `F_min`
- Surface and volume extraction on the Yee/node grid, including cut cells
- Analytic V(t) through the existing excitation-spec waveform system, with
  linear scaling of a 1 V solve
- Calibration from empirical laws for liquids, solids, vacuum flashover and the
  gas delay law, with air as a named gas, and a pressure (bar or psi) on every gas material (§4.5, §5.1)
- Validity-envelope flags, plus flags for triple junctions and divergent-field
  polarity
- Sharp-edge regularisation through a user-set minimum edge radius, default
  1 mm (§3.6)
- Material library as data, with default, user and project layers and three
  ways to define a user material: direct, calibrated from a law, or fitted from
  shot data
- Convergence check by local refinement
- Outputs as a table, fields, totals and solid shot life, delivered through
  `runner.py`, `exporter.py`, the workbench, and optionally the agent

### Explicitly out of scope

- Discharge physics: streamer or leader propagation, arc channels, plasma,
  space charge (`rho` is not implemented in `Electrostatics.solve`)
- Breakdown-induced changes to the circuit (no feedback into SPICE or FDTD)
- Conditioning, ageing, and surface-contamination models beyond the
  `N ∝ F^-n` solid life estimate
- Thermal and DC-conduction breakdown, and partial-discharge inception models
- Martin's 90%-area rule and any comparison against it
- Frequency-dependent dielectric strength for AC beyond what the time integral
  gives

## 2. What the existing code provides, and where it differs from the brief

| Brief assumed | Actual layout | Consequence |
|---|---|---|
| `wavesim_solver.sources.Waveform` is the shared waveform system | `Waveform`, `GaussianPulse` and `Sinusoid` live in `solver/wavesim_solver/sources.py`, but the **job-spec → callable** builder is `_build_waveform` in `solver/runner.py:688`. It deliberately duplicates `wavesim_workbench/excitation.py:evaluate` (`excitation.py:369`), and **no parity check** exists between the two. | Phase 1 moves `_build_waveform` into the solver package as `wavesim_solver.sources.waveform_from_spec(spec)`, with no change in behaviour, so the FDTD and breakdown paths share one builder. It also adds `tools/check_waveforms.py`, which compares `excitation.evaluate` with `waveform_from_spec`, as CONTRIBUTING requires for unavoidable FreeCAD-side copies. |
| "named surface/volume" | Conductors are named (`grid.pec_id`/`pec_names`, `parts.py`; job `pec_names` + `materials.npz:pec_id`). **Dielectric regions have no identity** in the solver: `materials._reject_named_dielectric`, and `materials.npz` holds only `eps/mu/sigma`. | Add a dielectric region labelling, `region_id` in `materials.npz` + `region_names` in `job.json`, mirroring the `pec_id` contract. The voxeliser already writes per-body labels at `wavesim_workbench/voxelize.py:2037–2064`. Subpixel-smoothed bodies (`_smooth_dielectric_body`) need their own label mask. Written only when breakdown analysis is on. |
| `wavesim_workbench/materials.py` edits material properties | Materials are FreeCAD scripted objects with `Eps`, `Mu`, `Sigma`, `Pec` and `Bodies`. There is **no** material library or preset file. Settings live in `FreeCAD.getUserAppDataDir()/wavesim_settings.json`. | The breakdown material library is new and kept separate from EM materials. A breakdown material is *assigned to* an EM material object (§5). |
| `results.py` shows results | Electrostatic results reach FreeCAD as slice snapshot leaves (`runner._save_static_slices`, `runner.py:1351`; quantities from `_es_quantities`, `runner.py:1335`), field-line curve plots, and a capacitance leaf (`results.py:1024–1034`, `_store_electrostatic_meta` at `1628`). | Hazard density and margin become new **slice quantities** through the same `_es_quantities` mechanism. The per-surface table becomes a new result leaf and window. |
| `refine.py` body refinement | Per-body minimum cell counts `(nx, ny, nz)` over the body's bounding box, graded back at `MaxGradingRatio` (`refine.py:24–39, 91–156`; API `refine_body`). | The convergence check (phase 6) drives these counts on the bodies holding the top-ranked surfaces and re-runs. |
| `ElectrostaticSolution` fields | `E` is on Yee edges and divides by the **open** length (`_gradient`, `_open_lengths`). `E_nodes` is display-grade and one-sided at walls. `node_charge` is Gauss over each dual cell. `_face_eps` gives the one-sided permittivity at a conductor face. | This fixes where the surface field is sampled (§3.3). |

### Feasibility check made while planning

A throwaway script, kept outside the repository and never committed, ran the
existing solver on a staircased rod–plane model:

- 56 × 56 × 64 cells at 0.5 mm, 185k unknowns, CG solve in 1.6 s
- rod radius 3 mm with a hemispherical tip, 8 mm gap to a ground plane
- rod held at 1 V
- conductor surface elements extracted as in §3.3, using the outward-edge field
  and projected areas
- water anode constants, `F0 = k+ = 0.3 MV/cm`, `m = 10`, 1 μs flat-top

What it showed:

1. The whole pipeline is cheap. Extraction plus hazard is a negligible
   fraction of the solve, and the 1 V solve scales by V with no re-solve.
2. The rod (anode) carried essentially 100% of the hazard, with
   `A_eff ≈ 0.035 cm²`, and the plane about 0%. At `V50 = 129 kV` the rod had
   `E_max ≈ 405 kV/cm`. The law's own value at that area,
   `0.3 · 0.035^(−0.1) ≈ 420 kV/cm`, sits close to it.
3. **Using the law's `k` directly as `F0` is not the 50% point.** A
   uniform-field law point then gives `H = 1`, so `P = 63%`. That is the
   reason §4 always calibrates, even for uniform fields: here calibration
   alone changes `F0` by `(ln 2)^(1/m) ≈ 0.964`.
4. On a staircased tip, the highest-hazard elements sit on the voxel steps.
   This is a direct, visible argument for running on cut cells and for the
   phase-6 convergence check.

## 3. Module placement, API and data flow

### 3.1 Dependency direction

The brief is respected as follows:

- All numerics are in `wavesim_solver`: extraction, engine, t_eff, calibration,
  fitting, library schema and units, and the streamer integral. This code
  imports nothing from the workbench or agent, and `test_boundaries.py` keeps
  enforcing that.
- The workbench never imports `wavesim_solver`. It writes a `breakdown` block
  into `job.json` and the `region_id` labels into `materials.npz`, launches
  `runner.py`, and reads `results.npz` and `summary.json`. The material-library
  panel reads the default library **as a data file** at
  `solver/wavesim_solver/data/breakdown_materials.json`, by path relative to the
  repository root, the same way it already locates `solver/runner.py`.
  Calibration and fitting run out of process as new runner job modes.
- The agent gets new `api_*` functions through the existing whitelisted bridge,
  and can read the per-surface CSV through `exporter.py`. It imports neither the
  workbench nor the solver.

The order of changes follows CONTRIBUTING: solver → job schema/runner →
workbench → agent.

### 3.2 Solver modules (new)

The new code is a subpackage, `solver/wavesim_solver/breakdown/`, because the
feature has about seven cohesive modules. A flat `breakdown_*.py` layout is the
alternative if Itai prefers it.

| Module | Contents |
|---|---|
| `breakdown/surfaces.py` | Extracts surface, volume and length elements from an `ElectrostaticSolution` |
| `breakdown/engine.py` | Hazard, `t_eff`, `P_fail`, margins, per-surface table, fields |
| `breakdown/library.py` | Schema, validation, unit conversion (**the single unit boundary**), layer merge |
| `breakdown/reference.py` | Reference geometries for calibration (Bruce/Rogowski plates, 45° insulator, sphere–plane, coax), built with the existing scaffolding (`set_box`, cut-cell fractions as in `tests/conformal_shapes.py`) |
| `breakdown/calibration.py` | Law → `(m, γ, F0)` with provenance |
| `breakdown/fitting.py` | Weibull maximum-likelihood fit with censoring and confidence intervals (phase 8) |
| `breakdown/streamer.py` | Field-line tracing and the `∫(α−η)dℓ` integral (phase 7b) |
| `data/breakdown_materials.json` | The default library, as data |
| `sources.py` (edited) | `waveform_from_spec(spec)` is moved from `runner.py`. New shapes `one_minus_cos` and `double_exp` are added here and mirrored in `excitation.py`. |

### 3.3 Surface extraction and field sample point

**Elements.** A *conductor surface element* is a live Yee edge (open length
`L > 0`) with exactly one end node on conductor body `b` and the other end free.
The element has:

- the surface node `n`
- the axis and outward direction
- the projected area `a_f`: the dual-cell face area perpendicular to the edge,
  the same `area` used in `_face_coefs`
- the field `E_f = −Δφ/L`, which is the `E` array value on that edge

Elements are then grouped **per surface node** into a projected-area vector
`a_n = (Σa_x, Σa_y, Σa_z)` with signs. The node takes:

- `ΔA_n = |a_n|`. A staircased plane with normal `n` exposes projected areas
  `A|n_x|`, `A|n_y|`, `A|n_z|`, so the vector norm recovers the true area
  instead of overcounting it by up to √3.
- `E_n = sqrt(Σ_axis E_axis²)`, taking for each axis the outward live edge
  leaving `n`.

**Field sample point: the outward edge, not the node.** The reasons:

1. `E_nodes` / `E_magnitude()` average the outward edge with the inward one,
   which is identically zero inside metal. At a surface node this halves the
   field: the documented wall trap of `_to_nodes`. It is display-grade only and
   must never feed `E^m`.
2. The outward edge is exactly the face whose permittivity `_face_eps` replaces
   with the **one-sided dielectric** value. That makes the edge field the one
   the solved equations actually balance: `ε0 · ε_face · E_f · a_f` summed over
   the node's outward faces is that node's `node_charge`. The hazard field and
   the reported charge are then one discretisation, not two.
3. Under cut cells, `L = f·h` is the open length, so `E_f` is the field over the
   open part of the edge. Its sample point sits about `f·h/2` from the true
   surface instead of `h/2`. This is the best surface field the grid carries.

**Known bias.** The edge field is the mean over the first (open) half-cell, so
on a convex electrode of radius `r` it reads low by roughly
`O(h/r)`: for a sphere, `E(r + fh/2)/E(r) ≈ (1 + fh/2r)^-2`. With `m = 10`, a
3% field error is about a 30% hazard error. Two mitigations:

- (a) **Charge cross-check**: `E_σ = node_charge / (ε0 ε_face ΔA_n)` is
  reported beside `E_n`, and a disagreement above a tolerance is flagged.
- (b) The phase-6 convergence check, which is the real control. A one-cell
  Richardson extrapolation of `E_n` to the true surface is computed and
  **reported beside `E_n`, but not used for the hazard** (decision, §9).

**Polarity** is taken per element from the sign of `node_charge` at the surface
node in the 1 V solve: positive is an anode, negative a cathode. The sign is
multiplied by `sign(V(t))` at each time, so a bipolar waveform makes one
electrode an anode in one lobe and a cathode in the other. The engine splits the
time integral into `v⁺(t) = max(v, 0)` and `v⁻(t) = max(−v, 0)`, and each
element accumulates anode hazard with one lobe and cathode hazard with the
other. Floating conductors need no special case: the sign is local, so a
floating body naturally has anode and cathode regions. Elements whose
`|σ|` falls below a small fraction of the surface's peak `|σ|` (proposed:
1%), such as the side walls of a driven electrode, are **counted as anode**,
the conservative choice for water (decision, §9).

**Dielectric (interface) surfaces.** These are faces between cells of
different `region_id`, or between a region and the background or vacuum. The
field is taken on the edges lying in the interface plane (tangential) plus the
normal edge on the region's side. The element measure is the interface area,
with the same projected-area vector rule. This feeds vacuum or gas surface
flashover.

**Volume elements.** These are nodes whose dual cell lies in a region. `|E|` is
built from the region's own edges only, using a masked collocation that ignores
edges whose face permittivity belongs to another region, so an interface node
does not mix the field of two materials. The measure is the node's dual volume,
the same weighting as `_field_energy`.

**Length elements.** These are edges along a conductor–dielectric–gap triple
line. They are used by the Stygar circumference law and the triple-junction
check. The measure is the edge length; the field is the max of the adjacent
surface-element fields.

```python
@dataclass(frozen=True)
class SurfaceElements:            # one per named surface
    name: str                     # conductor part name, or "region:<name>", or "<a>|<b>" interface
    kind: Literal["conductor", "interface", "volume", "line"]
    nodes: np.ndarray             # (n, 3) node indices
    measure: np.ndarray           # m², m³ or m
    e_per_volt: np.ndarray        # |E| per volt of drive, V/m/V
    sign: np.ndarray              # +1 anode / −1 cathode / 0 for volume
    e_charge_per_volt: np.ndarray # Gauss cross-check (conductors only)

def extract_elements(sol: ElectrostaticSolution,
                     region_id: np.ndarray | None = None,
                     region_names: dict[str, int] | None = None,
                     *, kinds=("conductor",)) -> list[SurfaceElements]: ...
```

### 3.4 Engine

```python
@dataclass(frozen=True)
class LocalFieldParams:           # SI internally, after library load
    m: float                      # Weibull field exponent
    gamma: float                  # time exponent
    F0: float                     # V/m
    M0: float = 1e-4              # m² (1 cm²) | m³ | m
    t0: float = 1e-6              # s
    F_min: float = 0.0            # V/m, optional 3-parameter threshold
    polarity: Literal["none", "split"] = "none"
    F0_cathode: float | None = None   # used when polarity == "split"
    teff_method: TeffMethod = TeffMethod.weighted()

@dataclass(frozen=True)
class TeffMethod:                 # see §4.4
    kind: Literal["weighted", "threshold"]
    exponent: float | None = None # weighted: default m/γ
    fraction: float | None = None # threshold: 0.63 liquids, 0.89 vacuum

def effective_time(v: Callable[[float], float] | np.ndarray, t: np.ndarray,
                   method: TeffMethod, params: LocalFieldParams,
                   lobe: Literal["+", "-", "abs"] = "abs") -> float: ...

@dataclass
class SurfaceResult:
    name: str; kind: str; polarity: str   # "anode" | "cathode" | "mixed" | "-"
    material: str
    E_max: float                  # V/m at V_peak
    A_eff: float                  # Σ ΔM (E/E_max)^m, in the element measure
    t_eff: float                  # s
    hazard: float                 # H for this surface
    P_fail: float
    share: float                  # % of the total H
    margin: float                 # V_ref/V_peak at P_ref for this surface alone
    flags: list[str]              # envelope / sharp-edge / triple-junction / polarity…
    direct_law: float | None      # direct-law cross-check when geometry ≈ reference type

@dataclass
class BreakdownResult:
    surfaces: list[SurfaceResult]
    P_fail: float                 # total, = 1 − exp(−ΣH)
    shots_to_1pct: float          # ln(1/0.99)/H, assumes independent shots
    V50: float; V_ref: float      # peak voltage for P=50% and P=P_ref
    solid_life: dict[str, float]  # shots, phase 3
    hazard_density: np.ndarray    # log10 per-node density, NaN off-surface
    margin_field: np.ndarray      # per-node local field margin
    provenance: dict              # material layer, calibration records, method

def analyse(sol, waveform, t: np.ndarray, assignments: Mapping[str, Material],
            *, v_peak: float, p_ref: float = 0.5,
            region_id=None, region_names=None,
            min_edge_radius: float | Mapping[str, float] = 1e-3,   # m, §3.6
            sharp_edges: Sequence[np.ndarray] | None = None        # §3.6
            ) -> BreakdownResult: ...
```

**Linearity.** The engine never re-solves. `H` scales as `V_p^m` (for
`F_min = 0`), so `V50 = V_p · (ln 2 / H)^(1/m)` and `V_ref` is closed-form. With
`F_min > 0`, the code does a 1-D root find on `V_p`. Several excitation patterns
(later phases) combine as `E_i(t) = Σ_k V_k(t) e_ik` per element, with `t_eff`
then per element. That costs `O(N_elements · N_t)` on surfaces, which is cheap.

**Margin.** For each surface,
`margin = V_ref(surface alone) / V_peak`. The local margin field at node `i` is
`F_allow(surface) / E_i`, where
`F_allow = F0 · (A_eff/M0)^(−1/m) · (t_eff/t0)^(−γ/m) · (−ln(1−P_ref))^(1/m)`.

### 3.6 Sharp edges: minimum edge radius

This section records Itai's decision of 2026-12-06 (§9, question 3).

A convex conductor (or interface) edge with zero radius has a field
singularity. For a 90° edge, `E ∝ ρ^(−1/3)`, so at `m = 10` the hazard density
`∝ ρ^(−10/3)` cannot be integrated, and the discrete hazard grows without bound
as the mesh is refined. Real hardware always has some radius. The tool
therefore takes a **minimum edge radius `r_min`** as user input and treats
every sharper edge as if it were rounded to `r_min`.

- **Input.** `min_edge_radius` takes a global value plus optional per-surface
  overrides (by conductor part name or region/interface name). **Default:
  1 mm** when the user gives none. The value used is reported per surface in
  the table. When the default was applied rather than user-set, the surface is
  flagged `EDGE_RADIUS_ASSUMED`.
- **Which edges.** The workbench finds them from the CAD, where the geometry is
  exact. These are B-rep edges whose two adjacent faces meet with a tangent
  discontinuity and are convex toward the dielectric, plus fillet faces
  (cylindrical or toroidal) whose radius is below `r_min`. They are sent to the
  solver as polylines in `job.json` (`breakdown.sharp_edges`, per surface).
  Re-entrant (concave) metal edges have a vanishing field and are ignored.
  Without CAD (solver-only scripts), the caller passes polylines or an element
  mask. If neither is given, the solver falls back to detecting
  non-convergence in phase 6.
- **Regularisation.** For surface elements within `c · r_min` of a sharp edge,
  the field raised to `m` is the **surface average of `E` over a patch of
  radius `c · r_min`** around the element, not the point value. The singularity
  is integrable in the average (`∫ρ^(−1/3)` converges), so the regularised
  hazard converges under refinement. It approximates the peak field on an edge
  physically rounded to `r_min`. The constant `c` (order 1) is fixed once, by
  test T15: a sharp 90° edge regularised with `r_min` must reproduce the hazard
  of the same edge modelled with a resolved fillet of radius `r_min`. Elements
  away from sharp edges, and edges whose real radius is at least `r_min`, are
  not touched, so smooth electrodes keep their unbiased field.
- **Resolution guard.** The average needs cells smaller than the patch. If the
  local cell size `h > r_min / 3` near a sharp edge, the surface is flagged
  `EDGE_UNDER_RESOLVED`, and phase 6 offers to refine that body until it is
  resolved.
- **What stays flagged.** If the regularised hazard still fails to converge
  (phase 6), the surface keeps `NONCONVERGENT_EDGE`. That means the edge
  detection missed it, or the field is singular for another reason, for
  example a triple junction.

### 3.7 Data flow

```
FreeCAD geometry
  → voxelise (pec_id + NEW region_id)                [workbench]
  → job.json {mode: electrostatic, breakdown:{…}}    [workbench → runner]
  → Electrostatics.solve at 1 V per excitation pattern [solver]
  → extract_elements(sol, region_id, …)              [solver]
  → waveform_from_spec(spec) → t_eff (weighted|threshold), lobes ±
  → analyse(): h_i, H, P_fail, margins, flags
  → results.npz: breakdown_hazard_density, breakdown_margin (node arrays, sliced
    through _save_static_slices); summary.json["breakdown"] (table, totals,
    provenance); exporter → breakdown_surfaces.csv
  → workbench: table leaf + window, slice colour maps (new quantities
    'hazard', 'margin'), flags in the report             [workbench]
  → agent: api get_breakdown_results(), set_breakdown(...) [agent, phase 5]
```

The job schema extension is optional, so absent means today's behaviour:

```jsonc
"electrostatic": {
  ...,
  "breakdown": {
    "waveform": {"type": "rectangular", ...},   // excitation-spec contract
    "v_peak": 250e3,                              // V; the 1 V solve is scaled
    "drive": "hv_electrode",                      // conductor whose potential is V(t)
    "window": [0, 2e-6],                          // s; required for CW/AC
    "p_ref": 0.5,
    "assign": {"hv_electrode": "water", "region:insulator": "rexolite",
               "region:switch_gas": {"material": "SF6",
                                     "pressure": {"value": 45, "unit": "psi"}}},  // §5.1
    "materials": { "water": { ...resolved library entry, law units... } },
    "teff": {"kind": "weighted"},
    "min_edge_radius": {"*": 1e-3, "hv_electrode": 2e-3},  // m; default 1 mm (§3.6)
    "sharp_edges": {"hv_electrode": [[[x, y, z], ...], ...]},  // CAD polylines, m
    "outputs": {"fields": true, "slices": [...]}
  }
}
```

The workbench always embeds the **resolved** material entries, so a run
directory is self-contained and reproducible regardless of later library edits.

## 4. Calibration (geometry transfer)

### 4.1 Procedure

Inputs are a law `F · t_eff^a · M^b = k` (or Stygar's form), its reference
probability `P_ref`, its reference geometry family `G(θ)`, its reference
waveform shape `w_ref(t)`, its own `t_eff` definition `D_law`, and its fitted
range. The steps:

1. `m = 1/b`, `γ = m·a`. The engine's measure type is area, volume or length,
   as the law states.
2. Pick calibration points `(t_j, M_j)` spanning the law's validity envelope,
   for example a 3 × 3 grid in log space.
3. For each point:
   1. Build `G(θ_j)` so its **nominal** measure equals `M_j` (for example, the
      flat face area of a Bruce/Rogowski plate pair). Martin's 90% rule is never
      evaluated: the reference geometry carries its own nominal area by
      construction.
   2. Time-scale `w_ref` so that its `t_eff` under `D_law` equals `t_j`.
   3. Solve at 1 V and extract elements.
   4. Find the drive `V_j` that puts the law's field `F_law(t_j, M_j) = k ·
      t_j^-a · M_j^-b` where the law measures it. For liquids and solids that is
      the peak local electrode field; for vacuum flashover and the gas delay law
      it is the mean field `V/d`.
   5. Compute `H1_j = Σ (ΔM_i/M0)(V_j e_i)^m (t_eff,user/t0)^γ`, where
      `t_eff,user` is the same `w_ref` evaluated with **the user's chosen**
      `t_eff` method.
   6. Then `F0_j = (H1_j / (−ln(1 − P_ref)))^(1/m)`, in closed form with no
      iteration.
4. Take `F0 = median_j F0_j`. Store the spread `max/min F0_j` as the
   calibration quality. A spread above 5% means the engine does not reproduce
   the law across its range with these `(m, γ)`. Report it, and treat it as a
   warning, not an error.
5. Store `CalibrationRecord`: law id, source citation, `(a, b, k, P_ref)`, the
   reference-geometry id and parameters, the `w_ref` id, `D_law`, the user
   `t_eff` method, the grid cell size, the per-point `F0_j`, the solver git
   revision and the date.

### 4.2 Consistency argument for t_eff

The law's constants were measured with `D_law` (a threshold) on `w_ref`. The
calibration feeds that **same `w_ref`** through the **user's** `D_user`, and the
analysis feeds the design waveform `w_des` through the same `D_user`. Two cases:

- If `w_des` has the shape of `w_ref`, the ratio `t_eff,user / t_eff,law` is the
  same constant in calibration and analysis. It cancels inside `F0`, so the
  prediction is **identical for any choice of `D_user`**. Test T6 checks this.
- If `w_des` differs from `w_ref`, the definitions disagree only through the
  shape difference. The weighted definition `∫|v|^(m/γ)dt` is the one that
  follows from integrating a local hazard rate `∝ E(t)^(m/γ)`, which is why it
  is the default. The threshold definitions stay available to reproduce
  published numbers exactly.

So the constants are never "in the wrong `t_eff`": each `F0` carries the
`D_user` it was calibrated with in its record. If the user switches `D_user`,
the default library entries are recalibrated automatically, which is cheap
because the reference solves are cached per geometry and cell size.

### 4.3 Reference geometries and waveforms per law

The waveforms below are **ASSUMPTIONS**. Itai accepted them on 2026-12-06
(§9); each record still carries them, so they can be replaced if better data
turns up.

| Law | Reference geometry `G` (solver `reference.py`) | `F` measured as | Reference waveform `w_ref` (**ASSUMED**) | `D_law` | `P_ref` |
|---|---|---|---|---|---|
| Martin liquids (water, oil) | Bruce/Rogowski-profile plane gap, gap ≪ flat diameter, axisymmetric in 3D. Sphere–plane as secondary. | peak local field on the anode (k+) / cathode (k−) | `1−cos` resonant charge to peak, then fast crowbar (pulse-charged line) — **ASSUMED** | time above 63% of peak | 0.5 **ASSUMED** |
| Stygar 2006 water | Large-area coax or plane–plane (water transmission line), `A` within the paper's range | peak field on the electrode, **no area term** (`b = 0`, so `m` is not set by the law: needs `m` from Martin, **flag**) | `1−cos` charge (Z-machine water lines) — **ASSUMED**, read from the paper | time above 63% | as stated in the paper (**UNVERIFIED**) |
| Martin solids | Embedded-electrode or plane-plane solid slab, uniform field volume `V` | peak field in the volume | `1−cos` charge — **ASSUMED** | 63% | 0.5 **ASSUMED** |
| Martin vacuum flashover (45°) | Flat electrodes, gap `d`, a **+45° insulator** cone or frustum between them (positive angle: the insulator widens toward the anode) | `V/d` normal to the electrodes | `1−cos` / ramp to peak — **ASSUMED** | time above 89% | 0.5 **ASSUMED** |
| Stygar 2004/5 flashover | Same 45° frustum; measure = **circumference** `C` (length elements) | peak `V/d` | as in the paper (**UNVERIFIED**) | weighted, `∫(E/E_p)^β dt` (equivalent to `γ = 1`, `m = β`) | the law is already probabilistic |
| T.H. Martin gas delay | Uniform-field plane gap (Rogowski), pressure and density `ρ` | mean field `V/d` | step / fast ramp — **ASSUMED** | n/a (delay law, §4.5) | delay is a median: **ASSUMED** |

Calibration is the only route by which the mean-field laws (vacuum `V/d`, gas
`E` mean) touch a design. They are **never** evaluated on an arbitrary
geometry. When a design surface is "close to the reference type", the direct
law value is shown beside the engine's result as a cross-check. "Close" means
`E_max/E_mean ≤ 1.2` (**proposed**) and, for vacuum, an insulator angle within
±10° of 45°, where both are measurable.

### 4.4 Effective-time definitions (first class)

- `weighted` (**default**): `t_eff = ∫ |v(t)|^(m/γ) dt` per polarity lobe.
  Liquids: `m/γ = 3`. Martin vacuum: `m/γ = 6`. Stygar 2004: exponent `β`, with
  `γ = 1`.
- `threshold`: time with `|v| ≥ fraction`, with `0.63` (liquids, solids) and
  `0.89` (vacuum flashover) as named presets for reproducing published numbers.
- Both use `waveform_from_spec`, evaluated on a time grid fine enough to
  resolve the rise. The default is 2000 samples over the window, or the
  `rectangular` breakpoints, adaptively refined until `t_eff` changes by less
  than 0.1%.

### 4.5 Gas: delay law and streamer criterion

- **Delay law** (phase 7a): `ρτ = 97800 (E/ρ)^−3.44`, with ρ in g/cm³, E in
  kV/cm, τ in s (the units pass a sanity check: SF₆ at 1 atm and 89 kV/cm gives
  τ ≈ 77 ns, air at 30 kV/cm about 60 ns, but they are **UNVERIFIED** against
  T.H. Martin 1989). It is calibrated through the uniform-gap reference to a
  local-field "delay hazard". The deterministic output is the predicted
  breakdown delay against the applied pulse duration, as a margin
  `τ_bd / t_window`. The mean-field direct value appears only as the
  cross-check.
- **Streamer criterion** (phase 7b):
  `K = ∫(α − η)[E(ℓ)/p] dℓ ≥ K_crit` along field lines, with `K_crit ≈ 18–20`
  (Meek/Raether; **UNVERIFIED** for the specific gas). Field lines are traced
  from cathode surface elements, reusing the exporter's field-line tracer if it
  can be shared solver-side, or a new RK tracer on `E`. The
  integral is taken over the region where `α > η`. The predicted path is drawn
  as a polyline. This needs `α(E/p)` and `η(E/p)` tables per gas in the library
  (SF₆ has a standard linearised form:
  `(α−η)/p ≈ 27.7·(E/p − 89.0)` in kV/(cm·bar), **UNVERIFIED** source to cite).
- **Air** (added at Itai's request, 2026-12-06). Air is a named gas in the
  default library. Like every gas entry, it carries a **pressure** property
  (§5.1), and its density comes from that pressure and the temperature (ideal
  gas). All three gas routes are available for it:
  1. the T.H. Martin delay law, driven by air density
  2. the static uniform-field law `V_b = 24.22 (δd) + 6.08 √(δd)` kV
     (Kuffel et al.), used the same way as every other law: as a
     **calibration source** through the uniform-gap reference. In phase 7b it
     also calibrates `K_crit` for air: choose `K_crit` so that the streamer
     integral on the Rogowski reference gap reproduces this curve across the
     envelope, the same geometry-transfer argument as §4.1
  3. the streamer integral with tabulated `α(E/N)`, `η(E/N)` for dry air.
     Using `E/N` (not `E/p`) makes the pressure scaling explicit at elevated
     pressure.

  A pressure outside the fitted range is flagged. The constants are in §5.4
  and are all **UNVERIFIED** until transcribed.
- **Gas pressure drives every gas law.** Density `ρ` (delay law), relative
  density `δ` (uniform-field law), and number density `N` (streamer `E/N`)
  are all derived from the material's pressure and temperature at library
  load time. Changing the pressure of a gas changes its breakdown strength
  with no other edit.

### 4.6 Validity envelope and model-limit flags

Every law and material entry stores fitted ranges: `t_eff`, measure (area,
volume or length), `E_max/E_mean`, pressure or density, gap. The engine computes
each surface's own values and flags:

| Flag | Condition |
|---|---|
| `OUT_OF_ENVELOPE:<axis>` | the surface's `t_eff`, `A_eff`, FEF, gas pressure (after any per-assignment override) or gap is outside the stored range, with the factor by which it is out |
| `NONCONVERGENT_EDGE` | phase 6: the hazard does not converge under refinement **after** the minimum-radius regularisation of §3.6. Without that regularisation it would be expected at every sharp convex edge: for a 90° edge, `E ∝ r^−1/3`, so the hazard density `∝ r^−10/3` is **not integrable** in 2D (`∫ r^(1−10/3) dr` diverges). With it, the flag means an edge the detection missed, or a singularity of another kind |
| `EDGE_RADIUS_ASSUMED` | sharp edges on this surface were regularised with the **default** `r_min = 1 mm`, not a user value |
| `EDGE_UNDER_RESOLVED` | cell size `h > r_min/3` near a regularised sharp edge (§3.6) |
| `TRIPLE_JUNCTION` | a conductor–solid–(vacuum/gas/liquid) line exists. The junction field and enhancement are reported, plus whether it is a cathode or anode junction. Cathode triple junctions in vacuum get the strongest warning |
| `DIVERGENT_FIELD_POLARITY` | `E_max/E_mean` is above the envelope and the surface is the cathode in a liquid or gas, where polarity behaviour differs from the calibration data |
| `UNVERIFIED_CONSTANT` | the material uses any constant without a verified source |
| `CHARGE_FIELD_MISMATCH` | `E_n` and `E_σ` (§3.3) differ by more than 5% (**proposed**) |
| `STYGAR_NO_AREA_TERM` | the Stygar 2006 law was used: `m` was not set by the law |

## 5. Material library

### 5.1 Schema

The library is JSON stored in the **law's own units**, which keeps entries
readable and easy to check against papers. Each value carries an explicit unit
string, and `library.load()` is the **single conversion boundary** to SI.

```jsonc
{
  "schema": "wavesim.breakdown/1",
  "materials": {
    "water": {
      "phase": "liquid",                         // gas | liquid | solid | vacuum
      "mode": "surface",                         // surface | volume | line
      "definition": "law",                       // direct | law | fit
      "local_field": {                           // filled by calibration if definition != direct
        "m": 10, "gamma": 3.333, "F0": {"value": null, "unit": "MV/cm"},
        "M0": {"value": 1, "unit": "cm2"}, "t0": {"value": 1, "unit": "us"},
        "F_min": {"value": 0, "unit": "MV/cm"},
        "polarity": {"handling": "split", "F0_cathode": null}
      },
      "law": {                                   // definition == "law"
        "id": "martin_liquid", "form": "F*t^a*A^b=k",
        "a": 0.3333, "b": 0.1,
        "k_anode": {"value": 0.3, "unit": "MV/cm*us^(1/3)*cm2^(1/10)"},
        "k_cathode": {"value": 0.6, "unit": "...", "verified": false},
        "F_definition": "peak_local", "teff_definition": {"kind": "threshold", "fraction": 0.63},
        "p_ref": 0.5, "reference_geometry": "bruce_plane", "reference_waveform": "one_minus_cos_charge"
      },
      "calibration": null,                       // CalibrationRecord once computed
      "envelope": {"t_eff": [0.01, 10, "us"], "area": [0.1, 1e4, "cm2"],
                   "fef": [1.0, 2.0], "gap": null, "pressure": null},
      "gas": null,                               // required when phase == "gas", see below
      "interfaces": {},                          // {"vacuum": {...flashover law...}, "SF6": {...}}
      "source": "J.C. Martin on Pulsed Power (1996), water breakdown notes",
      "verified": {"k_anode": true, "k_cathode": false}
    },
    "air": {
      "phase": "gas",
      "mode": "surface",
      "definition": "law",
      "gas": {
        "pressure": {"value": 1.01325, "unit": "bar"},   // ABSOLUTE; "bar" or "psi"
        "temperature": {"value": 20, "unit": "degC"},
        "molar_mass": {"value": 28.96, "unit": "g/mol"},
        "alpha_eta": {"table": "dry_air", "x": "E/N"}     // phase 7b
      },
      "envelope": {"pressure": [1, 10, "bar"], ...},
      "law": {"id": "th_martin_delay", ...},
      "source": "...", "verified": {"...": false}
    }
  }
}
```

**Gas pressure.** Every material with `phase: "gas"` (air, SF₆, N₂, user gases)
has a **required `gas.pressure`** property:

- **Units**: `bar` or `psi`, chosen by the user and stored as entered, so the
  panel shows it back in the unit it was typed in. `library.load()` converts to
  Pa at the single unit boundary (1 bar = 10⁵ Pa, 1 psi = 6894.757 Pa).
- **Absolute pressure.** Gauge values are accepted as `barg` or `psig`; one
  standard atmosphere (1.01325 bar, 14.696 psi) is added on load, and the
  stored value keeps its unit, so it is never silently reinterpreted.
- **Temperature** defaults to 20 °C when omitted. From pressure and
  temperature the loader derives `ρ`, `δ = ρ/ρ(20 °C, 1.01325 bar)` and `N`,
  which every gas law uses (§4.5).
- **Per-assignment override.** A design often has the same gas at different
  pressures, for example two switches. An assignment can therefore override
  the pressure without copying the material:
  `"assign": {"switch_gap": {"material": "SF6", "pressure": {"value": 3, "unit": "bar"}}}`.
  The override is validated like the material's own value and recorded in the
  result's provenance.
- **Envelope**: `envelope.pressure` is in the same units and is checked
  against the effective (possibly overridden) pressure, which raises
  `OUT_OF_ENVELOPE:pressure`.

Validation (in `library.py`):

- required fields per `definition` and `phase`
- units parse and are dimensionally right for each slot
- `m > 0`, `γ ≥ 0`, `0 ≤ F_min < F0`, `p_ref ∈ (0, 1)`
- envelope ranges are ordered
- a `law` entry and its `local_field` agree: `m = 1/b`, `γ = m·a` within 1e-6,
  with the mismatch named in the error
- `split` polarity requires both constants
- `phase: "gas"` requires `gas.pressure` with a unit of `bar`, `psi`, `barg` or
  `psig`, and an absolute value above 0; any other phase must not carry a `gas`
  block
- interface entries name an existing phase pair
- every numeric constant has `source` or `verified: false`

### 5.2 Layers and precedence

`project > user > default`, merged **by material name** (whole-entry override,
not field-wise, so an override can never silently combine half of two sources).
The layers:

1. **default**: `solver/wavesim_solver/data/breakdown_materials.json`, shipped
   and read-only
2. **user**: `<FreeCAD user app-data>/wavesim_breakdown_materials.json`, next to
   `wavesim_settings.json`
3. **project**: stored in the FreeCAD document, as a `BreakdownLibrary` object
   holding JSON. It can be exported to and imported from
   `<project>/wavesim_breakdown_materials.json`, so the agent's project layout
   can carry it.

The workbench resolves the merged entry for each assigned material and embeds it
in `job.json`. The solver validates again on load, which makes it the
authority. The panel shows which layer each entry came from and marks overrides.

### 5.3 Three ways to define a user material (phased)

- **a. Direct** (phase 2): the user types `m`, `γ`, `F0`, conventions,
  polarity constants and an optional `F_min`. No calibration.
- **b. From an empirical law** (phase 3 for liquids and solids, phase 4 for
  vacuum, phase 7 for gas): the user enters `(a, b, k, P_ref)`, picks a
  reference geometry and waveform from the shipped set, and the tool calibrates
  as in §4. In the GUI this runs as a runner job,
  `{"mode": "breakdown_calibrate"}`.
- **c. Fitted from shot data** (phase 8): a CSV of shots with peak voltage (or
  field), waveform id, and `broke` (0/1). Survived shots are right-censored.
  Each shot's `H_s(m, F0)` comes from the design's 1 V solve and the shot's
  `t_eff`, and the log-likelihood is
  `Σ_broke ln(1 − e^−H_s) − Σ_survived H_s`, maximised over `(m, F0)` (and
  optionally `γ` if several waveforms exist). Confidence intervals come from the
  profile likelihood, with a likelihood-ratio interval at 90%. The job mode is
  `{"mode": "breakdown_fit"}`. Outputs: fitted parameters, CI, a QQ/Weibull
  plot of the data, and a warning if fewer than 2 failures or fewer than 2
  survivors make `m` unidentifiable.

### 5.4 Constants (defaults and their status)

| Material / law | Constant | Value | Units | Source | Status |
|---|---|---|---|---|---|
| Water, J.C. Martin | form | `F t_eff^(1/3) A^(1/10) = k` | MV/cm, μs, cm² | *J.C. Martin on Pulsed Power* (Martin, Guenther, Kristiansen, eds., Plenum 1996) | form verified (standard) |
| Water | `k+` (anode) | 0.3 | as above | same | consistent with the brief's examples (1 cm², 1 μs → 0.30 MV/cm; 100 ns → 0.646 MV/cm); recheck page |
| Water | `k−` (cathode) | ≈ 0.6 ("≈ 2× anode") | as above | same (to locate) | **UNVERIFIED** |
| Water | `t_eff` def | time above 63% of peak | — | same | verify page |
| Water, Stygar 2006 | `E_p τ_eff^0.330 = 0.135` | 0.135 ± 0.009, exponent 0.330 ± 0.026 | MV/cm, μs | W.A. Stygar et al., *PRST-AB* **9**, 070401 (2006) | form from brief; area range, probability level and polarity **UNVERIFIED** |
| Transformer oil, J.C. Martin | `k` (≈ polarity-independent) | ≈ 0.5 | MV/cm, μs, cm² | Martin 1996 | **UNVERIFIED** (value and area exponent) |
| Solids, J.C. Martin | form | `E V^(1/10) = k_s` | MV/cm, cm³ | Martin 1996 | form from brief; per-material `k_s` **UNVERIFIED**, not shipped until transcribed |
| Polypropylene life | `N ∝ F^−n` | `n ≈ 9–10` | — | brief; source to identify (capacitor-film life data) | **UNVERIFIED** |
| Vacuum flashover, J.C. Martin (+45°) | `E = 175 t_eff^−1/6 A^−1/10` | 175 | kV/cm, μs, cm²; F = V/d | Martin 1996 | form from brief; `t_eff` at 89% verify page |
| Vacuum, Stygar | `P = 1 − exp(−E_p^β t_eff C / k^β)`, `t_eff = ∫(E/E_p)^β dt` | β, k | kV/cm, μs, cm | brief says "Stygar et al. 2004". Likely W.A. Stygar et al., *PRST-AB* **8**, 050401 (2005), "Improved design of a high-voltage vacuum-insulator interface" | citation, β and k **UNVERIFIED** |
| Gas delay, T.H. Martin | `ρτ = 97800 (E/ρ)^−3.44` | 97800, 3.44 | g/cm³, kV/cm, s | T.H. Martin, "An empirical formula for gas switch breakdown delay", Proc. 7th IEEE Pulsed Power Conf. (1989) | constants from brief; units sanity-checked only: **UNVERIFIED** |
| Streamer | `K_crit` | 18–20 | — | Raether/Meek criterion (textbook: Kuffel, Zaengl & Kuffel) | standard; per-gas value **UNVERIFIED** |
| SF₆ | `(α−η)/p = 27.7 (E/p − 89.0)` | 27.7, 89.0 | 1/(cm·bar), kV/(cm·bar) | standard linearisation (cite Kuffel et al. or the original) | **UNVERIFIED** |
| Air (and every gas) | density from `gas.pressure` | `ρ = p·M/(R·T)`, `M = 28.96 g/mol` for air | bar or psi (absolute), K → g/cm³ | ideal gas | standard. Real-gas correction is negligible below ~20 bar (**UNVERIFIED**) |
| Air, uniform field (static) | `V_b = 24.22 (δd) + 6.08 √(δd)` | 24.22, 6.08 | kV, cm, δ = relative density (1 at 20 °C, 1.013 bar) | Kuffel, Zaengl & Kuffel, *High Voltage Engineering Fundamentals* (Schumann-type fit) | constants **UNVERIFIED** (transcribe and check page). Stated range is roughly atmospheric `δd`, so higher pressures are an `OUT_OF_ENVELOPE` extrapolation until a high-pressure air data set is added |
| Air, pulsed delay | T.H. Martin delay law with air density | as above | as above | T.H. Martin 1989 (air is among the fitted gases: **UNVERIFIED**) | **UNVERIFIED** |
| Air, streamer | `α(E/N)`, `η(E/N)` tables | tabulated | 1/m vs Td | to transcribe from a published swarm data set (e.g. LXCat/BOLSIG+ for dry air, or Kuffel et al.'s tables), with the citation stored in the entry | **UNVERIFIED** until transcribed |
| Air | default pressure; pressure envelope | 1.01325 bar default; 1–~10 bar envelope proposed | bar or psi | above a few bar, large-gap breakdown departs from Paschen similarity (electrode surface and area effects) | **UNVERIFIED** |

Every default constant needs a source, or is marked UNVERIFIED. Unverified
constants **ship**, with `verified: false`, and every result that uses one
carries a visible `UNVERIFIED_CONSTANT` flag (decision, §9).

## 6. Phased implementation (small, independently testable PRs)

Every phase lands solver-first, then runner/schema, then workbench and agent
where relevant. Each lists 1–3 **checkpoint figures**. These are for Itai's
inspection only (rules in §8).

### Phase 1: engine, surface extraction, A_eff, analytic V(t), per-surface table (solver only)

- PR 1a (refactor, no behaviour change): move `runner._build_waveform` →
  `wavesim_solver.sources.waveform_from_spec`, and make the runner call it. Add
  `tools/check_waveforms.py` (parity with `excitation.evaluate` on every type).
  Existing FDTD tests must stay bit-identical.
- PR 1b: `breakdown/surfaces.py` (conductor elements only), `breakdown/engine.py`
  (weighted and threshold `t_eff`, lobes, H, P_fail, A_eff, V50, margins, table)
  with direct-form `LocalFieldParams`. No library yet: parameters are passed in.
- Tests: T1–T5 and T7 (§7).
- Checkpoints: (1) a rod–plane `y` mid-plane: |E| and log₁₀ hazard density
  (m = 10) side by side, with the per-surface table printed under the figure;
  (2) `v(t)` and `|v|^(m/γ)` for the five waveform types, with the computed
  `t_eff` annotated.

### Phase 2: material library and user materials, direct form

- `breakdown/library.py`, the `data/breakdown_materials.json` skeleton, unit
  conversion, validation, layer merge (pure functions, files passed in).
- Runner: the `electrostatic.breakdown` job block, results arrays, summary
  section. Exporter: `breakdown_surfaces.csv`.
- `region_id`/`region_names` in the job contract (solver side reads it and
  ignores it when absent).
- Checkpoints: (1) the per-surface table from an end-to-end `runner.py` job on
  the rod–plane, rendered as a matplotlib table; (2) a bar chart of hazard share
  by surface for a two-material case (e.g. a water gap with a solid insulator
  volume).

### Phase 3: calibration from empirical laws, liquids and solids

- `breakdown/reference.py` (Bruce/Rogowski plane gap, sphere–plane, solid slab),
  `breakdown/calibration.py`, the `breakdown_calibrate` runner mode, provenance
  records, volume elements, the solid shot-life estimate (Miner-sum over shots,
  `N_life = N_ref (F/F_ref)^−n`).
- Checkpoints: (1) computed vs. published water breakdown curve, `F` against
  `t_eff` on log–log for A = 1, 100, 10⁴ cm², published lines dashed and
  calibrated-engine points as markers; (2) the calibration spread `F0_j` across
  the envelope grid as a heat map; (3) the Bruce-profile reference field along
  the electrode surface, showing the edge contribution to `A_eff`.

### Phase 4: vacuum flashover and the triple-junction check

- Interface elements, line (circumference) elements, the 45° frustum reference,
  Martin 175-law calibration, the Stygar circumference law, the triple-junction
  detector and report.
- Checkpoints: (1) the 45° insulator reference: |E| slice with the triple
  junctions marked; (2) flashover field against `t_eff` (published Martin line
  vs. calibrated engine); (3) P_fail vs. `E_p` for the Stygar form at two
  circumferences.

### Phase 5: GUI colour maps, material panel and agent exposure

- Workbench: `wavesim_workbench/breakdown.py` (`BreakdownAnalysis` document
  object: waveform via `excitation.PARAMS` widgets, drive conductor, `v_peak`,
  window, assignments with an optional per-assignment gas pressure, `t_eff`
  method), `breakdown_library.py` (task panel: list with layer badges,
  add/edit/override/validate, import/export project JSON; gas materials show a
  **Pressure** field with a bar/psi unit selector and an absolute/gauge choice),
  voxeliser `region_id` output, new slice quantities `hazard` and `margin`, a
  per-surface table result leaf and window, flags shown in the run report.
- New waveform shapes `one_minus_cos` and `double_exp` in `excitation.py` and
  `waveform_from_spec`, so the FDTD gains them too, covered by
  `check_waveforms.py`.
- API: `set_breakdown(sim, ...)`, `get_breakdown_results(sim)`,
  `list_breakdown_materials()`, `set_breakdown_material(...)`. This bumps
  `API_VERSION` and the agent's `EXPECTED_API_VERSION`, re-dumps the API catalog
  and regenerates `docs/agent/TOOLS.md`. Manual chapter: a new section in
  `docs/manual/09-electrostatic.md`.
- Workbench API tests (`tests/run_api_tests.py`) gain a breakdown round trip.
- Checkpoints: (1) a screenshot-equivalent matplotlib reproduction of the
  `hazard` slice from `results.npz` (not a FreeCAD screenshot, unless that is
  trivial); (2) the table window contents dumped as a figure table.

### Phase 6: convergence check and sharp-edge minimum radius

- Solver: `engine.convergence(results_by_h)` gives the observed order, a
  Richardson estimate, and the converged / non-convergent classification
  (`NONCONVERGENT_EDGE` when E_max or H grows with refinement at order ≤ 0, or
  when it does not settle within 3 levels).
- Solver: the sharp-edge regularisation of §3.6 (patch-averaged field within
  `c·r_min` of a sharp edge, plus the `EDGE_RADIUS_ASSUMED` and
  `EDGE_UNDER_RESOLVED` flags), with `c` fixed by T15.
- Workbench: sharp-edge detection from the B-rep (non-tangent convex edges,
  fillets below `r_min`) is written to `breakdown.sharp_edges`. A **Minimum edge
  radius** field (default 1 mm), with per-body overrides, is added to the
  breakdown panel.
- Workbench: a "Check convergence" action refines the bodies holding the top-N
  hazard surfaces (default N = 3) through `refine.set_body_cell_counts` at ×1,
  ×1.5 and ×2 (or ×1, ×2, ×4 in a quasi-2D cut), re-runs, and reports. It also
  refines bodies flagged `EDGE_UNDER_RESOLVED` until `h ≤ r_min/3`.
- Checkpoints: (1) P_fail vs. cell size (log–log) for a smooth sphere–plane
  (converges), a sharp-edged plate unregularised (diverges), and the same plate
  with `r_min = 1 mm` (converges); (2) `E_n` vs. `E_σ` along the rod surface
  at two resolutions.

### Phase 7: gas delay law, then the streamer integral and paths (SF₆ and air)

- 7a: the T.H. Martin delay law through calibration, gas density derived from
  each gas's pressure and temperature, delay margin. Ships with **air** and
  SF₆ entries, each with a pressure property (bar or psi), and calibrates air's
  static
  uniform-field law (§4.5).
- 7b: field-line tracing, `α/η` tables (dry air, SF₆), the K integral, `K_crit`
  calibrated for air against the uniform-gap law, the predicted path polyline
  as a curve result.
- Checkpoints: (1) delay vs. E/ρ (published line vs. calibrated engine) for air
  and SF₆; (2) air on the uniform reference gap: breakdown voltage
  vs. `δd` at 1, 3 and 6 bar, published curve vs. streamer-integral engine;
  (3) a rod–plane in air at elevated pressure: field lines coloured by the running K,
  with the predicted path in bold.

### Phase 8: fitting user materials from shot data

- `breakdown/fitting.py`, the `breakdown_fit` runner mode, a panel import of a
  shot CSV, the fit report with confidence intervals.
- Checkpoints: (1) a Weibull plot of synthetic shots with the fitted line and
  CI band; (2) the profile likelihood in `m`.

### Phase 9: SPICE and FDTD-probe waveforms

- `waveform_from_spec` gains `{"type": "samples", "t": [...], "v": [...]}`
  (linear interpolation), and the runner accepts a path to a previous run's
  voltage monitor (`VoltageMonitor`) or a SPICE coupler node trace
  (`spice.SpiceCoupler`) to build it. User-supplied arrays use the same type.
  The same spec drives the FDTD, as in phase 5.
- Checkpoint: (1) the probe-derived V(t) overlaid with its analytic fit and the
  resulting `t_eff`.

## 7. Test plan

Solver tests go in `solver/tests/test_breakdown_*.py`, in the style of
`test_electrostatics.py`: ordered by information content, exact closed-form
cases first, then invariants, then guard rails. Discretisation checks use
`method='direct'`.

| # | Test | Expectation |
|---|---|---|
| T1 | Uniform-field parallel plates (`_plates` helper) | every surface element has the same E; `A_eff == A` to round-off; `ΔA` sums to the plate face area exactly |
| T2 | Linearity | a solve at V and at 1 V scaled by V give identical `e_i`, H, P_fail (direct method, round-off) |
| T3 | Flat-top pulse | `t_eff = τ` for weighted with any exponent (2, 3, 6, β) and for threshold at any fraction; trapezoid rise/fall behave as analytic integrals |
| T4 | Weibull area scaling | the breakdown field at fixed P satisfies `F ∝ A^(−1/m)` across plate areas, holding under refinement (2 resolutions) |
| T5 | Polarity | swapping electrode potentials swaps anode and cathode hazards exactly; a bipolar sine splits into the two lobes; a floating plate shows both signs |
| T6 | Calibration round trip | at each envelope point, re-solving the reference geometry reproduces the published law within 2% (proposed tolerance), and P = 50% at the law point. Switching `D_user` gives an identical design prediction when `w_des` has the shape of `w_ref` (§4.2) |
| T7 | Published examples (in the law's own `t_eff` def) | water anode 1 cm², 1 μs → 0.300 MV/cm (300 kV/cm); 100 ns → 0.646 MV/cm (646 kV/cm) |
| T8 | Regression geometries | coax (analytic surface field `V/(r ln(b/a))` and closed-form `A_eff = 2πaL` on the inner conductor for m → any, with the outer contribution `(a/b)^(m−1)`), rod–plane, sphere–plane (field at the sphere tip against the image-series value) |
| T9 | Cut-cell vs staircase | on the conformal coax (`tests/conformal_shapes.py`), the cut-cell E_max error is smaller than staircase and converges faster than first order |
| T10 | Projected area | a tilted staircased plate gives total area within 3% of analytic at 20 cells across |
| T11 | Library | unit conversion round trip; precedence; validation errors name the field; law/local-field mismatch is refused |
| T12 | Fitting (phase 8) | synthetic shots from known `(m, F0)` recover them inside the 90% CI in ≥ 85% of 200 seeded trials |
| T13 | Boundaries | `test_boundaries.py` unchanged and passing; `tools/check_waveforms.py` passes |
| T14 | Runner / exporter | an end-to-end job directory with a `breakdown` block produces the documented `results.npz` keys, `summary.json` section and CSV. A job without the block is byte-identical in its outputs to today's |
| T15 | Minimum edge radius | (a) a sharp 90° plate edge regularised with `r_min` gives a hazard that converges under refinement (3 levels, change < 5%), where the unregularised one diverges; (b) it matches the same edge modelled with a resolved fillet of radius `r_min` within 15% in H, which fixes `c`; (c) smooth surfaces and edges with radius ≥ `r_min` are bit-identical with and without regularisation; (d) the default is 1 mm and sets `EDGE_RADIUS_ASSUMED` |
| T16 | Air and gas pressure | ideal-gas density round trip (1.204 kg/m³ at 20 °C and 1.01325 bar); 1 bar = 14.5038 psi gives identical results; `barg`/`psig` add one atmosphere; a per-assignment pressure override changes only that assignment; a gas without `pressure` is refused; the calibrated engine on the uniform reference gap reproduces `V_b = 24.22 δd + 6.08 √(δd)` within 3% across its envelope (1 cm at δ = 1 gives ≈ 30.3 kV); pressures above the envelope raise `OUT_OF_ENVELOPE:pressure` |

Workbench: `tests/run_api_tests.py` gets a breakdown section (phase 5). Agent:
the catalog/tool tests after the API bump.

## 8. Working rules for every phase

- **Never commit images, figures, PNGs or scratch scripts**, nor anything made
  only so Itai can inspect progress.
- Checkpoint figures: plain matplotlib, reuse `viz.py`
  (`plot_electrostatic_slice`) where it fits, small 2-D cross-sections, no
  styling polish. Generate them with a short throwaway script and time-box them
  to a small fraction of the phase's effort. If a figure is hard to make, skip
  it, write down why in the phase's PR description, and continue.
- Write scratch scripts and figures **outside the repository** (for example the
  agent session folder), or in a folder excluded through `.git/info/exclude`.
  **Never** change a committed `.gitignore` for this. Run scratch scripts with
  `python -B` (or `PYTHONDONTWRITEBYTECODE=1`) so they leave no `__pycache__`
  in the repository.
- Show figures to Itai directly in the conversation when the environment
  allows; otherwise give the absolute path.
- Before **every** commit, run `git status` and confirm that no PNG, image or
  scratch script is staged.
- Follow CONTRIBUTING: solver first, then runner/schema, then workbench, then
  agent. Keep job and result formats backward compatible. Run each component's
  tests in its own environment.

## 9. Decisions (Itai, 2026-12-06) and remaining risks

The open questions from the first version of this plan were resolved as
follows. Questions 3 and 6 were answered explicitly; the others accepted the
proposed option.

1. **Field sample point at conductor surfaces.** Use the outward Yee-edge
   field (§3.3), cross-checked against the Gauss-charge field. The one-cell
   Richardson extrapolation to the true surface is **reported only**, not
   used for the hazard.
2. **Polarity where the surface charge is near zero** (including floating
   conductors). Elements below the small-`|σ|` threshold count as **anode**,
   the conservative choice for water (§3.3).
3. **Sharp edges.** The user sets a **minimum edge radius**, globally and per
   surface. When none is given, the **default is 1 mm**, and the surface is
   flagged `EDGE_RADIUS_ASSUMED`. Mechanism and tests: §3.6, phase 6, T15.
4. **Reference waveforms.** The assumed ones are accepted: `1−cos` charge for
   the Martin liquid, solid and vacuum laws, and a step or fast ramp for the
   gas delay law. They stay recorded in every calibration record.
5. **Reference probability** for the Martin laws: `P_ref = 0.5`.
6. **Materials and laws.** The phase order stays as planned, and **air** is
   added as a named gas: delay law, static uniform-field law, and streamer
   integral with dry-air `α/η` (§4.5, §5.4, phase 7, T16). Every gas material
   (air, SF₆, user gases) has a required **pressure** property in **bar or
   psi** (absolute, with gauge accepted), which can be overridden per
   assignment; density and `E/N` are derived from it (§5.1).
7. **UNVERIFIED constants ship**, with `verified: false` and a visible
   `UNVERIFIED_CONSTANT` flag on every result that uses them.
8. **Stygar 2006 has no area term.** Take `m = 10` from the Martin water law
   and keep the `STYGAR_NO_AREA_TERM` flag.
9. **Package layout**: a `wavesim_solver/breakdown/` subpackage.
10. **Agent exposure**: both breakdown setup and results, as MCP tools
    (phase 5).

Remaining risks:

- **The `c · r_min` regularisation constant** is set by one reference case (a
  90° edge vs. a resolved fillet, T15). Other edge angles may need their own
  `c`. T15 should be repeated at 60° and 120° before relying on it.
- **Air constants**, including the swarm-data tables and the
  uniform-field law's range at elevated pressure, are all UNVERIFIED and
  outside the classic near-atmospheric fit. Expect `OUT_OF_ENVELOPE` flags at
  high pressure until a high-pressure air breakdown data set is added.
- **Sharp-edge detection** depends on the B-rep. Imported meshes (STL) have no
  edges to classify, so they rely on phase-6 non-convergence detection alone.