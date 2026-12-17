---
name: wavesim-physics-guide
description: 'Physics rules of thumb for Wavesim FDTD, electrostatic and magnetostatic simulations (FreeCAD Wavesim workbench + MCP tools), each cited to the Wavesim manual (v0.1; v0.3 for magnetostatics) or the Wavesim docs/source. Covers cells per wavelength, graded mesh, refine_body, CFL time step, PML depth and clearance, background spacing, PEC vs PML faces, symmetry, Gaussian / sinusoid / Gaussian+sine waveforms vs bandwidth, max_time and energy decay, conformal PEC, subpixel smoothing, lossy sigma limit, numba/numpy backend (no CUDA), waveguide (TEM) vs lumped ports and their SPICE drive, port matrix Z/Y and S-parameters (Z0), probes, snapshots, energy/dissipation/voltage/current monitors, electrostatic capacitance (ground/symmetry, potentials, floating), magnetostatic inductance and resistance (flux wall/symmetry, Set Current loops, DC Current Ports, carries_current). Use when proposing or justifying mesh/cell size, PML, domain padding, boundaries, waveform, run length, ports, S-parameters, monitors, materials, electrostatic or magnetostatic setup, or diagnosing failed/unphysical runs.'
user-invocable: true
---

# Wavesim physics guide

Rules of thumb for setting up and checking Wavesim simulations driven through
the `wavesim` MCP tools. Every rule is taken from one of these sources only:

| Key | Source |
|---|---|
| **Manual** | [Wavesim Workbench manual v0.1](https://github.com/itaischles/Wavesim/blob/47724cdf888c86cdf781ad079980c7008a12b153/manual/wavesim-manual-v0.1.pdf). `p.` = the page number printed in the manual footer (PDF page = printed page + 3). |
| **Manual v0.3** | [Wavesim manual v0.3](https://github.com/itaischles/Wavesim/blob/e5c6f2e77727e95266441de74c36cce466fff87c/docs/manual/wavesim-manual-v0.3.pdf), cited for magnetostatics only. `p.` = the printed page number. |
| **README** | `../solver/README.md` (solver README in the Wavesim repository) |
| **SETUP** | `../docs/solver/HOW_TO_SET_UP.md` |
| **src** | Wavesim solver source, read-only, cited by file (used only where the docs are silent) |
| **TOOLS** / **PARAMS_FORMAT** / **MISSING_TOOLS** | `../docs/agent/TOOLS.md` / `../docs/agent/PARAMS_FORMAT.md` / `../docs/agent/MISSING_TOOLS.md` (tool names, parameters, known gaps) |

## How to use these rules

1. **Propose, never impose.** Present every number below as a *proposal* with a
   one-line rationale and its citation, e.g. *"Proposal: 20 cells/λ at
   f_max = 8 GHz (default; phase error a few tenths of a percent — Manual §8.1,
   p. 31). OK?"* The user decides; record decisions in SPECS/PARAMS.
2. **Cite every rule** you rely on, in the form used in this file.
3. **If a topic is marked "Not covered by the sources"**, say so and treat any
   suggestion as the user's call or an explicit, labelled assumption. Do not
   invent thresholds.
4. Prefer binding numbers to PARAMS (`"=NAME"`) so proposals stay editable
   (PARAMS_FORMAT §Binding).
5. Verify by convergence: change the mesh, rerun, compare (Manual §1.4, p. 1;
   §4.1.3, p. 10–12).

Detailed material: [ports and port matrix](./references/ports.md) ·
[failure modes and fixes](./references/failure-modes.md).

## Quick reference (defaults and limits)

| Quantity | Default / limit | Tool + parameter | Citation |
|---|---|---|---|
| Cells per wavelength (FDTD) | 20 (tool min 4) | `set_mesh(cells_per_wavelength=)` | Manual §6.4, p. 24–25; TOOLS set_mesh |
| Cell size formula | Δ = c / (f_max · N_λ · √(ε_r μ_r)) | `set_run_settings(max_frequency=)` re-derives | Manual §6.4, p. 24 |
| Cells per feature (electrostatic, magnetostatic) | 10 | `set_mesh(cells_per_feature=)` | Manual §6.4, p. 25; §9.4, p. 42; Manual v0.3 §10.6, p. 44 |
| Max grading ratio | 1.5 (tool 1.0–3.0) | `set_mesh(max_grading=)` | Manual §6.5 Table 6.2, p. 26 |
| Min cell size | 0 = no limit | `set_mesh(min_cell_size=)` | Manual §6.5, p. 26 |
| Curvature refinement | 1.0 = off | `set_mesh(curvature_refinement=)` | Manual §6.5, p. 26 |
| Graded (snapped) grid | on | `set_mesh(nonuniform=)` | Manual §6.5, p. 25 |
| Cell cap | 10 M cells (graded: silently coarsened; uniform: run stops) | PARAMS `MAX_NUM_CELLS`, checked by `validate_setup` | Manual §6.8, p. 28; TOOLS validate_setup |
| Time step | Δt = 0.99 / (c·√Σ 1/Δmin²), set by the smallest cell | `mesh_info` → `dt_s` | Manual §6.8, p. 28 |
| PML depth | 8 cells, *inside* the box (tool 1–64) | `set_domain(pml_cells=)` | Manual §6.2–6.3, p. 24; TOOLS set_domain |
| Background spacing | 0 mm on every face | `set_domain(spacing=)` | Manual §6.1, p. 23 |
| FDTD face default | PML (alt. PEC) | `set_domain(boundaries=)` | Manual Table 6.1, p. 24 |
| ES face default | Ground (alt. Symmetry) | `set_domain(es_boundaries=)` | Manual Table 6.1, p. 24 |
| MS face default | Flux wall (alt. Symmetry) | `set_domain(ms_boundaries=)` | Manual v0.3 Table 10.1, p. 42; §10.6, p. 44 |
| Max simulation time | 2 ns | `set_run_settings(max_time=)` | Manual §3.1, p. 5 |
| Max frequency (Simulation) | 1 GHz | `set_run_settings(max_frequency=)` | Manual §3.1, p. 5 |
| Source/port waveform default | Gaussian pulse, f_max **30 GHz** (tool default) | `excitation={"type":"gaussian","fmax":...}` | TOOLS add_source |
| Sinusoid ramp | 3 cycles, raised cosine | `{"type":"sinusoid","frequency":...}` | Manual Table 8.1, p. 32; src `sources.py` Sinusoid |
| Conformal PEC | on | `set_run_settings(conformal_pec=)` | Manual §7.4, p. 30 |
| Subpixel smoothing | on | `set_run_settings(subpixel=)` | Manual §7.4, p. 30 |
| Loss stability | k = σΔt / (2ε₀ε_r) < 1 | `create_material` / `set_material(sigma=)` | Manual §7.3, p. 29–30 |
| Lumped port load | R 50 Ω on; L 1 nH, C 1 pF off; series | `add_lumped_port(...)` | Manual Table 8.3, p. 35; TOOLS |
| S-parameter reference | Z0 = 50 Ω unless set | `export_results(z0=)` | TOOLS export_results |
| Snapshot interval | 20 steps' worth of time | `add_snapshot(record_interval=)` | TOOLS add_snapshot |

## 1. Cells per wavelength, mesh grading and refinement

- **FDTD cell size** follows Δ = c/(f_max·N_λ·√(ε_r μ_r)); N_λ default 20. The
  customary range is 10–20 cells/λ; at 20 the phase-velocity error is a few
  tenths of a percent, and dispersion error falls as Δ² (Manual §8.1, p. 31;
  §6.4, p. 24). Tools: `set_run_settings(max_frequency=)` (re-derives the
  cell), `set_mesh(cells_per_wavelength=)` or `set_mesh(cell_size=)`
  (`"auto"` re-derives).
- **Graded mesh**: background ε_r/μ_r set the coarse size; each dielectric body
  is meshed at its own shorter wavelength, and the fine spacing spans the whole
  slab on each axis. **Uniform grid** uses the highest-index non-PEC material
  (Manual §6.4, p. 25). Tool: `set_mesh(nonuniform=)`.
- Grid lines snap to bounding-box faces, flat faces normal to an axis, cylinder
  silhouettes and face outlines; cells grade up to the background size; nothing
  is snapped or refined inside the PML (Manual §6.5, p. 25).
- **Transmission lines need more cells across their cross-section than the
  wavelength rule gives.** Coax at 8 GHz, 20 cells/λ → 8 cells across the bore,
  Z₀ +5.9 %; refined to 0.5 mm cells → +0.46 % (Manual §1.4, p. 1; §4.1.3,
  Table 4.1, p. 10–12). Tool: `refine_body(body=, cells=[nx,ny,nz])` (needs
  the graded grid; counts are lower bounds; can only make cells finer;
  `cells=0` clears) (Manual §6.6, p. 26; TOOLS refine_body).
- **Local refinement saves cells, not steps**: Δt follows the smallest cell
  anywhere; the coax refinement cut cells 3.7× but steps only 12 % (Manual §6.8,
  p. 28; §8.6, p. 39). One 0.1 mm layer in a 1 mm grid → 5.8× more steps. Run
  time ∝ cells × steps.
- `min_cell_size` protects Δt by merging feature lines closer than it (moves an
  interface by up to half that size) (Manual Table 6.2, p. 26).
- `curvature_refinement` > 1 helps surfaces tangent to a grid plane (sphere
  pole, cylinder side) but adds whole planes of cells: keep modest; off by
  default because of Δt cost (Manual Table 6.2, p. 26; §6.8, p. 28).
- Inspect before running: `mesh_info`, `cross_section(grid=true)`,
  `voxel_preview` (Manual §5.6, p. 20; §6.7, p. 27; TOOLS voxel_preview).
  A cell count or Δt far from expected in the run summary means the mesh is not
  the intended one (Manual §8.6, p. 39).
- Above 10 M cells a graded mesh is coarsened silently; check the cell count
  (Manual §6.8, p. 28).

## 2. PML thickness and clearance

- PML = convolutional PML; default 8 cells; it occupies the **outermost cells of
  the box**, not a shell outside it (Manual §6.2–6.3, p. 24; §8.1, p. 31).
  Tool: `set_domain(pml_cells=)` (1–64).
- **A recommended PML depth other than the default: not covered by the
  sources — ask the user / treat as proposal.** (README's code example uses
  `d_pml=10`; that is an example, not a rule.)
- A PML face facing radiating / near-field content needs **spacing > PML depth
  plus a margin in which the near field can decay** (Manual §6.3, p. 24). The
  size of that margin is **not covered by the sources — treat as proposal**.
- PML absorbs a wave leaving the domain; it does **not** cleanly absorb a
  structure that stops inside it, an undecayed evanescent field, or a mode it
  was not designed for (Manual §8.1, p. 31–32).
- Absorber cells stay uniform at the background size (Manual §6.5, p. 25).

## 3. Domain padding / spacing

- Domain = smallest box containing assigned bodies, point sources, lumped/SPICE
  port ends, voltage/current paths and snapshot planes, plus per-face background
  spacing (default 0 mm) (Manual §3.3, p. 6; §6.1, p. 23). Tool:
  `set_domain(spacing=<mm> | {"x0":..,"z1":..})`.
- **Spacing 0 on purpose** = carry a line/substrate/trace straight out through
  the face so the PML makes it infinitely long (Manual §6.3, p. 24; TOOLS
  set_domain).
- A body that ends, bends or changes cross-section inside the PML reflects; the
  workbench warns "In the PML" / "absorber is not invariant" (Manual §6.3,
  p. 24); `validate_setup` warns on objects in the PML (TOOLS).
- Waveguide-port faces ignore spacing (taken as 0) (Manual §6.2, p. 24).
- Electrostatic: keep conductors off Ground faces with spacing (example: 3 mm
  on all faces for a 1 mm-gap plate pair) or use Symmetry (Manual §4.2.1,
  p. 14; §9.4, p. 42).
- Spacing is filled with the background material (Manual §6.1, p. 23; §7.5,
  p. 30). Tool: `set_domain(background=)` (re-derives the cell size).

## 4. PEC vs PML faces, symmetry

- FDTD faces: **PML** (absorbs outgoing waves, default) or **PEC** (forces
  tangential E = 0: a perfect mirror) (Manual Table 6.1, p. 24; §8.1, p. 32).
  Tool: `set_domain(boundaries=)`.
- PML suits a face a wave only has to leave; a waveguide port suits a face at which
  a line is driven or measured (Manual §8.3, p. 33).
- Waveguide-port faces become the port (no PML/PEC/spacing), whichever the
  drive; Gaussian-beam faces are forced absorbing (Manual §6.2, p. 24;
  TOOLS set_domain).
- Per-face CPML lets PEC walls and symmetry planes be combined with absorbing
  ends (README §Features). **Which field symmetries a PEC face represents, and
  when to halve an FDTD model: not covered by the sources — ask the user.** No
  PMC face is offered (Manual Table 6.1, p. 24).
- A PEC *background* fills the box with metal (waveguide/cavity interiors);
  conformal PEC does not apply to it (Manual §7.5, p. 30).
- Electrostatic: **Ground** (φ = 0; the box is the reference conductor) or
  **Symmetry** (∂φ/∂n = 0; halves mirror-symmetric models, closes shielded
  structures) (Manual §9.1, p. 40; §9.4, p. 42). Tool:
  `set_domain(es_boundaries=)`.
- Magnetostatic: **Flux wall** (a perfect conductor no flux crosses; joins
  whatever touches it into one conductor) or **Symmetry** (a magnetic mirror;
  halves mirror-symmetric models). No open boundary — see §13 (Manual v0.3
  §10.6, p. 44). Tool: `set_domain(ms_boundaries=)`.

## 5. Waveform choice vs bandwidth

| Family (manual) | Use | Tool `excitation` | Citation |
|---|---|---|---|
| Gaussian Pulse | Broadband; one run covers the band; default and usual port choice | `{"type":"gaussian","fmax":..}` | Manual Table 8.1, p. 32 |
| Sine Wave | Single-frequency steady state; abrupt switch-on → rings | type key not documented in TOOLS | Manual Table 8.1, p. 32 |
| Sinusoid (ramped CW) | Steady state, eased in over 3 cycles so the turn-on does not ring | `{"type":"sinusoid","frequency":..}` | Manual Table 8.1; TOOLS add_gaussian_beam |
| Rectangular Pulse | Step response, time-domain reflectometry | type key not documented in TOOLS | Manual Table 8.1 |
| Gaussian + Sine | Narrow band around a carrier at low cost | `{"type":"gaussian_sine","frequency":..,"fmax":..}` | Manual Table 8.1; TOOLS set_excitation |

- **Set the waveform f_max equal to the Simulation f_max.** A waveform's f_max
  does not follow the Simulation's; energy above the meshed band is
  under-resolved and nothing reports it (Manual §8.2, p. 32). The tool default
  is **30 GHz** while the Simulation default is **1 GHz** (TOOLS add_source;
  Manual §3.1, p. 5) → always pass `fmax` explicitly; retune with
  `set_excitation`.
- Gaussian bandwidth and duration are reciprocal (Manual §8.2, p. 32);
  `GaussianPulse.for_fmax` sets the −3 dB bandwidth ≈ f_max (src
  `wavesim_solver/sources.py`). Its spectrum above 10⁻³ of peak extends far past f_max
  (8 GHz pulse → ~30 GHz) (Manual §10.2, p. 45).
- Point source: illuminate a resonator / probe a response; **not** for driving
  a transmission line (use a waveguide port) (Manual §8.2, p. 32).
- Prefer the ramped sinusoid over a bare sine: an abrupt turn-on is a broadband
  impulse that excites unrelated resonances (src `sources.py` Sinusoid; Manual
  Table 8.1).
- Units: waveform values are SI; with tools pass `"8 GHz"` (case-sensitive:
  `mHz` ≠ `MHz`) (Manual §3.2, p. 6; TOOLS §Conventions).

## 6. Run length and convergence (energy decay)

- A run always ends at max time (default 2 ns) whatever the fields are doing
  (Manual §3.1, p. 5; §4.1.4, p. 13). Tool: `set_run_settings(max_time=)`
  (prefer `"=T_MAX"`); `start_run(steps=)` overrides for one run;
  `start_run(duration=)` sets max time permanently (TOOLS start_run).
- **Add an energy monitor** (`add_energy_monitor`): interior energy should rise
  as the pulse is launched and decay to nothing; the coax example fell eleven
  orders of magnitude (Manual §4.1.4, p. 13; §8.5, p. 37).
- **Energy that levels off** = field still trapped in the domain → truncated
  transform, Z(f) unreliable at the low end → lengthen max time / fix the
  terminations (Manual §4.1.4, p. 13).
- **A numeric decay threshold (e.g. "−40 dB") is not covered by the sources —
  treat as proposal.**
- Quick check: `start_run(steps=<a few hundred>)` (TOOLS start_run).
- Mesh convergence: rerun at ≥ 2 resolutions; the result should stop changing
  (Manual §1.4, p. 1; Table 4.1, p. 12; Table 4.2, p. 16).

## 7. Conformal PEC and subpixel smoothing

- **Conformal (cut-cell) PEC** — on by default. Removes the first-order error in
  a line's impedance and the spurious higher-order mode a staircased conductor
  launches at a waveguide port. Costs slower voxelisation and a shorter time step
  (more steps) where the smallest cut cells need it; barely-clipped cells are
  clamped at a threshold the run summary reports. Restricts the
  run to the CPU (Manual §7.4, p. 30). Tools: `set_run_settings(conformal_pec=,
  conformal_area_threshold=)`.
- Not in effect when conductors lie exactly on grid lines (the staircase is
  already exact) (Manual §4.2.4, p. 16); not applied to a PEC background
  (Manual §7.5, p. 30).
- **Subpixel smoothing** — on by default; gives cells cut by a dielectric
  boundary an averaged, direction-dependent ε so results vary smoothly as the
  geometry moves; PEC unaffected (Manual §7.4, p. 30). Tool:
  `set_run_settings(subpixel=)`.
- **When to turn subpixel off, and its accuracy limits: not covered beyond the
  above — treat as proposal** (e.g. parametric sweeps of dielectric geometry,
  labelled as an inference).

## 8. Materials, lossy media and backend limits

- Constants are frequency-independent; no dispersion model (Manual §7.2,
  p. 29). The panel accepts ε_r ≥ 1; the tool accepts > 0 (Manual Table 7.1;
  TOOLS create_material).
- **Loss stability:** k = σΔt/(2ε₀ε_r) must stay < 1; above it the field flips
  sign every step — the run completes, looks normal, and is wrong. With 1 mm
  cells the limit is σ ≈ 9 S/m (ε_r = 1), ≈ 740 S/m (ε_r = 80). **Model metals
  as PEC**, not as large σ; a finer grid lowers Δt and k (Manual §7.3,
  p. 29–30). `validate_setup` warns on the lossy time step (TOOLS).
- Overlapping bodies of different materials: cell ownership not guaranteed →
  cut one from the other with `boolean` (Manual §7.1, p. 29).
- Unassigned bodies take no part in the simulation (Manual §3.3, p. 6).
- The waveguide-port mode solve assumes μ_r = 1 on the port plane (Z₀, L, v ignore
  μ_r); the full-wave run does use μ_r (Manual §7.2, p. 29; §8.3.1, p. 34).
- **Backends:** the solver supports only `numpy` (reference, much slower) and
  `numba` (multithreaded, ~10–12× faster, bit-identical) (README §Features;
  src `wavesim_solver/simulation.py` `_load_backend`; Manual Table 11.2, p. 52).
  Conformal PEC or any lossy material restricts the run to CPU (Manual §7.3,
  p. 30; §7.4, p. 30; §11.3, p. 52). Electrostatic and mode solves always run on
  CPU (Manual §11.3, p. 52), and so do magnetostatic runs (Manual v0.3
  Table 10.1, p. 42). **No CUDA**: unsupported in v0.1 and removed from
  Wavesim; the agent config accepts only `auto|numba|numpy` (Manual §11.3,
  p. 52; TOOLS set_config). Tool: `set_config(key="backend", value="numba")`.
- Numba sweet spot ~4–6 threads (memory-bound stencil) (README §Quickstart) —
  not exposed by any tool.

## 9. Ports: lumped vs waveguide (TEM), and the SPICE drive

Summary; rules and pitfalls in [references/ports.md](./references/ports.md).

- **Waveguide port** (`add_waveguide_port`) — feed/terminate a transmission line whose
  PEC cross-section cuts a domain face; exact matched TEM termination down to
  DC; records V, I and Z(f). The line must reach the face and end there (Manual
  §8.3, p. 32–33).
- **Lumped port** (`add_lumped_port`) — R/L/C (+ optional V/I source) on a
  straight line across a gap; delivers exactly the typed value; the gap's own
  cell capacitance sits in parallel (Manual §8.4, p. 35–36).
- **SPICE drive** (`add_lumped_port(drive="spice")`,
  `add_waveguide_port(drive_mode="spice")`) — only for nonlinear /
  many-component circuits; a plain R/L/C belongs in the lumped port's own
  network; needs PySpice + ngspice; experimental (Manual App. A.2, p. 55).
- **Gaussian beam** (`add_gaussian_beam`) — illuminate scatterers/apertures;
  keep the beam inside the face; launch not amplitude-calibrated (Manual
  App. A.1, p. 54–55).

## 10. Port matrix and S-parameters

- The Z matrix (V = Z I) is a property of the structure; N ports → N runs, each
  driving one port with all other sources silenced; needs ≥ 2 waveguide/lumped
  ports and no SPICE-driven port (Manual App. A.3, p. 55–56). Tools:
  `configure_port_matrix`, `run_port_matrix`.
- Check reciprocity error and drive conditioning (> 10¹⁰ → gap) before trusting
  a band (Manual App. A.3, p. 56).
- Not de-embedded: includes the line between plane and component and a lumped
  port's cell capacitance (Manual App. A.3, p. 56).
- S-parameters are derived from Z by the harness, Z0 = 50 Ω unless
  `export_results(z0=)` (TOOLS export_results). The
  workbench itself produces no S-matrix or Touchstone file (Manual App. A.3,
  p. 56). **The Z→S formula is not covered by the reviewed sources.** Ask the
  user for the reference impedance (a waveguide port's own Z_ref is its mode Z₀ —
  Manual §8.3.3, p. 35).

More: [references/ports.md](./references/ports.md#port-matrix-z--y-and-s-parameters).

## 11. Monitors and probes

| Monitor | Measures | Tool | Citation |
|---|---|---|---|
| Probe | one component Ex…Hz or \|E\| / \|H\| at a point (snapped to a cell); cheapest | `add_probe(position=, component=)` | Manual §8.5, p. 37 |
| Snapshot | 2-D slice movie of E, H or S = E×H (all 3 components); ES: one φ, E or D frame. Axis-aligned (XY/YZ/XZ, read off the grid) or tilted (any normal; interpolated, smooths an interface over ~1 cell; results add Fu/Fv/Fn) | `add_snapshot(field=, normal=, offset=, record_interval=)`; tilted: `add_snapshot(normal=[nx,ny,nz], center=[x,y,z], up=)` | Manual §8.5, p. 37; §9.2, p. 41 |
| Energy | total EM energy vs time; interior (excl. PML, default) and/or whole domain; one per document | `add_energy_monitor(interior=, full=)` | Manual §5.3, p. 19; §8.5, p. 37 |
| Dissipation | ohmic P = Σ σ\|E\|² dV; zero if nothing is lossy; one per document; keep to interior | `add_dissipation_monitor(interior=, full=)` | Manual §8.5, p. 37; TOOLS |
| Voltage | V = ∫E·dl along an open path, first → last point | `add_voltage_monitor(path=)` | Manual §5.3, p. 19; §8.5, p. 37 |
| Current | I = ∮H·dl around a closed loop, right-hand rule | `add_current_monitor(path= \| circle=)` | Manual §5.3, p. 19; §8.5, p. 37 |
| Field along curve | φ / E / D vs distance along a curve (electrostatic only) | `add_field_line_monitor` | TOOLS only (not in manual v0.1) |
| Ports | waveguide and lumped ports record their own V(t), I(t) → Z(f) | — | Manual §8.3.3, p. 35; §10.1, p. 44 |

- Nothing is saved that no monitor asked for (except port records) (Manual
  §8.5, p. 36).
- Snapshot frames are interpolated to cell centres at one instant, so S is a
  true Poynting vector (Manual §8.1, p. 32). Choose `record_interval` with the
  output size in mind (Manual §8.5, p. 37).
- Electrostatic runs ignore probes; energy/voltage/current monitors record
  nothing (Manual §9.2, p. 41).
- Magnetostatic runs ignore probes and record no energy or voltage monitor;
  snapshots give one B, H, A or J slice, and a current monitor gives ∮H·dl,
  the current its curve encloses (Manual v0.3 §10.2, p. 42; §10.7, p. 45).
- Re-point a path monitor with `set_monitor_path` (TOOLS).

## 12. Electrostatic mode

- Solves ∇·(ε∇φ) = 0 with PEC conductors at fixed potential or fixed charge;
  returns φ, E, charges and the capacitance matrix (Manual §1.3, p. 1; §9.1,
  p. 40). Tool: `set_solver_mode(mode="electrostatic", extract_capacitance=,
  unset_conductors=)`.
- Conductors: `set_potential(body=, mode="potential"|"floating"|"default",
  volts=, charge=, unset_default=)`; touching bodies are one piece of metal
  with one condition; conflicts are refused (Manual §9.3, p. 41–42).
- Mesh: thinnest bounding-box dimension of any body ÷ cells per feature (10);
  re-derived when bodies change; fine cells are cheap (no Δt) (Manual §6.4,
  p. 25; §9.4, p. 42–43). Tool: `set_mesh(cells_per_feature=)`.
- **A conductor touching a Ground face is shorted to it**; extraction then
  fails, and a floating body there is refused. Fix: Symmetry on those faces,
  more spacing, or `extract_capacitance=false` (Manual §9.4, p. 42).
- Capacitance extraction: one extra solve per conductor (each at 1 V, others at
  0 V); needs ≥ 2 conductors; independent of the set potentials (Manual §9.2,
  p. 41).
- Quote the **mutual** matrix for a two-terminal capacitor; the Maxwell diagonal
  also contains the capacitance to the box (example 1.742 pF vs 1.024 pF mutual)
  (Manual §4.2.3, p. 15; §9.1, p. 40). All faces Symmetry → Maxwell rows sum to
  zero; mutual values stay exact (Manual §9.4, p. 42).
- Sanity check: W = ½ Σ Qᵢ Vᵢ (Manual §9.1, p. 40; §4.2.3, p. 16).
- Sources, ports and probes are ignored in ES mode (Manual §9.2, p. 41).

## 13. Magnetostatic mode

Citations in this section are to **Manual v0.3**.

- Solves ∇×(ν∇×A) = J for the DC field of the currents set up; reports each
  source's current, flux linkage and (ports) DC resistance, the field energy
  computed two ways (½∫B·H and ½∫A·J, which must agree), and on request the
  inductance matrix with coupling coefficients k = M/√(LᵢLⱼ) (§10.1, p. 41;
  §10.7, p. 44–45). Tool: `set_solver_mode(mode="magnetostatic",
  extract_inductance=)`.
- **Two conductors, two inductances.** PEC expels the field: its current is on
  the surface and the inductance is the external, high-frequency one, with no
  resistance. A conductive body carries DC through its whole section: the
  inductance includes the internal part (round wire: μ₀/8π ≈ 50 nH/m) and the
  body has a resistance. Not two estimates of one number — ask which the user
  wants (§10.1, p. 41). The export labels a port `dc` or `hf`.
- **Sources.** Set Current (`add_current_loop`) is a zero-thickness filament:
  its self-inductance grows as the mesh is refined and is never a result; its
  mutual inductances are. Use it for the field of a known current and for
  coupling between circuits. A DC Current Port (`add_current_port`) drives the
  model's own conductor across a gap: use it for a real conductor's inductance
  and resistance (§10.1, p. 41; §10.3, p. 42; §10.4, p. 42–43).
- **DC Current Port gap.** Two flat, facing, non-coplanar faces; the gap holds no
  metal. A gap thinner than one cell is rounded to one cell layer; one that
  holds no whole cell drops the port; both are warned before the run. The
  current returns through PEC, current-carrying bodies or the flux walls (one
  conductor together) (§10.4, p. 42–43).
- **Carries current.** `auto` (default: only above 1000 S/m), `conductor` (any
  σ > 0 — how a resistor is made) or `insulator`. In series with a port, σ sets
  the resistance and how the current spreads, not how much flows (§10.5,
  p. 43). Tool: `create_material` / `set_material(carries_current=)`.
- **Voltage drive** sets I = V/R from the circuit's own DC resistance, so it
  needs a conductive body; an all-PEC circuit is refused (§10.5, p. 43–44).
- **A static field induces no current**: a closed loop without a DC Current Port,
  or a body beside the circuit, carries nothing (§10.5, p. 44).
- **Box and boundaries.** There is no open boundary: a flux wall lowers every
  inductance, a symmetry wall raises it, and the free-space value lies between.
  Proposal: run with each and grow the background spacing until they agree to
  the accuracy needed. The 30 mm ring needed ≈ 1.5× its size of clearance for
  1 % (6 mm: 30.3 vs 60.9 nH; 48 mm: 42.2 vs 42.7 nH) (§10.6, p. 44; §4.3.4,
  Table 4.3, p. 15–16). Tool: `set_domain(ms_boundaries=, spacing=)`.
- **Mesh** as in electrostatics: thinnest bounding-box dimension of any body ÷
  cells per feature (10). A graded mesh with a low resolution plus
  `refine_body` on the conductors keeps a large box affordable (§10.6, p. 44;
  §4.3.4, p. 16). On the high side of each axis the solve ends one grid line
  short, so the wall sits one background cell inside the box; it matters only
  when that cell is a sizeable part of the spacing (§10.6, p. 44).
- **Cost.** Three unknowns per node, so heavier than an electrostatic solve on
  the same mesh; iterations grow with the cells across the field region. With
  one source extraction is free; with N sources it takes N solves (§10.2,
  p. 42). Always CPU (Table 10.1, p. 42).
- **Ignored**: point sources, waveguide and lumped ports, probes; energy and
  voltage monitors record nothing (§10.2, p. 42).
- **Checks.** A current monitor reads the current its curve encloses: exact on
  a curve through cell centres, a few % off for a circle (ring example:
  −1.006 A for 1 A) (§10.7, p. 45; §4.3.3, p. 15). A port's R should match
  ρL/A for a simple resistor (ring example: 10.000 Ω) (§4.3, p. 14–15). J
  shows the imposed current only, not the surface current on PEC; only the
  curl of A is physical (§10.1, p. 41; §10.7, p. 45).

## 14. Common failure modes and fixes

Top items; the full table (symptom → cause → fix → tool → citation) is in
[references/failure-modes.md](./references/failure-modes.md).

- Coarse line cross-section → Z₀ off by several % → `refine_body` (Manual §4.1.3).
- Waveform f_max ≠ Simulation f_max → energy above the meshed band (Manual §8.2).
- Body ends inside the PML / zero spacing on a radiating face → reflections that
  look like a poor absorber (Manual §6.3).
- Line not reaching, or passing through, a waveguide port → wrong Z, long ringing
  (Manual §8.3).
- σ too large (k > 1) → silently wrong; use PEC (Manual §7.3).
- Energy plateau → run too short or field trapped (Manual §4.1.4).
- ES conductor touching a Ground face (Manual §9.4).
- Graded mesh > 10 M cells coarsened silently (Manual §6.8).
