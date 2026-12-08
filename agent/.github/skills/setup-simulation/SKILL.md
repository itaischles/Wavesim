---
name: setup-simulation
description: 'Set up a Wavesim simulation on a built FreeCAD model: solver mode, materials and assignment of every solid, domain padding and PML/PEC boundaries, mesh and refinement, sources and waveforms, lumped and waveguide ports (waveform or SPICE drive), probes, snapshots, energy/voltage/current monitors, electrostatic potentials, magnetostatic currents (Set Current loops, DC Current Ports), port matrix; then validate_setup, voxel and cross-section previews, cost estimate and the run approval gate. Use after the model is confirmed, or when materials, excitation, monitors, mesh or boundaries change.'
---

# Simulation setup

## When to use
After `spec-definition` ends with the user's approval of spec + model (Change
Log), or when setup items change. If the approval is missing, go back to
`spec-definition` — do not set up an unapproved model.

## Rules
- Values as `"=PARAM"` wherever the tool accepts an expression (lengths,
  frequencies, times, amplitudes, impedances, eps/mu/sigma, positions, padding,
  cell size, max time, potentials). Add missing parameters with `set_param`
  first.
- Some arguments take plain numbers only: `pml_cells`, `cells_per_wavelength`,
  `cells_per_feature`, `max_grading`, `curvature_refinement`,
  `refine_body(cells=...)`, `every_n_steps`, `set_potential(charge=...)`
  (PARAMS has no charge unit). For these: keep the value in PARAMS
  (`[-]` group `Simulation`), then try `bind_param(object, property, "=NAME")`
  on the property `get_object` shows (e.g. on the Domain object). If the
  binding is refused, report it with the *Missing tool* template and use the
  current PARAMS value only if the user accepts (record it in SPECS).
- Physics defaults are **Proposals** with a rationale from
  `wavesim-physics-guide`.
- `screenshot` after each significant step and show it.
- Inspect / fix with `list_setup`, `get_object`, `modify_object` (values may be
  `"=PARAM"`), `delete_setup_object`.

## Procedure

1. **Solver mode** — `list_setup` to see the current mode. If it differs from
   SPECS: `set_solver_mode(mode, ...)` (electrostatic: `extract_capacitance`,
   `unset_conductors`; magnetostatic: `extract_inductance`). There is no "new
   simulation" tool: `create_project` already created the Simulation container.
2. **Run settings** (FDTD) — `set_run_settings(max_frequency="=F_MAX",
   max_time="=T_MAX")` (bind max time rather than passing `duration` to
   `start_run`). Optional: `subpixel`, `conformal_pec`,
   `conformal_area_threshold` per SPECS `## Mesh & Accuracy`.
3. **Materials** — `list_materials` (Vacuum and PEC exist). For each dielectric/
   lossy material: `create_material(label, eps="=EPS_X", mu=..., sigma="=SIGMA_X")`.
   Then `assign_material(bodies=[...], material=...)` for **every** solid that
   should be simulated (conductors → `PEC` or a lossy metal). Check with
   `list_objects` that no visible final solid has `material: null`; remove a
   body that must not be simulated with `unassign_material`. Magnetostatic:
   `carries_current` on each conductive material — `"conductor"` for a resistor
   (Auto leaves anything at or below 1000 S/m out of the circuit), `"insulator"`
   for a lossy body that must not carry current.
4. **Domain & boundaries** — `set_domain(spacing={...} or "=PAD",
   boundaries="PML" or {face: "PML"|"PEC"}, pml_cells=..., background=...)`;
   faces where geometry must run into the absorber or into a port get spacing 0.
   Electrostatic: `es_boundaries` (`ground` / `symmetry`). Magnetostatic:
   `ms_boundaries` (`flux wall` / `symmetry`) and background spacing; propose
   bracketing between the two boundaries (`wavesim-physics-guide` §13).
5. **Mesh** — `set_mesh(cells_per_wavelength=...)` or explicit
   `cell_size="=DX"`; graded grid with `nonuniform=true`, `max_grading`,
   `min_cell_size`, `curvature_refinement`; `refine_body(body, cells=[nx,ny,nz])`
   for thin/critical bodies (needs the non-uniform grid). Electrostatic and
   magnetostatic: `cells_per_feature`; a DC Current Port's gap needs at least one
   whole cell. Check `mesh_info` (cells, dt, steps).
6. **Excitation** (FDTD) — per SPECS:
   - point source `add_source(component, position, excitation)`;
   - beam `add_gaussian_beam(face, angle, waist, directional, excitation)`;
   - lumped port `add_lumped_port(plus/minus terminals or points, resistance,
     inductance, capacitance, topology, drive, excitation)`; `drive="spice"`
     with `netlist=...` replaces the R/L/C network with an ngspice circuit;
   - waveguide (TEM) port, waveform drive: `add_waveguide_port(face, conductors,
     excitation, bounds)` — the face becomes the port itself (no PML, no PEC,
     no background gap there; set that face's spacing 0 and let the line end on
     it);
   - SPICE: `add_lumped_port(drive="spice", netlist=...)` or
     `add_waveguide_port(drive_mode="spice", netlist=...)` — a waveguide port's
     SPICE drive is a launch on an interior plane and its face is **forced to PML** (the
     line must continue into the absorber). The netlist must be a file the user
     provides inside the project (the agent cannot write it).
   - Retune later with `set_excitation(object, excitation, index)`.
   **Excitation dict:** `{"type": "gaussian"|"gaussian_sine"|"sine"|"sinusoid"|"rect", ...}`
   with only the keys the type uses: `fmax` [Hz] (gaussian bandwidth,
   gaussian_sine envelope), `frequency` [Hz] (sine, sinusoid, gaussian_sine
   carrier), `amplitude` (all; waveguide port: forward-wave volts; lumped drive: V or
   A), `phase` [deg] (sine, sinusoid, gaussian_sine), `ramp_cycles` (sinusoid),
   `start_time`, `rise_time`, `flat_time`, `fall_time` [s] (rect). Values may be
   `"=PARAM"`.
7. **Electrostatic conductors** — `set_potential(body, mode="potential",
   volts="=V1")` or `set_potential(body, mode="floating", charge=...)` (charge is
   not bindable — see Rules); pass `unset_default="ground"|"float"` in a
   `set_potential` call for bodies nobody set. Check `conflicts` in the result.
   **Magnetostatic currents** — per SPECS:
   - `add_current_loop(curve|path|circle, current="=I1", reverse)` for the field
     of a known current or a mutual inductance (its own self-inductance is not
     a result);
   - `add_current_port(terminal_a, terminal_b, current="=I1" | voltage=...)`
     for the inductance and resistance of a real conductor: the two flat faces
     facing each other across a gap cut in it (face selectors as for lumped
     ports); the gap holds no metal and the current returns through PEC,
     current-carrying bodies or the flux walls. Voltage drive needs a resistive
     body in the circuit. `validate_setup` names broken return paths.
8. **Monitors** per SPECS `## Monitors & Probes`: `add_probe`, `add_snapshot`
   (`field`, `normal`, `offset`, `record_interval` or `every_n_steps`),
   `add_energy_monitor` (Proposal: always add one in FDTD — decay diagnostic),
   `add_dissipation_monitor` (lossy materials), `add_voltage_monitor(path)`,
   `add_current_monitor(path|circle)`, `add_field_line_monitor` (electrostatic);
   magnetostatic: snapshots of `B`, `H`, `A` or `J`, and current monitors (the
   enclosed current, a check against the sources);
   `set_monitor_path` to change a path.
9. **Port matrix** (if SPECS asks for Z/S of ≥ 2 ports) —
   `configure_port_matrix(ports)`: shows available ports, number of runs and
   notes. Nothing is stored; the matrix is run later with `run_port_matrix`.
10. `save_project`, `screenshot("iso")`.
11. **Validate** — `list_setup` then `validate_setup` (pass `throughput` if a
    previous run gives `cells × steps / wall_time_s`). Present:
    - **Errors** (run refused) — resolve each with the user (PARAMS/setup change).
    - **Warnings** — read them to the user (PML shell, overlaps, unassigned
      solids, objects in the PML, lossy time step…) and agree on each.
    - **Estimates** — cells vs `MAX_NUM_CELLS`, memory, dt, steps, runtime.
12. **Previews** — `voxel_preview(plane, offset, quantity)` through the
    important planes (thin features, gaps, port planes) — compare with the
    geometry; `cross_section(plane, offset, grid=true)` + `screenshot` to show
    the grid, then `cross_section(on=false)`.
13. **Gate** — summarize (materials, excitation, ports, monitors, domain, mesh,
    run length, cost) and ask for an explicit **"go"** to run. Record it in
    SPECS `## Change Log` (`- <date>: setup validated, run approved`).

## Exit condition
`validate_setup` has no errors, warnings discussed, previews shown, explicit "go".

## Next
`run-and-monitor` (or `parametric-sweep` if the user wants a sweep straight away).
