---
name: new-project
description: 'Short guided Q&A to start a new Wavesim simulation project: name and slug, goal, solver mode (FDTD, electrostatic or magnetostatic), frequency band, voltages or currents, physical size, reference geometry (STEP), what the user wants to know; then create_project, open_project, initial SPECS.md and PARAMS.md. Use when the user wants to start a new simulation, model or project.'
---

# New project

## When to use
The user wants to simulate something new (no existing project, or explicitly a
new one). For an existing project use `resume-project`.

## Procedure

1. **Short Q&A** — one batch of focused questions (accept free-form answers;
   unknowns are fine, they become Open Questions):
   1. Project name (tell the user the slug the tool will make: lowercase
      `[a-z0-9_-]`, spaces → `_`, e.g. "Coax 50 ohm" → `coax_50_ohm`).
   2. One-paragraph goal: what device/structure and why.
   3. Solver mode — explain briefly:
      - **FDTD** (full-wave, time domain): waves, fields vs time, spectra,
        impedance, S-parameters, radiation/coupling.
      - **Electrostatic**: static potentials on conductors → capacitance matrix,
        charges, potential/field slices. No sources, ports or time.
      - **Magnetostatic**: DC currents around closed curves or through the
        model's conductors → inductance matrix and coupling, DC resistance,
        flux linkage, B/H/A/J slices. No time, no frequency.
   4. Frequency band of interest (FDTD), voltage levels (electrostatic) or
      currents and the circuits they flow in (magnetostatic).
   5. Rough physical size (largest dimension, smallest feature).
   6. Reference geometry: a STEP file (it must be copied by the user into
      `<project>/imports/` after creation) or an example to start from.
   7. What the user ultimately wants to know (→ seeds `## Required Outputs`).
2. `list_projects` → make sure the slug is not already taken (if it is, offer
   `resume-project` or another name).
3. `create_project(name, solver_mode)` — the FreeCAD document opens with the
   Params sheet and the Wavesim Simulation container (Domain, Materials with
   Vacuum + PEC, Sources, Monitors). Then `open_project(name)` to make sure it is
   current and shown in FreeCAD. Tell the user they can watch it in FreeCAD.
4. **Initial SPECS.md** with `write_specs` — all 13 sections in this exact order:
   `# SPECS — <slug>`, `## Goal`, `## Geometry`, `## Materials`,
   `## Sources & Waveforms`, `## Ports`, `## Monitors & Probes`,
   `## Boundaries & Domain`, `## Mesh & Accuracy`, `## Run Control`,
   `## Required Outputs`, `## Open Questions`, `## Change Log`.
   Fill Goal, Required Outputs and Open Questions from the answers; write the
   other sections as `_open_` (or what is already known); first Change Log entry:
   `- <date>: project created (<mode>)`.
5. **Initial PARAMS.md** with `write_params` — title `# PARAMS — <slug>` and the
   groups `## Model`, `## Materials`, `## Excitation`, `## Ports`, `## Monitors`,
   `## Simulation`, `## Sweep`. Put in the values already known (e.g. band edges
   `F_MIN`, `F_MAX`; overall size), each `NAME = value [unit]  # description`,
   UPPER_SNAKE_CASE without unit suffixes. Keep `MAX_NUM_CELLS = 1e6 [-]` in
   `## Simulation` unless the user wants another cap. If validation fails, fix the
   reported line and retry (nothing is written on error).
6. Show a two-line summary (slug, mode, folder from `project_status`).

## Exit condition
Project exists and is current; SPECS.md and PARAMS.md are valid.

## Next
Hand off to `spec-definition`.
