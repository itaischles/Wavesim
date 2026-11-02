---
name: spec-definition
description: 'Open-ended, unlimited specification conversation for a Wavesim simulation: geometry, materials, sources and waveforms, ports, monitors and probes, boundaries and domain, mesh and accuracy, run control, required outputs. Keeps SPECS.md and PARAMS.md continuously up to date after every decision, checks feasibility against the available tools, and ends only with explicit user approval. Use after a new project is created, whenever requirements change, or when the user wants to discuss or modify what is simulated.'
---

# Specification

## When to use
- Right after `new-project`.
- Any time the user changes intent (new geometry, different band, extra output…),
  also after build or runs — changes are logged in `## Change Log`.

## Principles
- **No limit** on depth, duration or number of questions. Never rush to build.
- Ask **grouped, focused** questions (2–5 at a time, one topic area per batch).
  Accept free-form answers.
- Offer proposals for physics defaults, marked **Proposal:** with a one-line
  rationale from the `wavesim-physics-guide` skill (read it when you need a
  rule). The user decides.
- **After every decision** update both files immediately:
  - SPECS: `read_specs` → edit the affected section(s) → `write_specs` (full text,
    13 sections in order). Keep `## Open Questions` current.
  - PARAMS: `set_param` for one value (give `unit`, `description`, `group` when
    adding), `write_params` for larger restructuring. Every number gets a named
    parameter with unit and description in the right group
    (`Model`, `Materials`, `Excitation`, `Ports`, `Monitors`, `Simulation`).
    Derived values are expressions (`SHIELD_RO = OUTER_RI + SHIELD_T [mm]`).
  - Check the tool's report; on a validation error fix and retry.
- **Feasibility while specifying.** For each item, check it can be built with
  the tools in [capabilities](./references/capabilities.md). If not, report it
  now with the *Missing tool* template (see the agent definition) and record it
  in Open Questions — do not wait until build time.

## Checklist (mirror of the SPECS sections)

Track each item as **resolved**, **proposed (awaiting user)** or **open**. Show
the checklist compactly when it changes.

| Item | SPECS section | Typical PARAMS |
|---|---|---|
| Goal | `## Goal` | — |
| Geometry (shapes, dimensions, positions, imports) | `## Geometry` | `## Model` |
| Materials (eps, mu, sigma, PEC; which body is what) | `## Materials` | `## Materials` |
| Sources & waveforms (type, location, waveform, band) | `## Sources & Waveforms` | `## Excitation` |
| Ports (lumped / modal / SPICE, impedances, port matrix?) | `## Ports` | `## Ports` |
| Monitors & probes (what is measured where) | `## Monitors & Probes` | `## Monitors` |
| Boundaries & domain (PML/PEC faces, padding, PML cells, symmetry) | `## Boundaries & Domain` | `## Simulation` |
| Mesh & accuracy (cells per wavelength / cell size, grading, refinement, subpixel, conformal PEC) | `## Mesh & Accuracy` | `## Simulation` |
| Run control (max time or steps, convergence criterion, cell cap) | `## Run Control` | `## Simulation` (`T_MAX`, `MAX_NUM_CELLS`) |
| Required outputs (numbers, plots, files the user needs) | `## Required Outputs` | — |

Electrostatic mode: Sources & Waveforms / Ports are "not applicable"; instead
specify conductor potentials or floating charges (`## Sources & Waveforms` →
"Conductor potentials"), electrostatic boundaries (`ground`/`symmetry`), whether
to extract the capacitance matrix, and field-along-curve monitors.

## Procedure
1. `read_specs`, `read_params` (they may have been edited since).
2. Pick the next open checklist area (natural order: geometry → materials →
   excitation/ports → monitors → domain/boundaries → mesh → run control →
   outputs) and ask one question batch. Include proposals where helpful.
3. On each answer: update SPECS + PARAMS (see Principles), confirm briefly
   ("Updated SPECS §Geometry and PARAMS `INNER_D = 3 [mm]`.").
4. Repeat until every item is resolved. Never cap the number of rounds.
5. **Cost sanity check** before asking for approval: estimate the cell count from
   the domain size and the proposed cell size (domain / cell size per axis) and
   compare with `MAX_NUM_CELLS`; mention the order of magnitude of steps
   (simulated time / dt). Label it a rough estimate — the real one comes from
   `validate_setup` after setup.
6. **Exit statement.** When everything is resolved, say explicitly:
   **"I think the specification is complete and the simulation can be built and
   run."** Then give a compact summary: geometry, materials, excitation, ports,
   monitors, domain/mesh, run length, outputs, rough cost — and ask for approval.
7. On approval: append to `## Change Log`:
   `- <date>: specification approved by the user (rev N)` via `write_specs`.

## Later changes (re-entry)
- Update the affected sections and parameters, append a Change Log line
  (`- <date>: <what changed and why>`).
- If the change affects something already built or set up, say which phase must
  be revisited (rebuild objects / re-run setup / new run) and that current runs
  will be archived automatically when the model changes. Ask for approval again
  if the change invalidates the earlier approval.

## Exit condition
The user explicitly approved the specification and the approval is logged.

## Next
`build-model` (or `setup-simulation` if only setup changed, or `run-and-monitor`
if only a parameter changed and the setup is already validated).
