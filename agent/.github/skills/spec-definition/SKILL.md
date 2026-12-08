---
name: spec-definition
description: 'Open-ended, unlimited specification-and-modelling conversation for a Wavesim simulation, iterated together with building the CAD model in live FreeCAD: geometry, materials, sources and waveforms, ports, monitors and probes, boundaries and domain, mesh and accuracy, run control, required outputs. Keeps SPECS.md and PARAMS.md continuously up to date after every decision, builds/modifies geometry step by step with screenshots for visual feedback, checks feasibility against the available tools, and ends only with explicit user approval of spec + model. Use after a new project is created, whenever requirements or geometry change, or when the user wants to discuss or modify what is simulated.'
---

# Specification and model (iterative)

## When to use
- Right after `new-project`.
- Any time the user changes intent (new geometry, different band, extra output…),
  also after setup or runs — changes are logged in `## Change Log`.

## How this phase works
Specification and geometry converge **together**. A complicated model cannot be
agreed on in text alone, so the loop is:

> discuss → record in SPECS + PARAMS → build / modify in FreeCAD (bound to
> PARAMS) → screenshot → user reacts → discuss …

Build a geometric item as soon as it is concrete enough to draw (shape and
dimensions known or proposed) and the user agrees to see it — do not wait for
the whole specification. Each build step follows the `build-model` skill
(read it the first time you build). Non-geometric items (materials, excitation,
ports, monitors, domain, mesh, run control, outputs) are only *specified* here;
they are applied to the model later in `setup-simulation`.

## Principles
- **No limit** on depth, duration or number of questions or build iterations.
  Never rush.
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
- **Record before you build.** Every dimension goes into PARAMS (and its intent
  into SPECS `## Geometry`) *before* the geometry tool call that uses it, so the
  model is always bound to PARAMS. Changing a built dimension = `set_param`
  (the model follows), never re-creating the object with a new number.

## Checklist (mirror of the SPECS sections)

Track each item as **resolved**, **proposed (awaiting user)** or **open**; for
Geometry also **built** / **not built yet**. Show the checklist compactly when
it changes.

| Item | SPECS section | Typical PARAMS |
|---|---|---|
| Goal | `## Goal` | — |
| Geometry (shapes, dimensions, positions, imports) | `## Geometry` | `## Model` |
| Materials (eps, mu, sigma, PEC; which body is what) | `## Materials` | `## Materials` |
| Sources & waveforms (type, location, waveform, band) | `## Sources & Waveforms` | `## Excitation` |
| Ports (lumped / waveguide, SPICE drive, impedances, port matrix?) | `## Ports` | `## Ports` |
| Monitors & probes (what is measured where) | `## Monitors & Probes` | `## Monitors` |
| Boundaries & domain (PML/PEC faces, padding, PML cells, symmetry) | `## Boundaries & Domain` | `## Simulation` |
| Mesh & accuracy (cells per wavelength / cell size, grading, refinement, subpixel, conformal PEC) | `## Mesh & Accuracy` | `## Simulation` |
| Run control (max time or steps, convergence criterion, cell cap) | `## Run Control` | `## Simulation` (`T_MAX`, `MAX_NUM_CELLS`) |
| Required outputs (numbers, plots, files the user needs) | `## Required Outputs` | — |

Electrostatic mode: Sources & Waveforms / Ports are "not applicable"; instead
specify conductor potentials or floating charges (`## Sources & Waveforms` →
"Conductor potentials"), electrostatic boundaries (`ground`/`symmetry`), whether
to extract the capacitance matrix, and field-along-curve monitors.

Magnetostatic mode: Sources & Waveforms / Ports are "not applicable"; instead
specify the DC currents (`## Sources & Waveforms` → "Currents"): each Set
Current loop (curve, current, direction) and each DC Current Port (the two faces
of its gap, current or voltage drive), the circuit each current returns
through, which materials carry current (`carries_current`), PEC vs conductive
conductors (high-frequency vs DC inductance: ask which the user wants),
magnetostatic boundaries (`flux wall`/`symmetry`), whether to extract the
inductance matrix, and current monitors. There is no open boundary: agree on
bracketing the result between flux-wall and symmetry runs
(`wavesim-physics-guide` §13).

## Procedure
1. `read_specs`, `read_params`, `list_objects` (they may have changed since).
2. Pick the next open checklist area (natural order: goal → geometry, part by
   part → materials → excitation/ports → monitors → domain/boundaries → mesh →
   run control → outputs) and ask one question batch. Include proposals where
   helpful.
3. On each answer: update SPECS + PARAMS (see Principles), confirm briefly
   ("Updated SPECS §Geometry and PARAMS `INNER_D = 3 [mm]`.").
4. **Build step** (geometry only) — when a part is concrete enough: say in one
   line what you will build ("Next I'll draw the inner conductor and the shield
   from `INNER_D`, `OUTER_RI`, `LENGTH` — OK?"), then on the user's OK follow
   `build-model` for that part: create/modify with `"=PARAM"` dimensions,
   `check_geometry`, `screenshot` (and `cross_section` for inner structure),
   show it. Ask what to change. Fixes go back through step 3 (PARAMS/SPECS
   first), then the model follows.
5. Repeat 2–4 until every checklist item is resolved and every geometric part is
   built. Never cap the number of rounds.
6. **Cost sanity check** before asking for approval: estimate the cell count from
   the model's bounding box (`measure` / `list_objects`) plus padding and the
   proposed cell size (per axis) and compare with `MAX_NUM_CELLS`; mention the
   order of magnitude of steps (simulated time / dt). Label it a rough estimate —
   the real one comes from `validate_setup` after setup.
7. **Final model check** (from `build-model`): `check_geometry` (valid, no
   unintended overlaps), `measure` key bodies against PARAMS, `list_bindings`,
   iso + orthogonal screenshots, `save_project`.
8. **Exit statement.** When everything is resolved, say explicitly:
   **"I think the specification and the model are complete and the simulation
   can be set up and run."** Then give a compact summary: geometry (with the
   final screenshot), materials, excitation, ports, monitors, domain/mesh, run
   length, outputs, rough cost — and ask for approval of spec + model.
9. On approval: append to `## Change Log`:
   `- <date>: specification and model approved by the user (rev N)` via
   `write_specs`.

## Later changes (re-entry)
- Update the affected sections and parameters, adjust the model (parameter
  change → `set_param`; new/removed part → `build-model`), append a Change Log
  line (`- <date>: <what changed and why>`).
- If the change affects something already set up or run, say which phase must
  be revisited (re-check setup / new run) and that current runs are archived
  automatically when the model changes. Ask for approval again when the change
  invalidates the earlier spec + model approval.

## Exit condition
The user explicitly approved specification and model together, and the
approval is logged.

## Next
`setup-simulation` (or `run-and-monitor` if only a parameter changed and the
setup is already validated).
