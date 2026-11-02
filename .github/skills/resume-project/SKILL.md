---
name: resume-project
description: 'Resume an existing Wavesim project in a new or continuing chat: list_projects, open_project, read SPECS and PARAMS, project_status, list_runs; summarize the phase reached, open questions, current results and anything archived since last time; ask where to continue. Use when the user says resume, continue, open, reopen, or names an existing project, or at the start of a session when work already exists.'
---

# Resume a project

## When to use
The user wants to continue an existing project (any phase), possibly in a fresh
chat with no memory of earlier sessions.

## Procedure
1. `list_projects` → show the projects (mark the currently open one) and let the
   user pick (skip if they named one that exists).
2. `open_project(name)` — FreeCAD opens/activates the model; PARAMS.md is
   re-checked against the Params sheet and stale runs are archived. Report any
   `archived_runs` and any drift.
3. Read the state:
   - `read_specs` — goal, open questions, Change Log (approvals, last changes);
   - `read_params` — values and validation issues, `## Sweep`. If the user says
     they edited PARAMS.md or the FreeCAD Params sheet by hand, run
     `sync_params` (the file wins) and report the drift it overwrote;
   - `project_status` — SPECS/PARAMS validity, setup summary, runs and their
     states, previews, busy flag;
   - `list_runs` — current runs and sweeps (archived ones are not listed).
   - If the model is busy or a run/sweep is in progress: `get_progress` /
     `get_sweep_progress`.
4. **Determine the phase reached** from the evidence:
   - spec + model not approved in Change Log → *Specification & model*
     (iterative; say which geometric parts are already built — `list_objects`);
   - approved but setup incomplete (no excitation/monitors, materials not
     assigned) or validation not yet approved → *Setup*;
   - run in progress → *Run*; finished run without export → *Results*;
   - exported results → *Results / iteration*.
5. **Summarize** (compact): project, mode, phase reached, open questions,
   current runs with state and key results (only from current runs — use
   `list_outputs`/`read_output` on their `summary.md` if needed), anything
   archived since last time and why (if known from the Change Log), and
   warnings (invalid PARAMS, drift, model busy). Optionally `screenshot("iso")`.
6. Ask where to continue (offer the natural next phase as the default).

## Exit condition
User chose where to continue.

## Next
The skill of the chosen phase (`spec-definition` — with `build-model` for the
geometry steps —, `setup-simulation`, `run-and-monitor`, `export-results`,
`parametric-sweep`).
