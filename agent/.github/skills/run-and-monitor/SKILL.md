---
name: run-and-monitor
description: 'Start an approved Wavesim solver run (single run or N-port port matrix) in its visible console window and monitor it: start_run / run_port_matrix, get_progress (percent, elapsed, ETA, state), stuck detection, cancel_run, handling of failed and cancelled runs. Use when the user says go / run / start the simulation, asks for run status or progress, wants to stop a run, or a run failed or was cancelled.'
---

# Run and monitor

## When to use
- The user gave an explicit "go" after the `setup-simulation` gate (validation
  summary + cost shown). If not, go back and get it — never start without it.
- The user asks "status?", "how far is it?", "stop it".

## Procedure

1. **Run details** (one short question): run name (short, e.g. `baseline`,
   `quick_check`) and length:
   - full length from `T_MAX` (default; steps = max time / CFL dt), or
   - a quick check with `steps` of a few hundred (Proposal for a first run of a
     new geometry: catches setup errors in seconds/minutes).
   Do **not** pass `duration` unless the user wants to change the max time
   permanently — prefer `set_param("T_MAX", ...)` so it stays in PARAMS.
   Electrostatic and magnetostatic runs have no time axis: skip the length
   question and pass neither `steps` nor `duration`; `percent` covers the
   solves, and `last_status` says how many there are.
   **Approval gate:** if no "go" was given for exactly this run (same setup,
   same length), call `validate_setup` now, show errors/warnings and the cost
   for the chosen length (cells, memory, dt, steps — for a `steps` override,
   runtime ≈ estimate × steps / estimated steps) and ask for an explicit "go".
   Only then start.
2. **Start**:
   - single run: `start_run(run_name, steps?)`;
   - port matrix (Z/S of ≥ 2 ports): `run_port_matrix(run_name, ports?, steps?)`
     — one console run per driven port, sequentially.
   Both return at once with a `run_id`. If the result lists `archived_runs`, say
   so. If it is refused by validation, show the errors and go back to
   `setup-simulation`.
3. **Tell the user**: the run first *exports* (FreeCAD voxelizes the model; model
   changes are refused meanwhile, can take minutes on fine grids), then a
   **separate solver console window** opens; **closing that window stops the
   run** (state `cancelled`, not an error). They can keep working/asking.
4. **Monitor** with `get_progress(run_id)`: report `state`, `percent`,
   `elapsed_s`, `eta_s` (as minutes/seconds) and `last_status` in one line.
   - You have no way to wait between calls: do **not** call `get_progress` in a
     tight loop. Check once right after starting, once more after other useful
     work (e.g. explaining what will be exported), then report and tell the user
     to ask for an update any time ("status?").
   - When the user asks for status: call `get_progress` once and report.
   - **Stuck detection**: if `percent` and `last_status` are unchanged across 3
     status checks spread over a period much longer than the expected time per
     percent, or `state` stays `exporting`/`starting` for far longer than
     expected, tell the user and ask whether to `cancel_run(run_id)`. Never
     cancel without their consent.
5. **Outcomes**:
   - **finished** → hand off to `export-results` (directly, no extra question).
   - **failed** → show `error_tail` (verbatim, trimmed), explain the likely cause
     in plain terms (check `wavesim-physics-guide` → common failure modes) and
     propose a fix as a spec / PARAMS / setup change. No code workarounds.
   - **cancelled** → confirm "the run was cancelled (console closed or
     cancel_run)" and ask what next: re-run, change something, or stop.
   - `[Timeout]` / bridge errors during export → `project_status`, then retry or
     ask the user to check FreeCAD.
6. After an MCP server restart, a run that was `exporting` or a port-matrix
   between drives is reported `failed` ("interrupted"); a solver already running
   in its console finishes and is picked up by `get_progress`. Explain this if it
   happens.
7. Calibrate later estimates: after a finished run, note
   `cells × steps / wall_time_s` (from the export's summary metadata) as the
   `throughput` for future `validate_setup` calls.

## Exit condition
Run is finished (→ export), or cancelled/failed and the user decided what next.

## Next
`export-results` on finished; `spec-definition` / `setup-simulation` for fixes.
