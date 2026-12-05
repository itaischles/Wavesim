---
name: parametric-sweep
description: 'Define, approve, run and present a one-parameter Wavesim parametric sweep over any PARAMS value: choose parameter and explicit values, write the PARAMS Sweep section, estimate total runtime, get approval, run_sweep, monitor with get_sweep_progress, present summary.md and results.csv and per-point plots. Use when the user wants to vary a dimension, material or excitation value over several runs, compare designs, or study sensitivity.'
---

# Parametric sweep

## When to use
The user wants results for several values of one parameter. The base setup must
already validate (`setup-simulation` done); ideally one single run has finished
(gives a calibrated runtime).

## Limits (tell the user when relevant)
- One parameter per sweep, explicit value lists only (no ranges evaluated by the
  tool, no nested/multi-parameter sweeps) → for a range, *you* compute the
  explicit list (e.g. 5 values from 4 to 6 mm) and show it.
- No sweep comparison plot tool: when the user wants comparison plots (or SPECS
  asks for them), issue the *Missing tool* report, then offer the workaround
  (sweep `summary.md`, `results.csv` as a table, per-point plots one by one) for
  the user to accept.
- A sweep point may change geometry; values that are not live-bound (fillet
  radius, chamfer, polygon vertices, transforms) are **not** swept effectively —
  refuse such a parameter and explain.

## Procedure
1. **Define** with the user (one batch): parameter (must exist in PARAMS and be
   numeric — `get_param`), values (explicit list or range + count → list), unit,
   which outputs to compare (from SPECS Required Outputs or the run summary
   metrics), steps/duration per point (default: same as a normal run).
2. Check that the parameter actually drives something: `list_bindings` shows the
   bound properties using it.
3. **Write the sweep to PARAMS**: `read_params`, then `write_params` with the
   `## Sweep` section `NAME = [v1, v2, v3] [unit]` (a sweep line may omit the
   description). Update SPECS `## Run Control` + `## Change Log` (`write_specs`).
4. **Estimate cost**: `validate_setup` (with `throughput` from a previous run if
   known) → single-run runtime × number of points (+ export time per point).
   If the swept value changes the domain or mesh (a size, `F_MAX`, a cell size),
   say how cells and runtime scale for the extreme values and check that the
   largest point stays below `MAX_NUM_CELLS` by estimation. Do not temporarily
   `set_param` the extreme value just to validate it: changing the model
   archives the current runs.
5. **Approval gate**: show parameter, values with units, points, per-point and
   total estimated runtime, which outputs will be compared. Ask for explicit "go".
6. `run_sweep(param?, values?, unit?, steps?, duration?, export=true)` → returns a
   `sweep_id`. Explain: each point is a full run + export in its own console
   window, sequentially; **model changes are refused while the sweep runs**;
   **PARAMS.md is restored to its base values afterwards**; closing a console
   cancels that point.
7. **Monitor** with `get_sweep_progress(sweep_id)` — points done/total, each
   point's state and percent. Same polling etiquette as `run-and-monitor` (no
   tight loops; report on request). `cancel_run(sweep_id)` cancels the whole
   sweep — only with the user's consent.
8. **Present** when finished: `read_output` on the sweep `summary.md` and
   `results.csv` (paths from `get_sweep_progress`); tabulate the compared
   outputs vs parameter value with units; show the most relevant per-point plots
   (`list_outputs(<point run_id>)` → `read_output`), e.g. the S11 or impedance
   plot of each point. Static runs put their matrices in `results.csv` as
   columns such as `electrostatic.capacitance.mutual[A,B]` and
   `magnetostatic.inductance.matrix[A,B]`, next to
   `magnetostatic.sources.<name>.resistance` and `.flux_linkage`. State the
   trend in one or two sentences.
9. `read_params` to confirm the base values are back. If the sweep was
   interrupted (MCP server restart), compare PARAMS with the sweep's
   `PARAMS.base.md` (`read_output`) and restore with `write_params` if needed.
10. Log in SPECS `## Change Log`.

## Exit condition
Sweep finished and presented (or cancelled with the user's decision).

## Next
`spec-definition` (pick a design value → `set_param`), another sweep, or close.
