---
name: export-results
description: 'Export and present the results of a finished Wavesim run or port matrix: export_results (CSV, PNG plots, GIF animations, Touchstone sNp, capacitance, inductance), load_results into FreeCAD, list_outputs, show key plots in chat with read_output, summarize numbers against the Required Outputs in SPECS, point to summary.md and outputs/INDEX.md, offer next steps. Use when a run has finished, or the user asks for results, plots, S-parameters, impedance, capacitance, inductance, resistance or files.'
---

# Export and present results

## When to use
A run (or port matrix) is `finished`, or the user asks for its results.

## Rules
- Only current runs: confirm the run is listed by `list_runs`. Never read or
  quote anything under `runs/_archive` or `outputs/_archive`, nor numbers you
  remember from an archived run. If a run was archived, say so and offer a re-run.
- Use the paths returned by `list_outputs` — never construct file names.
- State units for every number.

## Procedure
1. `list_runs` → the run is current and `finished`.
2. `export_results(run_id, z0?, mp4?)` — `z0` only if SPECS asks for a reference
   impedance other than 50 ohm; `mp4` only if the user wants MP4 and ffmpeg is
   available (`check_environment`). Report `archived_runs` if present.
3. `load_results(run_id)` — results appear in FreeCAD's tree (Results group /
   Port Matrix); tell the user they can double-click result nodes to plot them.
4. `list_outputs(run_id)` → files with kind and description.
5. `read_output` on `outputs/<run folder>/summary.md` (path from `list_outputs`):
   read **Warnings** and **Errors** first and pass them on (e.g. "record not
   decayed → spectra smeared → longer run").
6. **Show key plots** (images are returned by `read_output`): pick the ones that
   answer the Required Outputs — e.g. port impedance Bode, `*_s_db.png`, probe
   spectrum, snapshot peak PNG / GIF, `capacitance_mutual.png`,
   `inductance_matrix.png`, static slice PNGs, mode plots.
   Typically 2–5 images; offer the rest.
7. **Numbers**: read the relevant CSVs (`read_output`, use `offset` for long
   files) — e.g. `sparams/*.sNp` or S CSV, `csv/*_impedance.csv`,
   `capacitance_matrix_F.csv`, `charges_C.csv`, `sources.csv`,
   `inductance_matrix_H.csv`, `coupling.csv`, `current_monitors_A.csv`. Quote
   values at the frequencies /
   conditions SPECS asks for; note that missing frequencies mean "no data"
   (outside the excited band), not zero.
8. **Summarize against SPECS `## Required Outputs`** (`read_specs`): one line per
   required item → value/plot, or "not available — why" (missing tool → template).
   Compare with expectations/analytic estimates the user gave, labelled as such.
9. Point to `outputs/<run folder>/summary.md` and `outputs/INDEX.md` for the full
   file list. If the user wants a current run set aside (e.g. a quick check),
   `archive_run(run_id)` moves it to `_archive` (nothing is deleted; never a
   running one).
10. Append to SPECS `## Change Log`: `- <date>: run <run_id> exported (key result)`.
11. **Next steps** — offer: refine (mesh/run length → `spec-definition`),
    parametric sweep (`parametric-sweep`), another configuration, or close
    (`save_project`).

## Interpretation notes (from ../docs/agent/OUTPUT_FORMATS.md)
- Spectra are un-windowed; an undecayed record gives a warning and smeared
  resonances → longer run.
- Lumped-port Z includes the mesh-dependent gap capacitance `C_cell`.
- Port-matrix Z is at the port planes; nothing is de-embedded. S is derived from
  Z with real `z0` (default 50 ohm).
- Snapshot GIFs animate one component (named in `manifest.json`); the dashed
  rectangle marks the PML boundary.
- H-derived time series are sampled at (n−½)·dt (spectra correct for this).
- Magnetostatic: never quote a Set Current loop's self-inductance (summary.md
  warns which entries); say whether a port's inductance is `dc` (current
  through a conductive body, includes the internal part) or `hf` (PEC only);
  the value depends on the box boundaries (flux wall low, symmetry high) —
  give the bracket if both were run. Check each current monitor against the
  source currents it encloses (a few % off for a circle is expected).

## Exit condition
Required Outputs answered (or gaps reported), user chose the next step.

## Next
`parametric-sweep`, `spec-definition` (changes), or end of session.
