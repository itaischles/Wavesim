# Project layout

Every path is produced by `wavesim_agent_mcp/paths.py`; no tool accepts an output
path from the agent. Read access (`read_output`, `import_step`) is restricted to
the current project folder (no `..`, no absolute paths elsewhere, no links out).

```
<projects_root>/
  <project_slug>/                         lowercase [a-z0-9_-]
    SPECS.md                              write_specs (required sections)
    PARAMS.md                             write_params / set_param  -- SOURCE OF TRUTH
    model/<project_slug>.FCStd            the FreeCAD model (save_project)
    previews/<NN>_<view>.png              screenshot (01_iso.png), voxel_preview (02_voxels_y.png)
    runs/<YYYYMMDD-HHMM>_<run_name>/      one run (start_run)
    runs/<YYYYMMDD-HHMM>_<run_name>/drive_<k>/   port-matrix drives (run_port_matrix)
    runs/_archive/<same names>/
    sweeps/<YYYYMMDD-HHMM>_<param>/       one sweep (run_sweep)
      sweep.json  PARAMS.base.md  summary.md  results.csv
      <PARAM>=<value><unit>/              each point is a full run folder
    sweeps/_archive/...
    outputs/<run folder name>/            export_results (see OUTPUT_FORMATS.md)
    outputs/<sweep folder>/<PARAM>=<v>/   sweep point exports
    outputs/_archive/<run folder name>/
    outputs/INDEX.md                      table of current runs (regenerated)
    log/actions.jsonl                     every MCP tool call (automatic)
    imports/                              (user-created) STEP files for import_step
```

* `run_name` and labels are slugified (`"Base line"` → `base_line`); collisions get
  `-2`, `-3`, ... (also against names already used in `outputs/`).
* **Run id** = the run folder relative to the project, with `/`:
  `runs/20261102-1040_baseline`, `sweeps/20261102-1100_inner_d/INNER_D=5mm`.
  A sweep id is the sweep folder (`sweeps/20261102-1100_inner_d`).
* Outside a project, tool calls are logged to
  `%APPDATA%\wavesim-agent\log\actions.jsonl`.

## Run folder

| File | Written by | Content |
|---|---|---|
| `run_state.json` | MCP server | `run_id, kind (run, matrix, matrix_drive, sweep_point), state (exporting, starting, running, finished, failed, cancelled), pid, created_at, started_at, finished_at, steps, mode, solver, cancel_requested, error, export_warnings, grid` |
| `PARAMS.snapshot.md` | MCP server | PARAMS.md at run start |
| `fingerprint.json` | MCP server | see below |
| `job.json`, `materials.npz` | FreeCAD (`export_job`) | solver job (schema in the workbench's `runner.py` docstring) |
| `run.log` | console wrapper | everything the runner printed (`PROGRESS n/N`, `STATUS ...`, `DONE ...`, tracebacks) plus `[wrapper] ...` lines |
| `exit.json` | console wrapper | `{returncode, finished_at, wall_s}` when the runner exits by itself |
| `results.npz`, `summary.json` | runner.py | raw results and summary |

States: `exporting` (FreeCAD is voxelizing the job; the model is locked),
`starting` (console launched, no output yet), `running`, `finished`, `failed`
(non-zero exit with a traceback; `error_tail` in get_progress), `cancelled`
(console window closed or `cancel_run`).

## Fingerprints and automatic archiving

`fingerprint.json`:

```json
{"version": 1,
 "params": {"INNER_D": 6.0, "FMAX": 8000000000.0, ...},
 "model_hash": "<sha256>", "setup_hash": "<sha256>",
 "versions": {"harness": "0.1.0", "workbench": "0.2.0.dev0", "api": 1},
 "excluded_params": []}
```

* `params`: resolved PARAMS values (storage units).
* `model_hash`: geometry digest of every material-assigned body (topology counts,
  volume, area, bounding box, rounded vertices, surface types) plus its Wavesim
  body properties (potentials, refinement). Computed by the workbench's
  `model_fingerprint` without voxelizing; stable across save/reopen.
* `setup_hash`: every object of the Simulation tree (materials, domain, sources,
  ports, monitors) and the simulation settings; loaded results and view state
  (cross-section) are excluded.

**When:** after every model-changing tool, `write_params`/`sync_params`/`set_param`,
`save_project`, `open_project`, and before `list_runs`, `start_run`,
`export_results`, the server computes the current fingerprint and compares it with
every run's. A run is **stale** when a hash or version differs or any parameter
value differs. Stale runs move — folder and matching `outputs/` folder — into
`runs/_archive/` and `outputs/_archive/`; nothing is ever deleted; a run that is
exporting/starting/running is never moved. `outputs/INDEX.md` is then regenerated
(current runs only: id, date, solver, steps, duration, state, key outputs). This
also catches changes the user makes directly in FreeCAD.

**Sweeps** are compared through `sweep.json`'s `base_fingerprint`, taken before the
sweep with the swept parameter in `excluded_params`, so the points never archive
each other; PARAMS.md is restored after the sweep. A stale sweep is archived as a
whole folder.
