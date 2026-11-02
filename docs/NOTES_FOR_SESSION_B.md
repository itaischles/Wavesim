# Notes for session B (building the Wavesim agent)

Everything the agent can do is in [TOOLS.md](TOOLS.md) (generated from the server,
87 tools). This page is what is *not* obvious from the tool descriptions.

## What exists

* MCP server `wavesim` (stdio), registered by [.vscode/mcp.json](../.vscode/mcp.json).
* FreeCAD must already be **running** with the Wavesim workbench (branch
  `agent-bridge`) and the **Agent bridge switched on** (toolbar *Agent Bridge
  On/Off*, or *Wavesim → Settings → Start the Agent bridge when FreeCAD starts*).
  There is no tool to start FreeCAD; if the bridge is unreachable every model tool
  fails with "The FreeCAD Agent bridge is not reachable ..." — ask the user.
* The token is read automatically from FreeCAD's settings on the same machine
  (`rpc_token` empty); only set it if the user moved FreeCAD's settings.

## Suggested skills / instructions

1. **First-time setup**: `check_environment` → for each failing item use its
   `fix` (mostly `set_config`); never guess paths — ask the user. Optional items
   (SPICE, ffmpeg, CUDA = not applicable) do not block.
2. **Requirements first**: `create_project`, then `write_specs` with all 13
   sections (put unknowns in *Open Questions*, ask the user), then
   `write_params` with every number the model needs. Keep the SPECS *Change Log*
   updated on every change of intent.
3. **Parametric modelling discipline**: give dimensions as `"=PARAM"` so the
   model follows PARAMS.md; change values only with `set_param`/`write_params`
   (never by re-creating geometry). Units are case-sensitive: `mHz` ≠ `MHz`.
4. **Show progress**: `screenshot` after each geometry/setup milestone (the image
   is returned to chat), `voxel_preview` before the first run of a new geometry
   (checks thin features survive the mesh).
5. **Before running**: `list_setup` + `validate_setup`; read warnings to the user
   (PML shell, overlapping bodies, unassigned solids). The cell cap is
   `MAX_NUM_CELLS` in PARAMS (`## Simulation`).
6. **Running**: `start_run` returns at once; poll `get_progress` every 10–30 s and
   report percent/ETA; the user sees the solver console window and may close it
   (→ state `cancelled`, not an error). A quick check: `steps` of a few hundred.
7. **Results**: `export_results`, then `read_output` on `outputs/<run>/summary.md`
   and `manifest.json` (via `list_outputs`) to find files; show PNG/GIF with
   `read_output` (images are returned). `load_results` puts results into
   FreeCAD's tree for the user to double-click.
8. **Iterating**: after a model change the stale runs disappear from `list_runs`
   (archived, not deleted — results in `runs/_archive`). Tell the user when
   `archived_runs` is non-empty in a result.

## Behaviour worth knowing

* **Model lock**: while a run is `exporting` or a sweep is running, every
  model-changing tool is refused ("The model is in use by ..."). Read-only tools
  work. Export of a fine model can take minutes.
* **Duration vs steps**: `start_run(duration=...)` sets the Simulation max time
  permanently (prefer binding `set_run_settings(max_time="=T_MAX")`);
  `steps=N` overrides the step count for that run only. With neither, steps =
  max time / CFL dt.
* **Mesh**: `set_run_settings(max_frequency=...)` re-derives the cell size
  (cells per wavelength, default 20); `set_mesh` sets it explicitly. The domain
  auto-sizes to the material-assigned bodies + per-face `spacing`; the PML is
  **inside** the box (its outer `pml_cells`). Geometry that should run into the
  absorber (feed lines) needs `spacing` 0 on that face.
* **Electrostatic mode**: no sources/ports/time; conductors via `set_potential`
  (PEC bodies only); probes are ignored; snapshots take `field='phi'|'E'|'D'`;
  results are the capacitance matrix, charges and slices.
* **Ports**: `add_modal_port` (waveform-driven TEM; the face becomes the port);
  `add_lumped_port` (R/L/C, terminals as object + selector or two points);
  `run_port_matrix` needs ≥ 2 matrix-capable ports and gives Z and S (S derived
  from Z, Z0 = 50 Ω unless `export_results(z0=...)`).
* **Selectors** for edges/faces are declarative (`{"parallel_to": "z"}`,
  `{"at_z": 1.6}`, `{"near_point": [...]}`); fillet/chamfer report how many edges
  matched.
* **Undo**: each model-changing call is one FreeCAD undo step (the user can Ctrl+Z).
* **Labels must be unique**; objects are referenced by label.
* **Sweeps**: one parameter, explicit values (from `## Sweep` or `values=[...]`);
  each point is a full run + export; `summary.md` + `results.csv` (all numeric
  `summary.json` fields per point) in the sweep folder; PARAMS.md restored.
* **Errors** are prefixed (`[ApiError]`, `[UsageError]`, ...); see TOOLS.md.
* **Save**: geometry/setup changes live in the open FreeCAD document; call
  `save_project` at milestones. Runs never depend on the saved file (the job is
  exported from the live document), but an unsaved model is lost if FreeCAD is
  killed (FreeCAD then offers *Document Recovery* on its next start).
* **MCP server restarts**: background jobs are tracked in memory. After a restart
  a run that was still `exporting`, a port matrix between drives, or a sweep is
  reported `failed` ("interrupted"); a solver already running in its console
  finishes normally and is picked up by `get_progress`. After an interrupted
  sweep, compare PARAMS.md with the sweep's `PARAMS.base.md`.
* **Bridge queue**: calls run one at a time in FreeCAD. A call that waits longer
  than the bridge timeout (900 s, e.g. behind a very long voxelization) is
  dropped, never executed late, and reported as `[Timeout]`.

## Known gaps / limitations

* The modal-port **"Compute Mode"** button (TEM mode preview) has no tool. The
  `voxel_preview` tool is different: it renders the voxelized materials on a
  slice (the prompt's "Compute Mode voxel preview" was interpreted this way).
* Not bindable to PARAMS (value is read once): fillet radius / chamfer size,
  extruded-polygon vertices, `transform` arguments.
* The fingerprint covers material-assigned geometry and the Simulation tree; the
  *geometry* of a monitor's path object (voltage/current/field-line curve) is not
  hashed (the link is) — editing that curve does not archive runs.
* SPICE ports are wired through but untested here (no ngspice/PySpice on the
  build machine); MP4 export untested (no ffmpeg).
* Runtime estimates in `validate_setup` assume 1e8 cell-updates/s; calibrate with
  `throughput=` from a previous run (cells × steps / wall_time_s).
* Only one sweep parameter at a time; no nested sweeps.
* The Settings dialog still offers a CUDA backend although Wavesim removed it
  (left unchanged on purpose: GUI behaviour must not change); the agent config
  only accepts auto/numba/numpy.
* Port-matrix drive folders are `drive_0`, `drive_1`, ... (what the existing
  assembler reads).
* Running headless (`freecadcmd`) prints a pre-existing
  `Init.py ... WAVESIM_PATH is not defined` warning; harmless.

## Verified (end-to-end, through MCP only, FreeCAD GUI open)

`scripts/smoke_e2e.py`: coax (cylinders + boolean cut matching
`manual_coax.FCStd`, PARAMS-bound dimensions, modal ports, probe, snapshot, energy
monitor) → validate → screenshot + voxel preview → 300-step run in the console
window → progress polling → export (CSV `t_s` first, GIF, `.s1p`) → load results →
`set_param` archives the run and updates INDEX.md → cancel kills the solver (no
orphan python) → 2-point sweep (PARAMS restored, sweep not self-archived) →
electrostatic parallel-plate capacitor (C_mutual 1.03 pF vs ideal 0.885 pF +
fringing). A 2-port matrix run on the coax exported `.s2p`, S and Z CSVs and loaded
into FreeCAD's tree. Dimension mismatch (`length="=FMAX"`) and paths outside the
project are refused; the GUI stayed responsive during job export.
