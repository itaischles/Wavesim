# Missing tools and known limitations

Capabilities the Wavesim agent (`.github/agents/wavesim.agent.md` and
`.github/skills/`) cannot provide with the current MCP tools, documentation
mismatches, and known limitations of the tool layer. Each item says what the
agent does meanwhile.

## Missing capabilities

| # | Missing tool / capability | Why it matters | Suggested inputs / outputs | Agent behaviour meanwhile |
|---|---|---|---|---|
| 1 | **Blocking progress wait** — e.g. `get_progress(run_id, wait_s=30)` / `get_sweep_progress(..., wait_s=...)` that returns when the state/percent changes or after `wait_s` | The agent's tool set has no sleep/wait; it cannot poll a run every 10–30 s without spinning | `wait_s` (≤ 120), returns the same payload plus `changed: bool` | Checks once or twice after starting, then reports on request ("status?"). Stuck detection is approximate. |
| 2 | **Modal-port "Compute Mode"** (TEM mode solve + preview + Z0 before a run) | Lets the user verify the port mode/impedance before spending a run | `compute_port_mode(port)` → image + Z0 per conductor | Uses a short `steps` run; mode plots appear in the export (`mode_<port>_<mi>.png`). |
| 3 | **Loft / sweep along path / revolve / sketch-based solids** | Horns, tapers with arbitrary profile, bent lines, helices | `create_loft(profiles)`, `create_revolve(points, axis, angle)`, `create_sweep(profile, path)` | Missing-tool report; offers approximation (cone/wedge/boolean/array) or STEP import, user decides. |
| 4 | **Far-field / radiation pattern, frequency-domain (DFT) field monitors, flux through a surface** | Antenna gain/directivity, field maps at one frequency, transmitted power | `add_farfield_monitor(freqs)`, `add_dft_monitor(plane, freqs)`, `add_flux_monitor(box/plane)` | Missing-tool report; offers time-domain snapshot GIFs / probes. |
| 5 | **Sweep comparison plots** (one plot overlaying a quantity — e.g. \|S11\| — across sweep points) | Comparing a quantity across sweep points at a glance | `export_sweep(sweep_id, quantity)` → PNG + CSV | Missing-tool report, then (if accepted) `results.csv` as a table and per-point plots one by one. |
| 6 | **Multi-parameter / nested sweeps** | Design-space studies | `run_sweep(params={A:[..], B:[..]})` | One parameter at a time. |
| 7 | **SPICE netlist authoring** | SPICE ports need a netlist file; the agent may not write files | `write_netlist(name, content)` restricted to `<project>/spice/` | Asks the user to provide the netlist inside the project. |
| 8 | **Copy a STEP file into the project** | `import_step` only reads inside the project; the user must copy files by hand | `import_step(source_path=...)` copying into `imports/` (with consent) | Asks the user to copy the file to `<project>/imports/`. |
| 9 | **Start FreeCAD / switch on the bridge** | First-time setup and recovery after FreeCAD closes | `start_freecad()` using `freecad_bin` | Asks the user. |
| 10 | **Plot the excitation waveform vs time / spectrum** (GUI has it) | Checking bandwidth vs `F_MAX` before a run | `plot_excitation(object)` → image | Explains the waveform parameters in words. |
| 11 | **Bindable fillet radius, chamfer size, extruded-polygon vertices, transform** | Rule "every number from PARAMS, bound" cannot be fully honoured | Re-create the feature on PARAMS change, or vertex expressions | Prefers bindable alternatives; otherwise missing-tool report and the unbound current value only if the user accepts (recorded in SPECS). Sweeps refuse such parameters. |
| 11b | **Expressions for integer/ratio settings** (`pml_cells`, `cells_per_wavelength`, `cells_per_feature`, `max_grading`, `curvature_refinement`, `refine_body` cells, snapshot `every_n_steps`) | Same rule; these arguments accept plain numbers only | Accept `"=NAME"` with a `[-]` parameter | Tries `bind_param` on the property shown by `get_object`; if refused, missing-tool report + user decision. |
| 11c | **Charge unit in PARAMS** (`C`, `nC`, `pC`, `fC`) | `set_potential(charge=...)` for floating conductors cannot come from PARAMS | Add charge to the unit whitelist and to `set_potential` binding | Missing-tool report; current value only if the user accepts. |
| 12 | **Dispersive / anisotropic materials** | Metals at optical frequencies, ferrites, plasmas | `create_material(model="drude", ...)` | Missing-tool report. |
| 13 | Solver performance settings (numba thread count, voxelisation process count) | Manual mentions them; long runs | `set_config("threads", N)` | Not offered. |

## Documentation mismatches in `docs/TOOLS.md` (generated from the workbench docstrings)

| # | Where | Problem | Workaround in the skills |
|---|---|---|---|
| D1 | `add_source`, `add_gaussian_beam`, `set_excitation`, ports | "waveform dict (see module doc)" — the module doc (keys per waveform type) is not in TOOLS.md | `setup-simulation` and `spec-definition/references/capabilities.md` carry the table from the workbench `api_excitation.py` docstring (`gaussian`, `gaussian_sine`, `sine`, `sinusoid`, `rect`; `fmax`, `frequency`, `amplitude`, `phase`, `ramp_cycles`, `start_time`, `rise_time`, `flat_time`, `fall_time`). |
| D2 | `modify_object` | refers to `get_object_props` — the tool is `get_object` | Skills name `get_object`. |
| D3 | `configure_port_matrix` | refers to `export_port_matrix_jobs` — the tool is `run_port_matrix` | Skills name `run_port_matrix`. |
| D4 | `create_material` | accepts any `eps > 0`; the GUI panel enforces `eps ≥ 1` | Physics guide notes it. |
| D5 | Waveform defaults | sources/ports default to a 30 GHz Gaussian, the Simulation `max_frequency` defaults to 1 GHz | Skills always pass `fmax="=F_MAX"` explicitly. |
| D6 | Manual vs tools | Manual says the port matrix gives Z/Y only; the harness exports S and `.sNp` (Z0 = 50 Ω default). Manual lists a CUDA backend (removed). Manual cell cap 10 M vs `MAX_NUM_CELLS`. | Physics guide records the discrepancies. |

## Possible bugs observed

| # | Observation | Impact |
|---|---|---|
| B1 | With `WAVESIM_AGENT_CONFIG` pointing to a fresh, empty config and a new empty `projects_root`, `list_projects` still reports `current: "smoke_capacitor"` — the current project is restored from `%APPDATA%\wavesim-agent\server_state.json`, which is not scoped to the config file and not checked against `projects_root`. | A first-time setup test (or a user switching projects roots) sees a "current" project outside the configured root. The `resume-project` skill always lists/opens explicitly, so the agent is not misled. |

## Known limitations of the tool layer

* **Not bindable to PARAMS** (value read once): fillet radius / chamfer size,
  extruded-polygon vertices, `transform` arguments (see items 11–11c).
* **Fingerprint scope:** it covers material-assigned geometry and the Simulation
  tree; the *geometry* of a monitor's path object (voltage/current/field-line
  curve) is not hashed (the link is), so editing that curve does not archive runs.
* **SPICE ports** are wired through but untested (no ngspice/PySpice on the
  build machine); **MP4 export** untested (no ffmpeg).
* **Runtime estimates** in `validate_setup` assume 1e8 cell-updates/s; calibrate
  with `throughput=` from a previous run (cells × steps / wall_time_s).
* **CUDA:** FreeCAD's Settings dialog still offers a CUDA backend although Wavesim
  removed it; the agent config only accepts `auto`/`numba`/`numpy`.
* **Port-matrix drive folders** are `drive_0`, `drive_1`, … (what the workbench's
  assembler reads).
* **MCP server restarts:** background jobs are tracked in memory. A run that was
  still `exporting`, a port matrix between drives, or a sweep is reported
  `failed` ("interrupted"); a solver already running in its console finishes and
  is picked up by `get_progress`. After an interrupted sweep, compare PARAMS.md
  with the sweep's `PARAMS.base.md`.
* **Bridge queue:** calls run one at a time in FreeCAD; a call waiting longer than
  the bridge timeout (900 s, e.g. behind a long voxelization) is dropped, never
  executed late, and reported as `[Timeout]`.
* Running headless (`freecadcmd`) prints a harmless `Init.py ... WAVESIM_SOLVER_PATH is
  not defined` warning.
