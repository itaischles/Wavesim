# Changelog

All notable changes to the Wavesim FreeCAD workbench are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and version numbers follow [Semantic Versioning](https://semver.org/):
MAJOR.MINOR.PATCH. While the version is 0.x, a MINOR bump may change
behaviour or document formats.

Add changes under Unreleased in the Added, Changed, Fixed or Removed groups.
At release time, move them into a dated version section and leave a fresh
Unreleased section above it.

GitHub release tags use the short form: v0.2 corresponds to version 0.2.0.

## [Unreleased]

### Added

- Particle tracking: a fourth solver mode that traces steady beams through the
  electrostatic field and the field of current loops, with space charge, four
  emission models, particle monitors and trajectory results
  ([manual chapter 11](docs/manual/11-particle-tracking.md)). The later manual
  chapters are renumbered.
- Tilted snapshot planes. A snapshot's Plane can now be **Custom**: a plane
  through a centre point with any normal, plus an optional "up" direction for
  the plot. It is sampled by interpolation on a square lattice of about the
  smallest cell, coarser on a strongly graded mesh so it stays about the size
  of an axis-aligned slice, wherever it crosses the domain. This works in
  full-wave,
  electrostatic and magnetostatic runs. The results window adds the in-plane
  (Fu, Fv) and through-plane (Fn) components, draws the in-plane arrows,
  outlines the geometry sectioned by the tilted plane and masks the absorber.
  The exporter labels the axes u/v and adds each sample's world x/y/z to the
  slice CSV. Scripting: `add_snapshot(normal=[nx, ny, nz], center=..., up=...)`.
  XY/YZ/XZ snapshots are unchanged.
- The AI agent supports magnetostatic simulations: `create_project` accepts
  the magnetostatic mode, the agent has tools for Set Current loops, Current
  Ports and task-panel or result-window images, and its skills cover the
  magnetostatic setup, physics and results. Sweeps add capacitance and
  inductance matrix entries to `results.csv`.
- Chained simulations: a **Chain** document runs several simulation documents
  together, in one solver process and on one time step, joined at their ports
  through a circuit of wires, resistors, inductors and capacitors written as a
  SPICE netlist ([manual chapter 14](docs/manual/14-chaining.md)). Lumped and
  Waveguide Ports gain a *Chain interface* drive, the workbench a Wavesim Chain
  toolbar and menu, and the solver `Chain`, `LinearNetwork` and a netlist
  parser, with `runner.py --chain`. The scripting API (version 4) and the AI
  agent have matching chain functions and tools.

### Changed

- Voxelisation is faster on large models, with bit-identical results. The
  conductor-surface sampler no longer falls back to matplotlib's
  point-by-point test, and once the section workers have cut a sweep's planes,
  the inside/outside test runs on several threads. On a 4-million-cell
  conformal spark-gap model this took a voxelisation from 256 s to 147 s.
- A Waveguide Port driven by a circuit now presents its own resistance,
  `circuit_resistance`, to the circuit instead of the line's reference
  impedance. It differs from `Z_ref` by the port sheet's same-step feedback,
  which the circuit now solves together with the fields (see Fixed).
- The user manual is now a set of Markdown chapters in `docs/manual/`, with
  its figures in `docs/manual/images/`, so it reads on GitHub and is kept up
  to date with the code. It has no version number of its own.
- The solver (`solver/`) and the AI agent (`agent/`) are now part of this
  repository, with their histories preserved. Wavesim always runs the bundled
  solver in `solver/`.
- The recommended FreeCAD `Mod` folder name is now `wavesim`.
- Packages and folders are renamed so each component has one clear home:
  - the workbench package `wavesim_gui` is now `wavesim_workbench`, and
    `wavesim_settings.py` is now `wavesim_workbench/settings.py`. Documents
    saved with 0.3 or earlier no longer open;
  - the solver package `wavesim` is now `wavesim_solver`, in `solver/`;
  - `runner.py`, `console_runner.py` and `exporter.py` moved into `solver/`;
  - all documentation, including the manual, is in `docs/`, with one folder
    per component;
  - the workbench tests are in `tests/` and the check scripts in `tools/`.
- The scripting API version is now 2: `export_job` no longer takes
  `wavesim_path`. An agent from 0.3 refuses to connect.
- The solver interpreter setting is now `solver_python` (environment variable
  `WAVESIM_SOLVER_PYTHON`) in the workbench settings and the agent
  configuration. It was `wavesim_python` (`WAVESIM_PYTHON`).

### Removed

- The solver-folder setting is gone: the *Wavesim repository* field in
  Settings, `wavesim_path` in the workbench settings, `job.json` and the agent
  configuration, and the `WAVESIM_PATH` environment variable (`WAVESIM_REPO`
  in `check_spectrum.py`).
- `Init.py` no longer tries to import the solver into FreeCAD's Python; it
  only ever did so to log the solver version.
- The agent no longer looks for the old `Mod\wavesim-workbench` folder.

### Fixed

- A Waveguide Port driven by a low-impedance circuit (a short or a few ohms on
  a coax) no longer goes unstable on fine or cubic meshes. The port read its
  face voltage from the previous step, which made a feedback loop that grew at
  the grid's own frequency once c·dt/h exceeded about 0.3; the circuit is now
  solved in the same step as the port's sheet. Reflection coefficients are
  unchanged.
- Lumped and Waveguide Ports compiled before the time step changed (a
  conformal run shortening its step, or a chain setting a shared one) now
  re-time themselves before the first step.
- Subpixel smoothing now treats permeability like permittivity. A cell cut by
  a magnetic body's surface used to take the volume-weighted mean of μ in
  every direction, which overstates μ for flux crossing the surface. On a
  μr = 100 rod threaded by two coils this put the mutual inductance up to 20%
  high. Flux crossing the surface now sees the harmonic mean and flux along it
  the arithmetic one, in the solver and in the voxeliser. A body with μr = 1
  now also clears a magnetic background under it, as snapped placement
  already did.
- Permittivity, permeability and conductivity now sit where the Yee grid
  uses them. Each E component's value is averaged over the box around its own
  edge, and each H component's over the box around its own face, rather than
  every component taking the value of one cell. Before, a dielectric boundary
  sat half a cell off for the components that cross it, which shifted
  resonances and port phases by a fraction of a cell. Both snapped and
  subpixel materials are affected, in the solver and in the voxeliser. Metal
  cells are left out of the snapped averages, so edges beside a conductor keep
  the dielectric's value.
- Modal (TEM) ports now measure their current on the same plane as their
  voltage. The current was read half a cell inside the port, which made every
  port report a reflection of about k·h/4 that was not there (about −32 dB at
  10 GHz with 0.5 mm cells) and shifted S21's phase by half a cell. On a line
  the grid represents exactly, |S11| now falls from 0.026 to 0.001 at 0.5 mm.
- Conformal PEC no longer slows waves along curved conductors. Cut faces too
  small for a stable run used to be enlarged to 40% of a full face, which acts
  as extra inductance: on a round coax the wave ran 0.6–1.2% slow and the line
  no longer matched its ports. Only faces below 10% are enlarged now, and the
  solver shortens the time step where a run would otherwise be unstable
  (typically to 70–85%, so runs take longer). It raises the threshold instead
  only if the step would have to drop below half. The run summary reports the
  step used, `dt_requested` holds the original, and the run keeps its
  simulated time and snapshot spacing. Documents saved earlier keep their
  stored threshold of 0.4 until it is changed in the property editor.

## [0.3.0]

### Added

- A magnetostatic solver mode, chosen in the Simulation panel next to Full wave
  and Electrostatic. It solves for the DC magnetic field of the currents you
  set up and reports each source's flux linkage, the field energy and, when
  Extract inductance is on, the inductance matrix with coupling coefficients.
  PEC expels the field (the high-frequency limit); a conductive body carries
  its DC current through its whole section. The Domain panel has its own
  magnetostatic boundary per face: Flux wall or Symmetry.
- Set Current: a DC current around a closed sketch, carried as a filament
  with an arrow showing its direction. Its mutual inductance with other
  sources is reported; its own inductance depends on the mesh and is greyed
  out in the results.
- Current Port: a DC current driven across a gap in a conductor. Pick the two
  flat faces facing each other across the gap; the gap volume is built
  automatically. Drive it by current, or by voltage (I = V/R from the
  circuit's own resistance). Its results include the circuit's inductance,
  and its DC resistance when the current returns through a conductive body.
- A "Carries current" choice on each material (Auto, Conductor, Insulator)
  decides which bodies carry a Current Port's current. Conductor makes a body
  of any conductivity a resistor in the circuit. The conductivity box now
  reaches 1e8 S/m, so copper can be entered.
- Magnetostatic snapshots of B, H, A and J, and Current Monitors that report
  the loop integral of H, a check of Ampere's law against the sources.
- An Inductance matrix result window: the sources with their currents,
  voltages, resistances and flux linkages, the inductance and coupling
  matrices, and the monitor readings. The exporter writes the same as
  `sources.csv`, `inductance_matrix_H.csv`, `coupling.csv`,
  `current_monitors_A.csv` and a heat-map.
- Scripting API: `set_solver_mode(..., "magnetostatic",
  extract_inductance=...)`, `set_domain(..., ms_boundaries=...)`,
  `add_current_loop`, `add_current_port` (current or voltage drive) and
  `carries_current=` on `create_material` / `set_material`.
- Scripting API: `capture_window` saves a task panel or a result window as a
  PNG, and `delete_setup_object` deletes a Results or Port Matrix group whole.
- A third worked example in the manual, a ring with a resistor
  (`workbench/manual/examples/manual_inductor.FCStd`).

### Changed

- The user manual is updated to v0.3 (`workbench/manual/wavesim-manual-v0.3.pdf`), with a chapter on
  magnetostatic simulations and an appendix on the scripting API, the Agent bridge and
  the results exporter. It replaces the v0.2 PDF.
- `set_monitor_path` deletes the monitor's previous path when the API generated it and
  nothing else uses it. A curve drawn by the user is kept.
- The magnetostatic mode needs a Wavesim solver with `wavesim.Magnetostatics`; an older
  one refuses the run with a message.
- The run console keeps its elapsed-time clock moving through long static
  solves, and a static run's status line says how many solves it needs, so a
  slow solve no longer looks hung.

### Fixed

- The example documents opened with nothing visible, because they had been saved
  without FreeCAD's display data.
- The Agent bridge guide denied that the bridge can read and write files. It can, at a
  path the request gives: it opens and saves documents, imports STEP files, exports jobs
  and saves images.

### Removed

- Unused PNG icons in `Resources/`.

## [0.2.0] - 2026-11-08

### Added

- A scripting API (`from wavesim_gui import api`) for simulation setup,
  materials, domain and mesh, parametric geometry, sources and ports, monitors,
  Params spreadsheet bindings, validation, previews, job export and results
  loading. Document-changing calls are undoable. See workbench/docs/API_INVENTORY.md.
- An optional Agent bridge for the Wavesim AI Agent, with an
  Agent Bridge On/Off toolbar button beside Settings. The bridge listens on
  127.0.0.1, requires a token and exposes registered scripting API operations
  rather than arbitrary Python execution. Settings include automatic startup,
  port selection and token management. See workbench/docs/AGENT_BRIDGE.md.
- A standalone results exporter for CSV, PNG, GIF and Touchstone output,
  including a summary and manifest. It supports ordinary runs and port-matrix
  results:
  `<solver-python> exporter.py <run-directory> <output-directory>`.
- Headless scripting API tests:
  `freecadcmd tests\run_api_tests.py`.
- Console-window solver execution for Run Simulation on Windows. FreeCAD
  remains usable, and the console displays status, progress, elapsed time,
  estimated remaining time and steps per second. Closing the window cancels
  the run. The progress dialog remains selectable in Settings and continues
  to be used on other platforms, for Port Matrix and for Compute Mode.
- Refresh Results, available beside the run commands and from the Results
  group's context menu, to inspect results recorded so far during console-based
  time-domain runs. Partial results and plot windows are clearly labelled.
  Impedance leaves and spectrum views are available after completion.
  Completed results replace the partial tree, and temporary files are removed.
- An electrostatic Field Along Curve monitor. Assign a sketch, select phi,
  E or D, and choose start and end vertices. Results plot the field against
  distance from the start, with Cartesian, tangential and perpendicular
  vector components and relevant line integrals.
- A Banding checkbox on snapshot plots. The number of colour-map bands is
  configurable in Settings; the default is 12.
- Electric-field lines and vector arrows on electrostatic potential snapshots,
  derived from E = -grad(phi), with controls to disable the overlays.
- Persistent voxelisation reuse when geometry, materials, mesh, background,
  subpixel and conformal settings are unchanged. The last full-wave and
  electrostatic voxelisations are cached separately and can be reused across
  Run Simulation, Port Matrix, Compute Mode and document sessions.
  Reuse can be disabled in Settings.

### Changed

- Toolbar commands create objects through the same functions as the scripting
  API, keeping scripted and interactively created objects consistent.
- Exported job.json files include origin_m, the world position of the grid
  origin. The solver ignores this metadata.
- Cross Section On/Off and Mesh Grid On/Off remain usable while task panels
  are open.
- Electrostatic progress dialogs show a percentage and estimated time
  remaining instead of an indeterminate busy indicator.
- Vector overlays on snapshots and TEM modes are easier to see.
- Material arrays in materials.npz are compressed, substantially reducing disk
  usage without changing how runs read them.
- Voxelisation is faster on models with expensive section cuts. Parallel
  workers start after a small set of sample planes is timed, and conformal
  PEC processing avoids cutting the same node planes twice. Results remain
  bit-identical to the previous sectioning path.

### Fixed

- Snapshot and mode plot checkboxes and dropdowns preserve zoom and pan.
- Switching between magnitude and component views after toggling Smooth no
  longer makes the snapshot colour bar disappear or leaves the plot unchanged.

## [0.1.0]

First public version.

[Unreleased]: https://github.com/itaischles/Wavesim/compare/v0.3...master
[0.3.0]: https://github.com/itaischles/Wavesim/compare/v0.2...v0.3
[0.2.0]: https://github.com/itaischles/Wavesim/compare/v0.1...v0.2
[0.1.0]: https://github.com/itaischles/Wavesim/releases/tag/v0.1
