# Port cleanup plan (temporary — delete this file when the work is merged)

Working notes for simplifying Wavesim's ports and sources. A future session
should be able to pick this up from here. Read `CONTRIBUTING.md` first.

## Ground rules

- **Branch:** all work happens on `port-cleanup`. Merge to `master` only when
  (1) every test suite passes, (2) current functionality is verified to work,
  and (3) the user and the agent both agree. Never merge on test results alone.
- **No backward compatibility.** Old `.FCStd` documents, old `job.json` files
  and old API names do not need to keep working. Delete shims, aliases,
  legacy proxies and `onDocumentRestored` back-fills that exist only for that
  reason; do not add deprecated wrappers.
- **Keep the test suite lean.** Drop tests that only pin removed or legacy
  behaviour. Don't add tests that restate the implementation. When classes
  merge, merge their tests rather than keeping one copy per old class.
- "Legacy" in the conformal solver tests and code (`test_conformal_*`,
  `grid.py`, `mode_solver.py`) means the **staircase** path, which is still
  live. It is not a compatibility shim. Leave it alone.
- Delete this file in the final commit before merging.

## Test commands

```powershell
# Solver (Python 3.14 per wavesim_settings.json; slow tests run by default)
cd solver; & "C:\Program Files\Python314\python.exe" -m pytest -q
#   quick pass: add  -m "not slow"
# Agent
cd agent; .venv\Scripts\python.exe -m pytest -q
# Workbench API (headless FreeCAD; must end with "API TESTS: OK")
& "<FreeCAD>\bin\freecadcmd.exe" tests\run_api_tests.py
# Workbench paths
python -m unittest tests.test_workbench_paths
# Cross-component gates (see CONTRIBUTING.md): tools\check_exporter.py,
# tools\check_lumped_port.py, tools\check_spectrum.py, ...
```

## Background: what the ports actually are (from the code)

There are two solver mechanisms:

| Mechanism | Classes today | How it works |
|---|---|---|
| **A. Soft circuit injection** (Piket-May lumped element) | `LineSource`, `TEMPort`, `_ModalLaunch`, `SpicePort` (`solver/wavesim_solver/sources.py`) | Runs after the E update. Reads V over a footprint, solves for I, adds `coef·I` to E. Additive, so it needs PML behind it. |
| **B. Impedance-sheet boundary** | `ModalPort` | Runs between the H and E updates. Overwrites the ghost H outside a domain face. The face is the termination: no PML, exact at DC, co-planar sheets add together. |

Footprints are either a **line** (`p0→p1` rasterised onto E edges) or a
**mode** (a solved TEM profile). The current mapping from GUI object to solver
class:

| GUI object | Solver object |
|---|---|
| Modal Port, waveform drive | `ModalPort` (B, on the face) |
| Modal Port, SPICE drive | `SpicePort(mode=)` (A, interior plane, face forced to PML) — **not** `ModalPort` |
| SPICE TEM Port (legacy command) | `SpicePort(mode=)` — same as the row above |
| SPICE Line Port | `SpicePort(p0, p1)` (A, line) |
| Lumped Port | `LineSource` (A, line, R/L/C + V/I drive) |
| Current Port | `Magnetostatics.add_port` (magnetostatics only, unrelated) |
| *(none — Python API only)* | `TEMPort`, `mode.to_source()` → `_ModalLaunch` |

`TEMPort`, `_ModalLaunch` and `SpicePort(mode=)` use the same mechanism and
differ only in how I is obtained. A SPICE Line Port is a Lumped Port whose
current comes from ngspice.

## Target model

| Kind | GUI name | Solver | Drives |
|---|---|---|---|
| Waveguide port (domain face, terminates the line) | **Waveguide Port** | `ModalPort` (sheet) | waveform; SPICE (see Phase 2) |
| Lumped port (across a gap, interior) | **Lumped Port** | `LineSource` | none / voltage / current / SPICE |
| DC current feed (magnetostatics) | **DC Current Port** | `Magnetostatics.add_port` | current / voltage |

## Done

- [x] Created branch `port-cleanup`.
- [x] Dropped legacy-only regression tests. Each one compared the code against
  a reimplementation of removed pre-fix code. 29 tests in the affected files
  pass, including the slow ones:
  - `test_mode_solver_spacing.py`: `test_the_old_pairing_fails_that_test`,
    `test_uniform_mesh_reproduces_the_old_pairing_bit_for_bit`,
    `test_averaging_the_face_permittivity_fails_that_test`, plus helpers
    `_legacy_face_coefs`, `_with_legacy_pairing`, `_shielded_line`.
  - `test_grid_spacing_order.py`: `test_dual_for_H_is_only_first_order` and
    the old-pairing branch of `_cavity_omega`.
  - `test_modal_port_multi.py`: `test_single_port_is_bit_identical_to_the_legacy_write`,
    `_LegacyModalPort`, and the `cls=` hook on `_run_single`.
  - `test_directional_launch.py`: the "emulate old" second run in
    `test_corrected_launch_rejects_the_backward_wave` (halves a slow test).

## Phase 1 — Workbench and API: one Lumped Port, one Waveguide Port

**Status: implemented on `port-cleanup`, pending full verification and the
user's review.** Decided with the user: full rename (module, document type,
command ID, job key, API; solver class in Phase 3), and "DC Current Port".
The user also asked that the manual use only the new names and never mention
the old ones ("previously modal port" and the like).

What was done, beyond the list below:
- Shared SPICE helpers live in `wavesim_workbench/spice_drive.py` (properties,
  job fields, panel widgets), used by both ports.
- `modal_port.py` → `waveguide_port.py`, `port_modal.svg` →
  `port_waveguide.svg`, type `"WaveguidePort"`, command
  `Wavesim_AddWaveguidePort`, API `add_waveguide_port`, job key
  `waveguide_ports` (the runner's `tem_sources` fallback is gone). Internal
  names followed: `waveguide_faces`, `FAMILY_WAVEGUIDE`, family/kind token
  `"waveguide"` (port matrix, results tree, exporter, runner summary).
- `onDocumentRestored` of the waveguide port no longer back-fills properties.
- `API_VERSION` / `EXPECTED_API_VERSION` = 3; `api_catalog.json` and
  `docs/agent/TOOLS.md` regenerated (`agent/scripts/dump_api_catalog.py` under
  freecadcmd, then `agent/scripts/gen_tools_doc.py` with the agent venv).
- `tools/check_lumped_port.py` checks the SPICE drive's build (no ngspice here).
- Left for Phase 3: runner `_build_modal_port` and the solver `ModalPort`
  class name. Left for Phase 5: "legacy" wording around the table-less
  whole-face drive of the waveguide port (still live, reachable from the API).
- Manual figures updated: `waveguide-port-panel.png` and
  `waveguide-port-differential.png` retaken through the agent bridge (the
  differential one on a rebuilt shield + two pins model), `current-port.png`
  = new panel + the original 3D view, and the SPICE Line Port icon cut out of
  the composed `toolbar-groups.png` / `toolbar-solver-modes.png` artwork.
  `docs/manual/examples/manual_coax.FCStd` re-saved with Waveguide Ports.
- Pre-existing gate failures, identical on `master` (not caused by this
  work): `tools/check_exporter.py` coax "matched line: Z ~ Z_ref" and
  `tools/check_ms_conductors.py` resistance tolerances.

Original task list:

1. **Merge SPICE Line Port into Lumped Port.** Add `SPICE` to the Lumped
   Port's `Drive` enum (`wavesim_workbench/lumped_port.py`). Show the netlist,
   node and advanced fields only for that drive. Move `ensure_spice_props` and
   `_spice_common_spec` out of `spice_port.py` into a small shared helper (or
   into `lumped_port.py`). A SPICE drive has no R/L/C and no waveform.
   - Job: a lumped entry with `drive: "spice"` carries
     `netlist/nodes/sign/uic`. The runner builds the SPICE-driven line port
     from it (see Phase 3 for the solver side).
   - The port matrix refuses SPICE-driven lumped ports, as it refuses SPICE
     ports today.
2. **Delete the legacy SPICE objects.** Remove `wavesim_workbench/spice_port.py`
   (`SpiceLinePortObject`, `SpiceTEMPortObject`, their view providers, task
   panels and commands), the `Wavesim_AddSpiceLinePort` /
   `Wavesim_AddSpiceTEMPort` registrations in `InitGui.py`, the
   `find_spice_*` / `spice_*_spec` calls in `voxelize.py`, and the icon
   aliases nothing else uses. The SPICE TEM spec builder that the Modal Port
   needs moves into `modal_port.py` (or disappears in Phase 2a).
3. **Delete `wavesim_workbench/tem_source.py`** (pre-rename proxy alias) and the
   `TEMSource → ModalPort` re-stamping in `ModalPortObject.onDocumentRestored`.
4. **Rename in the GUI and API:**
   - Modal Port → **Waveguide Port**: menu text, labels, auto-labels, task
     panel title, docs. Decide whether module, class and command IDs are
     renamed too (open decision 2).
   - Current Port → **DC Current Port** (labels and menu text).
5. **Agent API** (`wavesim_workbench/api_excitation.py` and the agent MCP
   registrations in `agent/`): delete `add_spice_line_port` and
   `add_spice_tem_port`. Add `drive="spice"` (+ netlist kwargs) to
   `add_lumped_port`. Rename `add_modal_port` if the GUI name changes. Update
   `docs/agent/` and any skills that mention the old names.
6. **Tests:** rewrite `tests/api/test_excitation.py::SpicePortTests` as a
   SPICE-drive case of `LumpedPortTests`. Update `SetExcitationTests`, which
   uses `add_spice_line_port`. Update `tools/check_*` scripts that reference
   SPICE ports.
7. **Results tree** (`results.py`): SPICE results are grouped by `meta["spice"]`.
   Keep that working for SPICE-driven lumped and waveguide ports.

## Phase 2 — Waveguide Port + SPICE drives the sheet

**Status: done on `port-cleanup` (user chose option (a)).**

- Solver: `ModalPort(mode, circuit=...)`. The circuit sees the domain as a
  Thevenin source `2b` behind `Z_ref` (`b` = arriving wave, from the previous
  step's V/I record) and returns the current `I` into the domain; the sheet
  launches `a = b + Z_ref*I`. A matched source launches `Vs/2` with no
  reflection; a resistor reflects its Γ; the face stays PML-free and DC-exact.
- New `wavesim_solver/circuit.py`: `SpiceCircuit` (`connect(resistance, dt)`,
  `advance(v_thevenin, dt) -> I`, `close()`), used by `ModalPort` and by the
  now line-only `SpicePort` (its `mode=` branch is deleted).
- `spice.py` fixes found once ngspice actually ran here: finite `tstop`
  (`max_steps`, default 1e7) plus `.save` of the port branch only (ngspice 47
  refused 1e12 points), quiet ngspice console (tail kept for errors), several
  ngspice instances per process (API declared once, private DLL copy per extra
  instance), DLL preload moved from the runner into `SpiceCoupler.start`.
- Workbench: SPICE-driven waveguide ports are `waveguide_ports` entries with
  `drive: "spice"`; the conductor table stays (exactly one driven row = the
  netlist's conductor, the others terminate). Deleted: `spice_ports`,
  `spice_tem_spec`, `force_spice_bc`, the `Fields` property / `fields` API
  argument, interior-plane clamping in `_interior_position`, the
  `spice_<i>` result series and their results-tree kinds and plots.
  `pml_port_faces` -> `beam_faces` (only beams force PML now; label
  "Gaussian beam (absorbing)").
- ngspice is installed on this machine outside the repo by the new
  `tools/install_ngspice.py` (adds libsndfile/libsamplerate from the full
  build, fixes spinit's code-model path, `--set-settings`). Tests:
  `solver/tests/test_circuit_drive.py` (fake-circuit physics + real-ngspice
  cases that skip without ngspice). End to end, the coax example with a
  matched 50 ohm SPICE generator launched 1.008 V for a 2 V EMF.
- Still to check by the user in the GUI: the Waveguide Port panel in SPICE
  mode (table visible, waveform columns hidden, hint asks for one ticked row).

## Phase 3 — Solver consolidation

**Status: done on `port-cleanup` (user chose "delete").**

- Deleted `TEMPort`, `_ModalLaunch`, `TEMMode.to_source()`, `SpicePort` and the
  directional H-sheet machinery (`LineSource._lagged_current`,
  `_inject_directional_h`). `build_port_kernel` became
  `TEMMode.modal_voltage_weights(grid)` (read-back weights only; the κ /
  dual-volume injection kernel served only the deleted launchers).
- `LineSource(p0, p1, circuit=...)`: the circuit gets the line's Thevenin pair
  `(v_mid, κ/2)` and returns the injected current; `close()` releases it. The
  runner builds a SPICE-driven lumped port as
  `LineSource(circuit=SpiceCircuit(...))`.
- Solver `ModalPort` → `WaveguidePort`; runner `_build_modal_port` →
  `_build_waveguide_port`; `test_modal_port*.py` → `test_waveguide_port*.py`.
- Tests deleted: `test_tem_port_impedance.py`, `test_tem_port_nonuniform.py`,
  `test_directional_launch.py`, the `to_source` cases of
  `test_gaussian_beam.py`. Tests that used `to_source` only as a launcher now
  launch from a z0 `WaveguidePort`. New: fake-circuit `LineSource(circuit=)` ≡
  `resistance=R` (bit-exact) and argument exclusivity, in
  `test_circuit_drive.py`.

## Phase 4 — Job schema and runner cleanup (no compatibility)

- Done in Phase 1: SPICE-driven lumped ports are `lumped_ports` entries with
  `drive: "spice"`; `modal_ports` is now `waveguide_ports`; `tem_sources` is
  no longer read. `spice_ports` now holds only SPICE-driven waveguide ports.
- Done in Phase 2: `spice_ports` is gone; SPICE-driven waveguide ports are
  `waveguide_ports` entries with `drive: "spice"`.
- **Status: done on `port-cleanup`.** Removed from the runner: the flat
  source `fmax`/`amplitude` form (the demo job and the voxelize fallback
  source now write `excitation`), the `direction` → `face` derivation (`face`
  is required), bool `energy`/`dissipation` monitors (dict only; an absent
  `energy` still means `{"full": true}`), snapshot `component`/`at_z` (`field`
  and `position` required), and the `_ms_can_superpose` check for older
  solvers. Removed from the exporter: the single-component
  `snapshot_<i>_data` key.
- Kept: `conductor_id`. The table-less waveguide port still writes it from its
  live `Conductor` spin box / API `conductor_index`; whether that path stays
  is a Phase 5 question. Old result leaves in `results.py` are Phase 5.
- Keep the workbench (`voxelize.py` spec builders) and the runner in step:
  they are released together, so no version negotiation is needed.

## Phase 5 — Repo-wide legacy shim sweep

**Status: done on `port-cleanup`.**

- User decision: a waveguide port without a conductor table always drives the
  dominant mode. Removed the `Conductor` property, its panel spin box, the API
  `conductor_index` argument and the job `conductor_id` input (the solved
  mode's `conductor_id` is still reported in results).
- Deleted migrations: Domain `Spacing` → per-face; `WavesimPotentialSet`;
  snapshot `Component` → `Field` and the Field enum widening; energy-monitor
  whole-grid default on restore; lumped-port terminal property-type upgrade
  (and its gate case); excitation enum refresh; retired mode-convergence
  property stripping; Domain-first reordering; restore-time expression unlock;
  wrong-type `Conductors` cleanup.
- Defaults now match a new simulation: `ConformalPEC` on, `SubpixelSmoothing`
  off.
- Results: dropped the single-component snapshot leaf path.
- Runner: dropped solver-version checks (`progress` signature probe,
  `_SHEET_DIVERGENCE_TOL` import guard, `Magnetostatics` presence); dead
  no-Domain boundary branch in `build_job_from_document`.
- Solver: `SnapshotMonitor`/`PoyntingMonitor` `at_z` → `position`; "legacy"
  wording for the live staircase path reworded.
- Kept on purpose: `onDocumentRestored` hooks that call the same idempotent
  property setup as `__init__` (standard FreeCAD practice; removing the call
  saves nothing).
- `manual_coax.FCStd` re-saved without the orphan `Conductor` property; all
  three examples open and build a job headless.

## Open decisions (ask the user before acting)

1. ~~Phase 2 option~~ — decided: (a), done.
2. ~~Rename scope~~ — decided: full rename.
3. ~~Current Port name~~ — decided: "DC Current Port".
4. ~~`TEMMode.to_source()`~~ — decided: delete, done.

## Suggested order

Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 (Phase 2 was done second). Commit each phase separately
on `port-cleanup` and run the full suites at the end of each phase. Before
proposing the merge, do a manual FreeCAD check: create, run and view results
for a Lumped Port (R, V drive, SPICE drive), a Waveguide Port (waveform and
SPICE) and a DC Current Port, then run the port matrix.
