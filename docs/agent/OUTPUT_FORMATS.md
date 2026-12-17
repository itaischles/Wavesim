# Wavesim export output formats

This document describes what `exporter.py` writes, so that an agent can find a
result and interpret it correctly without reading code. `exporter.py` sits next
to `runner.py` in the Wavesim workbench.

The exporter turns one **run folder** into a fixed tree of plain files: CSV,
Touchstone, PNG, GIF, Markdown and JSON. In a project, that tree is
`outputs/<run folder name>/` (see the harness project layout).

```
<solver_python> exporter.py <run_dir> <out_dir> [--z0 50] [--project-slug NAME] [--mp4]
```

| argument | meaning |
|---|---|
| `run_dir` | A run folder (`results.npz`, `summary.json`, `job.json`, optionally `PARAMS.snapshot.md`, `run_state.json`, `exit.json`, `run.log`). It can also be a **port-matrix** folder that holds `drive_<k>` subfolders (see below). |
| `out_dir` | Where the export goes. It is created if it does not exist. Files listed in an existing `manifest.json` from an earlier export are deleted first. No other files are touched. |
| `--z0` | Real reference impedance for every derived S-parameter, in ohm. Default 50. |
| `--project-slug` | Base name of the Touchstone file. It is slugified. By default it is the folder above `runs/` or `sweeps/` in the run path; if there is none, it is the run folder name. |
| `--mp4` | Also write MP4 animations. This works only if `ffmpeg` is on PATH. Otherwise the MP4s are skipped and a note is added to `summary.md` and `manifest.json`. |

**Exit codes:**
- `0`: `summary.md` was written. Some items may still have failed; they are
  listed under *Errors*.
- `2`: the input is unusable, for example there is no `results.npz` and no
  `drive_<k>` folders, or `--z0 <= 0`.

**Last stdout line:** `EXPORTED <n> files`. `<n>` counts every entry in
`manifest.json`, including `summary.md` and `manifest.json` themselves.

**Robustness:** each item (a probe, a snapshot, a port, and so on) is exported
on its own. If one item fails, the export continues and the failure is recorded
under *Errors* in `summary.md` and in `manifest.json["errors"]`. Missing data
is skipped without an error.

## 1. Directory layout

```
<out_dir>/
  summary.md          human/LLM-readable overview (start here)
  manifest.json       machine-readable list of every file + errors/warnings
  csv/                time series, spectra, impedances, tables, slices, lines
  plots/              PNGs (time series, spectra, Bode, |S|, modes, slices)
  animations/         GIF (and optional MP4) per time-domain snapshot
  sparams/            Touchstone .sNp, S-parameter CSV, zmatrix.csv
```

The fastest way to find something is to read `manifest.json["files"]`. Each
entry is `{"path", "kind", "description"}`, and `path` is relative to
`out_dir` and uses forward slashes.

## 2. Labels (file stems)

Every exported item gets a **label**: lowercase `[a-z0-9_-]`, where any other
run of characters (including spaces) becomes `_`. A collision gets `-2`,
`-3`, and so on. The label starts with a prefix that says what kind of item it
is. `<name>` is the user's object name from `summary.json`.

| label | source in results.npz | what it is |
|---|---|---|
| `energy` | `energy_*` | Total EM energy of the whole grid (including PML) |
| `energy_interior` | `energy_interior_*` | Energy of the grid without the absorber cells |
| `dissipation`, `dissipation_interior` | `dissipation*_*` | Ohmic power `Σσ\|E\|²dV` |
| `probe_<name>` | `probe_<i>_*` | Point field probe (one component) |
| `voltage_<name>` | `voltage_<i>_*` | Line integral `V = ∫E·dl` |
| `current_<name>` | `current_<i>_*` | Loop integral `I = ∮H·dl` |
| `waveguide_<name>` | `port_<si>v/i_*` | Waveguide port V(t)/I(t) |
| `lumped_<name>` | `lumped_<i>v/i_*` | Lumped port V(t)/I(t) (any drive) |
| `snapshot_<name>` | `snapshot_<i>_<comp>_data` | Field plane: an animation (FDTD) or a static slice (electrostatic or single-frame) |
| `line_<name>` | `line_<i>_*` | Electrostatic field sampled along a curve |
| `mode_<port>_<mi>` | `mode_<si>_<mi>_*` | Solved TEM port mode |
| `drive_<k>_<family>_<name>` | `drive_<k>/results.npz` | Port-matrix raw V/I for each drive |

## 3. CSV conventions (all CSVs)

- The first line is a header. There are no comment lines.
- The separator is `,` and the decimal point is `.`. Numbers use `%.10g`.
  Booleans are `true`/`false`. An empty cell means "not applicable or unknown".
  Strings that contain a comma are double-quoted.
- All values are **SI**: s, Hz, m, V, A, ohm, F, H, J, W, V/m, A/m, W/m², C/m².
  The unit is in the column name, for example `Ez_V_per_m` or `energy_J`.
- Coordinates are in the **solver frame** (metres). The origin is the
  simulation domain's low corner, not the CAD origin.

### 3.1 Time series: `csv/<label>.csv`

The first column is always `t_s`.

| label kind | header |
|---|---|
| energy | `t_s,energy_J` |
| dissipation | `t_s,power_W` |
| probe | `t_s,<Comp>_<unit>`, for example `t_s,Ez_V_per_m`, `t_s,Hy_A_per_m`, `t_s,absE_V_per_m` (`\|E\|`) |
| voltage monitor | `t_s,V_V` |
| current monitor | `t_s,I_A` |
| port (waveguide/lumped/spice), port-matrix drive | `t_s,V_V,I_A`. I is positive **into** the structure, so `V·I` is the power the port delivers. If V and I have different lengths, they are split into `<label>_v.csv` / `<label>_i.csv`. |

There is one row per recorded time step. A time stamp is `n·dt`. H-derived
quantities (`I`, H probes) are really sampled half a step earlier. The spectra
below correct for that, but raw CSVs do not.

### 3.2 Spectra: `csv/<label>_spectrum.csv` (probes, V/I monitors) and `csv/<label>_v_spectrum.csv`, `csv/<label>_i_spectrum.csv` (ports)

```
f_Hz,mag_<unit>_per_Hz,phase_deg,re_<unit>_per_Hz,im_<unit>_per_Hz
```

- Computed with `wavesim_solver.spectrum.spectrum`. This is a one-sided rfft multiplied
  by `dt`, so values are **densities per hertz** (V/Hz, A/Hz, (V/m)/Hz). They do
  not depend on dt or record length.
- No window is applied (the GUI default). The mean is not subtracted, and no
  zero padding is added.
- **Half-step stagger is corrected:** E-derived series use `stagger=0` and
  H-derived series use `stagger=-0.5·dt`.
- Rows run from DC up to `1.5 ×` the upper edge of the usable band, or to
  Nyquist if that is lower. The usable band is where the magnitude is at least
  `1e-3 ×` its own peak (`wavesim_solver.spectrum.usable_band`). Bins above that range
  are round-off.
- `phase_deg` is the principal value in (-180, 180].
- If the record had not decayed, `summary.md` *Warnings* carries the
  `wavesim_solver.spectrum` warning "Time series has not decayed". Treat sharp
  features as smeared in that case.

### 3.3 Port impedance: `csv/<port label>_impedance.csv`

```
f_Hz,re_Z_ohm,im_Z_ohm,mag_Z_ohm,phase_deg
```

- `Z(f) = V(f)/I(f)` is computed with `wavesim_solver.spectrum.impedance`. Both series
  are transformed the same way, each with its own stagger.
- **Only usable-band bins** with `f > 0` are written, where both V and I are at
  least 1e-3 of their peak. There can be gaps: the frequencies are ascending
  but not necessarily contiguous.
- This is the impedance the port sees looking into the structure, with every
  other port in its own termination.
- For a lumped port, it includes the bridged cell's gap capacitance `c_cell_F`
  in parallel (see `ports.csv`).
- For a waveguide port, compare it with `reference_impedance_ohm`. A matched line
  gives `Z ≈ Z_ref`.

### 3.4 Tables

- `csv/ports.csv` has one row per port:
  `family,name,source_index,topology,drive,resistance_ohm,inductance_H,capacitance_F,c_cell_F,reference_impedance_ohm,sheet_divergence`.
  - `family` is `waveguide` or `lumped`.
  - `sheet_divergence` should be about 1e-14. Larger values mean the waveguide
    port is unhealthy.
- `csv/modes.csv` has one row per solved TEM mode:
  `port,source_index,mode_index,conductor,conductor_id,driven,normal,position_m,impedance_ohm,eps_eff,capacitance_F_per_m,inductance_H_per_m,v_phase_m_per_s`.

### 3.5 Electrostatic results

- `csv/capacitance_matrix_F.csv` holds both conventions in one file:
  ```
  matrix,conductor,<name1>,<name2>,...
  maxwell,<name1>,C11,C12,...      # Maxwell matrix: C_ij = dQ_i/dV_j, others grounded (off-diagonals negative)
  ...
  mutual,<name1>,Cm11,Cm12,...     # mutual (two-terminal) capacitances; diagonal = capacitance to ground
  ```
  - Values are in farads.
  - The capacitance "between A and B" that people usually mean is
    `mutual[A][B] = -maxwell[A][B]`.
  - Conductors that are one fused body are reported once. In that case
    `summary.md` lists `capacitance: fused conductor groups ...` under
    *Warnings*.
- `csv/charges_C.csv`: `conductor,kind,potential_V,charge_C`.
  - `kind` is `applied` (potential given), `floating` (the potential is a
    result of the solve) or `grounded` (0 V).
- `csv/snapshot_<name>_slice.csv` holds the static slice values, one row per
  sample: `<a>_m,<b>_m,<comp>_<unit>...`.

### 3.6 Magnetostatic results

- `csv/sources.csv`:
  `source,kind,drive,current_A,voltage_V,resistance_ohm,flux_linkage_Wb,inductance_kind`.
  - `kind` is `loop` (Set Current filament) or `port` (DC Current Port).
  - `voltage_V` is set for a voltage-driven port only.
  - `resistance_ohm` is the port circuit's DC resistance; it is empty for a
    circuit closed by PEC alone.
  - `inductance_kind` is `dc` when the port's current returns through a
    conductive body (the inductance includes the internal part) and `hf` when
    it returns through PEC only (external, high-frequency inductance).
- `csv/inductance_matrix_H.csv`: `source,<name1>,<name2>,...`, in henries.
  The diagonal is the self-inductance; off-diagonal entries are mutual
  inductances (flux linked by the row source per ampere in the column source).
  Written when the inductance matrix was extracted.
  - A Set Current loop's diagonal entry depends on the mesh and is not a
    result. `summary.md` names those sources under *Warnings*.
- `csv/coupling.csv`: the coupling coefficients k = M / sqrt(Li Lj), with two
  or more sources.
- `csv/current_monitors_A.csv`: `monitor,loop_integral_of_H_A`, the current
  each current monitor's curve encloses.
- `csv/snapshot_<name>_slice.csv`: the B, H, A or J slice, as for
  electrostatic slices.
  - `a`/`b` are the in-plane axes: `x,y` for a z-normal slice, `x,z` for
    y-normal, `y,z` for x-normal.
  - Coordinates are sample centres. Components are `phi_V`, or
    `Ex/Ey/Ez_V_per_m`, or `Dx/Dy/Dz_C_per_m2`.
  - A tilted (Custom) slice has the header
    `u_m,v_m,x_m,y_m,z_m,<comp>_<unit>...`. `u`/`v` are metres from the
    plane's centre along its plot axes, and `x`/`y`/`z` give where each sample
    sits in the solver frame. Components stay Cartesian. Rows outside the
    domain hold `nan`.
  - The CSV is skipped (PNG only) above 250 000 samples. A note is added when
    that happens.
- `csv/line_<name>.csv`: `s_m,x_m,y_m,z_m,<comp>_<unit>...[,<F>_tangential_<unit>]`.
  - `s` is the distance along the curve.
  - The tangential column (`F·t̂`) is present for vector fields that have
    tangents.

## 4. S-parameters (`sparams/`)

**The solver has no native S-parameters.** Every S here is **derived from Z**
against a real reference `Z0` (`--z0`, default 50 Ω). The same `Z0` is used for
every port:

```
S = (Z − Z0·1)(Z + Z0·1)⁻¹          (one port: S11 = (Z − Z0)/(Z + Z0))
```

### 4.1 Single run

Every port that recorded both V and I gets:
- `sparams/<stem>.s1p`
- `sparams/<stem>_s11.csv`
- `plots/<stem>_s_db.png`

`<stem>` is `<project_slug>` when the run has exactly one such port. Otherwise
it is `<project_slug>_<port label>`, and the file is that port's S11 with every
other port in its own termination. That value is only meaningful for a driven
port.

A waveguide port's own `Z_ref` is written in the Touchstone comments for reference.
The S-parameters still use `Z0`.

### 4.2 Port matrix (run_dir with `drive_<k>` subfolders)

A port-matrix folder has no `results.npz` at its root. It has one subfolder per
drive (`drive_0`, `drive_1`, ... or zero-padded `drive_000`, ...). Each
subfolder holds `results.npz`, `summary.json` and `job.json`.

**Which port drive k energised** is read in this order:
1. `<run_dir>/matrix.json`, if present:
   `{"ports": [{"family": "waveguide"|"lumped", "index": <job list index>, "name": "..."}, ...]}`,
   in drive order.
2. Otherwise each drive's `job.json`: the single `waveguide_ports`/`lumped_ports`
   entry with a non-zero excitation amplitude (lumped entries with
   `drive: "none"` are ignored). Zero or several live ports in a drive is an
   error.

**Assembly** uses the same algorithm as `wavesim_workbench/portmatrix.assemble`.
Per frequency bin, `Z = V·I⁻¹`, where column k of the N×N matrices `V` and `I`
is drive k. A bin is reported only when:
- it is in band for every drive's driven port, and
- `cond(I) ≤ 1e10`.

Files:
- `sparams/<project_slug>.s<N>p`: Touchstone.
- `sparams/zmatrix.csv`:
  `f_Hz,re_Z11_ohm,im_Z11_ohm,re_Z12_ohm,im_Z12_ohm,...,cond_I,reciprocity_err`.
  - Entries are row-major (Z11, Z12, ..., Z21, ...).
  - `reciprocity_err = max|Zij−Zji| / max|Z|`. It should be small (well under
    1e-2). A band where it climbs is not trustworthy.
- `sparams/sparams.csv`: S in the same layout.
- `plots/zmatrix.png`, `plots/<slug>_s_db.png`.
- `csv/drive_<k>_<family>_<name>.csv`: the raw V/I per drive and port.

### 4.3 Touchstone conventions

- Touchstone **v1**. The option line is always `# Hz S RI R <Z0>`: frequency
  in Hz, S-parameters as real/imaginary pairs, real reference impedance `Z0`.
- Comment lines start with `!`. They hold the project, run folder, export
  time, grid, dt, steps, port names (`Port k: <name> (<family> port)`), the
  derivation statement and, for matrices, the median reciprocity error.
- Frequencies are strictly ascending, with in-band bins only (f > 0). There
  may be gaps.
- Each frequency has `1 + 2·N²` numbers:
  - **1-port:** `f re(S11) im(S11)`.
  - **2-port:** `f S11 S21 S12 S22` (the Touchstone v1 column-major exception)
    on one line.
  - **N ≥ 3:** row-major, one matrix row per line (wrapped after 4 pairs).
    Continuation lines start with whitespace.

  To parse robustly, take all numeric tokens after the option line and split
  them into chunks of `1 + 2·N²`.
- `sparams*.csv` columns, for each `ij` row-major:
  `re_Sij,im_Sij,mag_dB_Sij,phase_deg_Sij`.

## 5. Plots (`plots/*.png`)

PNGs are written with matplotlib's Agg backend at 110 dpi. Wherever a
`wavesim_solver.viz` helper fits, it is used (`plot_spectrum`, `plot_bode`,
`plot_monitor_time_series`).

| file | content |
|---|---|
| `<label>.png` | Time series against time in ns. Ports show V (left axis) and I (right axis, dashed). |
| `<label>_spectrum.png` | Magnitude spectrum on a log axis. Ports show V and I on twin axes. The grey shading is the usable band. |
| `<port label>_impedance.png` | Bode plot: \|Z\| on a log axis over the phase in degrees. A dashed line marks `Z_ref` for waveguide ports. A note gives the lumped `C_cell`. Gaps are masked out-of-band bins. |
| `<stem>_s_db.png` | \|Sij\| in dB, derived from Z. |
| `zmatrix.png` | Re and Im of every Z-matrix entry (port matrix). |
| `mode_<port>_<mi>.png` | TEM mode potential φ (normalised, 1 V on the driven conductor). Black outlines are the conductors. The title gives Z0. |
| `snapshot_<name>_peak.png` | Strongest recorded frame of an FDTD snapshot, with the same colour scale as its GIF. |
| `snapshot_<name>.png` | Static slice (electrostatic, magnetostatic or single-frame). φ uses viridis. A vector field (E/D, B/H/A/J) shows the magnitude (inferno) with unit in-plane direction arrows, hidden where the field is below 2% of its maximum. |
| `capacitance_mutual.png` | Heat map of the mutual capacitance matrix in pF. |
| `inductance_matrix.png` | Heat map of the inductance matrix in nH. |

On snapshot images, a **dashed rectangle** marks the edge of the absorber-free
interior. Everything outside it is PML. The domain box includes the PML. On a
tilted slice the absorber does not meet the plane in a rectangle, so its edge
is a dashed contour.

**Tilted slices** (a snapshot whose `Plane` is Custom; `"oblique": true` in
`summary.json`) are drawn against the plane's own axes `u` and `v`, in mm from
its centre. Each axis label gives its world direction. Samples outside the
domain are blank, and the arrows show the field projected onto the plane.

## 6. Animations (`animations/`)

There is one `snapshot_<name>.gif` per time-domain snapshot that has more than
one frame.

- **Component:** the GIF animates one component, the stored component with the
  largest peak magnitude, for example `Ez`. It is named in `manifest.json`.
  The magnitude is not animated.
- **Frames:** at most **120**. Longer records are subsampled evenly, always
  including the first and last frames. Playback is 12 fps at 80 dpi. The
  frame time in ns is in the title.
- **Colour scale:** symmetric, `RdBu_r` from `−v` to `+v`, where `v` is the
  99.5th percentile of |field| over the shown frames. The scale is fixed for
  the whole GIF, and saturated pixels can appear near sources.
- **Axes:** in-plane solver coordinates in mm. The pixels are the true
  (possibly graded) cells. A dashed rectangle marks the PML boundary.
- **MP4:** with `--mp4`, `snapshot_<name>.mp4` is also written when `ffmpeg`
  is on PATH. Otherwise it is skipped with a note "--mp4 requested but ffmpeg
  is not on PATH; MP4 skipped". The export does not fail.
- Electrostatic and magnetostatic slices and single-frame snapshots get no GIF
  (see Plots).

## 7. `summary.md`

The sections appear in this order:

1. `# Wavesim results export — <run folder name>`
2. `## Run metadata`: a bullet list of `- **key**: value`. The keys, when
   known:
   - **Run identity:** `run_folder`, `run_id` (from `run_state.json`),
     `project_slug`, `kind` (`fdtd` | `electrostatic` | `magnetostatic` |
     `mode_only` | `port_matrix`), `run_date` (`run_state.finished_at` → `exit.json` →
     `run_state.created_at` → the summary.json mtime), `params_snapshot`.
   - **Solver:** `solver_mode`, `Nx`, `Ny`, `Nz`, `dx_m`, `dy_m`, `dz_m`
     (minimum spacing when `graded_grid` is true), `dt_s`, `steps`,
     `sim_time_s`, `wall_time_s` (solver loop), `wrapper_wall_s` (whole
     process, from `exit.json`), `backend`.
   - **Geometry and boundaries:** `conformal_pec`, `lossy`, `subpixel`,
     `pml_faces`, `pec_faces`, voxel counts (`pec_cells`, `dielectric_cells`,
     `lossy_cells`, `cut_cells`, `clamped_faces`,
     `conformal_area_threshold[_requested]`, `dt_requested` when the solver
     shortened the time step).
   - **Port matrix:** `drives`, `matrix_ports`.
   - **Electrostatic:** `es_energy_J`, `es_method`, `es_boundary`.
   - **Magnetostatic:** `ms_energy_J`, `ms_method`, `ms_boundary`,
     `ms_solves`, `ms_iterations`.
   - **Always:** `exported_at`, `z0_ohm`.
3. `## Parameters (from PARAMS.snapshot.md)`: the first 80 lines of the run's
   parameter snapshot in a code block, when present.
4. `## Warnings`: spectrum warnings (an undecayed record), a raised conformal
   clamp threshold, a modal sheet divergence above 1e-8, a skipped or fused
   capacitance, a skipped inductance matrix or one with Set Current loops,
   and up to 20 `run.log` lines that contain "warn". `- none` if
   there are none.
5. `## Errors`: `- **<item>**: <Type>: <message>` for every item that failed.
   `- none` if there are none.
6. `## Notes` (optional): skipped MP4, oversized slices, viz fallback.
7. `## Files (<n>)`: a table `| path | kind | description |`.

## 8. `manifest.json`

```json
{
  "version": 1,
  "run_dir": "<absolute run folder>",
  "project_slug": "coax",
  "kind": "fdtd | electrostatic | magnetostatic | mode_only | port_matrix",
  "exported_at": "2026-11-02T11:01:40+02:00",
  "z0_ohm": 50.0,
  "metadata": { "...same keys as summary.md Run metadata...": null },
  "files": [ {"path": "csv/probe_p1.csv", "kind": "timeseries", "description": "..."} ],
  "warnings": ["..."],
  "errors": [ {"item": "snapshot bad", "error": "IndexError: ..."} ],
  "notes": ["..."]
}
```

`kind` values in `files`:

| kind | files |
|---|---|
| `timeseries` | `csv/<label>.csv` time series |
| `spectrum` | `csv/*_spectrum.csv` |
| `impedance` | `csv/*_impedance.csv` |
| `table` | `ports.csv`, `modes.csv`, `charges_C.csv`, `sources.csv`, `current_monitors_A.csv` |
| `capacitance` | `capacitance_matrix_F.csv` |
| `inductance` | `inductance_matrix_H.csv`, `coupling.csv` |
| `slice` | `csv/snapshot_*_slice.csv` |
| `field_line` | `csv/line_*.csv` |
| `touchstone` | `sparams/*.sNp` |
| `sparams_csv` | `sparams/*s11.csv`, `sparams/sparams.csv` |
| `zmatrix` | `sparams/zmatrix.csv` |
| `plot` | every PNG |
| `animation` | GIF/MP4 |
| `summary` | `summary.md` |
| `manifest` | `manifest.json` |

## 9. Interpretation notes and limitations

- Time stamps are `n·dt`. H-derived series (currents, H probes) are really
  sampled at `(n−½)·dt`. Spectra, Z and S correct for this, but the raw time
  CSVs do not.
- Spectra are un-windowed. A record that ends while still ringing produces a
  warning, and its resonances are smeared. The fix is a longer run.
- Z, S and Z-matrix rows exist only where the excitation put energy. A missing
  frequency means "no data", not "zero".
- A lumped port's Z includes the mesh-dependent gap capacitance `C_cell`.
- A port-matrix Z is reported at the port planes. Nothing is de-embedded.
- The snapshot GIF shows one component. The other stored components are in
  `results.npz` (`snapshot_<i>_<comp>_data`) but are not exported as data.
- Mode profiles are exported only as PNGs plus `modes.csv`. The raw φ/E arrays
  stay in `results.npz`.
