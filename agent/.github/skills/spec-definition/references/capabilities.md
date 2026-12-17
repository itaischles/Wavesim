# What the Wavesim tools can and cannot build

Feasibility reference for the specification phase. Source: `../docs/agent/TOOLS.md`
(88 tools) and `../docs/agent/MISSING_TOOLS.md`. "No tool" means the agent has no
tool for it — not necessarily that Wavesim cannot do it. Report anything in the
"No tool" lists with the *Missing tool* template.

## Geometry

| Available | Tool | Bindable to PARAMS |
|---|---|---|
| Box | `create_box` | length/width/height, position components, rotation angle |
| Cylinder (full or sector) | `create_cylinder` | radius or diameter, height, position, angle |
| Sphere | `create_sphere` | radius, position |
| Cone / frustum | `create_cone` | radii, height, position, angle |
| Torus | `create_torus` | radii, position |
| Wedge (ramp, trapezoidal prism) | `create_wedge` | all ten bounds, position |
| Extruded polygon (patch, taper, pad) | `create_extruded_polygon` | height, offset — **vertices are not bindable** |
| Boolean fuse / cut / common | `boolean` | follows its inputs |
| Mirror | `mirror` | base point |
| Linear / polar array | `linear_array`, `polar_array` | count, spacing / count, angle, centre |
| Fillet / chamfer | `fillet`, `chamfer` | **not bindable** (evaluated once) |
| Move / rotate | `transform` | **not bindable** (relative one-off); refused on bound placements |
| STEP import | `import_step` | file must be inside the project (e.g. `imports/`) |
| Measure, validity + overlaps | `measure`, `check_geometry` | — |

**No tool:** loft, sweep along a path, revolve of a profile, sketches / splines /
arbitrary curves for solids, helix, text, shell/thickness, offset surfaces.
Workarounds to *offer* (user decides): approximate with cones/wedges/booleans/
arrays, or import a STEP made elsewhere.

## Materials
Isotropic `eps`, `mu`, `sigma` (S/m) or PEC (`create_material`, `set_material`,
bindable). Background medium via `set_domain(background=...)`.
**No tool:** dispersive (Debye/Drude/Lorentz) models, anisotropic tensors,
magnetic conductivity, frequency-dependent tables.

## Excitation and ports (FDTD only)
- Soft point source of one field component: `add_source` (Ex…Hz).
- Gaussian beam / plane-wave-like illumination from a domain face:
  `add_gaussian_beam` (not amplitude-calibrated).
- Lumped R/L/C port, optional Thevenin/Norton or SPICE drive: `add_lumped_port`.
- Waveguide (TEM) port on a domain face: `add_waveguide_port` (waveform or SPICE drive).
- SPICE co-simulation: `add_lumped_port(drive="spice")`,
  `add_waveguide_port(drive_mode="spice")` — needs PySpice + ngspice; untested on the build
  machine. The **netlist file** must be provided by the user (the agent cannot
  write files).
- Waveforms (`excitation` dict): `gaussian` (`fmax`), `gaussian_sine`
  (`frequency`, `fmax`), `sine`, `sinusoid` (ramped CW, `ramp_cycles`), `rect`
  (`start_time`, `rise_time`, `flat_time`, `fall_time`); `amplitude`, `phase`.
- N-port Z/S matrix: `configure_port_matrix` + `run_port_matrix` (≥ 2 lumped or
  waveguide ports; not with SPICE-driven ports).
**No tool:** TFSF plane wave, waveguide modes other than the TEM/dominant mode
solve, user-defined arbitrary waveforms from a file, current sheet sources.

## Electrostatic
`set_solver_mode('electrostatic', extract_capacitance=..., unset_conductors=...)`,
`set_potential` (PEC bodies: potential / floating charge), `es_boundaries`
(`ground` / `symmetry`) in `set_domain`, snapshots `phi`/`E`/`D`,
`add_field_line_monitor`.

## Magnetostatic
`set_solver_mode('magnetostatic', extract_inductance=...)`, `ms_boundaries`
(`flux wall` / `symmetry`) in `set_domain`, DC current around a closed curve
(`add_current_loop`: an existing curve, a polygon path or a circle), DC current
across a gap in a conductor driven by current or voltage (`add_current_port`),
`carries_current` on `create_material` / `set_material`, snapshots of B, H, A
and J, current monitors (`add_current_monitor`) that read the enclosed
current. Results: each source's current, flux linkage and DC resistance, the
field energy, the inductance matrix and coupling coefficients.
**No tool:** AC (frequency-dependent) resistance or inductance, eddy currents,
permanent magnets, nonlinear (B-H curve) materials, forces and torques. A Set
Current loop's own self-inductance is not a result (it depends on the mesh).

## Monitors
Point probe (`Ex…Hz`, `|E|`, `|H|`), field snapshot plane (E, H, Poynting S;
axis-aligned or tilted at any angle; GIF animation), total energy
(interior/full), ohmic dissipation, voltage
∫E·dl along a path, current ∮H·dl around a loop, field along a curve
(electrostatic only).
**No tool:** far-field / radiation pattern / directivity / gain, RCS,
frequency-domain (DFT) field monitors, flux through a surface, Q-factor
extraction, SAR, 3D volume field export.

## Mesh and domain
Cell size / cells per wavelength / cells per feature (`set_mesh`), graded
non-uniform grid, min cell, curvature refinement, per-body refinement
(`refine_body`), subpixel smoothing + conformal PEC (`set_run_settings`),
padding per face, PML/PEC per face, PML cells, background (`set_domain`).
**No tool:** PMC walls, periodic / Bloch boundaries.

## Runs and outputs
Single run (`start_run`, optional `steps`/`duration`), port matrix, one-parameter
sweep with explicit values (`run_sweep`), cancel, archive. Exports: CSV time
series and spectra, port impedance, Touchstone `.sNp`, S/Z CSV, capacitance and
charges, inductance and coupling matrices with source currents, resistances and
flux linkages, PNG plots, GIF (MP4 with ffmpeg), `summary.md`, `manifest.json`,
sweep `summary.md` + `results.csv`.
**No tool:** multi-parameter / nested sweeps, optimisation loops, custom
post-processing (fitting, de-embedding, custom plots), restarting a run from a
saved state.
