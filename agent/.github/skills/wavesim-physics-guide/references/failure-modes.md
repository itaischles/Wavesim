# Failure modes and fixes

Citations as in [SKILL.md](../SKILL.md). Many of these give a *plausible wrong
answer without an error* (the manual's red boxes, Manual §1.1, p. 1). Propose
fixes to the user; do not apply silently.

| # | Symptom | Likely cause | Fix (proposal) | Tool | Citation |
|---|---|---|---|---|---|
| 1 | Line Z₀ several % off, no warning | Wavelength-based mesh leaves too few cells across the line cross-section | Refine the conductors; check convergence | `refine_body(body=, cells=)`, `set_mesh(cells_per_wavelength=)` | Manual §1.4, p. 1; §4.1.3, p. 10–12 |
| 2 | Response above some frequency looks wrong; nothing reported | Waveform f_max higher than the meshed Simulation f_max (tool default 30 GHz vs Simulation 1 GHz) | Set both to the same value | `set_excitation(excitation={"fmax":..})`, `set_run_settings(max_frequency=)` | Manual §8.2, p. 32; TOOLS add_source |
| 3 | "Poor absorber" reflections | Body ends, bends or changes section inside the PML | Carry it straight out through the face, or raise that face's spacing past the PML depth | `set_domain(spacing=)` | Manual §6.3, p. 24 |
| 4 | Radiating structure reflects / near field clipped | Spacing 0 (default) on a PML face; geometry inside the absorber | Spacing > PML depth + near-field margin (margin size: proposal) | `set_domain(spacing=, pml_cells=)` | Manual §6.3, p. 24 |
| 5 | Waveguide port reports mode of empty space | Line stops short of the port face | Geometry must reach the face; spacing 0 there | geometry tools, `set_domain(spacing=)` | Manual §8.3, p. 33 |
| 6 | Run rings for many round trips | Conductor passes through its waveguide port | End the conductor at the port plane | geometry tools | Manual §8.3, p. 33 |
| 7 | Mode reflects at a passive port | Conductor row deleted instead of left undriven | Keep the row with drive off | `add_waveguide_port(conductors=[{"body":..,"drive":false}])` | Manual §8.3.2, p. 34 |
| 8 | Lumped port shows large spurious series C | Port line inside a conductor | Use the faces bounding the gap | `add_lumped_port(plus=, minus=)` with `{"normal":..}` selectors | Manual §8.4, p. 36 |
| 9 | Lumped port reads kΩ at high f | Line stops short of a conductor (sliver gap in series) | Make the line reach both conductors | `add_lumped_port` | Manual §8.4, p. 36 |
| 10 | R–C port behaves as pure C / short | Unticked branch is absent, not zero | Set every intended branch explicitly | `add_lumped_port(resistance=, capacitance=, topology=)` | Manual §8.4, p. 36 |
| 11 | Large gap-capacitance fraction warning | Component footprint smaller than one cell | Refine across the line; never change the value | `refine_body`, `set_mesh` | Manual §8.4, p. 36 |
| 12 | Lossy run "looks normal" but is wrong | k = σΔt/(2ε₀ε_r) > 1 (e.g. metal as σ) | Model metals as PEC; finer grid lowers k | `set_material(pec=true)` or `set_material(sigma=)` | Manual §7.3, p. 29–30 |
| 13 | Z(f) unreliable at low end | Energy levels off: field trapped, run truncated | Longer max time; check terminations | `set_run_settings(max_time=)`, `add_energy_monitor` | Manual §4.1.4, p. 13 |
| 14 | Run far slower than expected | One tiny cell sets Δt everywhere | Set a min cell size; avoid needless curvature refinement | `set_mesh(min_cell_size=, curvature_refinement=)`, `mesh_info` | Manual §6.8, p. 28 |
| 15 | Results coarser than set | Graded mesh over 10 M cells coarsened silently (uniform grid: run stops) | Check cell count; reduce domain/resolution | `mesh_info`, `validate_setup` | Manual §6.8, p. 28 |
| 16 | Body missing from run | Not assigned to a material | Assign it | `assign_material` | Manual §3.3, p. 6; TOOLS validate_setup |
| 17 | Wrong material in overlap | Overlapping bodies of different materials | Boolean-cut one from the other | `boolean` | Manual §7.1, p. 29 |
| 18 | Expression gives absurd frequency | Expression evaluated in SI (8 = 8 Hz); unit case (`mHz` ≠ `MHz`) | Write SI / explicit units | `"8 GHz"`, `"=PARAM"` | Manual §3.2, p. 6; TOOLS §Conventions |
| 19 | ES extraction fails / floating refused | Conductor touches a Ground face (shorted to box) | Symmetry faces, more spacing, or no extraction | `set_domain(es_boundaries=, spacing=)`, `set_solver_mode(extract_capacitance=false)` | Manual §9.4, p. 42 |
| 20 | ES conflict, run refused | Touching bodies with different potentials/charges, or a lump both driven and floating | One condition per touching lump | `set_potential` | Manual §9.3, p. 42 |
| 21 | ES capacitance "too large" | Maxwell diagonal quoted instead of mutual | Report the mutual matrix | `export_results` | Manual §4.2.3, p. 15; §9.1, p. 40 |
| 22 | No capacitance matrix | Only one conductor | Need ≥ 2; single conductor C = charge at 1 V | `set_solver_mode(extract_capacitance=)` | Manual §9.2, p. 41 |
| 23 | Monitors empty in ES run | Probes/energy/voltage/current have no time axis there | Use snapshots (φ/E/D) or field-along-curve | `add_snapshot(field="phi")`, `add_field_line_monitor` | Manual §9.2, p. 41; TOOLS |
| 24 | Impedance plot mostly gaps | Excitation put almost no energy in that band | Check the drive spectrum; widen band | `set_excitation` | Manual §10.3, p. 46 |
| 25 | Port matrix band untrustworthy | Reciprocity error or drive conditioning climbing | Distrust that band; check waveform/terminations | `run_port_matrix` | Manual App. A.3, p. 56 |
| 26 | Port matrix refused | < 2 eligible ports, SPICE port present, ES mode, no waveform | Fix setup | `configure_port_matrix` | Manual §5.4, p. 20; TOOLS |
| 27 | Beam diffracts from face edge | Beam wider than the face interior | Widen the domain rather than the waist | `add_gaussian_beam(waist=)`, `set_domain(spacing=)` | Manual App. A.1, p. 54 |
| 28 | Magnetic material not seen in port Z₀ | Mode solver assumes μ_r = 1 | Known limitation; full-wave run uses μ_r | — | Manual §7.2, p. 29; §8.3.1, p. 34 |
| 29 | Run refused on GPU / CUDA | CUDA unsupported (v0.1) and removed from Wavesim | Use numba | `set_config(key="backend", value="numba")` | Manual §11.3, p. 52; TOOLS set_config |
| 30 | First run pauses at "Loading solver" | Numba JIT compile, once per session | Wait | — | Manual §2.4, p. 4; §8.6, p. 38 |
| 31 | Solver import error | Missing numpy/scipy/numba or wrong repo path | Fix environment | `check_environment`, `set_config` | Manual §2.4, p. 4; SETUP §6 |
| 32 | Snapshot shows one colour | A few hot cells dominate the scale | Lower Clip / log scale in the viewer (GUI) | `load_results` | Manual Table 10.1, p. 49 |
| 33 | MS run refused: DC Current Port has no return path | A terminal touches no conductor, the two terminals' conductors never meet, or a resistor at or below 1000 S/m is left on `auto` | Close the circuit; `carries_current="conductor"` on the resistor's material | `set_material(carries_current=)`, geometry tools | Manual v0.3 §10.4, p. 43; §10.5, p. 43 |
| 34 | MS ring or resistor carries no current | A static field induces none: no DC Current Port in that loop, or the body sits beside the circuit | Cut a gap in the loop and put a DC Current Port across it | `add_current_port` | Manual v0.3 §10.5, p. 44 |
| 35 | MS voltage-driven port refused | All-PEC circuit: R = 0 | Add the resistive body, or drive by current | `add_current_port(current=)` | Manual v0.3 §10.5, p. 43–44 |
| 36 | MS self-inductance grows with mesh refinement | A Set Current filament has no thickness | Quote only its mutual inductances; use a DC Current Port for a real conductor | `add_current_port` | Manual v0.3 §10.1, p. 41; §10.3, p. 42 |
| 37 | MS inductance depends strongly on the box | Flux walls lower L, symmetry walls raise it; no open boundary | Bracket with both boundaries, grow the spacing until they agree | `set_domain(ms_boundaries=, spacing=)` | Manual v0.3 §10.6, p. 44; Table 4.3, p. 16 |
| 38 | MS DC Current Port warned or left out of the run | The gap holds no whole cell | Refine across the gap, or widen it | `refine_body`, `set_mesh` | Manual v0.3 §10.4, p. 43 |
| 39 | MS current monitor a few % off the source current | Curve off the grid (e.g. a circle) | Expected; a curve through cell centres is exact | `add_current_monitor(path=)` | Manual v0.3 §10.7, p. 45 |

**Not covered by the sources:** numerical instability (blow-up) diagnosis other
than the lossy k > 1 rule; late-time PML instability; quantitative energy-decay
acceptance threshold — ask the user / treat as proposal.
