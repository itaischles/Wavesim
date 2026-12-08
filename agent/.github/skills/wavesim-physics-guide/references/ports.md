# Ports and port matrix — detailed rules

Citations as in [SKILL.md](../SKILL.md): Manual = workbench manual v0.1
(printed page numbers), README = Wavesim README, TOOLS/MISSING_TOOLS = docs of this repository.
Present every choice to the user as a proposal.

## Choosing a port type

| Need | Port | Tool | Citation |
|---|---|---|---|
| Drive or measure a transmission line (coax, stripline, microstrip) at a domain face | Waveguide (TEM) port, waveform drive | `add_waveguide_port(face=, conductors=, excitation=)` | Manual §8.3, p. 32–33; TOOLS add_waveguide_port |
| Matched termination of a line end | Waveguide port with drive unticked (receive-only) | `add_waveguide_port(conductors=[{"body":..,"drive":false}])` | Manual §8.3.2, p. 34 |
| Discrete R/L/C, 50 Ω termination, Thévenin/Norton feed across a gap | Lumped port | `add_lumped_port(plus=, minus=, resistance=, inductance=, capacitance=, topology=, drive=, excitation=)` | Manual §8.4, p. 35; TOOLS |
| Nonlinear / active / many-component circuit across a gap | Lumped port with SPICE drive | `add_lumped_port(plus=, minus=\|points=, drive="spice", netlist=, node_plus=, node_minus=)` | Manual App. A.2, p. 55 |
| Circuit driving a distributed TEM mode | Waveguide port with SPICE drive | `add_waveguide_port(drive_mode="spice", netlist=, conductors=)` | Manual App. A.2, p. 55; TOOLS |
| Illuminate a resonator / probe response | Point source (not for lines) | `add_source(component=, position=, excitation=)` | Manual §8.2, p. 32 |
| Plane-wave-like illumination of a scatterer/aperture/lens | Gaussian beam | `add_gaussian_beam(face=, angle=, waist=, directional=)` | Manual App. A.1, p. 54 |

## Waveguide (TEM) ports

- Terminates a whole domain face with the TEM mode of the PEC cross-section
  there; launches inward and absorbs what returns, **exactly and down to DC**
  for that mode. The face gets no PML, no PEC wall, no spacing (Manual §8.3,
  p. 32; §6.2, p. 24).
- Field on the face that does not project onto the mode is **not absorbed**.
  Fine for a closed cross-section below the first higher-order cut-off; a face
  that also carries radiation or evanescent fields is better terminated by a PML
  behind the structure (Manual §8.3, p. 33).
- **The geometry must reach the port face** (no spacing there), otherwise the
  port solves the mode of empty space (Manual §8.3, p. 33).
- **Conductors must end at the port, not pass through it**; otherwise a second
  Z₀ appears in parallel and the run rings for many round trips (Manual §8.3,
  p. 33).
- The conductor touching the edge of the solve region is the reference
  (ground) and gets no row (Manual §8.3.2, p. 34; §4.1.2, p. 9).
- **Undriven row ≠ absent row**: an undriven row still terminates its mode;
  deleting the row leaves the mode unabsorbed and it reflects (Manual §8.3.2,
  p. 34). Tool: keep the row with `"drive": false`.
- Multi-conductor ports: each row has its own drive/waveform/amplitude
  (differential = +1/−1) and records its own V, I (Manual §8.3.2, p. 34–35).
  Per-row waveform: `set_excitation(object=, excitation=, index=)`.
- `bounds` confines the mode solve to a sub-rectangle when one face carries two
  structures that should not be solved together (Manual §8.3.2, p. 35; TOOLS).
- Recorded: V = modal projection of E on the plane, I = projection of H one cell
  inside; both positive into the domain; Z_ref = the mode's Z₀; wave pair
  a = (V + Z_ref I)/2, b = (V − Z_ref I)/2 (Manual §8.3.3, p. 35).
- Z(f) = FFT(V)/FFT(I) over the band the pulse carried; gaps are frequencies
  with almost no drive energy, not missing data (Manual §10.3, p. 46).
- Mode solve ignores μ_r (Manual §8.3.1, p. 34). **Compute Mode** (fast 2-D Z₀
  check, the quickest way to choose a mesh — Manual §8.3.1, p. 33) **has no
  MCP tool** (MISSING_TOOLS #2); use a short run's port Z(f) or `voxel_preview`
  instead.
- Conformal PEC removes the spurious higher-order mode a staircased conductor
  launches at a waveguide port (Manual §7.4, p. 30).

## Lumped ports

- Three independent branches (R 50 Ω on; L 1 nH off; C 1 pF off), wired
  series or parallel; drive none / voltage (Thévenin, series) / current
  (Norton, parallel) (Manual Table 8.3, p. 35). Tool: `resistance=None`
  removes the R branch (TOOLS add_lumped_port).
- **An unticked branch is absent, not zero**: in series it is a short, in
  parallel an open (Manual §8.4, p. 36).
- **Keep the line out of the metal**: pick the faces bounding the gap (trace
  underside `{"normal":"-z"}`, ground top `{"normal":"+z"}`); an edge inside a
  conductor gives a large spurious series capacitance (Manual §8.4, p. 36;
  TOOLS example).
- **The line must reach both conductors**; a sliver of gap left in series is a
  few fF = kΩ at 10 GHz (Manual §8.4, p. 36).
- The element value is delivered exactly; nothing to compensate. The gap's own
  C_cell = ε dA/dl lies in parallel; it is an artefact only when the component
  footprint is smaller than one cell → refine the mesh across the line, never
  change the value (Manual §8.4, p. 36).
- Positive current leaves the + terminal; `reverse=true` swaps (Manual §8.4,
  p. 35; TOOLS).

## SPICE drive (experimental)

- Plain R/L/C → lumped port; SPICE only for nonlinear or many-component
  circuits (Manual App. A.2, p. 55; README §Features). Requires PySpice +
  ngspice shared library (`ngspice.dll`, not the console build) (Manual §2.2,
  p. 3; README §SPICE).
- Netlist rules: both nodes exist; each has a DC path to ground `0`; no
  analysis/output cards (removed; the workbench adds a transient at the FDTD
  step); one netlist drives one port; place no port element yourself (Manual
  App. A.2, p. 55; README §Netlist authoring contract). Use standard primitives
  only, no LTspice-only parts (README).
- SPICE-driven waveguide port: the netlist is wired across the port plane and
  drives the one ticked conductor; the face stays the port (no PML, exact at
  DC), and a matched generator in the netlist launches half its EMF forward
  (Manual App. A.2, p. 55).
- A document with any SPICE-driven port cannot run a port matrix (Manual App. A.3,
  p. 56; TOOLS configure_port_matrix).
- Experimental: check against a known case before relying on results (Manual
  App. A, p. 54). Untested in the harness (MISSING_TOOLS, known limitations).

## Gaussian beams (experimental)

- Launch face forced to PML; beam starts one absorber depth inside (Manual
  App. A.1, p. 54; TOOLS add_gaussian_beam).
- Waist w0 = 1/e E-amplitude radius; auto (0) = half the smaller face
  half-width → edge amplitude e⁻⁴ ≈ 1.8 %. For a wider beam **widen the
  domain**, don't enlarge the waist (Manual App. A.1, p. 54).
- Polarisation angle is in the face's own transverse frame; the same physical
  polarisation has different angles on opposite faces (Manual Table A.1,
  p. 54; TOOLS angle).
- Amplitude is not calibrated: measure the level with a probe (Manual App. A.1,
  p. 55).
- A ramped sinusoid is a good CW choice (TOOLS add_gaussian_beam).

## Port matrix (Z / Y) and S-parameters

- Single-run port impedance depends on the other terminations; the Z matrix
  (V = Z I) does not (Manual App. A.3, p. 55).
- N ports → N runs; geometry voxelised once; each run drives one port, every
  other source silenced; undriven lumped ports keep their load (Manual App. A.3,
  p. 56). Tools: `configure_port_matrix(ports=)` (validate/plan), then
  `run_port_matrix(run_name=, ports=, steps=)` (TOOLS).
- Eligible: waveform-driven waveguide ports (one entry per conductor row) and
  lumped ports; ≥ 2 required; refused in electrostatic mode and with SPICE
  ports (Manual §5.4, p. 20; App. A.3, p. 56; TOOLS).
- **All runs use one waveform**: that of the first selected port that carries
  one (Manual App. A.3, p. 56) → make sure it covers the band.
- Ports left out remain as terminations inside the described network (Manual
  App. A.3, p. 56).
- Quality: reciprocity error max|Z_ij − Z_ji| / max|Z| should be small for a
  passive reciprocal structure; drive conditioning ideal 1, > 10¹⁰ not reported
  (gaps). A climbing curve marks an untrustworthy band (Manual App. A.3, p. 56).
- **Not de-embedded**, no equivalent-circuit fit; reported at the port planes
  (Manual App. A.3, p. 56).
- Y = Z⁻¹ per frequency; shunt elements read more easily in Y; a flat
  "equivalent L/C" view means lumped behaviour in that band (Manual App. A.3,
  p. 56).
- **S-parameters**: the workbench reports none (Manual App. A.3, p. 56); the
  harness derives S from Z on `export_results`, writing Touchstone `.sNp`, with
  `z0` default 50 Ω (TOOLS export_results, run_port_matrix). The derivation formula is **not covered by the reviewed
  sources**. Propose a reference impedance to the user explicitly (system Z0
  or the mode Z₀ that a waveguide port uses as its own Z_ref, Manual §8.3.3, p. 35).
