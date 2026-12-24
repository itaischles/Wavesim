# -*- coding: utf-8 -*-
"""Conda-side solver runner for the Wavesim workbench.

This script is the *other end* of the workbench bridge. It is executed by the
external conda Python interpreter (the one that can ``import wavesim_solver``), **not**
by FreeCAD's bundled Python. FreeCAD serialises a job into a working directory
and spawns::

    <solver_python> runner.py <workdir>

The runner reads ``job.json`` (and an optional ``materials.npz`` of voxelised
material arrays), runs the FDTD solver, and writes
``results.npz`` + ``summary.json`` back into the same directory. While running it
prints ``PROGRESS n/N`` lines to stdout so the FreeCAD side can drive a progress
bar and cancel by killing the process, plus ``STATUS <text>`` lines for the
coarse non-numeric stages (loading the solver, factorising a TEM plane) so a
long-running step does not look like a frozen GUI.

The job/result contract is intentionally small and JSON-based so a future
persistent-worker server can reuse :func:`run_job` without re-spawning a fresh
interpreter (and re-paying the numba JIT warmup) on every run.

job.json schema
---------------
    {
      "backend": "auto",                      # 'auto'|'cuda'|'numba'|'numpy'
                                              # 'auto' -> 'cuda' when a CUDA GPU
                                              # is present, else 'numba' (see
                                              # _resolve_backend). The GPU path
                                              # allocates the grid as float32.
                                              # 'auto' never picks CUDA for a
                                              # conformal or a lossy job: that
                                              # backend refuses cut-cell
                                              # geometry and has no lossy E
                                              # update.
      "mode": "fdtd",               # optional; "electrostatic" solves once for the
                                    # potential instead of time-stepping (see
                                    # "Electrostatics" below), "magnetostatic"
                                    # once for the magnetic field (see
                                    # "Magnetostatics"), "particles" tracks a
                                    # steady beam through static fields (see
                                    # "particles"). Absent == "fdtd",
                                    # so every earlier job is unchanged.
      "pec_names": {"trace": 1, ..},# optional; part label -> the value that
                                    # labels its cells in materials.npz's
                                    # ``pec_id``. Both together or neither; only
                                    # a static job writes them, and the FDTD
                                    # path reads neither.
      "steps": 1000,
      "conformal_pec": false,       # did this job's voxelisation produce the six
                                    # pec_*_open_* arrays in materials.npz? What
                                    # actually ran, not what the user asked for
                                    # (the workbench falls back to staircase when
                                    # nothing is cut or the background is PEC).
                                    # Read *before* materials.npz is opened,
                                    # because it steers the backend and so the
                                    # grid dtype.
      "conformal_area_threshold": 0.1,  # optional; smallest open area fraction an
                                    # H face may have before it is clamped. The
                                    # run shortens dt (and lengthens "steps" and
                                    # every_N_steps to match) where the clamp
                                    # alone does not keep it stable. Ignored
                                    # without the arrays.
      "lossy": false,               # does materials.npz carry the three sigma_*
                                    # arrays? Same rule as conformal_pec: what
                                    # actually got voxelised, and read before the
                                    # arrays are opened, because a lossy grid is
                                    # CPU-only and that sets the grid dtype.
      "grid":   {"Nx":.., "Ny":.., "Nz":.., "dx":.., "dy":.., "dz":..,
                 "x":[..], "y":[..], "z":[..]},  # optional node-coordinate
                 # arrays (metres, solver frame, strictly increasing, N+1 nodes
                 # per axis). When present the runner builds a non-uniform
                 # rectilinear grid via create_grid_rectilinear (dx/dy/dz then
                 # carry the *minimum* spacing per axis); absent -> uniform
                 # create_grid. The workbench sends them only for a genuinely
                 # graded grid: create_grid_rectilinear derives spacings via
                 # diff(coords), which rounds ~1 ULP off a uniform tick, so a
                 # uniform run stays on create_grid to keep dt/results exact.
      "boundary": {"d_pml": 10, "faces": ["x0",...], "pec_faces": ["z0",...]} | null,
      "source": {"component":"Ez", "x":.., "y":.., "z":..,
                 "excitation": {"type":"gaussian"|"sine"|"sinusoid"|
                                "rectangular"|"gaussian_sine",
                                ...params (SI)...}} | null,
                 # see _build_waveform for the param set.
                 # "sinusoid" is the ramped CW drive (raised-cosine turn-on over
                 # "ramp_cycles" periods), built from the solver's Sinusoid.
      "waveguide_ports": [{"name":.., "normal":"z", "position":..,
                       "face": "z0".."z1",      # the domain face this port
                                                # terminates; WaveguidePort derives its
                                                # ghost-H plane and sign from it
                       "conductor_point": [a,b],# optional: a point inside the
                                                # conductor whose mode to launch
                                                # (solver metres, transverse slice
                                                # order). The mode with phi ~ 1 V
                                                # there is the one; absent =
                                                # the dominant (first) mode
                       "port": "<label>",       # optional: the owning port object;
                                                # every drive row of one multi-
                                                # conductor port shares it
                       "conductor": "<label>",  # optional: that row's conductor,
                                                # echoed into summary["modes"]
                       "bounds": [a0,a1,b0,b1], # optional in-plane subset (solver
                                                # metres, transverse slice order);
                                                # absent = the whole face
                       "drive": "waveform"|"spice"|"chain",
                       "excitation": {"type":.., ...},   # drive "waveform"
                       "netlist": "<path>", "nodes": ["port1p","0"],
                       "sign": 1.0, "uic": false,        # drive "spice"
                       "interface": "<name>"}, ...],     # drive "chain"
                       # A waveguide port face carries NO PML and NO PEC: the port is
                       # the boundary (see "Waveguide ports" below). SEVERAL entries may
                       # share one face -- that is how a multi-conductor port
                       # launches a superposition of modes; their sheets superpose
                       # on the ghost H plane and the plane is factorised once.
      "gaussian_beams": [{"face":"x0".."z1", "angle_deg":.., "waist":<metres>,
                       "directional":true,
                       "excitation": {"type":.., ...}}, ...],
                       # directional Gaussian beams launched from a boundary face,
                       # one PML-depth in (d_pml taken from "boundary"). "angle_deg"
                       # is the E polarization measured in that face's right-handed
                       # transverse frame (see wavesim_solver.sources._FACE_CFG). The face
                       # must be a PML face (the workbench forces it). "waist" is
                       # w0 in metres -- the 1/e E-amplitude radius, sitting at the
                       # launch plane (flat phase front) -- and must be positive;
                       # the workbench resolves its "auto" waist before writing.
                       # The solver zeroes the sheet over the transverse PML slabs,
                       # which is what keeps a DC-containing waveform from growing
                       # without bound there.
      "ngspice_dll": "<path to ngspice.dll>", # optional; library_path for all
                                              # SPICE drives (else PySpice search)
      "lumped_ports": [                       # lumped elements on a line
        {"name":.., "p0":[x,y,z], "p1":[x,y,z],
         "resistance":50.0, "inductance":.., "capacitance":..,  # each optional
         "topology":"series"|"parallel",
         "drive":"none"|"voltage"|"current"|"spice"|"chain",
         "excitation": {"type":.., ...},      # only when drive is voltage/current
         "netlist":"<path>", "nodes":["port1p","0"],  # only when drive == "spice"
         "sign":1.0, "uic":false,
         "interface":"<name>"}, ...],         # only when drive == "chain"
                      # One wavesim_solver.sources.LineSource each: the given branches
                      # wired between the two terminals, optionally in company
                      # with an ideal voltage (Thevenin) or current (Norton)
                      # source. An omitted branch is ABSENT, not zero (a short in
                      # series, an open in parallel); at least one branch or a
                      # drive is required. p0 is the "+" terminal. drive "spice"
                      # wires a SpiceCircuit across the same line instead: the
                      # netlist is the whole circuit (no branches).
      "electrostatic": {                      # required when mode == "electrostatic"
        "potentials": {"trace": 5.0, "gnd": 0.0},  # volts, keyed by part name
        "floating": {"shield": 0.0},          # optional; coulombs, keyed by part
                                    # name. Those parts are equipotentials whose
                                    # VOLTAGE the solve finds, holding the charge
                                    # given (0 = neutral). Disjoint from
                                    # "potentials": a part in both is a
                                    # contradiction the solver refuses. A part in
                                    # neither is grounded at 0 V.
        "boundary": "ground" | "neumann" | {"xmin": "ground", ...},
        "capacitance": true,                  # also extract the C matrix
        "method": "auto",                     # 'auto'|'direct'|'cg'
        "slices": [{"name":.., "field":"phi"|"E"|"D",
                    "normal":"z", "position":..}, ...],
                      # or a tilted plane, as for snapshots below:
                      # "normal": [nx,ny,nz], "center": [x,y,z], "up": [..]
        "lines": [{"name":.., "field":"phi"|"E"|"D",
                   "points": [[x,y,z], ...],     # solver-frame metres
                   "tangents": [[tx,ty,tz], ...],  # unit, direction of travel
                   "s": [..],                    # distance along the path, m
                   "vertex_s": [..],             # s at each curve vertex, m
                   "normal": [nx,ny,nz] | null}, ...]  # the curve's plane
                      # Sampled by the workbench (it has the geometry kernel);
                      # the runner interpolates the field at the points and
                      # saves line_<i>_<comp> beside the geometry it was given.
      },
      "magnetostatic": {                      # required when mode == "magnetostatic"
        "boundary": "flux_wall" | "symmetry" | {"xmin": "flux_wall", ...},
        "inductance": true,                   # also extract the L matrix
        "method": "auto",                     # 'auto'|'direct'|'cg'
        "loops": [{"name":.., "path": [[x,y,z], ...],   # closed filament,
                   "current": 1.0}, ...],     # solver m, A, flows in point order
        "ports": [{"name":.., "current": 1.0, # A, a -> b across the gap
                   "drive": "current"|"voltage", "voltage": ..,  # V, I = V/R
                   "terminals": {"a": {"point": [x,y,z], "normal": [..]},
                                 "b": {...}},  # the two face planes, solver m
                   "channel": {"lo": [i,j,k], "shape": [ni,nj,nk],
                               "bits": "<base64 np.packbits, C order>",
                               "cells": n},   # the gap's cells, a sub-block
                   "gap_m": ..}, ...],
        "slices": [{"name":.., "field":"A"|"B"|"H"|"J",
                    "normal":"z", "position":..}, ...],   # or tilted, as above
      },
      "particles": {                          # required when mode == "particles"
                      # Steady-state particle tracking. The electrostatic field
                      # comes from the "electrostatic" block above (its
                      # potentials, floating parts, boundary, slices and lines;
                      # the capacitance is not extracted). An external
                      # magnetic field comes from the "magnetostatic" block's
                      # "loops" (and "boundary"), when it has any.
        "emitters": [{"name":..,
                      "points": [[x,y,z], ...],   # start points, solver metres
                      "normals": [[nx,ny,nz], ...],  # unit emission normals
                      "areas": [a, ...],          # m² each point stands for
                      "species": {"name": "electron", "charge": -1.602e-19,
                                  "mass": 9.109e-31},   # C, kg; per emitter
                      "model": "fixed"|"space_charge_limited"|"thermionic"|
                               "fowler_nordheim",
                      "current": 1e-3,        # A, model "fixed"
                      "temperature": 1500,    # K, "thermionic"
                      "work_function": 4.5,   # eV, "thermionic" and
                                              # "fowler_nordheim"
                      "beta": 1.0,            # field enhancement, FN
                      "energy_eV": 0.0,       # start energy
                      "half_angle_deg": 0.0, "n_cone": 0}, ...],  # cone spread
        "monitors": [{"name":.., "origin": [x,y,z], "normal": [nx,ny,nz],
                      "radius": null}, ...],  # planes recording crossings
        "space_charge": true,                 # Gun iteration to self-consistency
        "self_magnetic": true,                # include the beam's own B
        "relaxation": 0.3, "tolerance": 1e-3, "max_iterations": 30,
        "cell_fraction": 0.25, "steps_per_turn": 40, "max_steps": 100000,
        "max_tracks": 2000, "record_every": 1  # trajectory recording
      },
                      # results.npz: traj_ids/offsets/x/y/z/t/ekin (ragged:
                      # track k is [offsets[k], offsets[k+1])), hit_id/part/x/y/
                      # z/weight/t/ekin_eV, pmon_<i>_x/y/z/ux/uy/uz/weight/t/
                      # ekin_eV, plus the electrostatic slices. Positions in
                      # solver metres; weights are currents in A.
      "mode_only": false,                     # solve TEM modes only; no FDTD run
      "monitors": {
        "energy": {"full": false, "interior": true},
                      # one whole-domain energy monitor per true region:
                      # "full" sums the entire grid, "interior" the grid less
                      # its absorber cells (which lie inside the domain box, so
                      # 'interior' can drop geometry the user meant to carry
                      # into the PML). Both false records no energy;
                      # an absent "energy" means {"full": true}
        "dissipation": {"full": false, "interior": true},
                      # ohmic power P = sum(sigma*|E|^2*dV), same regions and the
                      # same both-false-means-nothing rule. 'interior' is usually
                      # what is wanted: the PML dissipates by design and would
                      # swamp the material's own loss. Records 0.0 on a lossless
                      # grid rather than refusing.
        "probes":    [{"name":.., "component":"Ez", "x":.., "y":.., "z":..}, ...],
        "snapshots": [{"name":.., "field":"E", "normal":"z",
                       "position":.., "every_N_steps":20}, ...],
                      # "field" ('E'/'H') records all three components; 'S'
                      # records the Poynting vector S = E x H (Sx/Sy/Sz).
                      # A tilted plane gives "normal" as a vector and replaces
                      # "position" with "center" (solver-frame metres); "up"
                      # (optional) sets the plot's vertical in-plane axis:
                      # {"normal": [nx,ny,nz], "center": [x,y,z], "up": [..]}
        "voltages":  [{"name":.., "path": [[x,y,z], ...]}, ...],
        "currents":  [{"name":.., "path": [[x,y,z], ...]}, ...]
      }
    }

materials.npz holds ``eps_x/y/z``, ``mu_x/y/z`` and an optional ``pec_mask``,
plus — for a conformal PEC run — the six ``pec_edge_open_x/y/z`` and
``pec_face_open_x/y/z`` arrays: the dimensionless fraction of each Yee E edge /
H face **not** inside a conductor. Fractions rather than metres, so the solver
multiplies by its own spacing arrays and the geometry keeps a single owner. All
six or none (a partial set is refused): with them the solver integrates the cut
contour, without them it staircases exactly as before. ``pec_mask`` stays in
either case, but is only *read* on the staircase path.

It may also carry the three ``sigma_x/y/z`` arrays — the electric conductivity
in S/m seen by Ex/Ey/Ez — which switch the solver onto its two-coefficient
(lossy-dielectric) E update. All three or none. **Lossy dielectrics only:** a
good conductor belongs in ``pec_mask``, and where the two overlap PEC wins,
since the mask zeroes E after the update regardless. Absent ⇒ the one-coefficient
update, bit-identical to a pre-loss run.

results.npz holds the recorded monitor series (e.g. ``energy_times`` /
``energy_values`` for the whole grid, ``energy_interior_*`` for the PML-free
interior, and ``dissipation_*``/``dissipation_interior_*`` for the ohmic power);
summary.json holds scalar run metadata (dt, steps, wall time, grid
dims, voxel counts, and ``<key>_final``/``<key>_max`` per recorded energy
region — a dissipation region adds ``<key>_energy``, the time integral of the
power, which is the number to weigh against ``U(0) - U(t)``). It also echoes
``lossy`` and ``conformal_pec`` — both read off the *grid*, so they record what
the materials actually were rather than what the job asked for — and, for
a conformal run, ``cut_cells``, ``clamped_faces`` and the
``conformal_area_threshold`` in force. Those are likewise what *ran*: building
the Simulation measures this grid's small-cut stability and shortens ``dt``
when it has to (the failure is not monotone in resolution, so it cannot be
predicted). ``dt`` and ``steps`` in the summary are then the shortened step and
the correspondingly longer count, covering the job's simulated time, and
``dt_requested`` keeps the job's own step. Only if the step would have to fall
below half is the threshold raised instead; then the job's own value is kept
alongside as ``conformal_area_threshold_requested`` and
``clamped_faces`` counts the faces clamped at the threshold actually used. A snapshot stores one frame stack per recorded component (``snapshot_<idx>_<comp>_data``, e.g. ``snapshot_0_Ex_data``)
plus the ``snapshot_<idx>_times`` and the two in-plane node/edge coordinate arrays
(``snapshot_<idx>_edges0`` / ``_edges1``, metres, solver frame) they share; its
summary entry lists the ``field`` and the ``components`` actually saved. The
magnitude |E|/|H| is *not* stored -- the workbench derives it from the three
components (the same sqrt(Fx²+Fy²+Fz²) the solver's own magnitude monitor takes,
over the same collocated slices), which keeps results.npz a third smaller.
Every frame is **collocated to cell centres** by the solver's SnapshotMonitor,
so all components share one coordinate grid and each frame is one cell shorter
than the grid per in-plane axis; the edge arrays stay node coordinates and so
remain one entry longer than the frame (pcolormesh's convention). H frames are
additionally averaged across the half timestep onto the E timebase, so an E and
an H snapshot sharing a ``times`` entry are simultaneous -- what a Poynting
vector needs. The saved frames and edges are the **whole grid**: the PML lies
inside the domain box, so cropping it would hide the part of a body that was
deliberately carried out through the absorber. The summary instead carries
``interior0``/``interior1`` per snapshot -- the absorber-free span of each
in-plane axis in the edges' own frame, or null where that axis absorbs on
neither face -- and the results plot shades the rest.

A snapshot or static slice on a **tilted plane** (vector ``normal``) is sampled
by trilinear interpolation on a uniform square lattice laid on the plane (see
``wavesim_solver.plane``), covering the bounding rectangle of the plane's
intersection with the domain box. The lattice spacing is the smallest cell,
coarsened if needed to hold at most about twice the samples of the grid's
largest axis-aligned slice. It uses the same keys, but ``edges0`` /
``edges1`` are the lattice-cell edges along the plane's ``u`` / ``v`` axes,
in metres from ``center``. Samples outside the domain box are NaN. The
components stay **Cartesian** (Ex/Ey/Ez). The summary entry adds
``"oblique": true`` and the plane's ``center``, ``u``, ``v`` and ``n``
(solver frame), so the consumer can project onto the plane. ``inplane`` is
empty, and ``interior0``/``interior1`` are null. A time-domain one adds
``snapshot_<idx>_absorber``, a bool array of the frame's shape that is True
where the sample lies in the PML. Each TEM mode stores its two
transverse sample-coordinate arrays (``mode_<si>_<mi>_ca`` / ``_cb``), so the
workbench draws them on the real grid (uniform or non-uniform) instead of
assuming a constant cell size. Those are **node** coordinates, one per saved
sample: a mode's profiles are node-indexed, not cell-centred (see
:func:`_solve_modes`).

Waveguide ports
-----------
Each ``waveguide_ports`` entry names a grid plane (the ``normal`` axis and the
``position`` of the plane along it, in the solver frame) plus the ``face`` it
terminates. The runner calls :func:`wavesim_solver.mode_solver.solve_tem_modes` on that
plane to find the TEM mode of the PEC cross-section, hands it to a
:class:`wavesim_solver.sources.WaveguidePort` registered with
``Simulation.add_boundary`` (:func:`_build_waveguide_port`), and saves each solved
mode's 2D field profiles into ``results.npz`` (keys ``mode_<si>_<mi>_phi`` /
``_pec`` / ``_E_<comp>``) with its per-unit-length parameters under
``summary["modes"]``.

**Which mode an entry drives** is set by ``conductor_point`` when present: a
point inside the wanted conductor's cross-section, in solver metres on the two
transverse axes. ``mode_solver._solve_one`` pins φ to exactly 1.0 on the
energized conductor and 0.0 on the others, so the mode with φ ~ 1 there is that
conductor's -- an assignment fixed by the geometry, not by ``ndimage.label``'s
raster ordering. With no point, or a point matching no mode (stderr note), the
entry drives the dominant (first) mode.

**Several entries may name one plane.** A multi-conductor port emits one entry
per energized conductor, all on the same face; their sheets superpose on the
shared ghost H plane (``sources._GhostPlaneGroup``), which is how the port
launches ``Σ aᵢ·fᵢ(t)·modeᵢ``. The cross-section is factorised **once per
distinct plane** and the solve reused across those entries. Each entry still
saves the mode it drives as ``mode_<si>_0``, keeping a port's series and its mode
shapes on one ``si``; modes no entry drives are saved after the ones of the
plane's first entry, so nothing solved goes unreported. A mode entry carries
``driven`` (True for the one its port launches) and, when the workbench named
it, the ``conductor`` it energizes.

Each port also **records its own V(t) and I(t)**, saved as ``port_<si>v_times`` /
``_values`` and ``port_<si>i_*`` with the port named under ``summary["ports"]``
(``si`` is the same plane index the ``mode_<si>_<mi>`` arrays carry, which is
what ties a port's series to its mode shapes). Both come from
:class:`wavesim_solver.sources.WaveguidePort`'s own record and are co-timed at step ``n``:
``V`` is the eps-weighted modal projection of the plane E, ``I`` the Poynting-
paired modal projection of the H plane one cell inside the sheet, signed
**positive into the domain** so ``V*I`` is the power the port delivers inward.
The summary entry also carries the port's ``reference_impedance``
``Z_ref = 1/(s*G)`` -- the impedance that ``(V, I)`` pair is self-consistent
against, so ``a = (V + Z_ref*I)/2`` and ``b = (V - Z_ref*I)/2`` are the incident
and outgoing wave amplitudes (it equals Z0 whenever the admittance scale was
derived rather than overridden) -- and ``sheet_divergence``, the port's own
health check: the transverse divergence of the injected sheet at the *free*
nodes of its plane, which must be at round-off (~1e-14) because the ghost plane
runs open loop and anything left over integrates into a static field on both
port planes. Above the solver's threshold the runner also says so as a status
line, since the solver's own ``warnings.warn`` goes to stderr and the workbench
only surfaces that when a run fails.

A ``WaveguidePort`` is an **impedance sheet on the face**, not a source on an
interior plane: each step it writes the ghost tangential H just outside the face
to ``±s·(V̄ − 2a)·(n̂ × ê)``, which in one expression radiates a forward wave of
``a`` volts inward *and* absorbs whatever returns. Three consequences here:

* **The face carries no PML and no PEC.** The sheet terminates the mode with no
  reflection and — unlike the propagating-only CPML — no DC error, so a
  DC-containing drive (a Gaussian pulse) drains straight back out through it
  instead of stranding static charge. The workbench strips both the absorber pad
  and the PEC wall from a waveguide-port face (``domain.waveguide_port_faces``); the
  termination is local to each port, no far-end load is assumed. The one thing
  the sheet does *not* absorb is field its modal pattern does not describe —
  higher-order modes, or radiation off an open cross-section such as microstrip —
  which now reflects instead of being eaten by a pad. Closed cross-sections
  (coax, stripline) are what this is validated on.
* **The conductors must reach the face.** With no pad and no background gap the
  domain face lands on the geometry's own end, which is exactly what the mode
  solve needs. The runner still nudges the plane one cell inside
  (:func:`_interior_position`): ``grid.axis_index`` returns node ``N`` for a
  top-face plane (out of range for an ``N``-cell axis), and a low-face
  ``WaveguidePort`` writes its ghost H at ``k-1``, so it needs ``k >= 1``.
* **The mode is solved on the run's own grid.** No mode-mesh refinement, by
  design. The sheet's ``ê`` is a forward difference of φ landed on the Yee edges,
  which is an exact null vector of *this* grid's transverse divergence (the
  property that keeps the launch from depositing charge), and its admittance
  scale ``s = 1/(Z₀·G)`` relies on Z₀ and the discrete modal conductance G
  sharing that same discretisation. Solving on a finer mesh and interpolating
  back destroys both — and the Z₀ so found is not the Z₀ the FDTD grid presents,
  which showed up as artefacts. Refine the simulation grid instead.

With ``mode_only`` true the runner solves and saves the modes and skips the FDTD
time-stepping entirely. The workbench's "Compute Mode" button uses this, sending a
job that carries **only the one port** it wants previewed (it plots the modes and
throws the workdir away); a real run solves every port's mode and keeps them in
its own ``results.npz``/``summary.json``. An
optional ``bounds`` ``[a0,a1,b0,b1]`` (solver metres, transverse slice order)
confines the mode solve to a sub-rectangle of the face — e.g. one connector's
cross-section on a plane that cuts several — and is forwarded straight to
``solve_tem_modes(bounds=...)``; absent it solves on the whole face. The solver
embeds a bounded mode back into the full transverse plane (the port needs that
shape), so the runner crops the *saved* ``mode_*`` profiles and
their ``_ca``/``_cb`` coords back to the solved sub-rect (:func:`_bounds_window`)
— the results plot then shows the bounded region, not a face of zeros around it.
The port's own mode keeps its full shape.

Electrostatics
--------------
With ``mode: "electrostatic"`` the runner solves ``div(eps grad phi) = 0`` on the
same grid, with each named PEC part held at its assigned potential
(:func:`_run_electrostatic`), and never builds a CPML, a source, a port or a time
loop. It reuses the grid because the geometry *is* the same geometry: eps, the
conductors and the cut-cell open fractions all mean here what they mean to the
field solver, so a conformal or a graded run stays conformal or graded. Nothing
in this path reads ``dt``, ``Ex``..``Hz`` or the CFL condition.

Conductors are addressed by name, which ``pec_mask`` alone cannot express (it
answers "is this cell metal?", and a boundary condition has no name). The
workbench labels every PEC body: ``materials.npz`` gains ``pec_id`` and job.json
the matching ``pec_names``.

phi lives on the Yee **nodes**, which is what makes it fit -- the difference of
phi across an edge is that edge's E component. Slices are saved under the same
``snapshot_<i>_<comp>_data`` keys as a time-domain snapshot, as a stack of one
frame, with ``E``/``D`` collocated **to the nodes** (not to cell centres) so that
every quantity shares phi's coordinate grid. Their ``_edges0``/``_edges1`` are
therefore the **dual** cells (:func:`_node_dual_edges`), not ``grid.x``: that
array holds the N+1 boundaries of N cells while these are N samples sitting at
nodes, and drawing one against the other shifts the picture half a cell.

A conductor may instead be left **floating** (``electrostatic.floating``, a
charge per part): it is still an equipotential, but the number pinned is its
total charge and its potential is an unknown of the solve — an unconnected trace
picking up a voltage, an unbiased guard ring, a charged isolated body. The two
are exclusive per part, and a part in neither is grounded at 0 V. Grounded and
floating are easy to blur and are not the same conductor: grounded is 0 V holding
whatever charge that takes, floating is 0 C sitting at whatever potential that
takes. The found voltages come back in
``summary["electrostatic"]["floating_potentials"]``.

``summary["electrostatic"]`` carries the applied potentials, the charges asked of
any floating parts and the potentials they settled at, the per-conductor
charge, the field energy, and -- when asked for -- the capacitance matrix in both
conventions. ``maxwell[i][j]`` is dQ_i/dV_j with every other conductor grounded,
which is what a field solve measures; ``mutual`` is the two-terminal capacitance
people draw between pins. They are routinely confused, so both are named rather
than one being "the" capacitance matrix. Extraction drives one *body* at a time:
two named parts that are one lump of metal cannot be driven independently, so a
representative is chosen and the fusion reported under ``capacitance.fused``.

Magnetostatics
--------------
With ``mode: "magnetostatic"`` the runner solves ``curl(nu curl A) = J`` once on
the same grid (:func:`_run_magnetostatic`, ``wavesim_solver.Magnetostatics``) and, like
the electrostatic path, never builds a CPML, a source, a port or a time loop. A
lives on the Yee E edges and B/H on the H faces, so mu_r, the conductors and the
cut-cell fractions are read exactly as the FDTD reads them. PEC expels flux (the
high-frequency limit); a material with sigma carries the DC current of a port's
return path.

The sources are ``loops`` (closed filaments: their self-inductance depends on the
mesh, their mutual inductance does not) and ``ports``. A port's gap travels as a
packed cell block in job.json (a voxel-cache hit copies materials.npz verbatim, so
it cannot carry per-run extras); its terminals are derived here, as the gap's node
closure on conductor nodes, split by the nearer face plane
(:func:`_ms_port_masks`). Slices are saved under the
same one-frame ``snapshot_*`` keys as the electrostatic ones, collocated to the
nodes (``A_nodes`` .. ``J_nodes``), so they share the dual-cell edges and the
results window draws them unchanged. Each Current Monitor path in
``monitors.currents`` is evaluated as the loop integral of the static H -- exact
by discrete Ampere's law -- and saved in ``summary["magnetostatic"]["currents"]``.

``summary["magnetostatic"]`` carries each source's current (and a port's DC
resistance where it has one), the field energy (both 1/2 int B.H and 1/2 int A.J,
which agree to solver accuracy), the flux each source links, and -- when asked
for -- the inductance matrix, with the filament sources named so their
mesh-dependent diagonal is not mistaken for a result.

SPICE drives
------------
A lumped port or a waveguide port can be driven by a user ngspice netlist in
lockstep with the fields (:class:`wavesim_solver.circuit.SpiceCircuit`). Either
way the port's job entry carries ``drive: "spice"`` and the netlist fields. A
lumped port is a ``LineSource(circuit=...)`` on its line (see below); a
waveguide port stays the impedance sheet on its face, with the circuit setting
its launch (``WaveguidePort(circuit=...)``), so its face keeps no
PML and its V(t)/I(t) and modes are saved like any waveguide port's. The
ngspice shared library is taken from ``ngspice_dll`` (else PySpice's own
search). One netlist drives one port; several ports run independent ngspice
instances.

Lumped ports
------------
Each ``lumped_ports`` entry is one :class:`wavesim_solver.sources.LineSource` across a
straight ``p0 -> p1`` gap: up to three R/L/C branches wired ``series`` or
``parallel``, with an optional ideal voltage (Thevenin) or current (Norton)
source in company. The reactive branches are integrated with the trapezoidal
companion model (:mod:`wavesim_solver.lumped`), whose every branch resistance is
positive and finite, so **no value of L or C imposes a timestep limit** — a job
that was stable without the element stays stable with it. With ``drive:
"spice"`` the entry is a ``LineSource(circuit=SpiceCircuit(...))`` on the same
line and the netlist replaces the branches. Either way the port series land in
``results.npz`` as ``lumped_<idx>v_*`` / ``lumped_<idx>i_*`` with names and
branch values (or the netlist name) under ``summary["lumped_ports"]``.

The element contributes **exactly** its own admittance — measured spectrally
solver-side to four figures over 4–30 GHz — so there is nothing for the caller to
pre-compensate. Two discretisation facts the caller does own: the Yee cells the
line bridges keep their own gap capacitance ``C_cell = eps*dA/dl`` (``= dt/kappa``)
in **parallel** with it, which moves with the mesh and is only fixable by meshing;
and two elements sharing a line inject sequentially rather than as one solved
circuit, each then adding its own ``kappa/2`` in series — a single entry with a
``topology`` network is the way to put two branches on one gap.

Chained runs
------------
``runner.py --chain <chaindir>`` steps several member jobs in lock-step, their
ports joined by one circuit (:class:`wavesim_solver.chain.Chain`). A member is
an ordinary job folder; a port that joins the chain has ``drive: "chain"`` and
an ``interface`` name (default: the port's ``name``) in its ``lumped_ports`` or
``waveguide_ports`` entry. Run on its own (``runner.py <workdir>``) such a
port is an open circuit (lumped; it still records its voltage) or a matched
absorber (waveguide).
``<chaindir>/chain.json``::

    {
      "chain_version": 1,
      "members": [{"name": "A", "workdir": "A"}, ...],  # relative to chaindir
      "netlist": "circuit.cir",          # the interconnect, SPICE syntax
      "ports": [{"member": "A", "interface": "P1",
                 "plus": "n1", "minus": "0"}, ...],  # netlist nodes per port
      "max_time": 2e-9,                  # optional, seconds; or "steps";
                                         # else the longest member's own
      "circuit_backend": "auto",         # optional; "linear" is built in
      "save_nodes": ["n1", ...]          # optional node voltages to record
    }

Every interface named by a member must be wired here and vice versa. The
netlist is a SPICE deck whose first line is its title; v1 reads wires (shared
node names), R, L and C (:mod:`wavesim_solver.netlist`). All members run on the
smallest of their CFL steps; each one's step count and snapshot cadence keep
its own simulated time. Each member folder gets its usual ``results.npz`` /
``summary.json`` (with ``summary["chain"]``). The chain folder's
``results.npz`` uses a run folder's keys, so one reader serves both: each
wired port's own V/I record as ``lumped_<k>v_*`` / ``lumped_<k>i_*`` (named
``<member>.<interface>`` under ``summary["lumped_ports"]``, ``drive: "chain"``)
and each saved node as ``voltage_<k>_*`` (``summary["voltages"]``). Its
``summary.json`` also lists ``members`` and ``interfaces`` (nodes, kind,
circuit resistance). A failure writes ``{"ok": false, "error": ...}`` to the
chain folder's ``summary.json``.
"""

import json
import math
import os
import sys
import time


# --------------------------------------------------------------------------- #
# Job I/O helpers
# --------------------------------------------------------------------------- #

def _load_job(workdir):
    """Read and return the ``job.json`` dict from *workdir*."""
    with open(os.path.join(workdir, "job.json"), "r", encoding="utf-8") as handle:
        return json.load(handle)


#: This script's folder, ``solver/``, which holds the ``wavesim_solver`` package.
SOLVER_DIR = os.path.dirname(os.path.abspath(__file__))


def _ensure_solver_importable():
    """Put ``solver/`` on ``sys.path`` so ``import wavesim_solver`` resolves.

    Running this file as a script does that already; this covers importing it
    as a module (the checks and tests do).
    """
    if SOLVER_DIR not in sys.path:
        sys.path.insert(0, SOLVER_DIR)


def _emit_progress(done, total):
    """Print a single ``PROGRESS done/total`` line for the FreeCAD side.

    Flushed immediately so QProcess sees each update as it happens rather than
    in one buffered burst at the end.
    """
    sys.stdout.write("PROGRESS {}/{}\n".format(done, total))
    sys.stdout.flush()


def _emit_status(message):
    """Print a ``STATUS <text>`` line for the FreeCAD side to show to the user.

    Used for the coarse, non-numeric stages (loading the solver, factorising a
    TEM plane, ...) where there is no step count to drive a progress bar but the
    work can still take long enough that the GUI looks frozen without feedback.
    Flushed immediately so each stage appears as it happens. Any embedded
    newlines are escaped so the whole message stays on one stdout line (the
    FreeCAD side splits stdout on newlines); it un-escapes them for display.
    """
    sys.stdout.write("STATUS {}\n".format(message.replace("\n", "\\n")))
    sys.stdout.flush()


# The FreeCAD side asks for the results so far by writing this file into the
# run folder; its content is the request's sequence number. The answer goes to
# partial/<seq>/ -- a fresh folder per answer, because on Windows a file FreeCAD
# still has open cannot be replaced -- with summary.json written last, as the
# sign the folder is complete. The FreeCAD side (wavesim_workbench/run.py) owns the
# other half of this contract.
PARTIAL_REQUEST = "partial.request"
PARTIAL_DIR = "partial"
# How often the step callback looks for a request, in seconds.
_PARTIAL_POLL_S = 0.25


class _PartialResults:
    """Answer FreeCAD's mid-run requests for the results recorded so far."""

    def __init__(self, workdir):
        self.workdir = workdir
        self.request = os.path.join(workdir, PARTIAL_REQUEST)
        self.root = os.path.join(workdir, PARTIAL_DIR)
        self._next_check = 0.0
        self._seq = None

    def requested(self):
        """True if a request is waiting; consumes it. Cheap between checks."""
        now = time.monotonic()
        if now < self._next_check:
            return False
        self._next_check = now + _PARTIAL_POLL_S
        if not os.path.isfile(self.request):
            return False
        try:
            with open(self.request, "r", encoding="utf-8") as handle:
                self._seq = int(handle.read().strip() or 0)
            os.remove(self.request)
        except (OSError, ValueError):
            return False      # half-written or just replaced: next check
        return True

    def write(self, done, collect):
        """Write ``collect()``'s arrays and summary to ``partial/<seq>/``.

        A failure is reported and swallowed: a request for a look at the run
        must never be what ends it.
        """
        import numpy as np

        t0 = time.perf_counter()
        _emit_status("Writing the results so far for FreeCAD (step {:,})..."
                     .format(done))
        out = os.path.join(self.root, str(self._seq))
        try:
            os.makedirs(out, exist_ok=True)
            arrays, summary = collect()
            np.savez(os.path.join(out, "results.npz"), **arrays)
            tmp = os.path.join(out, "summary.json.tmp")
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2)
            os.replace(tmp, os.path.join(out, "summary.json"))
        except Exception as exc:
            _emit_status("Could not write the results so far: {}".format(exc))
            return
        _emit_status("Results so far written ({:.1f} s)."
                     .format(time.perf_counter() - t0))

    def discard(self):
        """Delete every answer and any unanswered request (never raises)."""
        import shutil

        shutil.rmtree(self.root, ignore_errors=True)
        try:
            os.remove(self.request)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# Backend selection — pick the fastest available update-kernel backend
# --------------------------------------------------------------------------- #

# The conformal (Dey-Mittra) PEC open-fraction arrays in materials.npz, in the
# order wavesim_solver.set_material_arrays takes them. Written by the FreeCAD-side
# voxeliser; all six or none.
_CONFORMAL_KEYS = (
    "pec_edge_open_x", "pec_edge_open_y", "pec_edge_open_z",
    "pec_face_open_x", "pec_face_open_y", "pec_face_open_z",
)

# The electric-conductivity arrays in materials.npz (S/m), in the order
# wavesim_solver.set_material_arrays takes them. All three or none, like the conformal
# set: the solver refuses a partial one, since it would leave one field
# component undamped while the other two decayed.
_SIGMA_KEYS = ("sigma_x", "sigma_y", "sigma_z")


def _cuda_available():
    """Return ``True`` when a CUDA GPU usable by the solver is present.

    Probes numba's CUDA driver binding. ``wavesim_solver.backend_cuda`` forces the
    legacy ctypes binding on import (the default native one is blocked by
    Windows Smart App Control on some machines); mirror that here so the probe
    uses the same binding the run will. Any import or driver error is swallowed
    and treated as "no GPU", so a machine without CUDA simply falls back to the
    CPU backend instead of failing the run.
    """
    os.environ.setdefault("NUMBA_CUDA_USE_NVIDIA_BINDING", "0")
    try:
        from numba import cuda
        return bool(cuda.is_available())
    except Exception:
        return False


def _resolve_backend(requested, conformal=False, lossy=False):
    """Resolve a job's requested backend string to a concrete backend name.

    ``'auto'`` (the workbench default) becomes ``'cuda'`` when a CUDA GPU is
    available, else ``'numba'`` (the multithreaded CPU backend). An explicit
    ``'numpy'``/``'numba'``/``'cuda'`` is honoured unchanged, so a user can force
    the CPU path on a GPU box, or demand the GPU and get a clear solver error if
    it is missing. FreeCAD's Python cannot make this choice (it cannot import
    numba), which is why the ``'auto'`` sentinel is resolved here on the solver
    side rather than when the job is written.

    **Conformal PEC is not implemented on CUDA and the backend refuses it**
    rather than silently staircasing (its H update would integrate the full face
    area while E is masked by the cut geometry — a wrong answer that looks like a
    working run). Since the workbench ships ``'auto'``, every conformal run on a
    GPU box would otherwise die at the first H update, so ``'auto'`` resolves to
    ``'numba'`` for a conformal job. An explicit ``'cuda'`` is left alone: the
    user named the GPU, and the solver's own ``NotImplementedError`` says far
    more than a silent downgrade would.

    **A lossy dielectric is CPU-only** for the same reason: the CUDA E update has
    no ``Ca``/``Cb`` pair, so a grid carrying conductivity would step as though it
    were lossless. The solver refuses it rather than doing that, so ``'auto'``
    resolves to ``'numba'`` here too, and an explicit ``'cuda'`` is again left to
    the solver's own error.
    """
    requested = (requested or "auto").lower()
    if requested != "auto":
        return requested
    if conformal or lossy:
        return "numba"
    return "cuda" if _cuda_available() else "numba"


# --------------------------------------------------------------------------- #
# Excitation waveforms — build the point source's temporal profile
# --------------------------------------------------------------------------- #

def _build_waveform(ws, s):
    """Build the solver temporal waveform ``f(t)`` for a point-source spec *s*.

    Reads the ``excitation`` sub-dict (the job.json contract shared with the
    workbench's :mod:`wavesim_workbench.excitation`). The maths is duplicated here on
    purpose rather than importing workbench code, so the solver side stays free
    to grow its own native waveform classes. Any callable ``f(t) -> float`` is a
    valid waveform (see ``wavesim_solver.sources``).
    """
    exc = s["excitation"]
    typ = exc.get("type", "gaussian")
    amp = float(exc.get("amplitude", 1.0))

    if typ == "gaussian":
        # Reuse the solver's own pulse so a plain Gaussian stays identical to
        # earlier runs (width = 1/(2*pi*fmax), t0 = 4*width).
        return ws.GaussianPulse.for_fmax(
            float(exc.get("fmax", 30.0e9)), amplitude=amp
        )

    if typ == "sine":
        freq = float(exc.get("frequency", 30.0e9))
        phase = math.radians(float(exc.get("phase_deg", 0.0)))
        return lambda t: amp * math.sin(2.0 * math.pi * freq * t + phase)

    if typ == "sinusoid":
        # Ramped CW. Use the solver's native Sinusoid so the launch machinery can
        # read its ``center_frequency`` (it tunes a directional beam's H time
        # shift to the numerical phase velocity). ``phase`` is in
        # radians solver-side; ``ramp_cycles`` is the raised-cosine turn-on length.
        return ws.Sinusoid(
            frequency=float(exc.get("frequency", 30.0e9)),
            amplitude=amp,
            phase=math.radians(float(exc.get("phase_deg", 0.0))),
            ramp_cycles=float(exc.get("ramp_cycles", 3.0)),
        )

    if typ == "rectangular":
        start = float(exc.get("start_time", 0.0))
        rise = float(exc.get("rise_time", 0.0))
        flat = float(exc.get("flat_time", 0.0))
        fall = float(exc.get("fall_time", 0.0))
        end = start + rise + flat + fall

        def rect(t):
            up = (1.0 if t >= start else 0.0) if rise <= 0.0 \
                else min(max((t - start) / rise, 0.0), 1.0)
            down = (1.0 if t <= end else 0.0) if fall <= 0.0 \
                else min(max((end - t) / fall, 0.0), 1.0)
            return amp * min(up, down)

        return rect

    if typ == "gaussian_sine":
        fmax = max(float(exc.get("fmax", 10.0e9)), 1.0e-30)
        width = 1.0 / (2.0 * math.pi * fmax)
        t0 = 4.0 * width
        freq = float(exc.get("frequency", 30.0e9))
        phase = math.radians(float(exc.get("phase_deg", 0.0)))
        return lambda t: (amp
                          * math.exp(-0.5 * ((t - t0) / width) ** 2)
                          * math.sin(2.0 * math.pi * freq * (t - t0) + phase))

    # Unknown type: a unit Gaussian rather than failing the whole run.
    return ws.GaussianPulse.for_fmax(
        float(exc.get("fmax", 30.0e9)), amplitude=amp
    )


# --------------------------------------------------------------------------- #
# Waveguide ports — solve each plane's transverse-static mode
# --------------------------------------------------------------------------- #

def _f(value):
    """Coerce a possibly-``None`` solver parameter to a JSON-friendly float."""
    return None if value is None else float(value)


# In-plane axes (in array-index order) of the slice perpendicular to a normal,
# mirroring ``wavesim_solver.monitors.record_snapshot``'s plane extraction.
_INPLANE_AXES = {"z": ("x", "y"), "y": ("x", "z"), "x": ("y", "z")}


def _field_components(field):
    """The three component tokens of field ``'E'``/``'H'``/``'S'`` (Poynting)."""
    u = str(field).upper()
    f = "S" if u.startswith("S") else ("H" if u.startswith("H") else "E")
    return [f + axis for axis in ("x", "y", "z")]


# Energy monitors: solver region -> the base key its series takes in results.npz.
# 'full' takes the bare "energy" prefix.
_ENERGY_KEY = {"full": "energy", "interior": "energy_interior"}

# Dissipation monitors, same scheme, so the two series read as the pair they
# are (U(0) - U(t) = integral of P dt).
_DISSIPATION_KEY = {"full": "dissipation", "interior": "dissipation_interior"}


def _monitor_regions(cfg):
    """The ``region`` values requested by a ``monitors.<name>`` entry.

    *cfg* is the per-region dict ``{"full": .., "interior": ..}``. Shared by
    the energy and dissipation monitors, which carry the same region/d_pml/faces
    trio solver-side and are auto-filled by the same hook.
    """
    return [r for r in ("full", "interior") if cfg.get(r)]


class _PoyntingComponentView:
    """Presents one Cartesian component of a ``PoyntingMonitor`` as a
    ``SnapshotMonitor``-shaped monitor so the snapshot save/crop loop can treat
    Poynting (S = E x H) exactly like an E or H field.

    A ``PoyntingMonitor`` records one ``(Na, Nb, 3)`` frame (Sx, Sy, Sz) per
    step; a ``SnapshotMonitor`` records one ``(Na, Nb)`` scalar frame. This view
    slices out component *comp_index* so its ``.snapshots`` is a list of 2D
    frames, its ``.snap_times`` and ``.normal`` mirror the shared monitor, and
    the results plot derives |S| and the in-plane power-flow quiver from the
    three views just as it does for a field's components.
    """

    def __init__(self, poynting, comp_index, normal):
        self._poynting = poynting
        self._i = int(comp_index)
        self.normal = normal
        self._cache = None

    @property
    def snapshots(self):
        # Recorded lazily during the run, so slice on first access afterwards.
        # (numpy is imported inside ``run_job``, not at module scope.)
        if self._cache is None:
            import numpy as np
            self._cache = [np.asarray(f)[..., self._i]
                           for f in self._poynting.snapshots]
        return self._cache

    @property
    def snap_times(self):
        return self._poynting.snap_times

    @property
    def lattice(self):
        """The sample lattice of an oblique Poynting monitor, else ``None``."""
        return getattr(self._poynting, "lattice", None)


def _oblique_plane(spec):
    """``(center, normal, up)`` of a slice spec on a tilted plane, or ``None``.

    A slice whose ``normal`` is an axis name ('x'/'y'/'z') is axis-aligned and
    placed by ``position``. A slice whose ``normal`` is a 3-vector is oblique
    and needs ``center`` (solver frame, metres); ``up`` is optional.
    """
    normal = spec.get("normal", "z")
    if isinstance(normal, str):
        return None
    center = spec.get("center")
    if center is None:
        raise ValueError("slice {!r} has a vector normal but no 'center'"
                         .format(spec.get("name", "")))
    up = spec.get("up")
    return ([float(c) for c in center], [float(c) for c in normal],
            None if up is None else [float(c) for c in up])


def _oblique_meta(lattice):
    """Summary entries describing an oblique slice's plane (solver frame)."""
    return {
        "oblique": True,
        "center": [float(c) for c in lattice.center],
        "u": [float(c) for c in lattice.u],
        "v": [float(c) for c in lattice.v],
        "n": [float(c) for c in lattice.n],
    }


def _axis_nodes(grid, axis):
    """The node (edge) coordinate array of *grid* along *axis* ('x'/'y'/'z')."""
    return {"x": grid.x, "y": grid.y, "z": grid.z}[axis]


def _axis_centers(grid, axis):
    """The cell-centre coordinate array of *grid* along *axis*."""
    return {"x": grid.xc, "y": grid.yc, "z": grid.zc}[axis]


def _bounds_window(grid, mode, bounds):
    """Index window ``(ia0, ia1, ib0, ib1)`` of a ``bounds`` rect on *mode*'s plane.

    Mirrors ``mode_solver.solve_tem_modes``'s own sub-rect indexing, so the saved
    profiles can be cropped back to exactly the cells it solved. ``None`` when the
    rect degenerates to nothing (⇒ save the whole plane, as before).

    That includes the solver's one-node reach past ``axis_index``: the profiles
    are node-indexed, and a rect covering cells ``ia0..ia1-1`` stands on nodes
    ``ia0..ia1``. Crop one node short and the saved picture is not the region
    that was solved -- and, worse, the two would disagree only on the far edge,
    which is exactly where the interesting boundary usually is.
    """
    a0, a1, b0, b1 = bounds
    ta = mode.transverse_axes
    shape = mode.phi.shape          # numpy is not imported at module scope here
    ia0, ia1 = grid.axis_index(ta[0], a0), grid.axis_index(ta[0], a1)
    ib0, ib1 = grid.axis_index(ta[1], b0), grid.axis_index(ta[1], b1)
    if ia1 <= ia0 or ib1 <= ib0:
        return None
    return ia0, min(ia1 + 1, shape[0]), ib0, min(ib1 + 1, shape[1])


def _crop_plane(arr, win):
    """Crop a full-plane 2D profile to a :func:`_bounds_window` (no-op if ``None``)."""
    if win is None:
        return arr
    ia0, ia1, ib0, ib1 = win
    return arr[ia0:ia1, ib0:ib1]


def _mode_at_point(np, modes, grid, point, name):
    """Pick the mode that energizes the conductor containing *point*.

    *point* is ``(a, b)`` in solver metres on the mode's two transverse axes --
    the workbench's ``conductor_point``, derived from a point inside that
    conductor's CAD cross-section. ``mode_solver._solve_one`` pins φ to **exactly
    1.0** on the energized conductor and 0.0 on every other one, so the mode whose
    φ is ~1 there *is* the one driving that conductor. That makes the assignment a
    property of the geometry rather than of ``ndimage.label``'s raster ordering.

    ``None`` (with an stderr note) when the point lands on no conductor -- a
    conductor that moved off the plane, or a table built against different
    geometry -- so the caller can fall back rather than drive the wrong mode.
    """
    axes = list(getattr(modes[0], "transverse_axes", []))
    if len(axes) != 2:
        return None
    shape = np.asarray(modes[0].phi).shape
    ia = min(max(grid.axis_index(axes[0], float(point[0])), 0), shape[0] - 1)
    ib = min(max(grid.axis_index(axes[1], float(point[1])), 0), shape[1] - 1)
    best, best_phi = None, 0.5   # φ is 1.0 on the energized conductor
    for mode in modes:
        value = float(np.asarray(mode.phi)[ia, ib])
        if value > best_phi:
            best, best_phi = mode, value
    if best is None:
        sys.stderr.write(
            "wavesim: port '{}' points at ({:.6g}, {:.6g}) m on the plane, which "
            "is not inside any solved signal conductor (it may be the grounded "
            "reference, or the geometry may have moved); falling back to the "
            "dominant mode.\n".format(name, point[0], point[1])
        )
    return best


def _choose_mode(np, modes, grid, entry, name):
    """Pick the mode an entry drives: the one energizing the conductor at
    ``conductor_point`` (written by a port's conductor table), else the dominant
    (first) mode.
    """
    point = entry.get("conductor_point")
    if point:
        match = _mode_at_point(np, modes, grid, point, name)
        if match is not None:
            return match
    return modes[0]


def _build_waveguide_port(ws, mode, grid, face, name, waveform=None, circuit=None):
    """Build the :class:`wavesim_solver.sources.WaveguidePort` boundary for *mode*.

    A waveguide port is an **impedance sheet on the domain face**, registered with
    ``Simulation.add_boundary`` so it runs between the H and E updates (it writes
    the ghost tangential H the very next E update consumes; a source hook, which
    runs after the E update, would be clobbered by the following H update). The
    same sheet launches the mode inward and terminates the plane -- with no
    reflection and no DC error, which is why the face needs no PML behind it.

    *face* (``'x0'``..``'z1'``) is passed straight through: ``WaveguidePort`` derives
    the ghost-H plane index and its sign from it, so nothing here has to encode a
    propagation direction.

    **No amplitude correction.** ``_build_waveform`` already folds the
    excitation's amplitude into ``f(t)``, and ``WaveguidePort``'s ``amplitude`` is the
    launched *forward-wave* voltage, calibrated by the solver to land one forward
    volt per unit on any grid or fill. So ``amplitude=1.0`` with the amplitude-
    carrying waveform is exactly the contract the workbench documents; scaling
    here would double-count. A *circuit* (a SPICE drive) replaces the waveform;
    with neither the port is a pure absorber.

    The port is compiled eagerly rather than on the first step, so a plane it
    cannot be built on -- no transverse E energy, a mode solved without ``Z₀``
    (its admittance scale is derived from Z₀ and has no fallback), or a low-face
    port whose ghost-H plane would fall off the grid -- is reported against the
    port's name before time-stepping starts.
    """
    if circuit is not None:
        port = ws.WaveguidePort(mode, face=face, circuit=circuit)
    elif waveform is not None:
        port = ws.WaveguidePort(mode, amplitude=1.0, waveform=waveform, face=face)
    else:
        port = ws.WaveguidePort(mode, face=face)
    try:
        port._setup(grid)
    except ValueError as exc:
        raise RuntimeError(
            "Waveguide port '{}' cannot be built on this plane: {}".format(name, exc)
        )
    return port


def _interior_position(normal, position, grid):
    """Nudge a face port's plane onto a cell the solver can actually use.

    A face port's plane sits on the domain boundary node, and the cell it lands
    on is ``grid.axis_index(normal, position)`` -- the *nearest node* used as a
    cell index. That needs clamping at both ends:

    * On a **high** face it returns node ``N``, one past the last cell of an
      ``N``-cell axis, which the mode solver's plane slice cannot index.
    * A low-face :class:`wavesim_solver.sources.WaveguidePort` writes its ghost H at
      ``k-1``, so its plane must sit at least one cell in.

    The clamp is therefore ``[1, N-1]``. Returns the clamped cell's node
    coordinate (or *position* unchanged when nothing moved).

    Applying it to *position* up front keeps the solve, the saved profiles and
    the port itself on one populated plane. A no-op for a genuinely interior
    port, whose cell is already well inside the range.
    """
    N = {"x": grid.Nx, "y": grid.Ny, "z": grid.Nz}[normal]
    coords = {"x": grid.x, "y": grid.y, "z": grid.z}[normal]
    k = grid.axis_index(normal, position)
    k_interior = min(max(k, 1), N - 1)
    return float(coords[k_interior]) if k_interior != k else position


def _solve_all_modes(ws, np, grid, job, chain_terminal=None):
    """Solve the TEM modes of every waveguide-port plane (any drive).

    Returns ``(waveguide_ports, mode_arrays, mode_meta)``:

    * ``waveguide_ports`` — one ``(plane_index, name, port)`` triple per
      ``waveguide_ports`` entry, the port a :class:`wavesim_solver.sources.WaveguidePort`
      boundary driving the chosen mode (:func:`_build_waveguide_port`). The plane
      index is the one the ``mode_<si>_<mi>`` arrays are keyed by, so the port's
      recorded V(t)/I(t) can be saved against the same ``si`` as its mode
      shapes;
      empty when ``mode_only``.
    * ``mode_arrays`` — the 2D field profiles for ``results.npz``
      (``mode_<si>_<mi>_phi`` / ``_pec`` / ``_E_<comp>``).
    * ``mode_meta`` — per-mode metadata for ``summary["modes"]``.

    Every mode is solved on *grid* itself -- the run's own FDTD grid, honouring
    any ``bounds``. There is deliberately no finer mode mesh: a ``WaveguidePort``'s
    profile must be a discrete null vector of *this* grid, and a Z₀ measured on a
    different mesh is not the Z₀ the run presents (see the module docstring).

    **Several entries may share one plane.** A multi-conductor waveguide port emits
    one entry per energized conductor, all on the same face, whose sheets
    superpose there. The cross-section is therefore factorised **once per
    distinct plane** (``normal``/``position``/``bounds``) and the solve reused --
    it is the expensive step and it does not depend on which conductor is being
    driven. Each entry still saves the mode *it* drives under its own ``si``, so
    the invariant that a port's V(t)/I(t) and its mode shapes share one index
    holds per drive row; modes no entry claims are saved against the plane's
    first entry so nothing solved goes unreported.
    """
    mode_only = bool(job.get("mode_only", False))

    # Every plane needing a mode solve, tagged with its drive.
    planes = [(t.get("drive") if t.get("drive") in ("spice", "chain")
               else "waveguide", t)
              for t in job.get("waveguide_ports") or []]

    waveguide_ports = []
    mode_arrays = {}
    mode_meta = []

    n_ports = len(planes)

    # --- pass 1: describe every entry, and solve each distinct plane once ---- #
    entries = []          # per si: the resolved parameters of that entry
    solved = {}           # plane key -> (modes, win)
    for si, (kind, t) in enumerate(planes):
        normal = t.get("normal", "z")
        name = t.get("name", "port")
        # Nudge the plane onto a usable cell *before* solving, so the solve, the
        # saved profiles and the port all sit on the same populated plane. The
        # face has no absorber, so this only moves it off the very edge
        # (nearest-node lands a high-face plane on node N, past the last cell, and
        # a low-face WaveguidePort needs a cell at k-1).
        position = _interior_position(normal, float(t.get("position", 0.0)), grid)

        # Characteristic frequency/amplitude for the results tree. A circuit-
        # driven port has no waveform (the circuit drives it), so it carries none.
        if kind in ("spice", "chain"):
            fmax, amplitude = 0.0, 1.0
        else:
            exc_spec = t.get("excitation") or {}
            etype = exc_spec.get("type", "gaussian")
            amplitude = float(exc_spec.get("amplitude", 1.0))
            if etype in ("sine", "gaussian_sine"):
                fmax = float(exc_spec.get("frequency", 0.0))
            else:  # gaussian uses fmax; rectangular has none
                fmax = float(exc_spec.get("fmax", 0.0))

        # Optional in-plane bounds (solver-frame metres, transverse slice order).
        bounds = t.get("bounds")
        # Two entries share a solve only if they name the same cell of the same
        # axis with the same sub-rect. ``position`` is already snapped to a node
        # by _interior_position, so equality here is exact, not approximate.
        key = (normal, float(position), tuple(bounds) if bounds else None)
        entries.append({
            "si": si, "kind": kind, "cfg": t,
            "normal": normal, "name": name, "position": position,
            "fmax": fmax, "amplitude": amplitude,
            "bounds": bounds, "key": key,
        })

        if key in solved:
            continue
        prefix = "Port {}/{}: ".format(si + 1, n_ports) if n_ports > 1 else ""
        _emit_status(
            "{}solving TEM mode on the {}-plane of '{}'\n"
            "(factorising the cross-section; this scales with grid "
            "size)...".format(prefix, normal, name)
        )
        # Confine the mode solve to a sub-rectangle of the face when the port
        # carries ``bounds``. Absent => the whole face.
        modes = ws.solve_tem_modes(
            grid, normal=normal, position=position,
            bounds=tuple(bounds) if bounds else None,
            compute_params=True,
        )
        _emit_status(
            "{}found {} TEM mode(s); building field profiles...".format(
                prefix, len(modes)
            )
        )
        # ``solve_tem_modes`` embeds a bounded solve back into the *full* plane
        # (the port needs the full transverse shape), padding it with zeros. Crop
        # the **saved** profiles back to the cells actually solved, so the results
        # plot draws the bounded region the user selected instead of a face of
        # zeros around it. The in-memory ``mode`` handed to ``WaveguidePort``
        # below keeps its full shape and is untouched.
        win = _bounds_window(grid, modes[0], bounds) if (bounds and modes) else None
        solved[key] = (modes, win)

    # --- pass 2: which mode does each entry drive? -------------------------- #
    # Done before anything is saved, so the plane's first entry knows which of
    # its modes nobody claimed and can report those too.
    for entry in entries:
        modes, _win = solved[entry["key"]]
        entry["chosen"] = None if (not modes or mode_only) else _choose_mode(
            np, modes, grid, entry["cfg"], entry["name"])

    first_of_plane = {}
    for entry in entries:
        first_of_plane.setdefault(entry["key"], entry["si"])
    claimed = {}   # plane key -> ids of the modes some entry drives
    for entry in entries:
        if entry["chosen"] is not None:
            claimed.setdefault(entry["key"], set()).add(id(entry["chosen"]))

    # --- pass 3: save profiles, and build the ports ------------------------- #
    for entry in entries:
        si, kind, t = entry["si"], entry["kind"], entry["cfg"]
        modes, win = solved[entry["key"]]
        if not modes:
            continue

        # What this entry reports. ``mode_only`` has no chosen mode (there is no
        # FDTD to drive), so the plane's first entry reports every mode -- which
        # is what the panel's "Compute Mode" preview scrolls through. Otherwise
        # each entry leads with the mode it drives, and the plane's first entry
        # also carries the ones no entry took.
        if entry["chosen"] is None:
            reported = list(modes) if si == first_of_plane[entry["key"]] else []
        else:
            reported = [entry["chosen"]]
            if si == first_of_plane[entry["key"]]:
                taken = claimed.get(entry["key"], set())
                reported += [m for m in modes if id(m) not in taken]

        for mi, mode in enumerate(reported):
            key = "mode_{}_{}".format(si, mi)
            mode_arrays[key + "_phi"] = np.asarray(
                _crop_plane(mode.phi, win), dtype=np.float64
            )
            mode_arrays[key + "_pec"] = np.asarray(
                _crop_plane(mode.pec, win), dtype=np.uint8
            )
            for comp, arr in mode.E.items():
                mode_arrays["{}_E_{}".format(key, comp)] = np.asarray(
                    _crop_plane(arr, win), dtype=np.float64
                )
            # Transverse sample coordinates (metres, solver frame) so the results
            # plot can draw the mode on the real (possibly non-uniform) axes
            # rather than assuming a constant da/db spacing.
            #
            # These are the **node** coordinates, not the cell centres: a mode's
            # profiles are node-indexed. ``phi[i, j]`` is the potential *at* node
            # ``(a[i], b[j])`` -- see ``mode_solver.TEMMode.E``, "φ sits on nodes,
            # so consecutive φ are one primary [width] apart", and the
            # ``a_nodes``/``b_nodes`` the solver carries for exactly this. The
            # arrays are still shaped (Na, Nb) like cells, with the plane's last
            # node simply unrepresented, which is what makes the confusion easy:
            # handing back cell centres is one constant half-cell shift on a
            # uniform mesh and so invisible, but on a graded mesh the two rulers
            # are not a rigid shift at all. Drawn on centres, this run's coax pin
            # -- centred on the axis, on the nodes either side of it -- came out
            # 1.25 mm off centre with the outer bore bursting through one corner
            # of the window and a cell clear of the other: a symmetric port that
            # plots skewed.
            t_axes = list(getattr(mode, "transverse_axes", []))
            if len(t_axes) == 2:
                # From the grid the mode was solved on -- the run's own grid --
                # sliced to the same window as the profiles above.
                ca = _axis_nodes(grid, t_axes[0])
                cb = _axis_nodes(grid, t_axes[1])
                if win is not None:
                    ca, cb = ca[win[0]:win[1]], cb[win[2]:win[3]]
                # One coordinate per saved sample. A node array is one longer
                # than the profiles it rules (N+1 nodes, N samples), and the
                # bounded slices above already drop the window's last node; the
                # unbounded case has to drop the plane's. Length is not cosmetic
                # here -- the plot only believes these coordinates when they
                # match the profile shape, and falls back to a uniform da/db
                # ruler when they do not, which is the very thing they exist to
                # replace.
                na, nb = mode_arrays[key + "_phi"].shape
                ca, cb = ca[:na], cb[:nb]
                mode_arrays[key + "_ca"] = np.asarray(ca, dtype=np.float64)
                mode_arrays[key + "_cb"] = np.asarray(cb, dtype=np.float64)
            meta = {
                "source_index": si, "mode_index": mi, "name": entry["name"],
                "conductor_id": int(mode.conductor_id),
                "normal": mode.normal, "position": float(mode.position),
                "transverse_axes": list(mode.transverse_axes),
                "da": float(mode.da), "db": float(mode.db),
                "Ecomps": list(mode.E.keys()),
                "impedance": _f(mode.impedance), "eps_eff": _f(mode.eps_eff),
                "capacitance": _f(mode.capacitance),
                "inductance": _f(mode.inductance),
                "v_phase": _f(mode.v_phase),
                "fmax": entry["fmax"], "amplitude": entry["amplitude"],
                "spice": kind == "spice",
                "driven": entry["chosen"] is not None and mi == 0,
            }
            # The entry's conductor names the mode it *drives*, which is the one
            # at mi == 0. The modes after it are the plane's unclaimed ones and
            # belong to other conductors entirely -- carrying this name onto them
            # would label three different modes with one conductor.
            if meta["driven"] and t.get("conductor"):
                meta["conductor"] = str(t["conductor"])
            mode_meta.append(meta)

        chosen = entry["chosen"]
        if chosen is None:
            continue

        # Waveguide port: an impedance sheet on the face that launches the chosen
        # mode inward and terminates the plane at the same time (no reflection,
        # exact at DC), which is why that face carries no PML. Registered as a
        # boundary, not a source -- see :func:`_build_waveguide_port`. Several such
        # sheets may share one face: they superpose on the ghost H plane, which
        # is how a multi-conductor port launches a superposition of modes. A
        # SPICE drive sets the launch from its circuit; a missing netlist leaves
        # the sheet a pure absorber, so the face is still terminated. A chain
        # drive takes its circuit from the chain run; run standalone it is a
        # matched absorber too.
        waveform = circuit = None
        if kind == "spice":
            netlist = _netlist_or_skip(entry["name"], t)
            if netlist is not None:
                circuit = ws.SpiceCircuit(netlist=netlist, **_spice_kwargs(job, t))
        elif kind == "chain":
            if chain_terminal is not None:
                circuit = chain_terminal(_interface_name(t, entry["name"]))
        else:
            waveform = _build_waveform(ws, t)
        waveguide_ports.append(
            (si, entry["name"],
             _build_waveguide_port(ws, chosen, grid, str(t["face"]), entry["name"],
                               waveform=waveform, circuit=circuit)))

    return waveguide_ports, mode_arrays, mode_meta


# --------------------------------------------------------------------------- #
# Electrostatics
# --------------------------------------------------------------------------- #

# The axis a slice normal indexes into, matching ``_INPLANE_AXES`` above and the
# solver's own ``viz._ES_PLANES``.
_NORMAL_AXIS = {"x": 0, "y": 1, "z": 2}


def _node_dual_edges(np, nodes, centres, n):
    """The ``n+1`` drawing boundaries for *n* node-centred samples.

    Electrostatic quantities live on the Yee **nodes**, not at cell centres, so
    ``grid.x`` is *not* their pcolormesh edge array: that holds the ``n+1``
    boundaries of ``n`` cells, while these are ``n`` samples sitting *at* nodes.
    Drawing one against the other shifts the picture half a cell. Node ``i`` owns
    the half cell either side of it, so the boundaries are the cell centres,
    closed by the two end nodes -- exactly the dual cell the operator integrates
    over, which is what puts a symmetry plane on the edge of the picture rather
    than half a cell inside it. Mirrors ``wavesim_solver.viz._node_edges``.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    if n < 2:
        return nodes[:2]
    return np.concatenate([nodes[:1], np.asarray(centres, dtype=np.float64)[:n - 1],
                           nodes[n - 1:n]])


def _es_quantities(np, sol, field):
    """``(components, arrays)`` for one electrostatic slice quantity.

    ``phi`` is the potential itself -- the only exact thing in the picture, being
    what was solved for -- and has no components. ``E`` and ``D`` are taken at the
    **nodes** rather than on their Yee edges, so every quantity shares phi's
    coordinate grid and two of these pictures can be compared point for point.
    """
    text = str(field)
    if text.lower().startswith("phi"):
        return ["phi"], [sol.phi]
    if text.upper().startswith("D"):
        return ["Dx", "Dy", "Dz"], list(sol.D_nodes)
    return ["Ex", "Ey", "Ez"], list(sol.E_nodes)


def _save_static_slices(np, grid, specs, shape, quantities, default_field,
                        result_arrays):
    """Save one static solution's slices; return their ``snapshots`` metadata.

    Shared by both static modes. Saved under the same ``snapshot_*`` keys the
    time-domain path uses, as a stack of exactly one frame: the results window
    already knows how to draw a plane with a component selector and an in-plane
    quiver, and a static solution is that with the time axis removed rather than
    a different thing.

    *quantities(field)* returns ``(components, arrays)`` with every array
    collocated to the Yee **nodes** in the solution's node *shape*, which is why
    the drawing edges are the dual cells (:func:`_node_dual_edges`).
    """
    snapshot_meta = []
    for idx, spec in enumerate(specs):
        oblique = _oblique_plane(spec)
        if oblique is not None:
            snapshot_meta.append(_save_static_oblique(
                np, grid, idx, spec, oblique, shape, quantities, default_field,
                result_arrays))
            continue
        normal = str(spec.get("normal", "z"))
        n_axis = _NORMAL_AXIS.get(normal, 2)
        comps, fields = quantities(spec.get("field", default_field))
        # ``axis_index`` can return the N-th node, which the solution does not
        # carry (one sample per cell, not per grid line).
        k = min(int(grid.axis_index(normal, float(spec.get("position", 0.0)))),
                shape[n_axis] - 1)
        ax0, ax1 = _INPLANE_AXES.get(normal, ("x", "y"))
        edges0 = _node_dual_edges(np, _axis_nodes(grid, ax0),
                                  _axis_centers(grid, ax0),
                                  shape[_NORMAL_AXIS[ax0]])
        edges1 = _node_dual_edges(np, _axis_nodes(grid, ax1),
                                  _axis_centers(grid, ax1),
                                  shape[_NORMAL_AXIS[ax1]])
        # Nothing is cropped: a static solve has no absorber at all, so every
        # cell here is a cell of the domain and the wall is where it draws.
        saved = []
        for comp, arr in zip(comps, fields):
            plane = np.take(np.asarray(arr, dtype=np.float64), k, axis=n_axis)
            result_arrays["snapshot_{}_{}_data".format(idx, comp)] = (
                plane[np.newaxis, ...])
            saved.append(comp)
        result_arrays["snapshot_{}_times".format(idx)] = np.zeros(1)
        result_arrays["snapshot_{}_edges0".format(idx)] = edges0
        result_arrays["snapshot_{}_edges1".format(idx)] = edges1
        field = saved[0] if len(saved) == 1 else saved[0][0]
        snapshot_meta.append({
            "name": spec.get("name", "slice"),
            "field": field,
            "components": saved,
            # A scalar has no in-plane vector to overlay.
            "inplane": [] if len(saved) == 1 else [field + ax0, field + ax1],
            "frames": 1,
        })
    return snapshot_meta


def _save_static_oblique(np, grid, idx, spec, oblique, shape, quantities,
                         default_field, result_arrays):
    """Save one static slice on a tilted plane; return its summary entry.

    The node-collocated arrays are trilinearly interpolated on the plane's
    lattice (:func:`wavesim_solver.plane.plane_lattice`), with NaN where the
    lattice overhangs the domain box. Components stay Cartesian and the plane's
    frame goes into the summary, as for a time-domain oblique snapshot.
    """
    from wavesim_solver.plane import plane_lattice

    center, normal, up = oblique
    lattice = plane_lattice((grid.x, grid.y, grid.z), center, normal, up=up)
    nodes = [np.asarray(_axis_nodes(grid, a), dtype=np.float64)[:shape[k]]
             for k, a in enumerate(("x", "y", "z"))]
    sample = _rect_interpolator(np, nodes, lattice.points.reshape(-1, 3))
    comps, fields = quantities(spec.get("field", default_field))
    saved = []
    for comp, arr in zip(comps, fields):
        plane = sample(arr).reshape(lattice.shape)
        plane[~lattice.inside] = np.nan
        result_arrays["snapshot_{}_{}_data".format(idx, comp)] = (
            plane[np.newaxis, ...])
        saved.append(comp)
    result_arrays["snapshot_{}_times".format(idx)] = np.zeros(1)
    result_arrays["snapshot_{}_edges0".format(idx)] = lattice.u_edges
    result_arrays["snapshot_{}_edges1".format(idx)] = lattice.v_edges
    field = saved[0] if len(saved) == 1 else saved[0][0]
    meta = {
        "name": spec.get("name", "slice"),
        "field": field,
        "components": saved,
        "inplane": [],
        "frames": 1,
    }
    meta.update(_oblique_meta(lattice))
    return meta


def _rect_interpolator(np, coords, points):
    """Trilinear interpolation on a rectilinear lattice at *points*.

    *coords* is the three per-axis sample coordinate arrays of the arrays to be
    sampled (graded spacing is fine: each axis is searched in its own
    coordinates, not assumed uniform). Returns ``sample(arr) -> values``, one
    value per point; the weights depend only on the points and the lattice, so
    they are worked out once and reused for every array on it. A point outside
    the lattice is clamped to its face, and an axis with a single sample (a 2-D
    run) contributes no interpolation along it.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    lo, hi, frac = [], [], []
    for axis in range(3):
        c = np.asarray(coords[axis], dtype=np.float64)
        n = len(c)
        p = pts[:, axis]
        if n < 2:
            zero = np.zeros(len(p), dtype=np.intp)
            lo.append(zero)
            hi.append(zero)
            frac.append(np.zeros(len(p)))
            continue
        i = np.clip(np.searchsorted(c, p, side="right") - 1, 0, n - 2)
        w = (p - c[i]) / (c[i + 1] - c[i])
        lo.append(i)
        hi.append(i + 1)
        frac.append(np.clip(w, 0.0, 1.0))

    def sample(arr):
        arr = np.asarray(arr, dtype=np.float64)
        out = np.zeros(len(pts))
        for cx in (0, 1):
            wx = frac[0] if cx else 1.0 - frac[0]
            ix = hi[0] if cx else lo[0]
            for cy in (0, 1):
                wy = frac[1] if cy else 1.0 - frac[1]
                iy = hi[1] if cy else lo[1]
                for cz in (0, 1):
                    wz = frac[2] if cz else 1.0 - frac[2]
                    iz = hi[2] if cz else lo[2]
                    out += wx * wy * wz * arr[ix, iy, iz]
        return out

    return sample


def _line_samples(np, grid, sol, field, points):
    """``(components, values)`` of one electrostatic quantity at *points*.

    phi is interpolated on the nodes it was solved on. E and D are **not** taken
    from their node-collocated display copies (``E_nodes``): that averaging
    already spreads a conductor surface over a whole cell, and interpolating it
    again would blur the field next to the metal -- exactly where a curve along
    a surface wants it. Each component is sampled on its own Yee edges instead
    (``Ex[i,j,k]`` at ``(xc[i], y[j], z[k])``; the last index along its own axis
    has no edge and is dropped), which keeps a field that is uniform up to a
    conductor exact to within half a cell of it.
    """
    shape = sol.phi.shape
    names = ("x", "y", "z")
    nodes = [np.asarray(_axis_nodes(grid, a), dtype=np.float64)[:shape[k]]
             for k, a in enumerate(names)]
    text = str(field)
    if text.lower().startswith("phi"):
        return ["phi"], [_rect_interpolator(np, nodes, points)(sol.phi)]

    head = "D" if text.upper().startswith("D") else "E"
    edges = sol.D if head == "D" else sol.E
    comps, values = [], []
    for k, (name, arr) in enumerate(zip(names, edges)):
        comps.append(head + name)
        m = shape[k] - 1
        if m < 1:
            # A 2-D run's out-of-plane axis: no edge along it, no component.
            values.append(np.zeros(len(points)))
            continue
        coords = list(nodes)
        coords[k] = np.asarray(_axis_centers(grid, name),
                               dtype=np.float64)[:m]
        cut = [slice(None)] * 3
        cut[k] = slice(0, m)
        values.append(_rect_interpolator(np, coords, points)(
            np.asarray(arr)[tuple(cut)]))
    return comps, values


# An electrostatic run reports progress in thousandths of the whole job: there
# are no time steps to count, only the fraction of each solve the solver says it
# has covered. Must match ``ES_PROGRESS_STEPS`` in ``wavesim_workbench/commands.py``.
ES_PROGRESS_STEPS = 1000


def _es_progress_stage(first, count, n_solves):
    """``progress=`` keyword for a static solve covering solves
    ``first..first+count``.

    Maps the solver's ``[0, 1]`` fraction onto that stage's share of the run's
    :data:`ES_PROGRESS_STEPS` (out of *n_solves* equal solves) and prints a
    ``PROGRESS`` line whenever the integer step moves.
    """
    last = {"done": -1}

    def report(fraction):
        done = int(ES_PROGRESS_STEPS * (first + count * fraction) / n_solves)
        done = max(0, min(done, ES_PROGRESS_STEPS))
        if done > last["done"]:
            last["done"] = done
            _emit_progress(done, ES_PROGRESS_STEPS)

    return {"progress": report}


def _save_static_lines(np, grid, sol, specs, result_arrays):
    """Sample a static solution along the field-along-curve monitors.

    Returns their ``field_lines`` metadata for the summary.
    """
    # The workbench sampled each curve; here the solution is interpolated at
    # those points. The geometry it was given is saved beside the values, so
    # the plot can take the tangential/normal parts without the document.
    line_meta = []
    for idx, spec in enumerate(specs):
        points = spec.get("points") or []
        if len(points) < 2:
            continue
        comps, values = _line_samples(np, grid, sol, spec.get("field", "phi"),
                                      points)
        for comp, vals in zip(comps, values):
            result_arrays["line_{}_{}".format(idx, comp)] = vals
        result_arrays["line_{}_s".format(idx)] = np.asarray(
            spec.get("s") or [], dtype=np.float64)
        result_arrays["line_{}_points".format(idx)] = np.asarray(
            points, dtype=np.float64)
        result_arrays["line_{}_tangents".format(idx)] = np.asarray(
            spec.get("tangents") or [], dtype=np.float64)
        result_arrays["line_{}_vertex_s".format(idx)] = np.asarray(
            spec.get("vertex_s") or [], dtype=np.float64)
        line_meta.append({
            "name": spec.get("name", "line"),
            "field": "phi" if len(comps) == 1 else comps[0][0],
            "components": comps,
            "normal": spec.get("normal"),
            "samples": len(points),
        })
    return line_meta


def _es_summary(sol, potentials, floating, known, boundary):
    """The ``summary["electrostatic"]`` block for a solution."""
    # Charges come from the same face coefficients the operator was assembled
    # from, so the reported charge is exactly the flux the solved equations
    # balanced -- not a second discretisation of the same integral.
    charges = {}
    for name in sorted(known):
        try:
            charges[name] = float(sol.charge(name))
        except KeyError:
            # Named, but occupying no conductor body: every cell it would have
            # owned was overwritten by a body placed after it.
            charges[name] = 0.0
    return {
        "potentials": potentials,
        # What each floating conductor was asked to hold, and the potential it
        # settled at -- the answer that was being asked for, and the only number
        # here that is an output rather than an input. Taken from the solution
        # rather than recomputed, so it is the value the fields were built from.
        "floating": floating,
        "floating_potentials": {
            name: float(sol.potential_of(name)) for name in sorted(floating)},
        "charges": charges,
        "energy": float(sol.energy),
        "method": sol.method,
        "iterations": int(sol.iterations),
        "unknowns": int(sol.n_unknowns),
        "grounded_bodies": int(sol.grounded_bodies),
        "boundary": sol.boundary if isinstance(sol.boundary, dict) else boundary,
    }


def _build_electrostatics(ws, grid, cfg):
    """An ``Electrostatics`` with the job's potentials and floating parts set.

    Returns ``(es, potentials, floating, known)``, ``known`` being every part
    name materials.npz labels.
    """
    potentials = dict(cfg.get("potentials") or {})
    floating = dict(cfg.get("floating") or {})
    known = set(getattr(grid, "pec_names", None) or {})
    missing = sorted((set(potentials) | set(floating)) - known)
    if missing:
        # Names come from job.json and the labels from materials.npz; they are
        # written together, so a mismatch means the two files are from different
        # builds rather than a user error worth guessing around.
        raise ValueError(
            "job.json assigns a potential to {} but materials.npz labels no such "
            "conductor (it has: {}). Re-run the job, or check that the PEC body "
            "still exists.".format(
                ", ".join(repr(m) for m in missing),
                ", ".join(sorted(known)) or "none"))
    es = ws.Electrostatics(grid)
    for name, volts in potentials.items():
        es.set_potential(name, float(volts))
    # A floating part is an equipotential holding a fixed charge, its voltage an
    # unknown of the solve. Exclusive with a potential per part -- the workbench
    # never emits a name in both, and the solver would let the last call win
    # silently, so the two loops must not overlap.
    for name, charge in floating.items():
        es.set_floating(name, float(charge))
    return es, potentials, floating, known


def _run_electrostatic(ws, np, grid, job, workdir, voxel_summary):
    """Solve the electrostatic problem described by *job* and write the results.

    Reuses everything the FDTD path built -- the same grid, the same eps/mu, the
    same conductors, cut cells included -- because the geometry is the same
    geometry. Nothing here reads ``dt``, the field arrays or the CFL condition.
    """
    cfg = job.get("electrostatic") or {}
    boundary = cfg.get("boundary") or "ground"
    method = str(cfg.get("method", "auto"))
    es, potentials, floating, known = _build_electrostatics(ws, grid, cfg)

    # The capacitance conductors are picked before anything is solved so the
    # progress bar can be shared out up front: one solve for the potentials,
    # then one per conductor for the matrix, each an equal slice.
    cap_names, cap_fused = [], []
    if cfg.get("capacitance"):
        # One conductor per *body*: two named parts that turn out to be the
        # same lump of metal cannot be driven independently, and the solver
        # refuses the pair rather than reporting a capacitance between them.
        # Picking a representative here turns that refusal into a run that
        # still produces the matrix, and names the fusion in the summary.
        for group in ws.body_parts(grid):
            group = sorted(group)
            if not group:
                continue
            cap_names.append(group[0])
            if len(group) > 1:
                cap_fused.append(group)
    n_solves = 1 + (len(cap_names) if len(cap_names) >= 2 else 0)

    _emit_status("Solving electrostatics ({:,} nodes, {} conductor(s))...".format(
        grid.Nx * grid.Ny * grid.Nz, len(known)))
    _emit_progress(0, ES_PROGRESS_STEPS)
    t0 = time.perf_counter()
    sol = es.solve(boundary=boundary, method=method,
                   **_es_progress_stage(0, 1,
                                        n_solves))
    wall_time = time.perf_counter() - t0

    result_arrays = {}

    # --- slices ---------------------------------------------------------- #
    snapshot_meta = _save_static_slices(
        np, grid, cfg.get("slices") or [], sol.phi.shape,
        lambda field: _es_quantities(np, sol, field), "phi", result_arrays)

    # --- field along curves ---------------------------------------------- #
    line_meta = _save_static_lines(np, grid, sol, cfg.get("lines") or [],
                                   result_arrays)

    # --- integrals ------------------------------------------------------- #
    es_summary = _es_summary(sol, potentials, floating, known, boundary)

    # --- capacitance matrix ---------------------------------------------- #
    if cfg.get("capacitance"):
        names, fused = cap_names, cap_fused
        if len(names) >= 2:
            _emit_status(
                "Extracting the capacitance matrix ({} conductors, {} solves)..."
                .format(len(names), len(names)))
            # capacitance_matrix reports over all of its solves at once, so it
            # is one stage covering every solve after the first.
            cap = ws.capacitance_matrix(
                grid, names, boundary=boundary, method=method,
                **_es_progress_stage(1, len(names),
                                     n_solves))
            result_arrays["capacitance_maxwell"] = np.asarray(cap.maxwell)
            es_summary["capacitance"] = {
                "names": list(cap.names),
                "maxwell": [[float(v) for v in row] for row in cap.maxwell],
                "mutual": [[float(v) for v in row] for row in cap.mutual()],
            }
            if fused:
                es_summary["capacitance"]["fused"] = fused
        else:
            es_summary["capacitance_skipped"] = (
                "fewer than two independent conductors: {} named part(s) form "
                "{} conductor body(s)".format(len(known), len(names)))

    _emit_status("Saving electrostatic results...")
    np.savez(os.path.join(workdir, "results.npz"), **result_arrays)

    summary = {
        "ok": True,
        "mode": "electrostatic",
        "steps": 0,
        "dt": float(grid.dt),
        "sim_time_s": 0.0,
        "wall_time_s": wall_time,
        "Nx": int(grid.Nx), "Ny": int(grid.Ny), "Nz": int(grid.Nz),
        "subpixel": bool(job.get("subpixel", False)),
        "conformal_pec": bool(grid.is_conformal),
        "electrostatic": es_summary,
    }
    summary.update(voxel_summary)
    if snapshot_meta:
        summary["snapshots"] = snapshot_meta
    if line_meta:
        summary["field_lines"] = line_meta
    with open(os.path.join(workdir, "summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    _emit_progress(ES_PROGRESS_STEPS, ES_PROGRESS_STEPS)
    return summary


# --------------------------------------------------------------------------- #
# Magnetostatics
# --------------------------------------------------------------------------- #

def _particle_species(wp, spec):
    """The solver species of one ``particles.emitters`` entry."""
    sp = spec.get("species") or {}
    return wp.Species(str(sp.get("name", "electron")),
                      float(sp.get("charge", wp.ELECTRON.charge)),
                      float(sp.get("mass", wp.ELECTRON.mass)))


def _particle_emitter(wp, np, spec):
    """A solver emitter from one ``particles.emitters`` entry of job.json."""
    species = _particle_species(wp, spec)
    geometry = (np.asarray(spec["points"], dtype=np.float64),
                np.asarray(spec["normals"], dtype=np.float64),
                np.asarray(spec["areas"], dtype=np.float64))
    energy = float(spec.get("energy_eV", 0.0))
    model = str(spec.get("model", "fixed"))
    cone = dict(half_angle=math.radians(float(spec.get("half_angle_deg", 0.0))),
                n_cone=int(spec.get("n_cone", 0)))
    if model == "fixed":
        return wp.SampledEmitter(*geometry, energy,
                                 current=float(spec.get("current", 0.0)),
                                 species=species, **cone)
    surface = wp.SampledEmitter(*geometry, energy, current=1.0)
    common = dict(energy_eV=energy, species=species, **cone)
    if model == "space_charge_limited":
        return wp.SpaceChargeLimited(surface, **common)
    if model == "thermionic":
        return wp.Thermionic(surface, float(spec["temperature"]),
                             float(spec["work_function"]), **common)
    if model == "fowler_nordheim":
        return wp.FowlerNordheim(surface, float(spec["work_function"]),
                                 beta=float(spec.get("beta", 1.0)), **common)
    raise ValueError("particle emitter {!r}: unknown model {!r}".format(
        spec.get("name"), model))


def _run_particles(ws, np, grid, job, workdir, voxel_summary):
    """Steady-state particle tracking through the static fields of *job*.

    The electrostatic field comes from the ``electrostatic`` block (the same
    potentials an electrostatic run takes); an external magnetic field, from the
    ``magnetostatic`` block's current loops, when it has any. With
    ``space_charge`` the beam is iterated to self-consistency with its own
    charge (and, with ``self_magnetic``, its own magnetic field).
    """
    from wavesim_solver import particles as wp

    pcfg = job.get("particles") or {}
    escfg = job.get("electrostatic") or {}
    mscfg = job.get("magnetostatic") or {}
    boundary = escfg.get("boundary") or "ground"
    emitter_specs = list(pcfg.get("emitters") or [])
    if not emitter_specs:
        raise ValueError("particle tracking run with no particle source: add "
                         "one on the face particles are emitted from.")
    emitters = [_particle_emitter(wp, np, s) for s in emitter_specs]
    monitors = [wp.PlaneMonitor(str(m["name"]), m["origin"], m["normal"],
                                radius=m.get("radius"))
                for m in pcfg.get("monitors") or []]
    tracker_options = dict(
        cell_fraction=float(pcfg.get("cell_fraction", 0.25)),
        steps_per_turn=int(pcfg.get("steps_per_turn", 40)),
        max_steps=int(pcfg.get("max_steps", 100000)),
        max_tracks=pcfg.get("max_tracks"),
        record_every=int(pcfg.get("record_every", 1)))
    space_charge = bool(pcfg.get("space_charge", True))
    max_iterations = int(pcfg.get("max_iterations", 30)) if space_charge else 1
    t0 = time.perf_counter()

    fields = []
    ms_summary = None
    loops = list(mscfg.get("loops") or [])
    if loops:
        _emit_status("Solving the magnetic field of {} current loop(s)..."
                     .format(len(loops)))
        ms = ws.Magnetostatics(grid)
        for loop in loops:
            ms.add_loop(str(loop["name"]), np.asarray(loop["path"], dtype=np.float64),
                        float(loop.get("current", 1.0)))
        ms_sol = ms.solve(boundary=mscfg.get("boundary") or "flux_wall",
                          method=str(mscfg.get("method", "auto")))
        fields.append(wp.GridField.from_magnetostatic(ms_sol))
        ms_summary = {"loops": [str(l["name"]) for l in loops],
                      "energy": float(ms_sol.energy)}

    es, potentials, floating, known = _build_electrostatics(ws, grid, escfg)
    names = sorted({e.species.name for e in emitters})
    _emit_status("Tracking {} through {:,} nodes{}...".format(
        ", ".join(names), grid.Nx * grid.Ny * grid.Nz,
        " with space charge" if space_charge else ""))
    _emit_progress(0, ES_PROGRESS_STEPS)

    def progress(it, entry):
        _emit_status(
            "Gun iteration {}: {:.4g} A emitted, charge change {:.2e}".format(
                it, entry["emitted_current"], entry["charge_change"]))
        _emit_progress(min(it, max_iterations) * ES_PROGRESS_STEPS
                       // max_iterations, ES_PROGRESS_STEPS)

    run = wp.SpaceChargeTracker(
        es, emitters, fields, monitors, boundary=boundary,
        self_magnetic=bool(pcfg.get("self_magnetic", True)) and space_charge,
        relaxation=float(pcfg.get("relaxation", 0.3)),
        tolerance=float(pcfg.get("tolerance", 1e-3)),
        max_iterations=max_iterations, **tracker_options).run(progress)
    result, sol = run.tracking, run.solution
    wall_time = time.perf_counter() - t0

    _emit_status("Saving particle results...")
    arrays = {}
    tr = result.trajectories
    arrays.update(traj_ids=tr.ids, traj_offsets=tr.offsets, traj_x=tr.x,
                  traj_y=tr.y, traj_z=tr.z, traj_t=tr.t, traj_ekin=tr.ekin_eV)
    hits = result.hits.arrays()
    for key in ("id", "part", "x", "y", "z", "weight", "t", "ekin_eV"):
        arrays["hit_" + key] = hits[key]
    monitor_meta = []
    for i, m in enumerate(monitors):
        a = m.arrays()
        for key in ("x", "y", "z", "ux", "uy", "uz", "weight", "t", "ekin_eV"):
            arrays["pmon_{}_{}".format(i, key)] = a[key]
        monitor_meta.append({
            "name": m.name, "origin": [float(v) for v in m.origin],
            "normal": [float(v) for v in m.normal],
            "crossings": int(a["weight"].size),
            "net_current": m.net_weight(),
            "mean_ekin_eV": (float(np.average(a["ekin_eV"], weights=np.abs(a["weight"])))
                             if a["weight"].size and np.any(a["weight"]) else 0.0),
            "max_ekin_eV": float(a["ekin_eV"].max()) if a["weight"].size else 0.0,
        })
    snapshot_meta = _save_static_slices(
        np, grid, escfg.get("slices") or [], sol.phi.shape,
        lambda field: _es_quantities(np, sol, field), "phi", arrays)
    line_meta = _save_static_lines(np, grid, sol, escfg.get("lines") or [],
                                   arrays)
    np.savez(os.path.join(workdir, "results.npz"), **arrays)

    particle_summary = {
        "emitted_current": result.emitted_current,
        "emitters": [{"name": s.get("name"), "model": s.get("model", "fixed"),
                      "species": {"name": e.species.name,
                                  "charge": e.species.charge,
                                  "mass": e.species.mass},
                      "start_points": int(len(s["areas"])),
                      "current": float(getattr(e, "current", 0.0))}
                     for s, e in zip(emitter_specs, emitters)],
        "current_by_target": result.current_by_target(),
        "power_by_target": result.power_by_target(),
        "n_trajectories": result.n_trajectories,
        "n_recorded": len(tr),
        "n_unfinished": result.n_unfinished,
        "unfinished_current": result.unfinished_current,
        "n_moved_out": result.n_moved_out,
        "n_blocked": result.n_blocked,
        "steps": result.steps,
        "space_charge": space_charge,
        "self_magnetic": run.B_self is not None,
        "iterations": run.iterations,
        "converged": run.converged if space_charge else True,
        "history": run.history,
        "monitors": monitor_meta,
        "part_names": {str(v): k for k, v in (grid.pec_names or {}).items()},
    }
    summary = {
        "ok": True,
        "mode": "particles",
        "steps": 0,
        "dt": float(grid.dt),
        "sim_time_s": 0.0,
        "wall_time_s": wall_time,
        "Nx": int(grid.Nx), "Ny": int(grid.Ny), "Nz": int(grid.Nz),
        "subpixel": bool(job.get("subpixel", False)),
        "conformal_pec": bool(grid.is_conformal),
        "origin_m": job.get("origin_m"),
        "electrostatic": _es_summary(sol, potentials, floating, known, boundary),
        "particles": particle_summary,
    }
    if ms_summary:
        summary["magnetostatic_field"] = ms_summary
    summary.update(voxel_summary)
    if snapshot_meta:
        summary["snapshots"] = snapshot_meta
    if line_meta:
        summary["field_lines"] = line_meta
    with open(os.path.join(workdir, "summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    _emit_progress(ES_PROGRESS_STEPS, ES_PROGRESS_STEPS)
    return summary


def _ms_quantities(sol, field):
    """``(components, arrays)`` for one magnetostatic slice quantity.

    All four are vectors, taken at the **nodes** (``*_nodes``) so every picture
    shares one coordinate grid, as the electrostatic ones do. A is
    gauge-dependent -- only its curl is physical -- and J is the *imposed*
    current (filaments, port channels, a conductor's DC flow), not the induced
    surface current on PEC.
    """
    head = str(field).strip().upper()[:1]
    if head not in ("A", "B", "H", "J"):
        head = "B"
    arrays = {"A": sol.A_nodes, "B": sol.B_nodes, "H": sol.H_nodes,
              "J": sol.J_nodes}[head]
    return [head + "x", head + "y", head + "z"], list(arrays)


def _ms_probe_currents(ws, np, grid, sol, specs):
    """Loop integral of the static H around each Current Monitor path.

    Evaluated with the solver's own ``CurrentMonitor`` quadrature -- the one the
    full-wave run records with -- by lending it the static H in the grid's H
    arrays for the duration. A static run never touches those arrays, and they
    are put back regardless. By discrete Ampere's law the integral is exactly
    the current the loop encloses, so this is a check the user can see.
    """
    out = {}
    if not specs:
        return out
    saved = (grid.Hx, grid.Hy, grid.Hz)
    try:
        grid.Hx, grid.Hy, grid.Hz = (np.asarray(h, dtype=np.float64)
                                     for h in sol.H)
        for spec in specs:
            path = spec.get("path") or []
            if len(path) < 2:
                continue
            mon = ws.CurrentMonitor(path=tuple(tuple(p) for p in path))
            ws.record_current(mon, grid)
            out[str(spec.get("name", "current"))] = float(mon.values[-1])
    finally:
        grid.Hx, grid.Hy, grid.Hz = saved
    return out


def _ms_unpack_mask(np, packed, shape):
    """A full-grid cell mask from the voxeliser's packed block (``_pack_mask``)."""
    import base64

    lo = [int(v) for v in packed["lo"]]
    sub_shape = tuple(int(v) for v in packed["shape"])
    if any(l < 0 or l + s > n for l, s, n in zip(lo, sub_shape, shape)):
        raise ValueError(
            "a DC Current Port's gap block {} at {} does not fit the {} grid; "
            "rebuild the job.".format(sub_shape, lo, shape))
    bits = np.frombuffer(base64.b64decode(packed["bits"]), dtype=np.uint8)
    sub = np.unpackbits(bits, count=int(np.prod(sub_shape))).astype(bool)
    full = np.zeros(shape, dtype=bool)
    full[lo[0]:lo[0] + sub_shape[0], lo[1]:lo[1] + sub_shape[1],
         lo[2]:lo[2] + sub_shape[2]] = sub.reshape(sub_shape)
    return full


def _ms_node_closure(np, cells):
    """Every node a corner of some cell in *cells* (the N-th node dropped).

    Same convention as the solver's node masks: node ``(i,j,k)`` is the low
    corner of cell ``(i,j,k)``, so cell ``(i,j,k)`` owns nodes ``i..i+1`` on
    each axis, and a corner at index ``N`` is not carried.
    """
    nodes = np.array(cells, dtype=bool)
    for axis in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis] = slice(0, -1)
        hi[axis] = slice(1, None)
        grown = nodes.copy()
        grown[tuple(hi)] |= nodes[tuple(lo)]
        nodes = grown
    return nodes


def _ms_scaled(quantities, scale):
    """``(components, arrays)`` with every array multiplied by *scale*."""
    comps, arrays = quantities
    if scale == 1.0:
        return comps, arrays
    return comps, [a * scale for a in arrays]


def _ms_drive_resistance(name, r):
    """A voltage-driven port's R, or a refusal when its circuit has none."""
    if r is None or not r > 0.0:
        raise ValueError(
            "DC Current Port {!r} is driven by voltage, but its current returns "
            "through PEC only, so its circuit has no resistance and I = V/R "
            "would be infinite. Drive it by current, or put a conductive "
            "body (a resistor) in its circuit.".format(name))
    return float(r)


def _ms_conductor_mask(np, workdir, grid):
    """The ``ms_conductor`` cell mask from materials.npz, PEC cells removed.

    ``None`` when the job has none (written before the per-material choice
    existed): the solver's own 1e3 S/m rule then decides, as it always did.
    An all-False mask is kept as it is -- "nothing here conducts" is a real
    answer when every lossy body is set to Insulator.
    """
    path = os.path.join(workdir, "materials.npz")
    if not os.path.isfile(path):
        return None
    with np.load(path) as data:
        if "ms_conductor" not in data.files:
            return None
        mask = np.asarray(data["ms_conductor"], dtype=bool)
    if mask.shape != (grid.Nx, grid.Ny, grid.Nz):
        raise ValueError("materials.npz's ms_conductor is {} but the grid is "
                         "{}; rebuild the job.".format(
                             mask.shape, (grid.Nx, grid.Ny, grid.Nz)))
    if grid.pec_mask is not None:
        mask = mask & ~np.asarray(grid.pec_mask, dtype=bool)
    return mask


def _ms_port_masks(ws, np, grid, port, conductor=None):
    """``(terminal_a, terminal_b, channel)`` for one DC Current Port job entry.

    The channel is the gap's cells, less any PEC. A terminal is where that gap
    meets a conductor: the channel's node closure restricted to conductor
    nodes (the solver's own :func:`wavesim_solver.parts.pec_node_mask`, plus the
    nodes of sigma cells above the solver's conductor threshold), each such
    node going to whichever of the two face planes it is nearer. By
    construction the channel's closure then holds nodes of both terminals,
    which is what ``add_port`` requires; whether each terminal is one contact
    and the circuit closes is the solver's to decide, and it names the parts.
    """
    from wavesim_solver.parts import pec_node_mask
    from wavesim_solver.magnetostatics import CONDUCTOR_SIGMA_THRESHOLD

    name = str(port["name"])
    shape = (grid.Nx, grid.Ny, grid.Nz)
    channel = _ms_unpack_mask(np, port["channel"], shape)
    if grid.pec_mask is not None:
        channel &= ~np.asarray(grid.pec_mask, dtype=bool)
    if not channel.any():
        raise ValueError(
            "DC Current Port {!r}: its gap holds no cell outside PEC. The gap "
            "between the two faces must be empty.".format(name))

    conductor_nodes = np.asarray(pec_node_mask(grid), dtype=bool)
    cells = None
    if conductor is not None:
        cells = conductor & ~channel
    elif grid.is_lossy:
        sigma = (np.asarray(grid.sigma_x, np.float64) + grid.sigma_y
                 + grid.sigma_z) / 3.0
        cells = (sigma > CONDUCTOR_SIGMA_THRESHOLD) & ~channel
    if cells is not None and cells.any():
        conductor_nodes |= _ms_node_closure(np, cells)
    touch = _ms_node_closure(np, channel) & conductor_nodes

    idx = np.nonzero(touch)
    pts = np.stack([np.asarray(grid.x)[idx[0]], np.asarray(grid.y)[idx[1]],
                    np.asarray(grid.z)[idx[2]]], axis=1)

    def distance(key):
        plane = port["terminals"][key]
        p = np.asarray(plane["point"], dtype=np.float64)
        n = np.asarray(plane["normal"], dtype=np.float64)
        return np.abs((pts - p) @ (n / np.linalg.norm(n)))

    d_a, d_b = distance("a"), distance("b")
    term_a = np.zeros(shape, dtype=bool)
    term_b = np.zeros(shape, dtype=bool)
    near_a = d_a < d_b
    near_b = d_b < d_a
    term_a[tuple(i[near_a] for i in idx)] = True
    term_b[tuple(i[near_b] for i in idx)] = True
    for key, mask in (("A", term_a), ("B", term_b)):
        if not mask.any():
            raise ValueError(
                "DC Current Port {!r}: terminal {}'s face meets no conductor on "
                "the grid -- the gap's cells touch no PEC or conductive cell "
                "on that side. Check that the face belongs to a PEC body or "
                "to a material that conducts in magnetostatics (its "
                "'Carries current' setting).".format(name, key))
    return term_a, term_b, channel


def _run_magnetostatic(ws, np, grid, job, workdir, voxel_summary):
    """Solve the magnetostatic problem described by *job* and write the results.

    The magnetostatic sibling of :func:`_run_electrostatic`: same grid, same
    materials and cut cells, nothing read from ``dt`` or the field arrays (bar
    the H arrays lent to the probe quadrature and handed back).
    """
    cfg = job.get("magnetostatic") or {}
    boundary = cfg.get("boundary") or "flux_wall"
    method = str(cfg.get("method", "auto"))
    loops = list(cfg.get("loops") or [])
    ports = list(cfg.get("ports") or [])
    if not loops and not ports:
        raise ValueError(
            "magnetostatic run with no current source: nothing drives the "
            "field. Add a Set Current loop or a DC Current Port.")

    # Which cells may carry a port's return current: the workbench's own
    # per-material verdict (Conductor / Insulator / Auto), passed to every
    # port. Absent only from a job written before it existed.
    conductor = _ms_conductor_mask(np, workdir, grid)
    port_masks = {}
    for port in ports:
        port_masks[str(port["name"])] = _ms_port_masks(ws, np, grid, port,
                                                       conductor)

    sources, currents, volts = {}, {}, {}
    for loop in loops:
        name = str(loop["name"])
        currents[name] = float(loop.get("current", 1.0))
        sources[name] = {"kind": "loop"}
    for port in ports:
        name = str(port["name"])
        term_a, term_b, channel = port_masks[name]
        drive = str(port.get("drive", "current"))
        if drive == "voltage":
            # Solved at 1 A until its resistance is known; see below.
            volts[name] = float(port.get("voltage", 0.0))
            currents[name] = 1.0
        else:
            currents[name] = float(port.get("current", 1.0))
        sources[name] = {
            "kind": "port", "drive": drive,
            "channel_cells": int(np.count_nonzero(channel)),
            "terminal_nodes": [int(np.count_nonzero(term_a)),
                               int(np.count_nonzero(term_b))],
        }

    def build(amps):
        """A Magnetostatics carrying every source at the currents *amps*."""
        out = ws.Magnetostatics(grid)
        for loop in loops:
            name = str(loop["name"])
            out.add_loop(name, np.asarray(loop["path"], dtype=np.float64),
                         amps[name])
        for port in ports:
            name = str(port["name"])
            term_a, term_b, channel = port_masks[name]
            # The channel is added to the mask only so it is never empty (the
            # solver refuses an empty one, and None would bring back its own
            # 1e3 S/m rule, overriding an Insulator); add_port strips the
            # channel from it again.
            out.add_port(name, term_a, term_b, channel, amps[name],
                         conductor=(None if conductor is None
                                    else conductor | channel))
        return out

    n_sources = len(sources)
    inductance = bool(cfg.get("inductance")) and n_sources >= 1
    # With one source the matrix is 1x1 and its entry is the flux that source
    # links per ampere -- which the main solve already has (``flux_linkage``
    # is (1/I) int A.J). Extraction would only repeat the same solve at 1 A,
    # and on a model of a few million edges that is minutes for nothing.
    extract_solves = n_sources if (inductance and n_sources > 1) else 0
    # Voltage drive. I = V/R needs R, which only a solve reports. With the
    # port alone, the field at V/R is the 1 A field times V/R, so one solve
    # is rescaled. With other sources a superposed solution cannot be
    # rescaled per source, so R is found first: by the matrix extraction when
    # it runs anyway (it reports every port's R), else by a solve at 1 A.
    resistance_pass = bool(volts) and n_sources > 1 and not extract_solves
    # The main field is the sum of the extraction's unit solves weighted by
    # the currents, so a solver that hands it back (``return_solution``)
    # saves the separate main solve: N solves instead of N + 1. Not with a
    # voltage port among several sources: there the extraction runs first to
    # find R, before the port's current -- and so the sum -- is known.
    superpose = bool(extract_solves) and not volts
    n_solves = (1 + extract_solves + int(resistance_pass)
                - int(superpose))
    stage = 0
    ind = None

    ms = build(currents)
    t0 = time.perf_counter()
    _emit_progress(0, ES_PROGRESS_STEPS)
    if volts and n_sources > 1:
        if extract_solves:
            _emit_status(
                "Extracting the inductance matrix first ({} sources, {} "
                "solves): it also gives each voltage-driven port's "
                "resistance, which sets its current I = V/R...".format(
                    n_sources, extract_solves))
            ind = ws.inductance_matrix(
                ms, boundary=boundary, method=method,
                **_es_progress_stage(stage,
                                     extract_solves, n_solves))
            stage += extract_solves
            found = dict(ind.resistances or {})
        else:
            _emit_status(
                "Voltage drive with {} sources needs two solves: solve 1 of "
                "2 finds each voltage-driven port's resistance at 1 A, solve "
                "2 applies I = V/R ({:,} cells)...".format(
                    n_sources, grid.Nx * grid.Ny * grid.Nz))
            pre = ms.solve(boundary=boundary, method=method,
                           **_es_progress_stage(stage, 1, n_solves))
            stage += 1
            found = {name: pre.resistance(name) for name in volts}
        for name, v in volts.items():
            currents[name] = v / _ms_drive_resistance(name, found.get(name))
        ms = build(currents)

    # Say how much work there is: on a large model each solve takes minutes,
    # and the bar (how far the residual has fallen) can sit near 0% for a
    # good part of the first one.
    if superpose:
        _emit_status(
            "Solving magnetostatics ({:,} cells, {} sources): {} solves, one "
            "per source at 1 A -- they give the inductance matrix, and their "
            "sum at the sources' own currents is the field...".format(
                grid.Nx * grid.Ny * grid.Nz, n_sources, n_solves))
        ind, sol = ws.inductance_matrix(
            ms, boundary=boundary, method=method, return_solution=True,
            **_es_progress_stage(stage, extract_solves,
                                 n_solves))
        stage += extract_solves
    else:
        later = (", then one per source for the inductance matrix"
                 if extract_solves and ind is None else "")
        _emit_status(
            "Solving magnetostatics ({:,} cells, {} source(s)): solve {} of "
            "{}{}...".format(grid.Nx * grid.Ny * grid.Nz, n_sources,
                             stage + 1, n_solves, later))
        sol = ms.solve(boundary=boundary, method=method,
                       **_es_progress_stage(stage, 1,
                                            n_solves))
        stage += 1
    wall_time = time.perf_counter() - t0

    # A lone voltage-driven port was solved at 1 A: everything linear in the
    # current scales by k = V/R on the way out (energy by k squared), and
    # what is per ampere -- L, R -- does not.
    scale = 1.0
    if volts and n_sources == 1:
        (name, v), = volts.items()
        scale = v / _ms_drive_resistance(name, sol.resistance(name))
        currents[name] = scale

    result_arrays = {}
    snapshot_meta = _save_static_slices(
        np, grid, cfg.get("slices") or [], tuple(sol.B_nodes[0].shape),
        lambda field: _ms_scaled(_ms_quantities(sol, field), scale),
        "B", result_arrays)

    for name, src in sources.items():
        src["current"] = float(currents[name])
        if name in volts:
            src["voltage"] = volts[name]
        src["flux_linkage"] = float(sol.flux_linkage(name)) * scale
        if src["kind"] == "port":
            r = sol.resistance(name)
            src["resistance"] = None if r is None else float(r)
            # PEC expels flux (the skin-effect limit) and a sigma path carries
            # DC through its whole section: two different inductances.
            src["inductance_kind"] = ("dc" if r is not None else "hf")

    probes = _ms_probe_currents(
        ws, np, grid, sol, (job.get("monitors") or {}).get("currents"))
    ms_summary = {
        "sources": sources,
        "energy": float(sol.energy) * scale * scale,
        "energy_AJ": float(sol.energy_AJ) * scale * scale,
        "boundary": boundary,
        "method": str(getattr(sol, "method", method)),
        "iterations": int(getattr(sol, "iterations", 0) or 0),
        "unknowns": int(getattr(sol, "n_unknowns", 0) or 0),
        "solves": n_solves,
        "currents": {k: v * scale for k, v in probes.items()},
    }
    if scale != 1.0:
        ms_summary["voltage_scale"] = scale

    if inductance and extract_solves:
        if ind is None:
            _emit_status("Extracting the inductance matrix ({} sources, {} "
                         "solves)...".format(n_sources, extract_solves))
            ind = ws.inductance_matrix(
                ms, boundary=boundary, method=method,
                **_es_progress_stage(stage,
                                     extract_solves, n_solves))
        names = list(ind.names)
        matrix = np.asarray(ind.matrix, dtype=np.float64)
        resistances = dict(ind.resistances or {})
    elif inductance:
        (name, src), = sources.items()
        if src["current"] == 0.0:
            raise ValueError(
                "source {!r} carries 0 A, so the run has no field to read an "
                "inductance from. Give it a current.".format(name))
        names = [name]
        matrix = np.array([[src["flux_linkage"] / src["current"]]])
        resistances = {name: src.get("resistance")}
    if inductance:
        result_arrays["inductance_matrix"] = matrix
        ms_summary["inductance"] = {
            "names": names,
            "matrix": [[float(v) for v in row] for row in matrix],
            "resistances": {str(k): (None if v is None else float(v))
                            for k, v in resistances.items()},
            # A filament's diagonal entry depends on the mesh (it is a wire a
            # fraction of a cell thick); named so the results do not report it
            # as a number.
            "filaments": sorted(n for n, s in sources.items()
                                if s["kind"] == "loop"),
        }
    elif cfg.get("inductance"):
        ms_summary["inductance_skipped"] = "no current source to drive"

    _emit_status("Saving magnetostatic results...")
    np.savez(os.path.join(workdir, "results.npz"), **result_arrays)

    summary = {
        "ok": True,
        "mode": "magnetostatic",
        "steps": 0,
        "dt": float(grid.dt),
        "sim_time_s": 0.0,
        "wall_time_s": wall_time,
        "Nx": int(grid.Nx), "Ny": int(grid.Ny), "Nz": int(grid.Nz),
        "subpixel": bool(job.get("subpixel", False)),
        "conformal_pec": bool(grid.is_conformal),
        "magnetostatic": ms_summary,
    }
    summary.update(voxel_summary)
    if snapshot_meta:
        summary["snapshots"] = snapshot_meta
    with open(os.path.join(workdir, "summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    _emit_progress(ES_PROGRESS_STEPS, ES_PROGRESS_STEPS)
    return summary


def _netlist_or_skip(name, e):
    """The entry's netlist path, or None (with a note) when the file is missing.

    A lumped port without its netlist is skipped; a waveguide port is kept as a
    pure absorber so its face stays terminated.
    """
    netlist = e.get("netlist") or ""
    if netlist and os.path.isfile(netlist):
        return netlist
    _emit_status("SPICE drive of '{}': netlist not found ({}); the port is not "
                 "driven.".format(name, netlist or "unset"))
    sys.stderr.write(
        "wavesim: SPICE drive of '{}' netlist not found: {!r}; not driven.\n"
        .format(name, netlist))
    return None


def _spice_kwargs(job, e):
    """The coupling keywords shared by every SPICE drive (line or sheet)."""
    return {"nodes": tuple(e.get("nodes", ("port1p", "0"))),
            "library_path": job.get("ngspice_dll") or None,
            "sign": float(e.get("sign", 1.0)),
            "uic": bool(e.get("uic", False))}


def _interface_name(entry, name):
    """The chain interface a ``drive: "chain"`` port entry belongs to."""
    return str(entry.get("interface") or name)


class _OpenCircuit(object):
    """The circuit of a chain port run on its own: nothing connected."""

    def connect(self, resistance, dt):
        pass

    def advance(self, v_thevenin, dt):
        return 0.0

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Lumped R/L/C ports — one LineSource per lumped_ports entry
# --------------------------------------------------------------------------- #

def _build_lumped_ports(ws, job, chain_terminal=None):
    """Build the line element of each ``lumped_ports`` entry.

    A :class:`wavesim_solver.sources.LineSource` for an R/L/C network and/or an
    analytic drive, or for ``drive: "spice"`` one whose circuit is a
    :class:`wavesim_solver.circuit.SpiceCircuit` (a missing netlist skips the
    port with a note). For ``drive: "chain"`` the circuit is the chain
    terminal for the entry's ``interface``; without a chain (*chain_terminal*
    None) the port is an open circuit -- still built, so it records its
    voltage and the ports after it keep their indices.
    Returns a list of ``(name, port, entry)`` -- the job entry travels with the
    port so the summary can report the network without reaching into the
    solver object's internals. An entry with neither a branch nor a drive is
    skipped with a note rather than allowed to raise out of the run: the solver
    refuses that combination, and it means a port the user has not finished
    configuring, not a job that should die at step 0. The branches are passed
    through as keywords, so an omitted one stays *absent* (a short in series,
    an open in parallel) instead of becoming a zero the solver would reject.
    """
    ports = []
    for e in job.get("lumped_ports") or []:
        name = e.get("name", "lumped")
        load = {key: float(e[key])
                for key in ("resistance", "inductance", "capacitance")
                if e.get(key) is not None}
        drive = str(e.get("drive", "none"))
        if drive == "chain":
            # Standalone, the port is an open circuit: still built, so it
            # records its voltage and every later port keeps its index.
            circuit = (chain_terminal(_interface_name(e, name))
                       if chain_terminal is not None else _OpenCircuit())
            ports.append((name, ws.LineSource(
                p0=tuple(e["p0"]), p1=tuple(e["p1"]), circuit=circuit), e))
            continue
        if drive == "spice":
            netlist = _netlist_or_skip(name, e)
            if netlist is None:
                continue
            ports.append((name, ws.LineSource(
                p0=tuple(e["p0"]), p1=tuple(e["p1"]),
                circuit=ws.SpiceCircuit(netlist=netlist,
                                        **_spice_kwargs(job, e))), e))
            continue
        if not load and drive == "none":
            sys.stderr.write(
                "wavesim: lumped port '{}' has neither a load nor a drive; "
                "skipping.\n".format(name))
            continue
        kwargs = dict(load)
        kwargs["topology"] = str(e.get("topology", "series"))
        if drive in ("voltage", "current"):
            kwargs[drive] = _build_waveform(ws, e)
        try:
            port = ws.LineSource(p0=tuple(e["p0"]), p1=tuple(e["p1"]), **kwargs)
        except Exception as err:
            sys.stderr.write(
                "wavesim: lumped port '{}' could not be built ({}); "
                "skipping.\n".format(name, err))
            continue
        ports.append((name, port, e))
    return ports


# --------------------------------------------------------------------------- #
# Core — callable so a future persistent worker can reuse it
# --------------------------------------------------------------------------- #

def run_job(workdir):
    """Run the simulation described by ``<workdir>/job.json``.

    Writes ``results.npz`` and ``summary.json`` into *workdir* and returns the
    summary dict. Designed to be importable and called directly by a long-lived
    worker process (which amortises the numba JIT warmup across many jobs).
    """
    run = prepare_run(workdir)
    if isinstance(run, dict):           # a static or mode-only job, done
        return run

    n_steps = run.n_steps
    # Throttle progress output: an update per ~1% of the run plus the final step
    # is plenty for a smooth bar without flooding the pipe on long runs.
    progress_every = max(1, n_steps // 100)
    _emit_progress(0, n_steps)

    # FreeCAD can ask for the results so far while the run goes (see
    # _PartialResults); the check is a clock read per step and a file stat at
    # most a few times a second.
    partial = _PartialResults(workdir)
    t0 = time.perf_counter()

    def callback(_sim, n):
        done = n + 1
        if done % progress_every == 0 or done == n_steps:
            _emit_progress(done, n_steps)
        if done < n_steps and partial.requested():
            partial.write(done, lambda: run.collect(
                False, time.perf_counter() - t0, done))

    _emit_status("Running FDTD simulation on {} ({} time steps)...".format(
        _backend_label(run.sim.backend), n_steps))
    run.sim.run(n_steps, callback=callback)
    wall_time = time.perf_counter() - t0
    # Whatever a mid-run request left behind goes before the final results
    # land, so a finished run folder holds what it always did.
    partial.discard()
    return finish_run(run, wall_time)


def _backend_label(backend):
    """How the progress window names a backend."""
    return {
        "cuda": "CUDA GPU (float32)",
        "numba": "Numba (multicore CPU)",
        "numpy": "NumPy (reference)",
    }.get(backend, backend)


class _Run(object):
    """A full-wave job built and ready to step (see :func:`prepare_run`).

    ``sim`` is the Simulation, ``n_steps`` the run length on the grid's current
    ``dt`` and ``collect(final, wall_time, steps_done=None)`` returns
    ``(result_arrays, summary)`` from what the monitors hold right now.
    """

    def __init__(self, workdir, job, sim, dt_job, snapshot_monitors,
                 voxel_summary, closers):
        self.workdir = workdir
        self.job = job
        self.sim = sim
        self.dt_job = float(dt_job)
        self._snapshots = [(mon, mon.every_N_steps) for mon in snapshot_monitors]
        self.voxel_summary = voxel_summary
        self._closers = closers
        self.collect = None
        self.chain_summary = None
        self.n_steps = int(job["steps"])
        self.sync_steps()

    def sync_steps(self):
        """Fit ``n_steps`` and the snapshot cadence to the grid's ``dt``.

        The job sized itself in steps of the CFL dt; a shorter step (conformal
        stability, a chain's shared step) keeps its simulated time and its
        snapshot cadence in seconds, not in steps.
        """
        dt = float(self.sim.grid.dt)
        ratio = self.dt_job / dt
        self.n_steps = int(math.ceil(int(self.job["steps"]) * ratio - 1e-9))
        for mon, every in self._snapshots:
            mon.every_N_steps = max(1, int(round(every * ratio)))
        if dt != self.dt_job:
            self.voxel_summary["dt_requested"] = self.dt_job

    def close(self):
        """Release what the ports hold (ngspice instances)."""
        for port in self._closers:
            try:
                port.close()
            except Exception:
                pass


def finish_run(run, wall_time):
    """Write ``results.npz`` + ``summary.json`` for a stepped run; return the
    summary."""
    import numpy as np

    result_arrays, summary = run.collect(True, wall_time)
    if run.chain_summary is not None:
        summary["chain"] = run.chain_summary
    # SPICE drives: tear down ngspice now the records are copied out.
    run.close()
    np.savez(os.path.join(run.workdir, "results.npz"), **result_arrays)
    with open(os.path.join(run.workdir, "summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def prepare_run(workdir, chain_terminal=None):
    """Build the simulation described by ``<workdir>/job.json``.

    Returns a :class:`_Run` ready to step. A job with nothing to step (a
    static solve, a mode-only request) is finished here instead, its results
    written, and its summary dict returned.

    *chain_terminal* is ``chain_terminal(name) -> ChainTerminal`` for a member
    of a chain run (:func:`run_chain`): each port with ``drive: "chain"`` is
    built on the terminal for its ``interface``. Without it such a port runs
    standalone: a lumped one is an open circuit (it records its voltage, with
    zero current), a waveguide one is a matched absorber.
    """
    import numpy as np

    job = _load_job(workdir)
    _ensure_solver_importable()

    # Resolve the update-kernel backend before allocating the grid: the CUDA GPU
    # path wants float32 field/material arrays for good throughput on consumer
    # cards, so the choice drives the grid dtype. Mode-only jobs never run the
    # FDTD loop (the backend is unused) and their mode solve is more accurate in
    # double precision, so they stay float64 / numba regardless.
    # The conformal and lossy flags have to come from the job, not from
    # materials.npz: this runs before the arrays are opened, because the backend
    # choice is what sets the grid dtype. The workbench writes both as what
    # actually got voxelised, not as what the checkbox said, so they are safe to
    # key on. Both rule out the GPU (its kernels implement neither).
    mode_only = bool(job.get("mode_only", False))
    electrostatic = str(job.get("mode", "fdtd")) == "electrostatic"
    magnetostatic = str(job.get("mode", "fdtd")) == "magnetostatic"
    particles = str(job.get("mode", "fdtd")) == "particles"
    conformal = bool(job.get("conformal_pec", False))
    lossy = bool(job.get("lossy", False))
    # A static job never enters the time loop either: it assembles a sparse
    # operator and hands it to scipy, which wants float64 and has no backend to
    # choose. Treated like ``mode_only`` for exactly that reason.
    backend = ("numba" if mode_only or electrostatic or magnetostatic
               or particles
               else _resolve_backend(job.get("backend", "auto"), conformal,
                                     lossy))
    field_dtype = np.float32 if backend == "cuda" else np.float64

    # Importing the solver pulls in numba/scipy and, on a cold interpreter, can
    # take several seconds — tell the user so the GUI does not look hung.
    _emit_status("Loading solver (first run may compile, please wait)...")
    import wavesim_solver as ws

    g = job["grid"]
    dx = float(g["dx"])
    dy = float(g.get("dy", dx))
    dz = float(g.get("dz", dx))
    # Non-uniform (rectilinear) grid when the job carries per-axis node
    # coordinate arrays (solver frame, metres); else the uniform grid. On a
    # uniform node array the two paths are bit-for-bit identical by design (the
    # solver derives constant spacing/dual arrays from the coordinates).
    gx, gy, gz = g.get("x"), g.get("y"), g.get("z")
    if gx is not None and gy is not None and gz is not None:
        grid = ws.create_grid_rectilinear(
            np.asarray(gx, dtype=np.float64),
            np.asarray(gy, dtype=np.float64),
            np.asarray(gz, dtype=np.float64),
            dtype=field_dtype,
        )
    else:
        grid = ws.create_grid(
            int(g["Nx"]), int(g["Ny"]), int(g["Nz"]), dx, dy, dz, dtype=field_dtype
        )
    grid = ws.set_vacuum(grid)

    # Optional voxelised materials.
    materials_path = os.path.join(workdir, "materials.npz")
    voxel_summary = {}
    if os.path.isfile(materials_path):
        data = np.load(materials_path)
        pec_mask = data["pec_mask"] if "pec_mask" in data.files else None
        # Conformal (Dey-Mittra) PEC open fractions: all six or none, which the
        # solver enforces (a partial set would mix conformal edges with staircase
        # faces, and E and H would see different conductors). Absent -> every
        # existing path is untouched and bit-identical. Left in float64 whatever
        # the field dtype is: they are geometry, not field data, and the solver
        # multiplies them by its own float64 spacing arrays.
        conformal_arrays = {}
        if all(key in data.files for key in _CONFORMAL_KEYS):
            conformal_arrays = {key: data[key] for key in _CONFORMAL_KEYS}
        elif any(key in data.files for key in _CONFORMAL_KEYS):
            raise ValueError(
                "materials.npz carries an incomplete set of conformal PEC "
                "arrays: {}. All six or none.".format(
                    sorted(set(_CONFORMAL_KEYS) & set(data.files))))
        # Electric conductivity (lossy dielectrics). Cast like eps/mu so the
        # coefficient build stays in the field dtype. Absent -> the solver's
        # one-coefficient E update, bit-identical to a pre-loss run; present ->
        # the Ca/Cb pair. All three or none, checked here so a truncated npz is
        # named rather than surfacing as a solver-side shape error.
        sigma_arrays = {}
        if all(key in data.files for key in _SIGMA_KEYS):
            sigma_arrays = {
                key: data[key].astype(field_dtype, copy=False)
                for key in _SIGMA_KEYS
            }
        elif any(key in data.files for key in _SIGMA_KEYS):
            raise ValueError(
                "materials.npz carries an incomplete set of conductivity "
                "arrays: {}. All three or none.".format(
                    sorted(set(_SIGMA_KEYS) & set(data.files))))
        # Cast to the grid's dtype so the field and material arrays stay
        # matched — the CUDA backend keys its per-cell arithmetic and scalar
        # coefficients off the field dtype, so a float32 grid needs float32
        # eps/mu to do genuine single-precision math (the arrays are written as
        # float64 by the FreeCAD-side voxeliser).
        # Named PEC parts: the label array pairs with the ``pec_names`` map in
        # job.json (the array is bulk and belongs in the npz, the names are
        # metadata and belong in the job). Both together or neither, which the
        # solver enforces -- a label outside the mask would describe metal the
        # field solver cannot see. Written only by an electrostatic job; the FDTD
        # path reads neither.
        part_arrays = {}
        pec_names = job.get("pec_names") or {}
        if "pec_id" in data.files and pec_names:
            part_arrays = {"pec_id": data["pec_id"],
                           "pec_names": {str(k): int(v)
                                         for k, v in pec_names.items()}}
        grid = ws.set_material_arrays(
            grid,
            data["eps_x"].astype(field_dtype, copy=False),
            data["eps_y"].astype(field_dtype, copy=False),
            data["eps_z"].astype(field_dtype, copy=False),
            data["mu_x"].astype(field_dtype, copy=False),
            data["mu_y"].astype(field_dtype, copy=False),
            data["mu_z"].astype(field_dtype, copy=False),
            pec_mask=pec_mask,
            conformal_area_threshold=(
                float(job["conformal_area_threshold"])
                if conformal_arrays and "conformal_area_threshold" in job
                else None),
            **part_arrays,
            **conformal_arrays,
            **sigma_arrays
        )
        if pec_mask is not None:
            voxel_summary["pec_cells"] = int(np.count_nonzero(pec_mask))
        # Conductor cells are excluded: on a conformal run the voxeliser fills
        # them with the material of the medium beside them (so the live edges
        # hugging the surface read the right eps), and counting those as
        # dielectric would inflate this by the whole volume of every conductor.
        dielectric = data["eps_x"] != 1.0
        if pec_mask is not None:
            dielectric = dielectric & ~pec_mask
        voxel_summary["dielectric_cells"] = int(np.count_nonzero(dielectric))
        if sigma_arrays:
            voxel_summary["lossy_cells"] = int(
                np.count_nonzero(data["sigma_x"] > 0.0))
            voxel_summary["max_sigma"] = float(data["sigma_x"].max())
        if grid.is_conformal and backend == "cuda":
            # The solver's own guard (backend_cuda._refuse_conformal) sits in the
            # per-call update_H wrapper, but Simulation.run('cuda') dispatches to
            # the resident-memory path (CudaResident) and never reaches it — so a
            # cut-cell grid runs on the GPU staircased, with H integrating the
            # full face area while E is masked by the cut geometry. That is a
            # silently wrong answer, which is the one outcome the guard exists to
            # prevent, so refuse here too rather than trust it. 'auto' never gets
            # this far (see _resolve_backend); reaching it means the backend was
            # asked for by name.
            raise NotImplementedError(
                "backend='cuda' cannot run conformal (Dey-Mittra) PEC: the GPU "
                "kernels only implement the staircase H update, so the run "
                "would be silently wrong rather than merely slow. Use "
                "backend='numba' (or 'numpy'), or turn off the Simulation's "
                "ConformalPEC to run staircased.")
        if grid.is_lossy and backend == "cuda":
            # Unlike the conformal case above, the solver's own guard does cover
            # the resident path (backend_cuda._refuse_lossy is called from
            # CudaResident.__init__), so this is not closing a hole — it is
            # raising before the grid is uploaded, and saying what to do about it
            # in the workbench's own terms. 'auto' never reaches here.
            raise NotImplementedError(
                "backend='cuda' cannot run lossy dielectrics: the GPU E update "
                "has no Ca/Cb coefficient pair, so a grid carrying conductivity "
                "would step as though it were lossless. Pick 'numba' (or "
                "'numpy') in Wavesim -> Settings, or clear the Sigma of every "
                "material to run the model lossless deliberately.")
        if grid.is_conformal:
            # Provisional: building the Simulation below measures this grid's
            # stability and may raise the threshold, which moves
            # both the threshold and the clamped-face count. They are re-recorded
            # there. Recorded here as well so a mode-only request — which returns
            # before any time loop exists, and so has no stability question to
            # answer — still reports them.
            voxel_summary["cut_cells"] = int(ws.count_cut_cells(grid))
            voxel_summary["conformal_area_threshold"] = float(
                grid.conformal_area_threshold)
            # Every clamped face is a cut the run only partly resolved, and a
            # large share of them is the signature of the small-cut instability.
            voxel_summary["clamped_faces"] = int(
                ws.conformal_geometry(grid).n_clamped)
            _emit_status(
                "Conformal PEC: {:,} cut cells, {:,} clamped faces "
                "(threshold {:.2f})".format(
                    voxel_summary["cut_cells"], voxel_summary["clamped_faces"],
                    grid.conformal_area_threshold))

    # Electrostatics: a different question about the same geometry. Taken here,
    # after the materials are on the grid (the solve reads eps, the conductors
    # and the cut-cell fractions) and before anything that assumes a time axis --
    # there are no ports to solve, no absorber to build and no loop to step.
    if electrostatic:
        return _run_electrostatic(ws, np, grid, job, workdir, voxel_summary)
    if magnetostatic:
        return _run_magnetostatic(ws, np, grid, job, workdir, voxel_summary)
    if particles:
        return _run_particles(ws, np, grid, job, workdir, voxel_summary)

    # Ports: solve each port plane's transverse mode. Done after the materials are
    # loaded (the mode solve reads the grid's own eps/mu/PEC) and before the FDTD
    # setup, so the waveguide-port boundaries exist for the Simulation below and a
    # mode-only request can return without building the time loop.
    waveguide_ports, mode_arrays, mode_meta = _solve_all_modes(
        ws, np, grid, job, chain_terminal
    )
    modal_boundaries = [port for _si, _name, port in waveguide_ports]

    if job.get("mode_only", False):
        _emit_status("Saving mode results...")
        np.savez(os.path.join(workdir, "results.npz"), **mode_arrays)
        summary = {
            "ok": True, "mode_only": True,
            "dt": float(grid.dt), "steps": 0, "wall_time_s": 0.0,
            "Nx": int(grid.Nx), "Ny": int(grid.Ny), "Nz": int(grid.Nz),
        }
        summary.update(voxel_summary)
        if mode_meta:
            summary["modes"] = mode_meta
        with open(os.path.join(workdir, "summary.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        _emit_progress(1, 1)
        return summary

    # Boundary: absorbing CPML on the PML faces, PEC walls on the PEC faces.
    # An explicit empty PML face list means a closed (PEC-cavity) domain, so
    # only fall back to all-six when the key is absent entirely. A waveguide-port
    # face appears in neither list -- the port terminates it itself, so the
    # workbench strips it from both (see domain.domain_grid_params).
    cpml = None
    boundary = job.get("boundary") or {}
    pml_faces = boundary.get("faces", list(ws.ALL_FACES))
    if pml_faces:
        cpml = ws.init_cpml(
            grid, d_pml=int(boundary.get("d_pml", 10)), faces=tuple(pml_faces)
        )
    pec_faces = tuple(boundary.get("pec_faces") or ())

    # Sources: an optional soft point excitation. ``source`` may be null when the
    # excitation comes entirely from the ports. Waveguide ports are *not* sources --
    # they go in ``boundaries=`` below, so they run between the H and E updates.
    sources = []
    s = job.get("source")
    if s:
        waveform = _build_waveform(ws, s)
        sources.append(ws.PointSource(
            s["component"], float(s["x"]), float(s["y"]), float(s["z"]), waveform
        ))

    # Boundary Gaussian beams: a one-way beam launched from a boundary face, one
    # PML-depth inside it. The E sheet is placed at cell ``d_pml`` (low face) or
    # ``N-1-d_pml`` (high face), so it sits on the first interior cell of the
    # forced-PML launch face and its backward lobe is absorbed. ``d_pml`` comes
    # from the run's boundary so the sheet matches the actual absorber thickness,
    # and the solver zeroes the sheet that same depth off every transverse edge.
    # ``waist`` is w0 in metres, at the launch plane; the workbench has already
    # resolved it to a positive number (the solver rejects anything else).
    for beam in job.get("gaussian_beams") or []:
        waveform = _build_waveform(ws, beam)
        sources.append(ws.GaussianBeam(
            str(beam["face"]),
            math.radians(float(beam.get("angle_deg", 0.0))),
            waveform,
            float(beam["waist"]),
            d_pml=int(boundary.get("d_pml", 10)),
            directional=bool(beam.get("directional", True)),
        ))

    # Lumped ports: an R/L/C network solved analytically, or a SPICE netlist on
    # the same line. Kept aside for the same reason -- each records the port
    # V(t)/I(t) saved after the run.
    lumped_ports = _build_lumped_ports(ws, job, chain_terminal)
    sources.extend(port for _name, port, _entry in lumped_ports)

    # Monitors. Probes and snapshots are point/plane recorders
    # described in the job. All locations are already in the solver frame
    # (origin baked into the voxel arrays).
    mon_cfg = job.get("monitors", {})

    # Energy: one solver monitor per requested region -- 'full' sums the entire
    # grid, 'interior' the grid less its absorber cells. The
    # solver takes the PML geometry off the CPML this run is built with, so the
    # interior monitor needs nothing from us but the region name.
    energy = [(region, ws.EnergyMonitor(region=region))
              for region in _monitor_regions(mon_cfg.get("energy",
                                                         {"full": True}))]

    # Dissipation: P = sum(sigma*|E|^2*dV), the ohmic power a lossy dielectric
    # absorbs -- the term that makes the energy series legitimately decay.
    # Region-selected exactly like energy ('interior' is usually what is wanted:
    # the PML shell dissipates by design and would swamp the material's own
    # loss). The solver records 0.0 on a lossless grid rather than refusing.
    dissipation = [(region, ws.DissipationMonitor(region=region))
                   for region in _monitor_regions(mon_cfg.get("dissipation",
                                                              {}))]

    probes = []  # (name, FieldProbe)
    for p in mon_cfg.get("probes", []):
        probes.append((
            p.get("name", "probe"),
            ws.FieldProbe(p["component"], float(p["x"]), float(p["y"]), float(p["z"])),
        ))

    # A snapshot records a whole field: one solver monitor per component, so the
    # results window can offer Ex/Ey/Ez (and |E|, derived from them) from a single
    # user-placed monitor.
    # A Poynting snapshot ("field": "S") is one ``PoyntingMonitor`` whose (Na,Nb,3)
    # S = E x H frames are split into Sx/Sy/Sz views, so the same save/crop loop
    # and results plot handle it like a field (|S| derived, in-plane quiver).
    snapshots = []  # (name, field, [(component, monitor-or-view), ...])
    snapshot_solver_monitors = []  # the actual solver monitors to register
    for s in mon_cfg.get("snapshots", []):
        every = max(1, int(s.get("every_N_steps", 20)))
        normal = s.get("normal", "z")
        field = str(s["field"])
        name = s.get("name", "snapshot")
        oblique = _oblique_plane(s)
        if oblique is not None:
            # A tilted plane: sampled on its own lattice by interpolation.
            # prepare_oblique validates the plane now (it raises if the plane
            # misses the domain) rather than on the first recorded step.
            center, nvec, up = oblique
            if field.upper().startswith("S"):
                poy = ws.ObliquePoyntingMonitor(center, nvec, every, up=up)
                ws.prepare_oblique(poy, grid)
                snapshot_solver_monitors.append(poy)
                mons = [(c, _PoyntingComponentView(poy, i, None))
                        for i, c in enumerate(_field_components("S"))]
                snapshots.append((name, "S", mons))
                continue
            mons = [(c, ws.ObliqueSnapshotMonitor(c, center, nvec, every, up=up))
                    for c in _field_components(field)]
            lattice = ws.prepare_oblique(mons[0][1], grid)
            for _c, m in mons[1:]:
                # One plane: share the lattice rather than building it thrice.
                m.lattice, m._interp = lattice, {}
            snapshot_solver_monitors.extend(m for _c, m in mons)
            snapshots.append((name, field, mons))
            continue
        position = float(s["position"])
        if field.upper().startswith("S"):
            poy = ws.PoyntingMonitor(position, every, normal=normal)
            snapshot_solver_monitors.append(poy)
            mons = [(c, _PoyntingComponentView(poy, i, normal))
                    for i, c in enumerate(_field_components("S"))]
            snapshots.append((name, "S", mons))
            continue
        comps = _field_components(field)
        mons = [(c, ws.SnapshotMonitor(c, position, every, normal=normal))
                for c in comps]
        snapshot_solver_monitors.extend(m for _c, m in mons)
        snapshots.append((name, field, mons))

    # Line-integral monitors: V = int E.dl / I = loop-int H.dl along a polyline
    # of solver-frame vertices (discretised from a sketch on the FreeCAD side).
    voltages = []  # (name, VoltageMonitor)
    for v in mon_cfg.get("voltages", []):
        voltages.append((v.get("name", "voltage"), ws.VoltageMonitor(v["path"])))

    currents = []  # (name, CurrentMonitor)
    for c in mon_cfg.get("currents", []):
        currents.append((c.get("name", "current"), ws.CurrentMonitor(c["path"])))

    all_monitors = [m for _region, m in energy]
    all_monitors.extend(m for _region, m in dissipation)
    all_monitors.extend(m for _name, m in probes)
    all_monitors.extend(snapshot_solver_monitors)
    all_monitors.extend(m for _name, m in voltages)
    all_monitors.extend(m for _name, m in currents)

    # ``boundaries`` run between the H and E updates, unlike sources (after E).
    # A waveguide port sets the ghost tangential H that the very next E update
    # consumes, so a source hook would be clobbered before it was ever read.
    dt_requested = float(grid.dt)
    sim = ws.Simulation(
        grid,
        cpml=cpml,
        sources=sources,
        boundaries=modal_boundaries,
        monitors=all_monitors,
        pec_faces=pec_faces,
        backend=backend,
    )

    if grid.is_conformal:
        # Only now are the step and the clamp threshold settled. Constructing
        # the Simulation probes this exact scheme for the small-cut instability
        # and shortens dt until it is stable (raising the threshold only if dt
        # would have to fall below half), because stability is not monotone in
        # resolution — the reference coax diverges at a 0.25 mm cell and runs at
        # 0.1875 mm. What the run used is what belongs in the summary; what the
        # job asked for is exactly the thing that can go unhonoured.
        requested = voxel_summary["conformal_area_threshold"]
        used = float(grid.conformal_area_threshold)
        if used != requested:
            voxel_summary["conformal_area_threshold"] = used
            voxel_summary["conformal_area_threshold_requested"] = requested
            voxel_summary["clamped_faces"] = int(
                ws.conformal_geometry(grid).n_clamped)
            _emit_status(
                "Conformal PEC: clamp threshold raised {:.2f} -> {:.2f} - the "
                "run diverges at {:.2f}. {:,} faces are now clamped, which "
                "costs accuracy.".format(requested, used, requested,
                                         voxel_summary["clamped_faces"]))

    closers = ([port for _si, _name, port in waveguide_ports]
               + [port for _n, port, e in lumped_ports
                  if e.get("drive") == "spice"])
    run = _Run(workdir, job, sim, dt_requested, snapshot_solver_monitors,
               voxel_summary, closers)
    if float(grid.dt) != dt_requested:
        _emit_status(
            "Conformal PEC: time step shortened to {:.0%} of the CFL limit for "
            "stability; {:,} steps.".format(float(grid.dt) / dt_requested,
                                             run.n_steps))

    # --- write results ---------------------------------------------------- #
    def _collect(final, wall_time, steps_done=None):
        """``(result_arrays, summary)`` from what the monitors hold right now.

        Called once at the end (*final*) and also mid-run, from the step
        callback, when FreeCAD asks for the results so far: every monitor and
        port record is a list that grows step by step, so a copy of it at step
        n is the run up to step n. A mid-run call has no teardown and repeats
        no one-off warnings, and its summary carries a ``partial`` entry saying
        how far the run had got.
        """
        # Seed with the solved TEM-mode profiles so they ride along in the same
        # results.npz the monitors write into.
        result_arrays = dict(mode_arrays)
        for region, mon in energy:
            result_arrays[_ENERGY_KEY[region] + "_times"] = np.asarray(mon.times)
            result_arrays[_ENERGY_KEY[region] + "_values"] = np.asarray(mon.values)
        for region, mon in dissipation:
            key = _DISSIPATION_KEY[region]
            result_arrays[key + "_times"] = np.asarray(mon.times)
            result_arrays[key + "_values"] = np.asarray(mon.values)

        # Probes: one time series each, keyed by index (names kept in the summary).
        probe_meta = []
        for idx, (name, mon) in enumerate(probes):
            result_arrays["probe_{}_times".format(idx)] = np.asarray(mon.times)
            result_arrays["probe_{}_values".format(idx)] = np.asarray(mon.values)
            probe_meta.append({"name": name, "component": mon.component})

        # Snapshots: per recorded component a stack of frames (n_frames, N_axis1,
        # N_axis2), plus the times and the two in-plane node (edge) coordinate arrays
        # (metres, solver frame) shared by the components, so the results plot honours
        # non-uniform spacing via pcolormesh.
        d_pml = int(boundary.get("d_pml", 10))
        pml_set = set(pml_faces)

        def _interior_pad(axis):
            """Absorber cell counts (lo, hi) at the two faces of *axis*."""
            return (
                d_pml if (axis + "0") in pml_set else 0,
                d_pml if (axis + "1") in pml_set else 0,
            )

        def _interior_span(edges, axis):
            """The absorber-free coordinate span of *axis*, in the *edges* frame.

            The PML lies **inside** the domain box, so a snapshot is saved whole --
            cropping it would hide exactly the geometry a body was carried out
            through the absorber to model, which is what carrying it there was for.
            Instead the interior's two coordinates ride along in the summary and the
            results plot shades the rest, so the picture says where the absorber is
            rather than pretending the domain stops at it. ``None`` on an axis that
            absorbs on neither face.
            """
            lo, hi = _interior_pad(axis)
            if not lo and not hi:
                return None
            return [float(edges[lo]), float(edges[len(edges) - 1 - hi])]

        def _absorber_mask(points):
            """True where a point of an oblique slice lies in the absorber."""
            mask = np.zeros(points.shape[:-1], dtype=bool)
            for a, axis in enumerate(("x", "y", "z")):
                nodes = np.asarray(_axis_nodes(grid, axis), dtype=np.float64)
                lo, hi = _interior_pad(axis)
                if lo:
                    mask |= points[..., a] < nodes[lo]
                if hi:
                    mask |= points[..., a] > nodes[len(nodes) - 1 - hi]
            return mask

        snapshot_meta = []
        for idx, (name, field, mons) in enumerate(snapshots):
            saved = []
            interior = (None, None)
            lattice = getattr(mons[0][1], "lattice", None) if mons else None
            for comp, mon in mons:
                if not mon.snapshots:
                    continue
                data = np.asarray(mon.snapshots)
                if lattice is not None:
                    # Lattice-cell edges along u/v, metres from the centre.
                    edges0, edges1 = lattice.u_edges, lattice.v_edges
                else:
                    ax0, ax1 = _INPLANE_AXES.get(getattr(mon, "normal", "z"),
                                                 ("x", "y"))
                    edges0 = np.asarray(_axis_nodes(grid, ax0), dtype=np.float64)
                    edges1 = np.asarray(_axis_nodes(grid, ax1), dtype=np.float64)
                    # The frames are collocated to cell centres by the solver's
                    # SnapshotMonitor and are therefore one cell short per
                    # in-plane axis (cells 0..N-2); the node array is the
                    # pcolormesh edge array for them, trimmed to match.
                    edges0 = edges0[:data.shape[1] + 1]
                    edges1 = edges1[:data.shape[2] + 1]
                result_arrays["snapshot_{}_{}_data".format(idx, comp)] = data
                if not saved:
                    # Same plane and cadence for every component: save once.
                    result_arrays["snapshot_{}_times".format(idx)] = \
                        np.asarray(mon.snap_times)
                    result_arrays["snapshot_{}_edges0".format(idx)] = edges0
                    result_arrays["snapshot_{}_edges1".format(idx)] = edges1
                    if lattice is not None:
                        # A tilted plane crosses the absorber in no rectangle,
                        # so it is marked per sample instead of by span.
                        result_arrays["snapshot_{}_absorber".format(idx)] = (
                            _absorber_mask(lattice.points) & lattice.inside)
                    else:
                        interior = (_interior_span(edges0, ax0),
                                    _interior_span(edges1, ax1))
                saved.append(comp)
            if lattice is not None:
                # Components are Cartesian; the plane's frame rides along so the
                # consumer projects onto it (in-plane quiver, through-plane part).
                meta = {
                    "name": name, "field": field, "components": saved,
                    "inplane": [],
                    "frames": len(mons[0][1].snapshots),
                    "interior0": None, "interior1": None,
                }
                meta.update(_oblique_meta(lattice))
                snapshot_meta.append(meta)
                continue
            # The two components lying *in* the slice plane, in array-index order —
            # the in-plane vector the results plot draws as a quiver overlay. Named
            # here because only this side knows the slice normal.
            normal = getattr(mons[0][1], "normal", "z") if mons else "z"
            pax0, pax1 = _INPLANE_AXES.get(normal, ("x", "y"))
            snapshot_meta.append({
                "name": name, "field": field, "components": saved,
                "inplane": [field + pax0, field + pax1],
                "frames": len(mons[0][1].snapshots) if mons else 0,
                # Absorber-free span per in-plane axis, in the saved edges' own
                # frame (metres); null where that axis absorbs on neither face.
                "interior0": interior[0], "interior1": interior[1],
            })

        # Voltage/current line integrals: one time series each, keyed by index.
        voltage_meta = []
        for idx, (name, mon) in enumerate(voltages):
            result_arrays["voltage_{}_times".format(idx)] = np.asarray(mon.times)
            result_arrays["voltage_{}_values".format(idx)] = np.asarray(mon.values)
            voltage_meta.append({"name": name})

        current_meta = []
        for idx, (name, mon) in enumerate(currents):
            result_arrays["current_{}_times".format(idx)] = np.asarray(mon.times)
            result_arrays["current_{}_values".format(idx)] = np.asarray(mon.values)
            current_meta.append({"name": name})

        # Waveguide ports: the V(t)/I(t) each WaveguidePort recorded at its own sheet, saved
        # in the same two-``_times``/``_values``-pairs shape as a SPICE-driven port so the
        # results tree reuses the shared 1-D plotter. Keyed by the port's *plane*
        # index, which is what ``mode_<si>_<mi>`` uses -- that is the only link
        # between a port's series and its mode shapes.
        #
        # Both series are the port's own record and are co-timed at step n: V is the
        # eps-weighted modal projection of the plane E, I the Poynting-paired
        # projection of the H plane one cell inside the sheet, positive *into* the
        # domain. ``reference_impedance`` (= 1/(s*G), the impedance that pair is
        # self-consistent against, so a = (V + Z_ref*I)/2 is the incident wave) is
        # set when the port compiles, hence always present here.
        #
        # ``sheet_divergence`` is the port's own health check, and the one number
        # that says whether the run behind it can be trusted at all: the injected
        # sheet must have zero transverse divergence at the plane's *free* nodes,
        # because the ghost plane runs open loop and anything left over integrates
        # into a static field on both port planes rather than radiating away. The
        # solver measures it when the port compiles and warns on its own — but a
        # Python warning goes to stderr, which the workbench only surfaces when a run
        # fails, so it is echoed here as a status line and stored in the summary.
        # Round-off is ~1e-14 and a real failure ~1e-1, so the threshold is not a
        # tuning knob; it comes from the solver so there is one owner of it.
        from wavesim_solver.mode_solver import _SHEET_DIVERGENCE_TOL as _DIV_TOL
        port_meta = []
        wg_entries = job.get("waveguide_ports") or []
        for si, name, port in waveguide_ports:
            times = np.asarray(port.times)
            result_arrays["port_{}v_times".format(si)] = times
            result_arrays["port_{}v_values".format(si)] = np.asarray(port.voltages)
            result_arrays["port_{}i_times".format(si)] = times
            result_arrays["port_{}i_values".format(si)] = np.asarray(port.currents)
            divergence = getattr(port, "sheet_divergence", None)
            drive = str(wg_entries[si].get("drive") or "waveform")
            meta = {
                "name": name, "source_index": si, "kind": "waveguide",
                "drive": drive,
                "reference_impedance": _f(getattr(port, "reference_impedance", None)),
                "modal_conductance": _f(getattr(port, "modal_conductance", None)),
                "sheet_divergence": _f(divergence),
            }
            if drive == "chain":
                meta["interface"] = _interface_name(wg_entries[si], name)
                meta["chained"] = port.circuit is not None
            port_meta.append(meta)
            if final and divergence is not None and divergence > _DIV_TOL:
                _emit_status(
                    "Port '{}': the injected modal sheet has a transverse "
                    "divergence of {:.3g} (round-off is ~1e-14). It will pile a "
                    "static field onto both port planes instead of radiating. The "
                    "usual cause is a permittivity map that disagrees with its own "
                    "cut-cell geometry - check eps_x/eps_y/eps_z against "
                    "pec_edge_open_*.".format(name, divergence))

        # Lumped R/L/C ports: the same two series, under their own key prefix. The
        # branch values ride in the summary so a results window can say what the
        # element *was* without reopening job.json.
        lumped_meta = []
        for idx, (name, port, cfg) in enumerate(lumped_ports):
            times = np.asarray(port.times)
            result_arrays["lumped_{}v_times".format(idx)] = times
            result_arrays["lumped_{}v_values".format(idx)] = np.asarray(port.voltages)
            result_arrays["lumped_{}i_times".format(idx)] = times
            result_arrays["lumped_{}i_values".format(idx)] = np.asarray(port.currents)
            meta = {"name": name, "drive": str(cfg.get("drive", "none"))}
            if meta["drive"] == "spice":
                meta["netlist"] = os.path.basename(str(cfg.get("netlist", "")))
            elif meta["drive"] == "chain":
                meta["interface"] = _interface_name(cfg, name)
                meta["chained"] = not isinstance(port.circuit, _OpenCircuit)
            else:
                meta["topology"] = str(cfg.get("topology", "series"))
            for key in ("resistance", "inductance", "capacitance"):
                if cfg.get(key) is not None:
                    meta[key] = float(cfg[key])
            # kappa is the element's own model of the grid it landed on. It is *not*
            # a series parasitic (the element delivers exactly its own admittance);
            # what it buys is the gap capacitance dt/kappa = eps*dA/dl the bridged
            # cells keep in parallel, which is what a user comparing the recorded Z
            # against a nominal R/L/C needs, and which moves with the mesh.
            try:
                kappa = float(port.self_coupling(grid))
            except Exception:
                kappa = None
            if kappa:
                meta["kappa"] = kappa
                meta["c_cell"] = float(grid.dt) / kappa
            lumped_meta.append(meta)

        summary = {
            "ok": True,
            "dt": float(grid.dt),
            "steps": run.n_steps,
            "wall_time_s": wall_time,
            "Nx": int(grid.Nx), "Ny": int(grid.Ny), "Nz": int(grid.Nz),
            "backend": sim.backend,
            "sim_time_s": float(grid.time_step * grid.dt),
            "pml_faces": list(pml_faces),
            "pec_faces": list(pec_faces),
            "subpixel": bool(job.get("subpixel", False)),
            # Read off the grid, not the job: this is what the run's conductors
            # actually were. The job's request can go unhonoured (an incomplete or
            # absent array set falls back to staircase), and a stored result that
            # claims conformal when it staircased is worse than no field at all.
            "conformal_pec": bool(grid.is_conformal),
            # Likewise off the grid: whether this run stepped the lossy E update.
            "lossy": bool(grid.is_lossy),
        }
        summary.update(voxel_summary)
        # Per recorded region: <key>_final / <key>_max, so a run recording both the
        # whole grid and the interior reports each ("energy_*" is the whole grid).
        for region, mon in energy:
            if mon.values:
                summary[_ENERGY_KEY[region] + "_final"] = float(mon.values[-1])
                summary[_ENERGY_KEY[region] + "_max"] = float(max(mon.values))
        # Dissipation reports a third number the energy series has no analogue for:
        # the time integral of the power, i.e. the joules the lossy material
        # actually absorbed over the run. That is the quantity to compare against
        # U(0) - U(t), and it is the monitor's own trapezoid so the two agree.
        for region, mon in dissipation:
            if mon.values:
                key = _DISSIPATION_KEY[region]
                summary[key + "_final"] = float(mon.values[-1])
                summary[key + "_max"] = float(max(mon.values))
                summary[key + "_energy"] = float(mon.energy())
        if probe_meta:
            summary["probes"] = probe_meta
        if snapshot_meta:
            summary["snapshots"] = snapshot_meta
        if voltage_meta:
            summary["voltages"] = voltage_meta
        if current_meta:
            summary["currents"] = current_meta
        if lumped_meta:
            summary["lumped_ports"] = lumped_meta
        if port_meta:
            summary["ports"] = port_meta
        if mode_meta:
            summary["modes"] = mode_meta
        if not final:
            summary["partial"] = {
                "steps_done": int(steps_done),
                "steps_total": run.n_steps,
                "sim_time_s": float(grid.time_step * grid.dt),
            }
        return result_arrays, summary

    run.collect = _collect
    return run


# --------------------------------------------------------------------------- #
# Chained runs — several member jobs stepped in lock-step through a circuit
# --------------------------------------------------------------------------- #

CHAIN_VERSION = 1


def _load_chain(chaindir):
    """Read ``chain.json`` from *chaindir* and check its version."""
    with open(os.path.join(chaindir, "chain.json"), "r", encoding="utf-8") as handle:
        spec = json.load(handle)
    version = int(spec.get("chain_version", 0))
    if version != CHAIN_VERSION:
        raise ValueError(
            "chain.json has chain_version {}; this runner reads {}.".format(
                version, CHAIN_VERSION))
    return spec


def run_chain(chaindir):
    """Run the chained simulation described by ``<chaindir>/chain.json``.

    Every member is an ordinary full-wave job folder (``job.json`` +
    ``materials.npz``), prepared exactly as :func:`run_job` would, except that
    its ``drive: "chain"`` ports are built on the chain circuit's terminals.
    All members then step in lock-step on one shared ``dt`` (the smallest of
    theirs). Each member writes its own ``results.npz`` / ``summary.json`` into
    its folder, as a standalone run does; the chain folder gets the circuit's
    view: every interface's V(t)/I(t) and the recorded node voltages.

    Returns the chain-level summary.
    """
    import numpy as np

    spec = _load_chain(chaindir)
    _ensure_solver_importable()
    _emit_status("Loading solver (first run may compile, please wait)...")
    import wavesim_solver as ws

    netlist_path = os.path.join(chaindir, spec.get("netlist", "circuit.cir"))
    netlist = ws.parse_netlist_file(netlist_path)
    ports = spec.get("ports") or []
    if not ports:
        raise ValueError("chain.json wires no ports.")
    circuit = ws.build_chain_circuit(
        netlist, [(p["plus"], p["minus"]) for p in ports],
        backend=str(spec.get("circuit_backend", "auto")),
        record_nodes=spec.get("save_nodes") or ())
    index = {}
    for k, p in enumerate(ports):
        key = (str(p["member"]), str(p["interface"]))
        if key in index:
            raise ValueError("chain.json wires {}.{} twice.".format(*key))
        index[key] = k
    used = set()

    def terminals_of(member):
        def terminal(interface):
            key = (member, interface)
            if key not in index:
                raise ValueError(
                    "Member '{}' has a chain port '{}' that chain.json does not "
                    "wire.".format(member, interface))
            used.add(key)
            return circuit.terminal(index[key])
        return terminal

    members = spec.get("members") or []
    runs = []
    for n, m in enumerate(members, start=1):
        name = str(m["name"])
        _emit_status("Preparing member {}/{}: {}".format(n, len(members), name))
        run = prepare_run(os.path.join(chaindir, m["workdir"]),
                          chain_terminal=terminals_of(name))
        if isinstance(run, dict):
            raise ValueError("Member '{}' is not a full-wave run; only FDTD "
                             "simulations can be chained.".format(name))
        runs.append((name, run))
    unused = sorted(set(index) - used)
    if unused:
        raise ValueError("chain.json wires {}, which no member has as a chain "
                         "port.".format(", ".join("{}.{}".format(*k)
                                                  for k in unused)))

    chain = ws.Chain([run.sim for _name, run in runs], circuit)
    for _name, run in runs:
        run.sync_steps()
    if spec.get("max_time") is not None:
        n_steps = int(math.ceil(float(spec["max_time"]) / chain.dt - 1e-9))
    elif spec.get("steps") is not None:
        n_steps = int(spec["steps"])
    else:
        n_steps = max(run.n_steps for _name, run in runs)
    for _name, run in runs:
        run.n_steps = n_steps

    progress_every = max(1, n_steps // 100)
    _emit_progress(0, n_steps)
    partials = [(_PartialResults(run.workdir), run) for _name, run in runs]
    t0 = time.perf_counter()

    def callback(_chain, n):
        done = n + 1
        if done % progress_every == 0 or done == n_steps:
            _emit_progress(done, n_steps)
        if done < n_steps:
            for partial, run in partials:
                if partial.requested():
                    partial.write(done, lambda run=run: run.collect(
                        False, time.perf_counter() - t0, done))

    _emit_status("Running {} chained simulations on {} ({} time steps)...".format(
        len(runs), _backend_label(runs[0][1].sim.backend), n_steps))
    chain.run(n_steps, callback=callback)
    wall_time = time.perf_counter() - t0
    for partial, _run in partials:
        partial.discard()

    # The circuit's view: each interface's own record, keyed like a lumped
    # port's (and the saved nodes like voltage monitors), so the workbench's
    # results tree reads the chain folder as it reads a run folder.
    arrays = {}
    interfaces = []
    lumped_meta = []
    for k, (p, term, (_sim, port)) in enumerate(
            zip(ports, circuit.terminals, chain.ports)):
        times = np.asarray(port.times)
        arrays["lumped_{}v_times".format(k)] = times
        arrays["lumped_{}v_values".format(k)] = np.asarray(port.voltages)
        arrays["lumped_{}i_times".format(k)] = times
        arrays["lumped_{}i_values".format(k)] = np.asarray(port.currents)
        kind = "waveguide" if isinstance(port, ws.WaveguidePort) else "lumped"
        interfaces.append({
            "member": p["member"], "interface": p["interface"],
            "plus": p["plus"], "minus": p["minus"], "kind": kind,
            "resistance": _f(term.resistance),
        })
        lumped_meta.append({
            "name": "{}.{}".format(p["member"], p["interface"]),
            "drive": "chain", "interface": p["interface"], "chained": True,
            "member": p["member"], "kind": kind,
        })
    nodes = []
    for k, (name, values) in enumerate(sorted(chain.node_values.items())):
        arrays["voltage_{}_times".format(k)] = np.asarray(chain.node_times)
        arrays["voltage_{}_values".format(k)] = np.asarray(values)
        nodes.append({"name": "V({})".format(name), "node": name})

    member_meta = []
    for (name, run), dt_requested in zip(runs, chain.dt_requested):
        run.chain_summary = {"chain_dir": os.path.abspath(chaindir),
                             "member": name, "dt_requested": dt_requested}
        summary = finish_run(run, wall_time)
        member_meta.append({
            "name": name, "workdir": os.path.relpath(run.workdir, chaindir),
            "dt_requested": dt_requested,
            "Nx": summary["Nx"], "Ny": summary["Ny"], "Nz": summary["Nz"],
        })
    chain.close()

    summary = {
        "ok": True, "chain": True, "chain_version": CHAIN_VERSION,
        "dt": float(chain.dt), "steps": n_steps,
        "sim_time_s": float(chain.time_step * chain.dt),
        "wall_time_s": wall_time,
        "circuit_backend": circuit.backend,
        "members": member_meta, "interfaces": interfaces,
        "lumped_ports": lumped_meta, "voltages": nodes,
    }
    np.savez(os.path.join(chaindir, "results.npz"), **arrays)
    with open(os.path.join(chaindir, "summary.json"), "w",
              encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #

def main(argv):
    chain = len(argv) >= 3 and argv[1] == "--chain"
    if len(argv) < 2 or (argv[1] == "--chain" and not chain):
        sys.stderr.write("usage: runner.py <workdir>\n"
                         "       runner.py --chain <chaindir>\n")
        return 2

    workdir = argv[2] if chain else argv[1]
    try:
        summary = run_chain(workdir) if chain else run_job(workdir)
    except Exception as exc:  # report the failure into the workdir, then exit non-zero
        import traceback
        message = "{}: {}".format(type(exc).__name__, exc)
        sys.stderr.write(message + "\n")
        traceback.print_exc()
        try:
            with open(os.path.join(workdir, "summary.json"), "w",
                      encoding="utf-8") as handle:
                json.dump({"ok": False, "error": message}, handle, indent=2)
        except Exception:
            pass
        return 1

    sys.stdout.write(
        "DONE steps={steps} dt={dt:.3e}s wall={wall_time_s:.2f}s\n".format(**summary)
    )
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
