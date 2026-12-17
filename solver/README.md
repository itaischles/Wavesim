# Wavesim

A compact, validated **FDTD electromagnetic solver** in Python + NumPy, with an
optional multithreaded **Numba** backend (substantially faster at 3D sizes, same
results).

Wavesim integrates Maxwell's equations on a Yee grid with a functional design:
one `FDTDGrid` state object and a set of pure functions that advance it. The full
3D arrays can run as a thin 2D slice (`Nz = 1`) or as a true 3D domain (`Nz > 1`)
on the same code, with uniform or graded spacing. Boundaries are **CPML**
(convolutional perfect matched layer), **PEC** (perfect electric conductor) and
waveguide ports. The same grid and geometry also feed 3D **electrostatic** and
**magnetostatic** solvers for capacitance and inductance extraction.

The import package is named `wavesim_solver`.

---

## Features

- **Functional core** — `FDTDGrid` dataclass + pure update functions; you write
  the time loop, there is no hidden framework. An optional `Simulation` class
  runs the canonical loop for you (same physics, bit-identical results); `run`
  takes a per-step callback and an optional progress line.
- **Full 3D Yee curl** operators, vectorised with NumPy slicing (no cell loops).
- **Optional Numba backend** — JIT, multithreaded drop-in kernels for the hot
  update functions (`Simulation(backend='numba')`), **substantially faster** than
  NumPy at 3D sizes and **bit-identical** to it. NumPy stays the default and the
  reference; Numba is opt-in.
- **Uniform and rectilinear grids** — `create_grid` for constant spacing,
  `create_grid_rectilinear` for per-axis node coordinates (graded meshes).
- **Materials** — per-axis ε, µ and σ, set with `set_dielectric` (whole domain),
  `set_box`, `set_cylinder` and `set_coax`, or as arrays with
  `set_material_arrays`.
- **Subpixel smoothing** (Kottke) of lossless dielectric interfaces:
  `subpixel=True` on boxes and cylinders, or any ε function or shape through
  `smooth_from_function` / `smooth_shape_region` (`reduce_fine_eps` for
  pre-sampled arrays).
- **Lossy dielectrics** — conductivity σ through a two-coefficient E update.
  Metals belong in the PEC mask.
- **CPML boundaries** (Roden–Gedney) selectable **per face**, so PEC walls and
  symmetry planes are easy to combine with absorbing ends, with a material-aware
  σ profile for dielectrics that run into the absorber.
- **PEC** domain faces and interior conductors, staircased or **conformal**
  (Dey–Mittra cut cells, from open fractions given to `set_material_arrays`).
- **Conformal stability check** — `Simulation` probes cut-cell grids for the
  small-cut instability and by default shortens the time step when needed
  (raising the area threshold only as a last resort, since clamping costs
  accuracy).
- **Named PEC parts** — pass `name=` when placing a conductor, then list parts,
  check for shorts, and address them by name in the electrostatic solver.
- **Waveforms** — `GaussianPulse`, `Sinusoid` (CW with a smooth turn-on), or any
  callable `f(t)`.
- **Sources** — `PointSource`, `ArraySource`, `PlaneSource` (given transverse
  profiles) and `GaussianBeam` (one-way, from a domain face), or subclass
  `Source`. Uniform plane waves and `VolumeSource` are not implemented yet.
- **Lumped R/L/C elements** — `LineSource` places a Thevenin/Norton source,
  ideal voltage/current source, or passive load on a line between two points,
  and self-records its port V(t)/I(t) for impedance or your own
  S-parameter analysis. The load is any of `resistance=` / `inductance=` /
  `capacitance=`, or several in `topology='series'`/`'parallel'` — reactances
  via a trapezoidal companion model, so the scheme stays semi-implicit and
  stable for any component values. Pass a `circuit=` only when the
  termination is genuinely a circuit.
- **SPICE co-simulation** — a full ngspice circuit (authored in LTspice or any
  tool), solved in lockstep with the FDTD loop, on a line
  (`LineSource(circuit=SpiceCircuit(...))`) or on a `WaveguidePort`'s face (`WaveguidePort(circuit=SpiceCircuit(...))`). See
  [SPICE co-simulation](#spice-co-simulation-ngspice).
- **Chained simulations** — several simulations stepped in lock-step on one
  time step, their lumped and waveguide ports joined by a circuit of wires,
  R, L and C written as a SPICE netlist. See
  [Chained simulations](#chained-simulations).
- **2D TEM mode solver** — finds the PEC conductor cross-sections on a grid plane
  and solves each supported TEM mode (ε-weighted electrostatic BVP), reporting
  per-unit-length C, L, Z₀, phase velocity and ε_eff. It solves on the run's own
  grid, including conformal cut cells, with a grounded or Neumann outer boundary.
  A solved mode is what a `WaveguidePort` absorbs and launches.
- **`WaveguidePort`** — an impedance sheet on a domain face that absorbs a TEM mode,
  exact at DC, and can also launch it. Register with `Simulation.add_boundary`;
  use one port per mode. It records V(t)/I(t), and its `reference_impedance` turns
  them into incident and outgoing wave amplitudes for S-parameters. A `circuit=`
  (e.g. a SPICE netlist) can set its launch instead of a waveform.
- **3D electrostatic solver** — `Electrostatics(grid)` takes driven, grounded and
  floating conductors and returns potential, field, energy and charge, including
  on conformal cut cells. Box faces are fixed potentials or Neumann planes;
  there is no open boundary or space charge. `capacitance_matrix` gives Maxwell
  and two-terminal capacitances.
- **3D magnetostatic solver** — `Magnetostatics(grid)` solves for the static
  magnetic field on the same grid and geometry as the FDTD, including conformal
  cut cells. Sources are closed filament loops (`add_loop`) and current ports
  (`add_port`). PEC expels flux; finite-σ conductors carry port current by a DC
  flow solve, which adds internal inductance.
  `inductance_matrix` extracts self and mutual inductances between named
  sources, and solutions report energy, flux linkage and port DC resistance. A
  filament's self-inductance depends on the mesh, so use a port to measure it.
  Uses a multithreaded conjugate-gradient kernel when Numba is installed. The box
  faces are flux walls or symmetry planes; there is no open boundary.
- **Diagnostics** — point field, `|E|`/`|H|` magnitude, 2D snapshots (XY/XZ/YZ
  slice planes), 2D **Poynting** power-flow slices (`S = E × H` as a vector, same
  slice geometry), line-integral voltage (∫E·dl) and current (∮H·dl) monitors,
  total energy (whole grid, or interior without the PML) and ohmic dissipation in
  lossy dielectrics. Snapshots are collocated off the staggered Yee points onto
  cell centres and H is averaged onto the E timebase, so every component of a
  frame shares one coordinate grid and one instant — exactly what a Poynting
  vector needs (frames are one cell shorter than the grid per in-plane axis — see
  `SnapshotMonitor`). `ObliqueSnapshotMonitor` / `ObliquePoyntingMonitor` take
  the same slices on a **tilted** plane (centre point + normal, optional "up"):
  each component is trilinearly interpolated from its own Yee samples onto a
  square lattice covering the plane's cut through the domain (NaN outside), so a
  linear field is exact (see `wavesim_solver.plane`).
- **Spectra and network quantities** — `spectrum`, `impedance`, `admittance`,
  `transfer_function` and `usable_band`, with E/H half-step stagger correction,
  optional Hann, Hamming, Tukey or exponential windows, and a warning when a
  signal has not decayed.
- **Visualisation** — grid/material/PML plots, field snapshots, animations,
  Poynting power-flow arrows over a flux-magnitude map, voltage/current time
  series, spectra, Bode and R/X plots, TEM-mode profiles, electrostatic slices,
  and full-3D helpers (orthogonal XY/XZ/YZ slice triptych + multi-plane
  animation).
- **Validated** — each subsystem is checked against analytic results.

---

## Quickstart

The only hard dependencies are `numpy`, `scipy`, `matplotlib`, and `pillow`
(`numba` is optional, for the faster backend). Use conda **or** a plain-Python
`venv` + `pip` — either works. See the [setup guide](../docs/solver/HOW_TO_SET_UP.md)
for details.

```bash
# Option A — conda
conda create -n wavesim python=3.11 -y
conda activate wavesim
conda install -n wavesim numpy scipy matplotlib pillow -y   # scipy: TEM mode + static solvers
pip install numba          # optional — only for the faster backend='numba'
```

```bash
# Option B — plain Python 3.10+ with a venv (no conda)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy scipy matplotlib pillow
pip install numba          # optional — only for the faster backend='numba'
```

```bash
# then, either way, get the code (the solver is the solver/ folder)
git clone https://github.com/itaischles/Wavesim.git Wavesim
cd Wavesim/solver
```

A minimal free-space pulse:

```python
import wavesim_solver as ws

grid = ws.create_grid(Nx=200, Ny=200, Nz=1, dx=0.5e-3)   # dt set automatically
grid = ws.set_vacuum(grid)
cpml = ws.init_cpml(grid, d_pml=10)                       # absorb on all 4 faces
src  = ws.GaussianPulse.for_fmax(10e9)                    # callable waveform src(t)
snap = ws.SnapshotMonitor(component='Ez', position=0.0, every_N_steps=20)

for n in range(2000):
    t = n * grid.dt
    grid = ws.update_H(grid);  grid, cpml = ws.update_H_pml(grid, cpml)
    grid = ws.update_E(grid);  grid, cpml = ws.update_E_pml(grid, cpml)
    grid = ws.apply_pec_mask(grid)
    grid.Ez[100, 100, 0] += src(t)                        # soft injection
    ws.record_snapshot(snap, grid)
    grid.time_step += 1
```

Prefer to skip the loop? The same run via the Simulation orchestration layer:

```python
import wavesim_solver as ws

sim  = ws.Simulation(grid, cpml=cpml)                     # backend='numba' is faster in 3D
sim.add_source(ws.PointSource('Ez', 50e-3, 50e-3, 0.0, ws.GaussianPulse.for_fmax(10e9)))
snap = sim.add_monitor(ws.SnapshotMonitor('Ez', position=0.0, every_N_steps=20))
sim.run(2000)                                             # bit-identical to the loop
```

For large 3D runs, pass `backend='numba'` to `Simulation` (requires `pip install
numba`) — multithreaded JIT kernels that are bit-identical to the NumPy default.
The stencil is memory-bandwidth-bound, so a handful of threads is usually enough
(`numba.set_num_threads(n)`).

Every module carries a thorough docstring covering the public API, the canonical
loop, and the conventions worth committing to memory — start with
`wavesim_solver/__init__.py`, `wavesim_solver/simulation.py`, and `wavesim_solver/mode_solver.py`.

---

## Static solvers

```python
import numpy as np
import wavesim_solver as ws

# Capacitance between two named plates
grid = ws.set_vacuum(ws.create_grid(Nx=40, Ny=40, Nz=40, dx=0.5e-3))
grid = ws.set_box(grid, 5e-3, 15e-3, 5e-3, 15e-3, 8e-3, 9e-3,
                  eps_r=1.0, pec=True, name='top')
grid = ws.set_box(grid, 5e-3, 15e-3, 5e-3, 15e-3, 11e-3, 12e-3,
                  eps_r=1.0, pec=True, name='bottom')
C = ws.capacitance_matrix(grid)
C.between('top', 'bottom')            # farads

# Mutual inductance between two loops
grid = ws.set_vacuum(ws.create_grid(Nx=40, Ny=40, Nz=40, dx=0.5e-3))
t = np.linspace(0, 2*np.pi, 64, endpoint=False)

def ring(z):
    return np.column_stack([10e-3 + 4e-3*np.cos(t),
                            10e-3 + 4e-3*np.sin(t), np.full_like(t, z)])

ms = ws.Magnetostatics(grid)
ms.add_loop('primary', ring(8.2e-3), current=1.0)
ms.add_loop('secondary', ring(12.2e-3), current=0.0)
L = ws.inductance_matrix(ms)
L.between('primary', 'secondary')     # henries
```

Both use a closed box. For an isolated structure, move the walls out until the
answer stops changing.

---

## SPICE co-simulation (ngspice)

An arbitrary ngspice circuit can drive a port, solved in lockstep with the
time loop (`SpiceCircuit`, built on `spice.SpiceCoupler`). Each step the port
hands the circuit its Thevenin equivalent and takes back the current the
circuit pushes into it:

- **On a line**, `LineSource(circuit=SpiceCircuit(...))` makes the netlist the
  line's circuit law: the Thevenin pair is the time-centred port voltage `v_mid` behind the discrete
  self-coupling `κ/2`. A resistor netlist injects exactly what
  `LineSource(resistance=R)` does (`tests/test_circuit_drive.py`).
- **On a face**, `WaveguidePort(mode, circuit=SpiceCircuit(...))`: the sheet
  launches `a = b + Z_ref·I` (`b` the arriving wave), so the face stays an
  exact, PML-free port. The circuit is solved in the same step as the sheet,
  which keeps a near-short stable on any mesh; its Thevenin resistance is the
  port's `circuit_resistance`, a term of that solve rather than `Z_ref`. A
  generator matched to `Z_ref` in the netlist launches half its EMF; a resistor
  reflects its own Γ.

Nonlinear terminations (diodes, transistors) run through the same path.

### Install ngspice + PySpice

Runtime is **ngspice** driven through **PySpice**. Author the netlist anywhere
(e.g. LTspice) — it is only the interchange format; LTspice itself cannot
lockstep. On Windows, under the solver Python:

```powershell
<solver-python> -m pip install PySpice
<solver-python> tools\install_ngspice.py --set-settings
```

The script downloads the official ngspice release from SourceForge (checked
against its published MD5) into `%LOCALAPPDATA%\ngspice\<version>`, outside the
repository. Besides the "ngspice as a DLL" package it adds the runtime DLLs that
package leaves out (libsndfile and libsamplerate, from the full Windows build),
points `spinit` at the install's own code models, and with `--set-settings`
writes the DLL path into Wavesim's settings. Pass that path as `library_path=`
when scripting, or set `NGSPICE_LIBRARY_PATH`. On Linux/macOS install the shared
library from the package manager (`libngspice0`, `brew install libngspice`).
The solver tests that run a real netlist (`tests/test_circuit_drive.py`) find
the library the same way and skip without it.

### Netlist authoring contract

- **Name two port nodes** where the FDTD structure connects (e.g. `port1p`,
  `port1n`); pass them as `nodes=(plus, minus)`. `plus` is the FDTD `+` terminal
  (`p0`). wavesim splices the Thevenin companion across them — you place *no*
  port component yourself.
- **Provide a ground.** SPICE needs a DC path to node `0`; the simplest port ties
  the minus terminal to ground (`nodes=("port1p", "0")`).
- **Standard primitives only.** R/L/C, independent + controlled sources,
  diodes/BJT/MOSFET with explicit `.model`/`.subckt` cards are portable to
  ngspice; avoid LTspice-only library parts and behavioural `A`-devices.
- **No analysis cards.** wavesim owns the transient — any `.tran`/`.ac`/`.op`/
  `.probe`/`.end` in your file is stripped; `.model`/`.subckt`/`.include`/`.param`
  are kept.

### Example

```python
import wavesim_solver as ws

grid = ws.set_vacuum(ws.create_grid(Nx=140, Ny=80, Nz=1, dx=0.5e-3))
cpml = ws.init_cpml(grid, d_pml=10)
sim  = ws.Simulation(grid, cpml=cpml)

# launch a pulse down a parallel-plate line …
sim.add_source(ws.LineSource(p0=(15e-3, 15e-3, 0.0), p1=(15e-3, 25e-3, 0.0),
                             voltage=ws.GaussianPulse.for_fmax(20e9), resistance=50.0))

# … terminated by a SPICE circuit (driver.net names nodes port1p / 0).
port = ws.LineSource(p0=(50e-3, 15e-3, 0.0), p1=(50e-3, 25e-3, 0.0),
                     circuit=ws.SpiceCircuit(
                         netlist="driver.net", nodes=("port1p", "0"),
                         library_path=r"C:\ngspice\Spice64_dll\dll-vs\ngspice.dll"))
sim.add_source(port)
sim.run(2000)
port.close()    # release ngspice

# port.times / port.voltages / port.currents are the co-simulated port record.
```

To drive a **waveguide port** instead, hand the circuit to a `WaveguidePort` on the
face (put a matched generator, EMF behind `Z₀`, in the netlist to launch half its
EMF forward):

```python
mode = ws.solve_tem_modes(grid, normal='z', position=0.0, compute_params=True)[0]
port = ws.WaveguidePort(mode, face='z0', circuit=ws.SpiceCircuit(
    netlist="driver.net", nodes=("port1p", "0"),
    library_path=r"C:\ngspice\Spice64_dll\dll-vs\ngspice.dll"))
sim.add_boundary(port)
# ... run, then port.close() to release ngspice
```

---

## Chained simulations

`Chain` steps several `Simulation`s in lock-step, their ports joined by one
circuit. Each joined port — a `LineSource` or a `WaveguidePort` — takes one of
the circuit's terminals as its `circuit=`; the chain gives all members the
smallest of their time steps and solves the circuit each step, between the
members' H and E updates, so no interface adds a delay.

The circuit is a SPICE netlist (`parse_netlist` / `parse_netlist_file`) of
wires (shared node names), R, L and C, solved by the built-in `LinearNetwork`
(modified nodal analysis, trapezoidal L and C). `build_chain_circuit` picks a
backend from `CHAIN_BACKENDS`; a netlist with sources or nonlinear parts is
reported line by line as unsupported.

```python
import wavesim_solver as ws

net = ws.parse_netlist("* two ports joined through 25 ohm\nR1 a b 25\n")
circuit = ws.build_chain_circuit(net, ports=[("a", "0"), ("b", "0")],
                                 record_nodes=["a", "b"])
pa = ws.LineSource(p0=..., p1=..., circuit=circuit.terminal(0))
pb = ws.WaveguidePort(mode_b, face="z0", circuit=circuit.terminal(1))
chain = ws.Chain([ws.Simulation(grid_a, cpml=cpml_a, sources=[pa]),
                  ws.Simulation(grid_b, cpml=cpml_b, boundaries=[pb])], circuit)
chain.run(4000)
# pa / pb keep their usual V/I records; chain.node_times / chain.node_values
# hold the recorded nodes. chain.dt is the shared step.
```

One member may not hold a lumped and a waveguide port of the same connected
group (they would wait for each other within its step); `Chain` refuses it. The
workbench writes chains as `chain.json` + `circuit.cir` folders, run with
`python runner.py --chain <folder>`.

---

## Solver layout

```
solver/
├── README.md
├── wavesim_solver/       # solver package
│   ├── grid.py           # FDTDGrid dataclass, uniform + rectilinear construction
│   ├── materials.py      # vacuum / dielectric / box / cylinder / coax / raw arrays
│   ├── subpixel.py       # subpixel smoothing of dielectric interfaces
│   ├── loss.py           # coefficients for lossy dielectrics
│   ├── update.py         # E and H field updates (3D curl) — NumPy reference
│   ├── pml.py            # CPML init + corrections (per-face, material-aware)
│   ├── pec.py            # PEC faces, interior mask, conformal geometry
│   ├── parts.py          # named PEC parts
│   ├── stability.py      # conformal stability probes
│   ├── backend_numba.py  # optional Numba drop-in for update.py + pml.py
│   ├── sources.py        # waveforms, sources and ports
│   ├── lumped.py         # R/L/C companion models
│   ├── circuit.py        # external circuits: SpiceCircuit, chain circuits (LinearNetwork)
│   ├── netlist.py        # SPICE-subset netlist parser (R/L/C, .include)
│   ├── chain.py          # Chain — several simulations in lock-step through a circuit
│   ├── spice.py          # ngspice co-simulation coupler (PySpice)
│   ├── mode_solver.py    # 2D TEM mode solver (modes for WaveguidePort)
│   ├── electrostatics.py # 3D electrostatic solver + capacitance matrix
│   ├── magnetostatics.py # 3D magnetostatic solver + inductance matrix
│   ├── _cg_numba.py      # multithreaded Numba CG kernel
│   ├── monitors.py       # fields, snapshots, Poynting, energy, dissipation, V, I
│   ├── spectrum.py       # spectra, Z(f), Y(f), transfer functions
│   ├── simulation.py     # Simulation class — runs the canonical loop (numpy | numba)
│   ├── viz.py            # all plotting and animation (2D + full-3D helpers)
│   └── constants.py      # C0, EPS0, MU0, ETA0
├── runner.py             # runs a workbench job (job.json -> results.npz)
├── console_runner.py     # runs runner.py in its own console window
├── exporter.py           # exports a finished run to CSV/PNG/GIF/Touchstone
└── tests/                # pytest suite
```

---

## Documentation

- **[Setup guide](../docs/solver/HOW_TO_SET_UP.md)** — environment setup (conda
  + VS Code) and how to run a simulation.
- **Module docstrings** — each `wavesim_solver/*.py` module documents its own public API
  with worked examples; `__init__.py` lists everything re-exported under `ws.`.

---