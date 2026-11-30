# Wavesim FreeCAD Workbench

The Wavesim workbench turns FreeCAD solids into electromagnetic simulations.
Assign materials, configure the mesh, place sources, ports and monitors, and run
the simulation. Results appear in the FreeCAD document tree as plots and tables.

Three solvers use the same geometry, materials and mesh:

- **Full wave (FDTD)** solves Maxwell's equations in the time domain, providing
  field animations, probe records, energy measurements and port impedances.
- **Electrostatic** solves for conductors held at fixed potentials or charges,
  providing potential and field distributions, conductor charges, capacitance
  matrices and field measurements along curves.
- **Magnetostatic** solves for DC currents set around curves or driven through
  conductors, providing magnetic field and current distributions, circuit
  resistances and inductance matrices.

Models can be built interactively, through a parametric
[scripting API](docs/API_INVENTORY.md), or with the
[Wavesim AI Agent](https://github.com/itaischles/Wavesim-AI-Agent) through an
optional local [Agent bridge](docs/AGENT_BRIDGE.md). Saved results can be exported
to CSV, PNG, GIF and Touchstone files.

## Installation

1. Clone this repository into FreeCAD's `Mod` folder. The folder must be named
   `wavesim-workbench`. In PowerShell:

   ```
   git clone https://github.com/itaischles/Wavesim-FreeCAD-Workbench "$env:APPDATA\FreeCAD\v1-1\Mod\wavesim-workbench"
   ```

   A downloaded ZIP works too; rename the folder after unpacking it.
2. Clone the [Wavesim](https://github.com/itaischles/Wavesim) solver anywhere and
   create a Python environment (3.10 or newer) with `numpy`, `scipy` and `numba`.
   The magnetostatic solver needs commit `741ac80` (27 November 2026) or later.
3. Restart FreeCAD, select the Wavesim workbench, and set the solver Python and the
   Wavesim repository under **Settings**.

Chapter 2 of the manual gives the details.

## About

The workbench runs inside **FreeCAD 1.1**; the separate Wavesim solver runs in its
own Python environment with `numpy`, `scipy` and `numba`. On Windows, the solver
can run in its own console while FreeCAD remains usable, with partial results
available during time-domain runs.

The [user manual](manual/wavesim-manual-v0.3.pdf) explains installation, numerical
methods and worked examples, and covers the scripting API, the Agent bridge and the
results exporter in an appendix. See the [changelog](CHANGELOG.md) for what changed
between versions.
