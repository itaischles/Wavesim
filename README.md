# Wavesim

Wavesim is an electromagnetic simulator in three parts: a Python solver
(`kernel/`), a FreeCAD workbench (the repository root) and an AI agent (`agent/`). See
[CONTRIBUTING.md](CONTRIBUTING.md) for how they fit together.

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
[scripting API](workbench/docs/API_INVENTORY.md), or with the
[Wavesim AI Agent](agent/README.md) through an
optional local [Agent bridge](workbench/docs/AGENT_BRIDGE.md). Saved results can be exported
to CSV, PNG, GIF and Touchstone files.

## Installation

1. Clone this repository into FreeCAD's `Mod` folder as `wavesim` (an existing
   `wavesim-workbench` checkout keeps working). In PowerShell:

   ```
   git clone https://github.com/itaischles/Wavesim "$env:APPDATA\FreeCAD\v1-1\Mod\wavesim"
   ```

   A downloaded ZIP works too; rename the folder after unpacking it. Do not
   install two copies in `Mod` at once.
2. Create a Python environment (3.10 or newer) with `numpy`, `scipy` and `numba`
   for the solver. The solver itself is bundled under `kernel/` and is used
   automatically unless another Wavesim repository is set in **Settings** or
   `WAVESIM_PATH`.
3. Restart FreeCAD, select the Wavesim workbench, and set the solver Python under
   **Settings**.

Chapter 2 of the manual gives the details.

## About

The workbench runs inside **FreeCAD 1.1**; the separate Wavesim solver runs in its
own Python environment with `numpy`, `scipy` and `numba`. On Windows, the solver
can run in its own console while FreeCAD remains usable, with partial results
available during time-domain runs.

The [user manual](workbench/manual/wavesim-manual-v0.3.pdf) explains installation, numerical
methods and worked examples, and covers the scripting API, the Agent bridge and the
results exporter in an appendix. See the [changelog](CHANGELOG.md) for what changed
between versions.

Workbench checks live in `workbench/tools`; existing `tools/check_*.py` commands
remain available as compatibility launchers. See [CONTRIBUTING.md](CONTRIBUTING.md)
for how the kernel, workbench and agent fit together and how to test each one.
