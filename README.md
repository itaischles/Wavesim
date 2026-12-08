# Wavesim

Wavesim simulates electromagnetic fields in FreeCAD models. It has three parts,
all in this repository:

- a **FreeCAD workbench**, the `wavesim_workbench` package, that turns CAD
  solids into simulations and shows the results in FreeCAD;
- a Python **solver**, the `wavesim_solver` package in
  [`solver/`](solver/README.md), which also works on its own without FreeCAD;
- an optional **AI agent** ([`agent/`](agent/README.md)) that builds, runs and
  reports simulations in your FreeCAD window from VS Code.

## Features

Three solvers use the same geometry, materials and mesh:

- **Full wave (FDTD)** solves Maxwell's equations in the time domain, providing
  field animations, probe records, energy measurements and port impedances.
- **Electrostatic** solves for conductors held at fixed potentials or charges,
  providing potential and field distributions, conductor charges, capacitance
  matrices and field measurements along curves.
- **Magnetostatic** solves for DC currents set around curves or driven through
  conductors, providing magnetic field and current distributions, circuit
  resistances and inductance matrices.

In the workbench you assign materials (permittivity, permeability,
conductivity or PEC) to bodies, set up a graded mesh that follows the geometry
(with per-body refinement), and add:

- **sources and ports**: point sources, Gaussian beams, waveguide (TEM) ports
  and lumped R/L/C ports; either port can instead be driven by an ngspice
  circuit (SPICE co-simulation);
- **static drives**: conductor potentials (electrostatic), and currents around
  curves or through conductors (magnetostatic);
- **monitors**: field probes, field snapshots, energy, dissipation, voltage and
  current monitors, and fields along curves.

A Port Matrix run extracts Z and Y matrices over several ports, exported as
Touchstone S-parameters. A cross-section view cuts the model and shows the mesh
on the cut. On Windows the solver runs in its own console window while FreeCAD
stays usable, and a time-domain run's partial results can be loaded while it
runs. Results appear in the FreeCAD document tree as plots and tables, and can
be exported to CSV, PNG, GIF, MP4 and Touchstone files.

Models can be built interactively, through a parametric
[scripting API](docs/workbench/API_INVENTORY.md), or by the
[AI agent](agent/README.md) through the local
[Agent bridge](docs/workbench/AGENT_BRIDGE.md).

## Accuracy

Wavesim's three solvers are mature. On a set of electrostatic, magnetostatic
and full-wave problems compared with the industry-standard CST Studio Suite
2026, Wavesim's capacitances, inductances, resonant frequencies and
S-parameters typically agree with CST to a few tenths of a percent. On the
same mesh Wavesim is as accurate as CST's own Cartesian solver, and in most
cases more accurate, and it solves each problem in seconds where CST takes
minutes. The
[comparison report](docs/solver/cst_benchmark/CST_COMPARISON.md) has the
details.

## Requirements

- **FreeCAD 1.1**. Wavesim is developed and tested on Windows.
- A separate **Python 3.10 or newer** for the solver, with `numpy`, `scipy`,
  `numba`, `matplotlib` and `pillow`. FreeCAD's own Python lacks these, so the
  workbench runs the solver in this second Python as a separate process.
- Optional: `PySpice` and the ngspice shared library for a SPICE drive
  (`tools\install_ngspice.py` installs the library on Windows); `ffmpeg` on
  `PATH` for MP4 animations.

## Installation

1. Clone this repository into FreeCAD's `Mod` folder. In PowerShell:

   ```
   git clone https://github.com/itaischles/Wavesim "$env:APPDATA\FreeCAD\v1-1\Mod\wavesim"
   ```

   A downloaded ZIP works too. Keep only one copy of Wavesim in `Mod`.
2. Create the solver environment, for example with conda:

   ```
   conda create -n wavesim python=3.11 -y
   conda install -n wavesim numpy scipy matplotlib pillow -y
   conda run -n wavesim pip install numba
   ```

   A venv with `pip install numpy scipy numba matplotlib pillow` works equally.
   The solver itself is bundled in `solver/` and needs no installation.
3. Restart FreeCAD and select the **Wavesim** workbench. Under **Settings**, set
   *Solver Python interpreter* to the environment's `python.exe`. Wavesim
   always runs the bundled solver in `solver/`.
4. To check the installation, save a new document, press **New Simulation** and
   then **Run Simulation**. With no materials assigned, Wavesim runs a small
   demo box and reports `run complete` in the Report view.

## The AI agent

The agent runs in VS Code (GitHub Copilot agent mode) or Claude Code and works
only through a curated set of tools: it never runs code or writes arbitrary
files. It needs its own Python environment and the Agent bridge switched on in
FreeCAD. Open the `agent` folder as the VS Code workspace and follow the
[agent README](agent/README.md).

## Using the solver without FreeCAD

The `wavesim_solver` package in `solver/` is a standalone Python library with
its own examples and tests; see the [solver README](solver/README.md) and its
[setup guide](docs/solver/HOW_TO_SET_UP.md).

## Documentation

All documentation lives in [`docs/`](docs/README.md), one folder per
component.

- The [user manual](docs/manual/README.md) explains the
  numerical methods and gives worked examples
  ([example documents](docs/manual/examples/)). It also covers the
  scripting API, the Agent bridge and the results exporter in an appendix.
- [Scripting API](docs/workbench/API_INVENTORY.md) and
  [Agent bridge](docs/workbench/AGENT_BRIDGE.md) references.
- [Solver setup](docs/solver/HOW_TO_SET_UP.md) and
  [agent guides](docs/agent/USING_THE_AGENT.md).
- [Changelog](CHANGELOG.md).
- [Contributing](CONTRIBUTING.md): how the components fit together, their
  interfaces, and how to test each one.

## Repository layout

| Path | Contents |
|---|---|
| `Init.py`, `InitGui.py` | FreeCAD startup files (FreeCAD needs them at the root) |
| `wavesim_workbench/` | the FreeCAD workbench package, including its settings |
| `Resources/` | workbench icons |
| `solver/` | the solver: the `wavesim_solver` package, the `runner.py`, `console_runner.py` and `exporter.py` scripts the workbench and agent launch, and the solver tests |
| `agent/` | the AI agent: MCP server, skills and tests |
| `docs/` | all documentation: workbench, solver and agent references and the user manual |
| `tests/` | workbench tests |
| `tools/` | workbench check scripts |
