[Contents](README.md) · Previous: [1 Introduction](01-introduction.md) · Next: [3 Concepts and the document tree](03-concepts.md)

# 2 Installation and setup

## 2.1 Requirements

- FreeCAD 1.1.
- The Wavesim solver repository: the folder that contains the `wavesim`
  package folder.
- A separate Python 3.10 or newer with `numpy`, `scipy` and `numba`. SPICE
  co-simulation additionally requires `PySpice` and the ngspice shared library,
  and the results exporter `matplotlib` ([Section C.3](c-scripting-and-agent-bridge.md#c3-the-results-exporter)).

A second Python is required because FreeCAD's bundled interpreter lacks the
solver's numerical stack, while the solver's interpreter cannot open a FreeCAD
document. The workbench is therefore given the path of the solver's interpreter
([Section 2.3](#23-the-settings-dialog)). The two processes share no memory and no imports: the workbench
writes the job to a folder and launches the solver as a separate process, which
writes its results back to the same folder ([Figure 2.1](#figure-2-1); [Chapter 12](12-workbench-and-solver.md)).

<a id="figure-2-1"></a>

```mermaid
flowchart LR
    W["<b>FreeCAD + workbench</b><br/><i>the front end</i><br/><br/>· geometry and settings<br/>· no physics"]
    S["<b>Wavesim solver</b><br/><i>the back end</i><br/><br/>· all the physics<br/>· no FreeCAD, no CAD"]
    W -- "job.json<br/>materials.npz" --> S
    S -- "results.npz<br/>summary.json" --> W
    style W fill:#f3f4f6,stroke:#2f6fb0,color:#1c1f23
    style S fill:#f3f4f6,stroke:#c9741a,color:#1c1f23
```

<p align="center"><em>Figure 2.1: Two Pythons. The workbench runs inside FreeCAD's Python; the solver runs in its own. They are two separate programs that share files on disk and nothing else.</em></p>

## 2.2 Installation

**Workbench.** Copy the workbench folder into FreeCAD's `Mod` folder. On
Windows this is `%APPDATA%\FreeCAD\v1-1\Mod\`, and elsewhere the `Mod`
subfolder of the path returned by `FreeCAD.getUserAppDataDir()` in FreeCAD's
Python console. **The folder must be named `wavesim-workbench`**, since the
workbench locates its icons and solver launcher by that name. Restart FreeCAD.

**Solver environment.** Create a Python environment with the three packages,
for example with conda:

```
conda create -n wavesim python=3.11 -y
conda install -n wavesim numpy scipy -y
conda run -n wavesim pip install numba
```

A `venv` with `pip` is equally suitable. The Wavesim repository may be placed
anywhere on disk. It need not be installed into the environment, as the
workbench adds it to the solver's search path at each run.

**SPICE co-simulation (optional).** Install `PySpice` into the same environment
and obtain the ngspice *shared library* (`ngspice.dll` on Windows), not the
console program. It is required only for the features in [Appendix A](a-advanced-features.md).

## 2.3 The Settings dialog

The dialog opens from the <kbd>Settings…</kbd> button, the last on the Wavesim
toolbar, or from the Wavesim menu ([Figure 2.2](#figure-2-2)). Its nine rows are:

- **Solver Python interpreter:** the `python.exe` of the solver environment.
- **Wavesim repository:** the folder that *contains* the `wavesim` package
  folder, not the package folder itself.
- **Results output folder:** the runs of each document are written to a
  subfolder named after the document; by default beside FreeCAD's user data.
  [Chapter 12](12-workbench-and-solver.md) lists its contents.
- **ngspice.dll:** required only for SPICE ports.
- **Solver backend:** leave on Automatic. The CUDA GPU option is listed, but
  **v0.3 has no GPU support** ([Section 12.3](12-workbench-and-solver.md#123-compute-backends)).
- **Voxelisation:** the number of processes used to slice the geometry before
  the solver starts. `Serial (one process)` gives the same result, more slowly.
- **Voxelisation reuse:** **Reuse the last one when the model is unchanged**,
  or `Always voxelise again` ([Section 8.6](08-full-wave.md#86-running-a-simulation)).
- **Solver run:** **In its own console window (FreeCAD stays usable)**, or
  `In a progress dialog (FreeCAD waits)` ([Section 8.6](08-full-wave.md#86-running-a-simulation)). The console window is
  available on Windows only; elsewhere the progress dialog is always used.
- **Colour map bands:** the number of flat colours a snapshot is cut into when
  its **Banding** box is ticked (default **12**; [Section 11.5](11-results.md#115-the-snapshot-viewer)).

Below the rows, the **Agent bridge (AI agent access)** group sets whether the
Agent bridge starts with FreeCAD, its port and its token ([Section C.2](c-scripting-and-agent-bridge.md#c2-the-agent-bridge)).

The settings are stored in `wavesim_settings.json` beside FreeCAD's user data
(the dialog shows the full path), not in FreeCAD's preferences, and therefore
survive a preferences reset. Changes take effect at the next run without
restarting FreeCAD.

<a id="figure-2-2"></a>
<p align="center"><img src="images/settings-dialog.png" width="551" alt="The Settings dialog"></p>
<p align="center"><em>Figure 2.2: The Settings dialog.</em></p>

## 2.4 Verifying the installation

1. **The workbench loads.** Select **Wavesim** in FreeCAD's workbench selector.
   The Wavesim toolbar appears, with the cross-section toolbar below it.
   Otherwise, the Report view (View → Panels → Report view) contains a line
   beginning `Wavesim: failed to load`.
2. **The repository is found.** If FreeCAD was started before the repository
   was set, the Report view shows `Wavesim: solver path not found:`. The warning
   is harmless once the setting is saved.
3. **The solver environment is complete.** The following command prints
   nothing if all three packages are installed:

   ```
   <your solver environment>\python.exe -c "import numpy, scipy, numba"
   ```

4. **A run completes.** Save a new document and press
   <kbd>New Simulation</kbd>, then <kbd>Run Simulation</kbd>. With no bodies
   assigned to a material, the workbench runs a small demo box and reports
   `Wavesim: no materials assigned; running the demo box.` The solver opens in
   a console window of its own, which first shows
   `Loading solver (first run may compile, please wait)...`; the first run of a
   session may pause here while the solver compiles. On success, the console
   window closes and the Report view prints `Wavesim: run complete in`,
   followed by the run time and the output folder.

On failure, an error box gives the cause. `Solver Python interpreter not found:`
indicates a wrong interpreter path. `The solver run failed:` followed by
`ModuleNotFoundError` indicates a package missing from the solver environment,
or a wrong repository path.

[Contents](README.md) · Previous: [1 Introduction](01-introduction.md) · Next: [3 Concepts and the document tree](03-concepts.md)
