[Contents](README.md) · Previous: [12 Results and post-processing](12-results.md) · Next: [14 Chaining simulations](14-chaining.md)

# 13 How the workbench uses the solver

## 13.1 Two programs, one document

The workbench and the Wavesim solver are separate programs, running in separate
Pythons ([Section 2.1](02-installation-and-setup.md#21-requirements)). They share files on disk and nothing else. When
<kbd>Run Simulation</kbd> is pressed:

1. The **workbench** converts the document into numbers. It builds the grid,
   cuts every material body into cells (voxelisation) and writes the job and
   the material arrays into the run folder. This happens inside FreeCAD, behind
   a `Voxelizing geometry...` progress window, unless the last voxelisation can
   be reused ([Section 8.6](08-full-wave.md#86-running-a-simulation)).
2. It starts the **solver** as a separate process, in a console window of its
   own: the solver's Python, running the bundled solver's `solver\runner.py`
   on that folder.
3. The solver reads the folder, runs the simulation, and writes its results
   back into it.
4. The workbench reads the results and builds the Results group in the tree.

<a id="figure-13-1"></a>

```mermaid
flowchart LR
    W["<b>FreeCAD + workbench</b><br/><i>the front end</i><br/><br/>· your CAD geometry<br/>· materials, ports, monitors<br/>· builds the grid<br/>· voxelises the solids<br/>· draws the results"]
    S["<b>Wavesim solver</b><br/><i>the back end</i><br/><br/>· bundled in solver/<br/>· its own Python<br/>· solves Maxwell's equations<br/>· knows nothing of CAD<br/>· writes the results"]
    W -- "job.json<br/>materials.npz" --> S
    S -- "results.npz<br/>summary.json" --> W
    style W fill:#f3f4f6,stroke:#2f6fb0,color:#1c1f23
    style S fill:#f3f4f6,stroke:#c9741a,color:#1c1f23
```

<p align="center"><em>Figure 13.1: The front end and the back end, two separate programs. Only the four files cross between them.</em></p>

FreeCAD stays usable while the solver runs, and checks the run folder for the
end of the run ([Section 8.6](08-full-wave.md#86-running-a-simulation)). The console window reports the solver's stages;
during a full-wave run one of them names the backend in use. Closing the window
stops the solver immediately. With the progress dialog chosen in Settings
instead, FreeCAD waits for the run, and <kbd>Cancel</kbd> stops it.

If the run fails, an error box shows `The solver run failed:` followed by the
solver's own message, and the Report view repeats it.

## 13.2 What is written to disk

Each document has its own folder inside the results folder set in Settings
([Section 2.3](02-installation-and-setup.md#23-the-settings-dialog)):

```
<results folder>\<document name>\run\
```

<a id="table-13-1"></a>
*Table 13.1: The files of a run folder.*

| File | Written by | Contents |
|---|---|---|
| `job.json` | workbench | The grid, the boundaries, the sources, ports and monitors, the run length, and the solver settings. |
| `materials.npz` | workbench | The material of every cell. |
| `results.npz` | solver | Everything the monitors and ports recorded. |
| `summary.json` | solver | Grid size, time step, step count, run time, the backend used — or the error, if the run failed. |

[Appendix B](b-run-files.md) describes the four files in enough detail to open them in Python.

Two consequences follow.

- **Each run replaces the last.** The folder name depends only on the
  document, so a new run deletes the four files before it starts — after
  asking, if results exist ([Section 5.4](05-command-reference.md#54-solving)). To compare two variants, save each as
  its own document, or copy the run folder aside first. A cancelled run has
  already deleted the old results. The Results group still lists them, but its
  entries no longer open ([Section 12.1](12-results.md#121-the-results-tree)).
- **The folder is named after the file, not its location.** A saved document
  uses its file name without the extension, so two documents with the same
  file name in different folders share one run folder. An unsaved document
  uses its label, such as `Unnamed`. Save a document before running it.

Other folders beside `run` hold other jobs. A <kbd>Port Matrix (Z / Y)</kbd>
sweep writes to `matrix`, with one subfolder per run, `drive_0`, `drive_1` and
so on; it never touches `run`, and an ordinary run never touches `matrix`.
<kbd>Compute Mode</kbd> on a waveguide port uses a temporary folder, deleted once
the mode has been displayed. The `voxel_cache` folder, also beside `run`, holds
the last full-wave, electrostatic and magnetostatic voxelisation, one of each,
for reuse ([Section 8.6](08-full-wave.md#86-running-a-simulation)). No run clears it, and deleting it only means that the
next run voxelises again.

## 13.3 Compute backends

> [!CAUTION]
> **Wavesim has no GPU support yet**
>
> Simulations run on the CPU, across all its cores. Choose
> `Numba (multicore CPU)`, or leave
> `Automatic (CUDA GPU if available, else Numba)` on a machine without an
> NVIDIA GPU.

The Settings dialog lists four backends. They behave as follows:

<a id="table-13-2"></a>
*Table 13.2: The solver backends offered in Settings.*

| Setting | What happens |
|---|---|
| Automatic | Selects Numba, the multicore CPU backend, for any run with conformal PEC or a lossy material. That is the usual case, since conformal PEC is on in every new simulation. On a machine with an NVIDIA GPU, a run with neither goes to the GPU, which is not supported; on such a machine, choose Numba. |
| CUDA GPU | Not supported. Any run with conformal PEC or a lossy material is refused with an error. |
| Numba | The supported backend. |
| NumPy | Much slower; kept as a reference implementation. |

Electrostatic, magnetostatic and particle tracking runs, and the mode solve
behind <kbd>Compute Mode</kbd>, always run on the CPU, whatever the setting.

The `Voxelisation:` setting controls something else: the number of processes
the workbench uses to cut the geometry into cells before the solver starts. The
default is one per core, less one. `Serial (one process)` produces exactly the
same cells, more slowly. The `Voxelisation reuse:` setting decides whether an
unchanged model is voxelised again.

## 13.4 Re-running a stored job

A run folder holds everything the solver needs, so a run can be repeated from a
terminal, without FreeCAD:

```
<your solver environment>\python.exe <Wavesim folder>\solver\runner.py <run folder>
```

`<Wavesim folder>` is the Wavesim folder in FreeCAD's `Mod` folder ([Section 2.2](02-installation-and-setup.md#22-installation)),
and `<run folder>` is, for example, `<results folder>\<document name>\run`. The
solver prints its progress as `PROGRESS` and `STATUS` lines and ends with a
line beginning `DONE`, replacing `results.npz` and `summary.json` in that
folder.

This suits a run on another machine, or one that should outlive FreeCAD, which
can be closed meanwhile. The `"backend"` entry in `job.json` can also be
changed before re-running. The only path `job.json` holds is
`"ngspice_dll"`, the ngspice library of [Section 2.3](02-installation-and-setup.md#23-the-settings-dialog); for a job with SPICE
ports on another machine, update it to match.

<kbd>Run Simulation</kbd> does not rebuild the Results group after a re-run.
Most entries read `results.npz` when they open ([Section 12.1](12-results.md#121-the-results-tree)), so they show the
re-run's data; the electrostatic, magnetostatic and particle report summaries
are stored on their entries and keep the old numbers. The scripting function `load_results`
rebuilds the whole group from any finished run folder ([Section C.1](c-scripting-and-agent-bridge.md#c1-the-scripting-api)). Anything
else is read in Python ([Appendix B](b-run-files.md)).

[Contents](README.md) · Previous: [12 Results and post-processing](12-results.md) · Next: [14 Chaining simulations](14-chaining.md)
