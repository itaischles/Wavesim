[Contents](README.md) · Previous: [Appendix B: Files a run writes](b-run-files.md)

# Appendix C: Scripting and the Agent bridge

Three tools let a model be built, run and exported without the toolbar: a
**scripting API** for FreeCAD's Python console, the **Agent bridge**, through
which an AI agent drives that API, and a **results exporter** that turns a run
folder into ordinary files. All three act on the same document objects and run
folders as the toolbar does, so a scripted model and a clicked one are
identical, and either can be finished by the other.

## C.1 The scripting API

The API is one module, imported in FreeCAD's Python console (View → Panels →
Python console):

```python
from wavesim_workbench import api
```

Every toolbar command has a function that does the same, and the API adds the
geometry a simulation needs: Part primitives, booleans, transforms, arrays,
fillets and chamfers, and STEP import. The rules are the same throughout:

- **One call, one undo step.** Each function that changes the document is a
  single entry in FreeCAD's undo history, and returns the object it created or
  a short report.
- **Objects by name.** Wherever an object is expected, its label, its internal
  name or the object itself is accepted. An ambiguous or unknown name raises
  `api.ApiError` with a readable message; no function opens a dialog.
- **Quantities with units.** A plain number is read in the argument's default
  unit (mm, Hz, s, V, …); a string such as `"2.4 GHz"` or `"500 ps"` carries
  its own. Units are case-sensitive: `mHz` is millihertz.
- **Parameters.** A string that starts with `=`, such as `"=GAP/2"`, binds the
  property to a cell of a `Params` spreadsheet, so the model follows the
  parameter on every recompute ([Section 3.4](03-concepts.md#34-parametric-models-expressions-and-varsets)).

`help()` on any function gives its arguments, units and an example. The
[scripting API reference](../workbench/API_INVENTORY.md)
(`docs/workbench/API_INVENTORY.md` in the Wavesim folder) lists every function
beside the toolbar command or panel it replaces.

**There is no function that runs the solver.** A scripted run takes three
steps: export the job to a folder, run the solver on it as in [Section 13.4](13-workbench-and-solver.md#134-re-running-a-stored-job), and
load the results into the tree. The script below builds the parallel-plate
capacitor of [Section 4.2](04-quick-start.md#42-a-parallel-plate-capacitor) in this way:

```python
from wavesim_workbench import api
import subprocess

doc = App.newDocument("plates")
sim = api.new_simulation(doc)
api.create_box(doc, label="Bottom", length=10, width=10, height=1,
               position=[-5, -5, -1.5])
api.create_box(doc, label="Top", length=10, width=10, height=1,
               position=[-5, -5, 0.5])
api.assign_material(sim, ["Bottom", "Top"], "PEC")
api.set_solver_mode(sim, mode="electrostatic")
api.set_domain(sim, spacing=3)
api.set_potential(sim, body="Top", volts=1)
api.set_potential(sim, body="Bottom", volts=0)
api.add_snapshot(sim, field="phi", normal="y", offset=0)
print(api.validate_setup(sim))          # errors, warnings, cell count

run = r"<a run folder>"
api.export_job(doc, workdir=run)        # voxelises; writes job.json, materials.npz
subprocess.run([r"<your solver environment>\python.exe",
                api.runner_path()["runner"], run])
api.load_results(doc, workdir=run)      # builds the Results group
```

A magnetostatic model is set up the same way. The lines below drive the ring of
[Section 4.3](04-quick-start.md#43-a-ring-with-a-resistor), given the two bodies `Ring` and `Resistor`:

```python
api.set_solver_mode(sim, mode="magnetostatic")
api.assign_material(sim, ["Ring"], "PEC")
api.create_material(sim, label="Carbon", sigma="100 S/m",
                    carries_current="conductor", bodies=["Resistor"])
api.add_current_port(sim, label="Feed", current="1 A",       # or voltage="1 V"
    terminal_a={"object": "Ring", "face": {"normal": "+y", "at_y": 14.25}},
    terminal_b={"object": "Ring", "face": {"normal": "-y", "at_y": 15.75}})
api.add_current_monitor(sim, circle={"center": [28.5, 15, 1.5],
                                     "radius": 3, "normal": "y"})
api.set_domain(sim, spacing=6, ms_boundaries="flux wall")    # or "symmetry"
```

`add_current_loop` takes a closed curve by name, or draws one from `path=` or
`circle=` as `add_current_monitor` does. A face is picked by a selector such as
`{"normal": "+y", "at_y": 14.25}` rather than by its index. Every view can be
saved as an image: `screenshot` takes the 3-D view, and `capture_window` a task
panel or a result window.

`export_job` writes to the folder it is given and leaves the document's own run
folder alone. FreeCAD waits while `subprocess.run` runs the solver.
`load_results` accepts any finished run folder, including one re-run by hand
([Section 13.4](13-workbench-and-solver.md#134-re-running-a-stored-job)).

A particle tracking model adds sources and monitors to an electrostatic set-up.
The lines below are the gun of [Section 11.5](11-particle-tracking.md#115-a-worked-example-an-electron-gun),
given its four bodies assigned to PEC and their potentials set:

```python
api.add_particle_source(sim, faces={"body": "Cathode",
                                    "select": {"normal": "+z"}},
                        model="space_charge_limited", start_points_per_cell=2)
for z in (11, 18, 25):
    api.add_current_loop(sim, circle={"center": [0, 0, z], "radius": 5,
                                      "normal": "z"}, current=350)
api.add_particle_monitor(sim, center=[0, 0, 27], normal="z", radius=7)
api.set_particle_settings(sim, relaxation=0.3, max_iterations=30)
```

The mode is set with `api.set_solver_mode(sim, mode="particles")`.
`set_particle_source` and `set_particle_monitor` change an existing object.

A chain ([Chapter 14](14-chaining.md)) is scripted the same way. Its members
are saved simulation documents whose interface ports were added with
`drive="chain"` (Lumped Port) or `drive_mode="chain"` (Waveguide Port) and an
`interface=` name; an interface is then named `"<member>.<interface>"`:

```python
chain = api.new_chain()                              # a new chain document
api.add_chain_member(chain, file=r"<folder>\filter.FCStd")
api.add_chain_member(chain, file=r"<folder>\feed.FCStd")
nodes = api.connect_interfaces(chain, a="feed.port", b="filter.in")
api.add_chain_element(chain, line="R1 {} {} 1k".format(nodes["plus_node"],
                                                       nodes["minus_node"]))
print(api.validate_chain(chain))                     # errors, cells, dt, steps

run = api.export_chain_job(chain)["workdir"]         # voxelises every member
subprocess.run([r"<your solver environment>\python.exe",
                api.runner_path()["runner"], "--chain", run])
api.load_chain_results(chain)
```

## C.2 The Agent bridge

The Agent bridge lets the **Wavesim AI agent** build and run simulations in an
open FreeCAD window, where every step it takes can be seen as it happens. The
agent runs in VS Code through an MCP server, which lives in the `agent` folder
of the Wavesim folder and is installed and configured as its
[README](../../agent/README.md) describes. This section covers only the
FreeCAD side.

1. **Switch the bridge on.** Press <kbd>Agent Bridge On/Off</kbd>, beside
   <kbd>Settings…</kbd>. The button is shown pressed, and the status bar reads
   `Agent bridge: ON (127.0.0.1:9875)`. Press it again to switch the bridge
   off.
2. **Give the agent the token.** The token is generated the first time the
   bridge starts, and is shown in the **Agent bridge (AI agent access)** group
   of the Settings dialog ([Section 2.3](02-installation-and-setup.md#23-the-settings-dialog)). <kbd>Copy</kbd> puts it on the
   clipboard. <kbd>Regenerate</kbd> replaces it, after which an agent holding
   the old token is refused.

The same group sets the `Port (127.0.0.1):`, **9875** by default. Change it if
another program uses that port, and give the agent the same number. Ticking
`Start the Agent bridge when FreeCAD starts` switches the bridge on at every
start.

**What the agent can do.** The bridge accepts connections from the same
computer only, and every request must carry the token. A request can call only
the functions of the scripting API and a few document operations: new, open,
save, recompute. It cannot run any other code. Some of these functions do read
or write files, at a path the request gives: they open and save documents,
import STEP files, export jobs and save images. Calls run one at a time, so
each one appears in the 3-D view and the tree as it is made, and each is an
undo step that can be undone by hand. For a run, the agent exports the job and
starts the solver in a console window of its own. Closing that window stops
the solver, as for any run ([Section 8.6](08-full-wave.md#86-running-a-simulation)).

> [!CAUTION]
> **Any program that holds the token can drive FreeCAD**
>
> The token is the only thing that separates the agent from any other program
> on the same computer. Treat it as a password, regenerate it if it has been
> shared, and switch the bridge off when no agent is using it.

## C.3 The results exporter

The exporter writes everything a run recorded into ordinary files, for a
report, a spreadsheet or a circuit simulator. It runs in the solver's Python,
not in FreeCAD, and needs `matplotlib` there:

```
<your solver environment>\python.exe <Wavesim folder>\solver\exporter.py <run folder> <output>
```

`<run folder>` is an ordinary run folder ([Section 13.2](13-workbench-and-solver.md#132-what-is-written-to-disk)) or a
<kbd>Port Matrix (Z / Y)</kbd> sweep's `matrix` folder. The output folder
receives:

- `csv/` — every time series, spectrum, impedance and snapshot slice, for an
  electrostatic run the charges and the capacitance matrices, and for a
  magnetostatic run the sources, the inductance and coupling matrices and the
  Current Monitor readings, as CSV tables in SI units;
- `plots/` — a PNG of each;
- `animations/` — a GIF of each snapshot, and an MP4 as well with the `--mp4`
  option, when `ffmpeg` is installed;
- `sparams/` — Touchstone files of the ports' $S$-parameters, with CSV copies;
- `summary.md`, a readable summary of the run and of what was written, and
  `manifest.json`, the same list for a program.

An item that cannot be exported is recorded in `summary.md`, and the export
continues. The last line printed is `EXPORTED` followed by the number of files.

**The $S$-parameters are derived, not measured.** The solver records each
port's voltage and current, from which the impedance $Z(f)$ follows
([Section 12.4](12-results.md#124-frequency-domain-impedance)). The exporter converts it against a real reference impedance
$Z_0$,

```math
\boldsymbol{S} = (\boldsymbol{Z} - Z_0\mathbf{1})(\boldsymbol{Z} + Z_0\mathbf{1})^{-1},
```

with $Z_0$ set by `--z0`, **50 Ω** by default. A waveguide port's own reference
impedance is not used. From an ordinary run, each port gives a one-port file,
`.s1p`, holding its $S_{11}$ with every other port in its own termination. Only
a `matrix` folder gives the full $N$-port matrix, in one `.sNp` file. The files
are Touchstone version 1, with the frequency in hertz and $S$ as real and
imaginary parts.

[Contents](README.md) · Previous: [Appendix B: Files a run writes](b-run-files.md)
