[Contents](README.md) · Previous: [Appendix A: Advanced features](a-advanced-features.md) · Next: [Appendix C: Scripting and the Agent bridge](c-scripting-and-agent-bridge.md)

# Appendix B: Files a run writes

A run folder ([Section 13.2](13-workbench-and-solver.md#132-what-is-written-to-disk)) holds two JSON files, readable in any text editor,
and two NumPy archives. All four are in SI units — metres, seconds, volts,
amperes, joules — and every coordinate is measured in metres from the minimum
corner of the domain, not from FreeCAD's origin. They open in the solver's
Python:

```python
import json
import numpy as np
run = r"<results folder>\<document name>\run"
summary = json.load(open(run + r"\summary.json"))
data = np.load(run + r"\results.npz")
print(data.files)                  # every array in the archive
t = data["probe_0_times"]          # seconds
v = data["probe_0_values"]
```

**`job.json`** is the job as the workbench wrote it: the `grid`, the
`boundary`, one list per kind of source and port, the `monitors` and the step
count, with an `electrostatic` block for an electrostatic run and a
`magnetostatic` block, holding the Set Current `loops` and the Current `ports`,
for a magnetostatic one. `origin_m` gives the world position of the domain's
minimum corner, in metres, so that a solver coordinate plus `origin_m` is a
FreeCAD coordinate; the solver does not read it. `backend` is the
entry worth editing by hand ([Section 13.4](13-workbench-and-solver.md#134-re-running-a-stored-job)). A particle
tracking job is an electrostatic one with a `particles` block — the emitters'
start points, normals, areas and species, the monitor planes and the run
settings — and, with Set Current loops, a `magnetostatic` block carrying them.

**`materials.npz`** holds one $N_x \times N_y \times N_z$ array per quantity
and field component: `eps_x`, `eps_y`, `eps_z`, `mu_x`, `mu_y`, `mu_z` and
`pec_mask`. Index $(i,j,k)$ of a material component is that component's Yee
position, not the cell centre: `eps_x[i,j,k]` belongs to the $E_x$ edge at the
centre of cell $i$ along $x$ and on nodes $j$, $k$, and `mu_x[i,j,k]` to the
$H_x$ face on node $i$. `pec_mask` is per cell. A conformal run adds six
open-fraction arrays (`pec_edge_open_*`,
`pec_face_open_*`), a lossy run `sigma_x/y/z`, and an electrostatic or
magnetostatic run `pec_id`, one label per conductor. A magnetostatic run also
adds `ms_conductor`, true in the cells whose material carries current. The
archive is compressed and opens with `np.load` like the others.

**`results.npz`** holds every recorded series as a pair of arrays, `…_times`
and `…_values`. The index $k$ counts objects of one kind in the order of
`job.json`; their names are in `summary.json` under `probes`, `voltages`,
`currents`, `ports`, `lumped_ports`, `snapshots` and
`field_lines`.

<a id="table-b-1"></a>
*Table B.1: The arrays in `results.npz`.*

| Recorded by | Arrays |
|---|---|
| Energy, dissipation | `energy_*` (whole domain), `energy_interior_*`; `dissipation_*`, `dissipation_interior_*` |
| Probe, path monitor | `probe_k_*`; `voltage_k_*`, `current_k_*` |
| Waveguide port, lumped port | `port_kv_*` and `port_ki_*`; `lumped_kv_*`, `lumped_ki_*` |
| Waveguide port mode | `mode_k_m_phi`, `mode_k_m_E_Ex`, … with node coordinates `mode_k_m_ca`, `mode_k_m_cb` |
| Snapshot | `snapshot_k_times`; `snapshot_k_<comp>_data` per recorded component (no magnitude); `snapshot_k_edges0/1`, one entry longer than a frame, for `pcolormesh`. A tilted (Custom) slice uses the same keys, with edges along its own `u`/`v` axes in metres from its centre and NaN outside the domain, plus `snapshot_k_absorber`, True where a sample lies in the PML; its `summary.json` entry carries `"oblique": true` and the plane's `center`, `u`, `v` and `n` |
| Field Along Curve | `line_k_<comp>` per recorded component; `line_k_s`, the distance along the path; `line_k_points`, `line_k_tangents` and `line_k_vertex_s` |
| Electrostatic run | the slices, stored as one-frame snapshots; `capacitance_maxwell` |
| Magnetostatic run | the slices, stored as one-frame snapshots; `inductance_matrix` |
| Particle tracking run | the slices, as for an electrostatic run; trajectories `traj_x/y/z`, `traj_t`, `traj_ekin` (eV), end to end, track `k` being `traj_offsets[k]` to `traj_offsets[k+1]`, with `traj_ids`; end points `hit_id/part/x/y/z/weight/t/ekin_eV`; crossings of monitor `k`, `pmon_k_x/y/z/ux/uy/uz/weight/t/ekin_eV`. Weights are currents in A; `u` is $\gamma v/c$ |

**`summary.json`** opens with `ok`. A failed run holds only `ok: false` and the
`error`. A completed run adds `dt`, `steps`, `sim_time_s`, `wall_time_s`, `Nx`,
`Ny`, `Nz`, `conformal_pec`, the cell counts and one entry per monitor; a
full-wave run also records `backend`, `pml_faces`, `pec_faces`, `lossy` and one
entry per port. Each `ports` entry carries the port's `reference_impedance`, and
each `modes` entry the mode's parameters. An electrostatic run carries an
`electrostatic` block with the `potentials`, `charges` and `energy`, and a
`capacitance` block holding the conductor `names` and the `maxwell` and
`mutual` matrices. A magnetostatic run carries a `magnetostatic` block: per
source in `sources`, its `current`, `voltage`, `resistance` and
`flux_linkage`; the `energy`; the Current Monitors' loop integrals in
`currents`; and an `inductance` block with the source `names`, the `matrix` in
henries and the `filaments`, the Set Current loops whose diagonal entry depends
on the mesh. A particle tracking run carries the `electrostatic` block and a
`particles` block: the `emitted_current`, per-source `emitters`,
`current_by_target` and `power_by_target`, trajectory counts, the iteration
`history` with `iterations` and `converged`, the `monitors`, and `part_names`,
which names the numbers in `hit_part`.

While a console run is going, the run folder also holds an `exit.json` and,
after <kbd>Refresh Results</kbd>, a `partial` folder. Both are deleted when the
finished run's results have been loaded; after a cancelled or failed run, the
last `partial` folder stays, for the tree that still shows it.

**Ports in a chain.** A port whose drive is <kbd>Chain interface</kbd>
([Chapter 14](14-chaining.md)) is written to `job.json` with
`drive: "chain"` and its `interface` name, in its `lumped_ports` or
`waveguide_ports` entry; its `summary.json` entry repeats both and adds
`chained`, true when the run was a chain run.

## B.1 A chain run's files

A chain run writes one folder, `<results folder>\<chain document>\chain`, with
a run folder per member inside it, named after the member:

```
chain\
├─ chain.json        the chain job
├─ circuit.cir       the netlist, SPICE syntax
├─ results.npz       the interfaces and the recorded nodes
├─ summary.json
├─ filter\           a member's run folder: job.json, materials.npz,
└─ feed\             results.npz, summary.json, as above
```

**`chain.json`** gives `chain_version` (1); the `members`, each a `name` and
its `workdir` relative to the chain folder; the `netlist` file; one `ports`
entry per interface, naming its `member`, `interface` and the netlist nodes it
sits on, `plus` and `minus`; and, optionally, `max_time` in seconds (else the
longest member's own), the `circuit_backend` (`auto`; `linear` is the built-in
one) and the `save_nodes` whose voltages to record.

**The member folders** are ordinary run folders, and their `summary.json` adds
a `chain` block: the chain folder, the member's name and `dt_requested`, the
member's own time step before the chain set the shared one.

**The chain folder's `results.npz`** uses a run folder's names (Table B.1): each
interface's voltage and current as `lumped_kv_*` and `lumped_ki_*`, named
`<member>.<interface>` under `lumped_ports` in `summary.json`, and each
recorded node's voltage as `voltage_k_*`, named `V(<node>)` under `voltages`.
The chain's **`summary.json`** carries `ok`, `chain: true`, `dt`, `steps`,
`sim_time_s`, `wall_time_s`, the `circuit_backend` used, the `members` with
their `dt_requested` and grid sizes, and the `interfaces`, each with its
nodes, its `kind` (`lumped` or `waveguide`) and the `resistance` it presents
to the circuit. A failed chain run writes `ok: false` and the `error` here.

The chain folder runs without FreeCAD:

```
<solver-python> solver\runner.py --chain "<results folder>\<chain document>\chain"
```

[Contents](README.md) · Previous: [Appendix A: Advanced features](a-advanced-features.md) · Next: [Appendix C: Scripting and the Agent bridge](c-scripting-and-agent-bridge.md)
