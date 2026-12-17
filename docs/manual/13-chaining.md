[Contents](README.md) · Previous: [12 How the workbench uses the solver](12-workbench-and-solver.md) · Next: [Appendix A: Advanced features](a-advanced-features.md)

# 13 Chaining simulations

A **chain** runs several simulations together. Each one is an ordinary
Wavesim document with its own geometry, materials, mesh and monitors; the
chain joins them at their ports through a circuit, and the solver steps all of
them at once, in lock-step, solving the circuit every time step. A connector
and the cable behind it, a filter and its feed network, or a junction and the
lines on each arm can be modelled separately, each with the mesh it needs, and
still interact exactly as they would in one model.

## 13.1 Chain interfaces

A simulation joins a chain through its **chain interfaces**: Lumped Ports or
Waveguide Ports whose drive is <kbd>Chain interface</kbd>. Pick it in the
port's panel (the Lumped Port's `Drive:`, the Waveguide Port's `Drive:`) and
give it an `Interface name:`; empty means the port's label. Each interface has
two terminals, `+` and `-`, which are the port's own `+` and `-`.

- A **Lumped Port** interface is the port's line across a gap. The chain's
  circuit replaces the R/L/C network and the source; the port bridges its
  cells' gap capacitance as any lumped port does ([Section 8.4](08-full-wave.md#84-lumped-ports)).
- A **Waveguide Port** interface is the port's face ([Section 8.3](08-full-wave.md#83-waveguide-ports)). The circuit drives the
  one ticked conductor row, and the other rows keep terminating their modes.
  The port carries the TEM mode only, so put it where the line is uniform:
  a few cross-section sizes away from a junction, bend or step, where the
  junction's non-TEM fields have died out.

Run on its own, a document with chain interfaces still simulates: a lumped
interface is left open (it records its voltage, with zero current), and a
waveguide interface is a matched absorber. The port matrix ([Section 5.4](05-command-reference.md#54-solving))
leaves interfaces out and treats them as those terminations in every run.

## 13.2 The chain document

<kbd>New Chain</kbd> creates a new document holding one **Chain** and opens its
panel. A chain document holds no Simulation of its own. Its tree is:

```
Chain                      (double-click: the Chain panel)
├─ Members
│  ├─ filter               (filter.FCStd: in, out)
│  └─ feed                 (feed.FCStd: port)
└─ Results                 (after a run)
```

A **member** is a simulation document, stored by its path relative to the
chain document (so a project folder can be moved as a whole) and by its
absolute path. Double-clicking a member opens its document.

The **Chain panel** has four tabs. Every change is applied immediately, as one
undo step, so the panel only has a Close button.

- **Members** — <kbd>Add...</kbd> picks `.FCStd` files, <kbd>Remove</kbd>,
  <kbd>Open</kbd>, and <kbd>Re-read all</kbd>, which opens each member
  (hidden, unless it is already open), reads its interfaces, cells and time
  step, and fills the table. The line below it gives the total cell count,
  the memory, the shared time step and a rough run time.
- **Wiring** — <kbd>Connect</kbd> joins interface A to interface B, `+` to
  `+` and `-` to `-` (or crossed, with `Swap polarity`). Terminals joined
  this way sit on one **node**, and are connected by an ideal wire;
  connecting a third interface to either side joins it to the same nodes. The
  node table lists the nodes (double-click a name to rename it), and the
  elements box adds an R, L or C between two nodes. Terminals not on any node
  are listed: a run refuses them.
- **Circuit** — where the circuit comes from (below), a preview of the
  netlist the run will use, and what the circuit solver cannot read in it.
- **Run** — the simulated time (`0` = the longest of the members' own
  `Max time`), the nodes whose voltage to record, and <kbd>Validate</kbd>.

## 13.3 The circuit

The circuit is a SPICE netlist. With **Generated from wiring** (the default)
the panel writes it: a comment naming each interface's two nodes, then the
element lines. Wires are not elements: terminals with the same node name are
the same node. Two other sources are offered:

- **Generated + include file**: the generated netlist, plus `.include` of a
  file of your own whose R/L/C lines may use the wiring's node names.
- **User netlist file**: your file is the whole circuit, and the panel's
  `Interface nodes:` table gives each interface's `+` and `-` node in it.
  <kbd>Export template netlist...</kbd> writes a starting file with every
  interface's nodes named.

The circuit solver is built in. It reads **wires, R, L and C**, in SPICE
syntax: element lines `R1 n1 n2 50`, values with SPICE suffixes (`4.7k`,
`10p`, `1meg`), `*` comments, `+` continuations and `.include`. Any other line
(a source, a diode, a subcircuit, an analysis card) is reported with its line
number; those need a SPICE backend for the interconnect, which is planned.
Sources belong in the members: a Lumped Port voltage source or a waveform
Waveguide Port in one member drives the whole chain.

The interfaces of different members share no ground. A group of interfaces
joined only to one another floats, as two cable ends joined by a connector do,
and the solver needs nothing more; node `0` is an ordinary node name.

> **Note — The physics (skippable).** Every time step each interface is, to
> the circuit, a voltage source behind a resistance (a Thévenin pair) that
> the field solve provides; the circuit is solved for the currents, which the
> ports put back into the fields in the same step. For a lumped interface
> that is the port's own semi-implicit circuit law; for a waveguide interface
> the port's sheet and the circuit are solved together in the step, which keeps
> a low-impedance circuit (a short) stable on any mesh. R, L and C use the
> trapezoidal rule, which imposes no time-step limit of its own. No interface
> adds a delay: a pulse crossing a wire between two equal waveguide ports
> arrives exactly when it would in one long line.

## 13.4 Running a chain

<kbd>Validate</kbd> (or <kbd>Run Chain</kbd>, which validates first) checks
that every member exists, is a full-wave simulation and has a mesh; that
interface names are unique; that every terminal is wired; and that the circuit
is one the solver reads. It reports the total cells, the memory, the shared
time step, the step count and a rough run time.

<kbd>Run Chain</kbd> then:

1. asks before replacing the previous chain results in
   `<results path>/<chain document>/chain`;
2. voxelises each member in turn, into its own folder under that one;
3. runs all members in one solver process, in its own console window or the
   progress dialog (as set in Settings);
4. fills the chain document's **Results** group, and the Results group of
   every member document that is open. <kbd>Load Chain Results</kbd> repeats
   this step later, for instance after opening a member.

**One time step.** All members run on the smallest of their own time steps.
Each member still runs its own simulated time and snapshot cadence in seconds,
but a coarse member then takes more steps than it would alone; Validate warns
when the members' time steps differ by more than 1.5×. Meshing the members
alike avoids it.

**Memory.** All member grids are in memory together, so the total cell count
is what matters; Validate reports it.

**The chain's results.** The chain's Results group holds each interface's
voltage and current, named `<member>.<interface>`, plotted and transformed
exactly as a lumped port's (impedance included), and the voltage of every
recorded node. Each member's own results — its monitors, snapshots and ports —
are in its own Results group, as after a normal run.

> **Caution.** One member may not hold a lumped and a waveguide interface of
> the same connected circuit (the two kinds are solved at different points of
> the step, and within one simulation they would wait for each other). A
> lumped interface in one member and a waveguide interface in another may be
> joined freely. Validate names the conflict if there is one.

## 13.5 Scripting and the agent

Every panel action has a scripting function — `new_chain`,
`add_chain_member`, `connect_interfaces`, `add_chain_element`,
`set_chain_circuit`, `validate_chain`, `export_chain_job`,
`load_chain_results` ([Appendix C](c-scripting-and-agent-bridge.md)) — and
the ports take `drive="chain"` / `drive_mode="chain"` with an `interface`
name. A chain job folder can be run without FreeCAD:
`<solver-python> solver\runner.py --chain <folder>` ([Appendix B](b-run-files.md)).
The AI agent runs chains with its `chain-simulations` skill.

[Contents](README.md) · Previous: [12 How the workbench uses the solver](12-workbench-and-solver.md) · Next: [Appendix A: Advanced features](a-advanced-features.md)
