[Contents](README.md) · Previous: [4 Quick start: three worked examples](04-quick-start.md) · Next: [6 The domain and the mesh](06-domain-and-mesh.md)

# 5 Command reference

The workbench adds three toolbars and one menu. The main toolbar, **Wavesim**,
holds 25 buttons in five groups separated in the order they are used: set up
the model, drive it, measure it, run it, configure it ([Figure 1.1](01-introduction.md#figure-1-1)). The second
toolbar, **Wavesim Cross Section**, occupies its own row below the first; it
cuts the model open for inspection and changes nothing in it ([Section 5.6](#56-the-cross-section-toolbar)). The third,
**Wavesim Chain**, works on chain documents, which run several simulations
together ([Section 5.7](#57-the-chain-toolbar)). The
**Wavesim** menu lists the same commands, the two cross-section buttons
included, and the chain commands under **Wavesim → Chain**.

Four rules hold for every button:

- **Most buttons require a Simulation**, and are greyed out until one exists.
  Only <kbd>New Simulation</kbd>, <kbd>Agent Bridge On/Off</kbd> and
  <kbd>Settings…</kbd> act without one. <kbd>Refine Body Mesh</kbd>
  additionally requires a selected solid, and the last two are never greyed
  out.
- **An Add button creates its object and opens its panel.** The object is
  placed in the Sources or Monitors group. OK keeps it, **Cancel deletes it
  again**. Double-clicking it in the tree reopens the panel. The voltage and
  current monitors are the exception and have no panel. <kbd>Set Current</kbd>
  keeps its object on Cancel.
- **A new object starts at the middle of the domain.** A point source and a
  probe are created at the centre of the domain box, a snapshot on the XY plane
  through that centre, and a waveguide port or Gaussian beam on the Z min face.
  Each is moved from its own panel. The other sources and monitors take their
  place from a selection or a curve.
- **Refusals are printed in the Report view** (View → Panels → Report view),
  each line beginning `Wavesim:`.

## 5.1 Model setup

<a id="table-5-1"></a>
*Table 5.1: The Model setup group.*

| | Button and its tooltip |
|:-:|---|
| <img src="../../Resources/icons/sim_new.svg" width="24" alt=""> | **New Simulation**<br>“Create a Wavesim simulation container in the active document” |
| <img src="../../Resources/icons/material.svg" width="24" alt=""> | **New Material**<br>“Create an EM material (eps_r / mu_r / sigma / PEC); drag bodies onto it in the tree to assign them” |
| <img src="../../Resources/icons/refine.svg" width="24" alt=""> | **Refine Body Mesh**<br>“Mesh the selected body with a chosen number of cells across its bounding box in x/y/z” |

<kbd>New Simulation</kbd> builds the Simulation with its Domain, its groups and
the two seeded materials, Vacuum and PEC ([Section 3.1](03-concepts.md#31-the-simulation-container-and-its-groups)). With no document open
it creates one first.

<kbd>New Material</kbd> opens the material panel. **The material is created
only on OK**; Cancel leaves nothing behind. Geometry is not selected first:
bodies are assigned by **dragging them onto the material in the model tree**
([Chapter 7](07-materials.md)).

<kbd>Refine Body Mesh</kbd> requires one or more solids to be selected — in the
tree, or by clicking any face of the body in the 3-D view, which selects the
whole body — and is greyed out until they are. A body that is not assigned to a
material is not part of the simulation, and is refused:

```
These bodies are not assigned to a Material, so they are not part of the simulation and cannot be refined:
… Drag them onto a Material in the tree first.
```

The panel sets the number of cells across the body's bounding box
([Section 6.6](06-domain-and-mesh.md#66-refining-one-body)).

## 5.2 Sources and ports

<a id="table-5-2"></a>
*Table 5.2: The Sources and ports group.*

| | Button and its tooltip |
|:-:|---|
| <img src="../../Resources/icons/source_point.svg" width="24" alt=""> | **Add Point Source**<br>“Add a soft point source with a selectable temporal excitation (Gaussian, sine, rectangular, Gaussian+sine)” |
| <img src="../../Resources/icons/port_waveguide.svg" width="24" alt=""> | **Add Waveguide Port**<br>“Add a waveguide port that terminates a domain face with the TEM mode of the PEC cross-section there — launching the mode inward and absorbing what returns (exactly, and at DC), with no PML needed on that face. Driven by a temporal waveform or an external SPICE circuit (chosen in the task panel)” |
| <img src="../../Resources/icons/beam_gaussian.svg" width="24" alt=""> | **Add Gaussian Beam**<br>“Add a directional Gaussian-beam source launched from a domain face, with a selectable polarization, waist and temporal excitation” |
| <img src="../../Resources/icons/port_lumped.svg" width="24" alt=""> | **Add Lumped Port**<br>“Add a lumped element across a gap — an R/L/C load, a voltage or current source, or an external SPICE circuit — between two picked vertices/faces or along a picked edge” |
| <img src="../../Resources/icons/potential.svg" width="24" alt=""> | **Set Potential**<br>“Electrostatic mode: hold PEC bodies at potentials. Bodies touching a driven one inherit it; the rest are grounded at 0 V” || <img src="../../Resources/icons/current_loop.svg" width="24" alt=""> | **Set Current**<br>“Magnetostatic mode: drive a DC current around a closed sketch curve. Select the sketch first, or drag it onto the new object in the tree afterwards” |
| <img src="../../Resources/icons/current_port.svg" width="24" alt=""> | **Add DC Current Port**<br>“Magnetostatic mode: drive a DC current across a gap in a conductor. Select the two flat faces either side of the gap first (A, then B), or pick them in the panel” |
| <img src="../../Resources/icons/particle_source.svg" width="24" alt=""> | **Add Particle Source**<br>“Particle tracking: emit particles from the faces selected in the 3D view, with a fixed current or a space-charge-limited, thermionic or field-emission model” |

The first four buttons drive a full-wave run, <kbd>Set Potential</kbd> an
electrostatic one, <kbd>Set Current</kbd> and <kbd>Add DC Current Port</kbd> a
magnetostatic one and <kbd>Add Particle Source</kbd> a particle tracking one,
which also takes <kbd>Set Potential</kbd> and <kbd>Set Current</kbd>. The group
is never available in full. The first four are greyed out in every static mode,
as is <kbd>Port Matrix (Z / Y)</kbd>; the others are greyed out outside their
own modes. The toolbar keeps its shape when switching mode ([Figure 5.1](#figure-5-1)).

<a id="figure-5-1"></a>
<p align="center"><img src="images/toolbar-solver-modes.png" width="735" alt="The toolbar in full-wave, electrostatic, magnetostatic and particle tracking mode"></p>
<p align="center"><em>Figure 5.1: The toolbar in each solver mode, with a Simulation in the document, nothing selected and no run in progress.</em></p>

<kbd>Add Point Source</kbd> creates a source at the domain centre. Its panel
sets the position, the field component and the waveform ([Section 8.2](08-full-wave.md#82-sources-and-excitation-waveforms)).

<kbd>Add Waveguide Port</kbd> creates a port on the Z min face; the face is chosen
in its panel, which also selects between a waveform drive and a SPICE drive
([Section 8.3](08-full-wave.md#83-waveguide-ports), [Section A.2](a-advanced-features.md#a2-spice-co-simulation)).

<kbd>Add Gaussian Beam</kbd> launches a beam from the Z min face
([Section A.1](a-advanced-features.md#a1-gaussian-beam-sources)).

<kbd>Add Lumped Port</kbd> takes the port's two terminals from the current
selection, so **the gap's geometry is selected before the button is pressed**:
two vertices, two flat faces, or one edge. The terminals can be changed
afterwards in the panel ([Section 8.4](08-full-wave.md#84-lumped-ports)), which also selects the drive,
including an external SPICE circuit ([Section A.2](a-advanced-features.md#a2-spice-co-simulation)).

<kbd>Set Potential</kbd> opens a panel listing every PEC body. It creates no
object: it edits the bodies' own settings and writes nothing until OK is
pressed ([Section 9.3](09-electrostatic.md#93-conductor-conditions-the-set-potential-panel)). With no PEC body in the document it refuses:

```
Wavesim: no PEC bodies to hold a potential. Assign solid bodies to a material with PEC ticked.
```

<kbd>Set Current</kbd> takes a closed curve selected before the button is
pressed, or one dragged onto the object in the tree afterwards ([Section 10.3](10-magnetostatic.md#103-currents-around-a-curve-set-current)).
<kbd>Add DC Current Port</kbd> takes its two faces from the current selection, in
pick order, so **the two faces either side of the gap are selected before the
pressed; they can be changed in the panel ([Section 10.4](10-magnetostatic.md#104-currents-through-a-conductor-the-dc-current-port)).

<kbd>Add Particle Source</kbd> takes its emitting faces from the current
selection; they can be changed in the panel ([Section 11.3](11-particle-tracking.md#113-the-particle-source)).

## 5.3 Monitors

<a id="table-5-3"></a>
*Table 5.3: The Monitors group.*

| | Button and its tooltip |
|:-:|---|
| <img src="../../Resources/icons/probe.svg" width="24" alt=""> | **Add Probe**<br>“Add a point field probe that records a field value over time” |
| <img src="../../Resources/icons/snapshot.svg" width="24" alt=""> | **Add Snapshot**<br>“Add a snapshot monitor capturing a 2D field slice at a chosen time interval” |
| <img src="../../Resources/icons/energy.svg" width="24" alt=""> | **Add Energy Monitor**<br>“Record the total electromagnetic energy in the domain over time, with or without the PML volume” |
| <img src="../../Resources/icons/dissipation.svg" width="24" alt=""> | **Add Dissipation Monitor**<br>“Record the ohmic power absorbed by lossy material over time, with or without the PML volume” |
| <img src="../../Resources/icons/voltage.svg" width="24" alt=""> | **Add Voltage Monitor**<br>“Record the voltage V(t) = ∫E·dl along an open sketch curve (drag the sketch onto the monitor in the tree)” |
| <img src="../../Resources/icons/current.svg" width="24" alt=""> | **Add Current Monitor**<br>“Record the current I(t) = ∮H·dl around a closed sketch curve (drag the sketch onto the monitor in the tree)” |
| <img src="../../Resources/icons/field_line.svg" width="24" alt=""> | **Add Field Along Curve**<br>“Plot phi, E or D along a sketch curve against the distance travelled along it (electrostatic runs; drag the sketch onto the monitor in the tree)” |
| <img src="../../Resources/icons/particle_monitor.svg" width="24" alt=""> | **Add Particle Monitor**<br>“Particle tracking: record where particles cross a plane, with their energy and current” |

A probe is created at the domain centre and a snapshot on the XY plane through
it. What each monitor records is described in [Section 8.5](08-full-wave.md#85-monitors). The first six
monitor buttons are not greyed out in the static modes, although no static
solve has a time axis: they ignore point sources, waveguide ports, lumped ports and
probes, and print a warning naming what they ignored ([Chapter 9](09-electrostatic.md), [Chapter 10](10-magnetostatic.md)). A
magnetostatic run evaluates each Current Monitor once, as the loop integral of
the static H ([Section 10.7](10-magnetostatic.md#107-running-and-reading-the-inductance-matrix)). <kbd>Add Field Along Curve</kbd> is the reverse.
It is available only in electrostatic and particle tracking modes, and a
full-wave run ignores the monitor with a warning ([Section 9.6](09-electrostatic.md#96-fields-along-a-curve)).
<kbd>Add Particle Monitor</kbd> is available only in particle tracking mode
([Section 11.4](11-particle-tracking.md#114-the-particle-monitor)).

One energy monitor and one dissipation monitor are permitted per document. Both
buttons remain enabled, but a second press is refused with
`Wavesim: an energy monitor already exists.` or
`Wavesim: a dissipation monitor already exists.`

> [!CAUTION]
> **The voltage and current monitors have no panel**
>
> Either button creates the monitor in the tree and prints an instruction in
> the Report view; there is no panel to open. The path is set by **dragging a
> sketch from the model tree onto the monitor**:
>
> - voltage — an **open** curve. `V = ∫E·dl` runs from the curve's start to its
>   end.
> - current — a **closed** curve. `I = ∮H·dl` is positive by the right-hand
>   rule along the curve's direction.
>
> A monitor with no sketch dropped on it records nothing.
> <kbd>Add Field Along Curve</kbd> takes its curve the same way, or from a
> sketch selected before the button is pressed, but it does have a panel, which
> opens on a double-click ([Section 9.6](09-electrostatic.md#96-fields-along-a-curve)).

## 5.4 Solving

<a id="table-5-4"></a>
*Table 5.4: The Solving group.*

| | Button and its tooltip |
|:-:|---|
| <img src="../../Resources/icons/run.svg" width="24" alt=""> | **Run Simulation**<br>“Run the simulation out-of-process via the Wavesim solver and load the results” |
| <img src="../../Resources/icons/matrix.svg" width="24" alt=""> | **Port Matrix (Z / Y)**<br>“Run the solver once per selected port and extract the Z / Y matrix relating them” |
| <img src="../../Resources/icons/results_refresh.svg" width="24" alt=""> | **Refresh Results**<br>“Show the results of the running simulation so far in the Results tree (the run goes on)” |

<kbd>Run Simulation</kbd> performs four steps in order:

1. Where the document already has results on disk, it asks first:
   `Previous results for this document will be overwritten.`
   <kbd>Overwrite and Run</kbd> proceeds; Cancel allows the old results to be
   moved aside.
2. It turns the geometry into a grid, in a progress window with a Cancel
   button. When nothing that affects the grid has changed since the last run,
   it reuses the last one.
3. It starts the solver in a console window of its own, which shows its
   progress. **FreeCAD stays usable while the solver runs**, and closing the
   console window cancels the run.
4. When the run ends, it rebuilds the Results group and shows a **Wavesim Run
   Complete** summary.

A document with no body assigned to a material runs a small demo box instead.
[Section 8.6](08-full-wave.md#86-running-a-simulation) describes a run in detail. While a run is in progress,
<kbd>Run Simulation</kbd> is greyed out for that document.

<kbd>Refresh Results</kbd> is available only while a full-wave run is going in
a console window. It loads what the monitors have recorded so far into the
Results tree, without stopping the run ([Section 12.2](12-results.md#122-results-before-the-run-ends)). The same command is on
the right-click menu of the Results group.

<kbd>Port Matrix (Z / Y)</kbd> runs the solver **once per selected port**, and
therefore takes N times as long as a single run. It requires at least two ports
that record their own $V(t)$ and $I(t)$ — waveguide or lumped ports — and refuses
otherwise. A dialog selects the ports, after which the same overwrite question
is asked. The result is a **Port Matrix** group beside Results, holding a Z or
Y matrix rather than $S$-parameters ([Section A.3](a-advanced-features.md#a3-the-port-matrix-z--y)).

Four buttons remain enabled and refuse when pressed, each stating its reason in
the Report view: a second energy or dissipation monitor,
<kbd>Set Potential</kbd> with no PEC body, <kbd>Port Matrix (Z / Y)</kbd> with
fewer than two ports, and <kbd>Refine Body Mesh</kbd> on a body assigned to no
material.

## 5.5 Settings

<a id="table-5-5"></a>
*Table 5.5: The Settings group.*

| | Button and its tooltip |
|:-:|---|
| <img src="../../Resources/icons/agent_bridge.svg" width="24" alt=""> | **Agent Bridge On/Off**<br>“Let the Wavesim AI agent (VS Code, via MCP) drive this FreeCAD session. Listens on 127.0.0.1 only and needs the token from Wavesim -> Settings.” |
| <img src="../../Resources/icons/settings.svg" width="24" alt=""> | **Settings…**<br>“Configure the Wavesim solver interpreter and repository paths” |

<kbd>Agent Bridge On/Off</kbd> switches the Agent bridge on and off
([Section C.2](c-scripting-and-agent-bridge.md#c2-the-agent-bridge)). While it is on, the button is shown pressed and the status bar
reads `Agent bridge: ON`, followed by the address. <kbd>Settings…</kbd> opens
the Settings dialog ([Section 2.3](02-installation-and-setup.md#23-the-settings-dialog)). Neither requires a document, and neither is
ever greyed out.

## 5.6 The cross-section toolbar

The cross-section toolbar cuts the model open on a plane and draws the cell
grid on the cut, which is how the mesh is inspected against the geometry it is
meant to resolve. It carries two on/off buttons and three controls:

<a id="table-5-6"></a>
*Table 5.6: The cross-section toolbar's controls.*

| | Control | What it does |
|:-:|---|---|
| <img src="../../Resources/icons/cross_section.svg" width="24" alt=""> | **Cross Section On/Off** | Cuts the model on the plane, or restores it. |
| <img src="../../Resources/icons/cross_section_grid.svg" width="24" alt=""> | **Mesh Grid On/Off** | Draws the Domain's cell grid on the cut plane. |
| | Axis (`X`/`Y`/`Z`) | Which axis the cut plane is normal to. |
| | Position (mm) | Where the cut plane sits on that axis. |
| | <kbd>Flip</kbd> | Which half of the model is kept; the cut plane does not move. |

Both buttons remain available while a task panel is open, so the mesh can be
inspected while it is being edited in the Domain panel. The two buttons are
linked: the grid is drawn only on a cut, so switching the grid on switches the
cut on with it, and switching the cut off takes the grid down.

The cut plane is the domain's grid plane. There is one position, not two, and
moving the cut moves the drawn mesh with it. While the grid is on, only the
grid plane on the cut axis is drawn; switching the cut off hides all three. The
first cut in a document is normal to Z, through the middle of the domain. Axis,
position and Flip can be set before the cut is switched on, and are stored with
the document.

## 5.7 The chain toolbar

The chain toolbar creates and runs **chains**: several simulation documents
run together, joined at their chain-interface ports through a circuit
([Chapter 14](14-chaining.md)). Except for <kbd>New Chain</kbd>, its buttons
need a chain document to be active.

<a id="table-5-7"></a>
*Table 5.7: The chain toolbar.*

| | Button and its tooltip |
|:-:|---|
| <img src="../../Resources/icons/chain_new.svg" width="24" alt=""> | **New Chain**<br>“Create a chain document: several simulation documents run together, joined at their chain-interface ports through a circuit” |
| <img src="../../Resources/icons/chain_member.svg" width="24" alt=""> | **Add Chain Member**<br>“Add simulation documents (.FCStd) to the chain” |
| <img src="../../Resources/icons/chain.svg" width="24" alt=""> | **Edit Chain**<br>“Members, wiring, circuit and run settings of the chain” |
| <img src="../../Resources/icons/chain_run.svg" width="24" alt=""> | **Run Chain**<br>“Voxelise every member and run them together, joined by the chain's circuit” |
| <img src="../../Resources/icons/chain.svg" width="24" alt=""> | **Load Chain Results**<br>“Load the last chain run's results into the chain document, and into each member document that is open” |

**The cut itself.** Each visible solid is cut into a closed solid, with a
capped face where the plane passed, so a cut conductor reads as metal rather
than as a hollow shell. The status bar reports how many bodies were cut. A body
lying entirely on the discarded side is hidden, cut or not, and where the plane
lies beyond every body nothing remains to draw, as the Report view states.

**Its limits.** The cut is a view: a cut model runs exactly as an uncut one,
and the cut cannot enlarge the domain. It is not live, so geometry or mesh
edited while a cut is up appear when the cut is switched off and on again. It
does not survive closing the document, which reopens whole with the cut off.

Axis, position and Flip are not commands: they have no menu entry, no keyboard
shortcut, and FreeCAD's Customize dialog does not list them. The **cap style**
has no toolbar control at all. It is the Domain property `WavesimXSecStyle`, in
the property editor's Grid group: `Shaded` (the default) tints the cut face a
darker shade of the body's colour, `Hatched` draws cross-hatching over it, and
`Plain` leaves it in the body's colour.

[Contents](README.md) · Previous: [4 Quick start: three worked examples](04-quick-start.md) · Next: [6 The domain and the mesh](06-domain-and-mesh.md)
