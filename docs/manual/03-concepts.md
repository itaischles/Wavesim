[Contents](README.md) · Previous: [2 Installation and setup](02-installation-and-setup.md) · Next: [4 Quick start: three worked examples](04-quick-start.md)

# 3 Concepts and the document tree

## 3.1 The Simulation container and its groups

All objects the workbench adds to a document are held under a single
**Simulation** object in the model tree. <kbd>New Simulation</kbd> creates it
with this layout:

```
Simulation
├─ Domain
├─ Materials
│   ├─ Vacuum
│   └─ PEC
├─ Sources
├─ Monitors
├─ Results        (after a run)
└─ Port Matrix    (after a sweep)
```

- **Domain** — the box that is solved, its boundaries and its mesh. Exactly one
  exists, created with the Simulation and always listed first.
- **Materials** — one entry per material, with the bodies made of it nested
  beneath.
- **Sources** — point sources, waveguide and lumped ports, Gaussian beams, the
  magnetostatic Set Current loops and DC Current Ports, and Particle Sources.
- **Monitors** — everything that records during a run, Particle Monitors
  included.
- **Results** — what the last run produced.
- **Port Matrix** — the output of a <kbd>Port Matrix (Z / Y)</kbd> sweep.

A document holds a single Simulation; <kbd>New Simulation</kbd> is greyed out
once one exists. The Simulation is created with two materials, **Vacuum** and
**PEC**, and with the Domain background — the medium of every cell no body
fills — set to Vacuum.

Double-clicking **Simulation** opens its panel, which holds the settings that
apply to the whole run: the solver (`Full wave (FDTD)` by default,
`Electrostatic`, `Magnetostatic` or `Particle tracking`), the display units, the
maximum simulation time (default **2 ns**) and the maximum frequency (default
**1 GHz**).

Each run replaces the results of the previous one: <kbd>Run Simulation</kbd>
deletes the Results group and builds a new one. The Port Matrix group sits
beside Results rather than inside it, and is therefore left untouched by an
ordinary run. [Figure 3.1](#figure-3-1) shows a complete tree.

<a id="figure-3-1"></a>
<p align="center"><img src="images/model-tree-coax.png" width="404" alt="The model tree of the coax example after a run"></p>
<p align="center"><em>Figure 3.1: The model tree of the coax example after a run.</em></p>

## 3.2 Units: CAD length units and the solver's SI

The solver works in SI units (metres, seconds, hertz). The workbench converts
on export, so an SI length is never entered.

**Lengths.** FreeCAD stores every length in millimetres and displays it in the
property editor in the unit system selected in FreeCAD's preferences. **The
Wavesim panels always show lengths in millimetres**, irrespective of that
setting.

**Time and frequency.** Each Simulation has its own display units, set in its
panel: `s`, `ms`, `us`, `ns`, `ps`, `fs` for time (default **ns**) and `Hz`,
`kHz`, `MHz`, `GHz`, `THz` for frequency (default **GHz**). They are used by
every panel that shows a time or a frequency. Changing a unit re-expresses the
same physical value — 1.5 GHz becomes 1500 MHz — and has no effect on the run.

> [!CAUTION]
> **Expressions are evaluated in seconds and hertz**
>
> Behind the panels, times are stored in **seconds** and frequencies in
> **hertz**. An expression bound to one of these properties ([Section 3.4](#34-parametric-models-expressions-and-varsets)) is
> evaluated in those units, not in the unit the panel shows. An expression `8`
> on the maximum frequency means 8 Hz, not 8 GHz; write `8e9`. The property
> editor's tooltip on each such property says which unit it is in.

## 3.3 Automatic domain sizing

The domain is not drawn. It is the smallest box that contains:

- every body assigned to a material;
- every point source, and both ends of every lumped port;
- every voltage and current monitor path, and every snapshot plane;
- every Set Current curve and DC Current Port gap;

plus a **background spacing** set per face. The box is empty until a body is
assigned to a material, and is resized whenever a body is assigned, its
geometry edited, or an object placed outside the current box.

A body not assigned to a material takes no part in the simulation: it is
ignored by the domain and never reaches the solver. [Chapter 6](06-domain-and-mesh.md) covers the box,
its boundaries and its mesh in full.

## 3.4 Parametric models: expressions and VarSets

Any property that shows the `f(x)` button in FreeCAD's property editor can be
bound to an expression — a formula, or a parameter kept in a **VarSet**
(FreeCAD's variable set object). A single parameter can thereby drive a sweep:
bind several properties to the same VarSet parameter, change the parameter and
run again.

The following properties accept expressions:

- on the Simulation: `MaxTime` and `MaxFrequency`;
- on a material: `Eps`, `Mu` and `Sigma`;
- on a source or port drive: the waveform parameters, such as `Fmax`,
  `Amplitude`, `Frequency`, `RiseTime`.

An expression owns its property: it is re-evaluated at every recompute, so a
value typed into the panel would be discarded. A bound row is therefore
**greyed out**, with the expression named in its tooltip:

```
Driven by the expression '…'. Edit it in the property editor (the f(x) button); a value typed here would be overwritten on the next recompute.
```

Each run replaces the results of the previous one ([Chapter 13](13-workbench-and-solver.md)). Keeping the
results of two parameter values side by side therefore requires a saved copy
of the document for each.

[Contents](README.md) · Previous: [2 Installation and setup](02-installation-and-setup.md) · Next: [4 Quick start: three worked examples](04-quick-start.md)
