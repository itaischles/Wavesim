[Contents](README.md) · Next: [2 Installation and setup](02-installation-and-setup.md)

# 1 Introduction

## 1.1 What the workbench does, in a nutshell

The Wavesim workbench turns FreeCAD solids into an electromagnetic simulation.
You assign a material to each body, say where the simulated region ends, place
sources and monitors, and press <kbd>Run Simulation</kbd>, all from the
toolbar of [Figure 1.1](#figure-1-1). The Wavesim solver performs the computation, and the
results are returned to the FreeCAD document tree as plots and tables.

This manual is written for a physicist. It assumes knowledge of (among others):
Maxwell's equations, complex impedance and Fourier transforms, and explains the
numerical methods as far as is required to judge a result. Boxes marked **The
physics (skippable)** can be skipped without losing the thread. **Caution**
boxes mark common mistakes that give a wrong answer without an error. [Chapter 4](04-quick-start.md)
works through three complete examples step by step, one for each field solver,
and [Chapter 11](11-particle-tracking.md) a fourth, for particle tracking. A
model can also be built from FreeCAD's Python console, or by an AI agent,
through the scripting API of [Appendix C](c-scripting-and-agent-bridge.md).

<a id="figure-1-1"></a>
<p align="center"><img src="images/toolbar-groups.png" width="735" alt="The Wavesim toolbar, in its five groups"></p>
<p align="center"><em>Figure 1.1: The Wavesim toolbar, in its five groups. <a href="05-command-reference.md">Chapter 5</a> describes every button.</em></p>

## 1.2 Front end and solver: the mental model

The workbench (front end) and the Wavesim solver (back end) are separate
programs that communicate through files on disk.

The workbench lives inside FreeCAD. It knows about geometry, materials, ports
and monitors; it does *no* physics. The solver is bundled with the workbench, in
its `solver` folder, but runs in a Python of its own. It knows nothing about
FreeCAD, CAD geometry or the user interface. It is handed a grid, some material
arrays and a list of what to record, and it solves Maxwell's equations on that
grid.

Each runs in its own Python; hence the two Python installations
([Chapter 2](02-installation-and-setup.md)) and the run folder left on disk ([Chapter 13](13-workbench-and-solver.md)). This manual is about
the front end: what you do in FreeCAD and how to use the workbench.

## 1.3 The solvers

The workbench currently offers four solver modes, selected with `Solve:` in the
Simulation panel. All four act on the same geometry, materials and mesh.

**Full wave (FDTD)**, the default, solves Maxwell's equations in the time
domain ([Chapter 8](08-full-wave.md)). Excitation by a short pulse yields the response over a
broad frequency band in a single run.

**Electrostatic** solves $\nabla\cdot(\varepsilon\nabla\varphi)=0$ for
conductors held at fixed potentials or charges, and returns the potential, the
field, the conductor charges and the capacitance matrix ([Chapter 9](09-electrostatic.md)).

**Magnetostatic** solves
$\nabla\times(\mu^{-1}\nabla\times\boldsymbol{A})=\boldsymbol{J}$ for DC
currents set around curves or driven through conductors, and returns the
magnetic field, the circuits' resistances and the inductance matrix
([Chapter 10](10-magnetostatic.md)).

**Particle tracking** follows steady beams of electrons, protons or ions
through the electrostatic field of the conductors and the magnetic field of
current loops, including the beam's own space charge, and returns the
trajectories and the current and power each electrode collects
([Chapter 11](11-particle-tracking.md)).

Toolbar buttons that do not apply to the selected solver are greyed out
([Section 5.2](05-command-reference.md#52-sources-and-ports)).

## 1.4 The workflow at a glance

Every simulation follows the same steps ([Figure 1.2](#figure-1-2)). Steps 1–3 are done once
for a model. You will usually go round steps 4–8 several times, refining the
mesh until the answer stops changing. The mesh is the step most likely to give
a wrong answer without any warning: a transmission line, for example, needs
more cells across its cross-section than its wavelength alone asks for.
[Chapter 4](04-quick-start.md) shows this happening, and [Chapter 6](06-domain-and-mesh.md) explains the controls that fix
it.

<a id="figure-1-2"></a>

```mermaid
flowchart TB
    subgraph R1[" "]
        direction LR
        S1["<b>1 Geometry</b><br/>Draw or import the<br/>solids in FreeCAD.<br/><i>FreeCAD</i>"]
        S2["<b>2 New Simulation</b><br/>Creates the Simulation<br/>and its Domain.<br/><i>Ch. 3, 5</i>"]
        S3["<b>3 Materials</b><br/>Drag each body onto<br/>its material.<br/><i>Ch. 7</i>"]
        S4["<b>4 Domain and mesh</b><br/>Set spacing, boundaries,<br/>resolution.<br/><i>Ch. 6</i>"]
        S1 --> S2 --> S3 --> S4
    end
    subgraph R2[" "]
        direction RL
        S5["<b>5 Excitation</b><br/>Sources and ports,<br/>potentials, currents<br/>or emitters.<br/><i>Ch. 8–11</i>"]
        S6["<b>6 Monitors</b><br/>Say what to record,<br/>and where.<br/><i>Ch. 8–11</i>"]
        S7["<b>7 Run</b><br/>Press Run Simulation.<br/><i>Ch. 8–11, 13</i>"]
        S8["<b>8 Results</b><br/>Open the entries in<br/>the Results group.<br/><i>Ch. 12</i>"]
        S5 --> S6 --> S7 --> S8
    end
    R1 --> R2
    style R1 fill:none,stroke:none
    style R2 fill:none,stroke:none
    classDef cad fill:#f3f4f6,stroke:#6b7280,color:#1c1f23
    classDef setup fill:#f3f4f6,stroke:#2f6fb0,color:#1c1f23
    classDef drive fill:#f3f4f6,stroke:#c9741a,color:#1c1f23
    classDef measure fill:#f3f4f6,stroke:#2a9d7f,color:#1c1f23
    class S1 cad
    class S2,S3,S4,S7 setup
    class S5 drive
    class S6,S8 measure
```

<p align="center"><em>Figure 1.2: The workflow, and the chapter that covers each step.</em></p>

[Contents](README.md) · Next: [2 Installation and setup](02-installation-and-setup.md)
