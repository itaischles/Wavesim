[Contents](README.md) · Previous: [3 Concepts and the document tree](03-concepts.md) · Next: [5 Command reference](05-command-reference.md)

# 4 Quick start: three worked examples

This chapter follows three short but complete paths through the workbench, one
for each solver: a coaxial line solved in full wave ([Section 4.1](#41-a-coaxial-line)), a
parallel-plate capacitor solved electrostatically ([Section 4.2](#42-a-parallel-plate-capacitor)), and a ring
with a resistor solved magnetostatically ([Section 4.3](#43-a-ring-with-a-resistor)). Each is worked through
in the order of [Figure 1.2](01-introduction.md#figure-1-2), each step names the section that covers it in
depth, and each has a result that is checked against an analytic value. The
finished documents, saved without results, are `manual_coax.FCStd`,
`manual_capacitor.FCStd` and `manual_inductor.FCStd` in the
[examples](examples/) folder beside this manual (`docs/manual/examples` in the
Wavesim folder).

## 4.1 A coaxial line

The first model is a 60 mm air-filled coaxial line, terminated at both ends by
waveguide ports and driven with a pulse over 0–8 GHz.

A coaxial line is used for two reasons. Its cross-section carries a pure TEM
mode whose characteristic impedance follows from the radii alone, so the
workbench can be checked against an analytic value at two independent points:
the mode solver, before any time stepping, and the impedance recovered from the
full-wave run. And it is the geometry on which the default mesh fails, for a
reason that applies to every transmission line ([Section 4.1.3](#413-the-mesh)).

The results of this example will be compared to the analytic answer. For an
air line of inner radius $a$ and outer radius $b$,

```math
Z_0 = \frac{\eta_0}{2\pi}\ln(b/a) = 49.94\ \Omega \qquad (b/a = 2.3).
```

### 4.1.1 The model

1. **Draw the geometry.** In FreeCAD's Part workbench, create a `Cylinder` of
   radius **3.0 mm** and height **60 mm**, and a `Tube` of inner radius
   **6.9 mm**, outer radius **11.0 mm** and the same height, both at the
   origin. Name them `Inner` and `Outer` ([Figure 4.1](#figure-4-1)). Save the document: the
   run folder is named after the file ([Section 12.2](12-workbench-and-solver.md#122-what-is-written-to-disk)).
2. **Create the simulation.** Switch to the Wavesim workbench and press
   <kbd>New Simulation</kbd>. The Simulation appears in the tree with its
   Domain, its groups and the materials **Vacuum** and **PEC** ([Section 3.1](03-concepts.md#31-the-simulation-container-and-its-groups)).
3. **Assign both bodies to PEC.** Drag `Inner` and `Outer` in the model tree
   and drop them onto **PEC**, beneath which they are then listed
   ([Figure 4.4](#figure-4-4)). The domain sizes itself to the two solids ([Section 3.3](03-concepts.md#33-automatic-domain-sizing)). In
   the Domain panel, set the four X and Y faces to `PEC` ([Section 6.2](06-domain-and-mesh.md#62-boundary-conditions)). The
   ports below take the two Z faces.
4. **Set the frequency band.** Double-click **Simulation** and set
   `Max frequency:` to **8 GHz**, leaving `Max simulation time:` at **2 ns**
   and the solver at `Full wave (FDTD)` ([Figure 4.3](#figure-4-3)). The panel reports the
   resulting `Time steps:`. Conformal (cut-cell) PEC conductors is on by
   default and is left on ([Section 7.4](07-materials.md#74-conformal-pec-and-subpixel-smoothing)).

<a id="figure-4-1"></a><a id="figure-4-2"></a>
<table>
<tr>
<td align="center" width="50%"><img src="images/coax-solids.png" width="157" alt="The two solids"><br><em>Figure 4.1: The two solids.</em></td>
<td align="center" width="50%"><img src="images/coax-domain-and-ports.png" width="206" alt="The model with its domain box and both port planes"><br><em>Figure 4.2: The model with its domain box and both port planes.</em></td>
</tr>
</table>

### 4.1.2 The ports

A **waveguide port** terminates a domain face with the mode of the PEC
cross-section on that face. It launches that mode inward and absorbs what
returns, so no absorbing boundary is needed on that face ([Section 8.3](08-full-wave.md#83-waveguide-ports)).

1. **Add the driven port.** Press <kbd>Add Waveguide Port</kbd>. In its panel
   ([Figure 4.5](#figure-4-5)) set `Port face:` to `Z min (z0)`, tick **Drive** on the `Inner`
   row and choose the `Gaussian Pulse` waveform at amplitude **1.0**. The panel
   names the reference conductor below the table: `Outer` touches the edge of
   the solve region, so it is ground and carries no mode of its own.
2. **Set the waveform's band.** Set the panel's own `Max frequency:` to
   **8 GHz**.
3. **Add the terminating port.** Press <kbd>Add Waveguide Port</kbd> again, set
   `Port face:` to `Z max (z1)` and leave **Drive** unticked. An undriven waveguide
   port is a pure absorber, and it still terminates its face. [Figure 4.2](#figure-4-2) shows
   both planes, with arrows in the direction each mode enters the domain.

<a id="figure-4-3"></a><a id="figure-4-4"></a>
<table>
<tr>
<td align="center" width="50%"><img src="images/coax-simulation-panel.png" width="349" alt="The Simulation panel"><br><em>Figure 4.3: The Simulation panel, with the band set to 8 GHz.</em></td>
<td align="center" width="50%"><img src="images/coax-tree-pec.png" width="300" alt="The tree after both bodies are assigned to PEC"><br><em>Figure 4.4: The tree after both bodies are assigned to PEC.</em></td>
</tr>
</table>

### 4.1.3 The mesh

Press <kbd>Compute Mode</kbd> at the foot of the port panel. The mode solver
solves the two-dimensional electrostatic problem on the port plane alone and
reports $Z_0$ without an FDTD run, so a mesh can be assessed before the full
simulation is run.

At the default `Resolution:` of 20 cells per wavelength it reports
**52.87 Ω**, 6% above the analytic value. At 8 GHz the wavelength is 37 mm,
which puts about seven cells across the 13.8 mm bore and only two in the gap
between the conductors ([Figure 4.6](#figure-4-6)). A transmission line is electrically small
across its axis, so a mesh derived from the wavelength does not resolve the
cross-section that carries the mode.

<a id="figure-4-5"></a>
<p align="center"><img src="images/waveguide-port-panel.png" width="404" alt="The Waveguide Port panel"></p>
<p align="center"><em>Figure 4.5: The Waveguide Port panel on the Z min face. <code>Drive:</code> selects a waveform or an external SPICE circuit; the table lists one row per conductor on the plane.</em></p>

Select `Inner` and press <kbd>Refine Body Mesh</kbd>, then do the same with
`Outer`. Ask for **12** cells across `Inner` in X and Y and **44** across
`Outer`, which puts 0.5 mm cells across the bore. The request is a lower bound:
the mesher also lays grid planes on the faces the body itself presents, and the
bore wall of `Outer` is one of them, so the 44 requested across its span are
delivered as 46 ([Section 6.6](06-domain-and-mesh.md#66-refining-one-body)). <kbd>Compute Mode</kbd> now reports
**50.17 Ω**, within 0.5% of the analytic value.

The two mode pictures differ in more than smoothness. At 20 cells per
wavelength the bore is an octagon, and the potential falls from the inner
conductor to the shield in about two cells; the refined mesh resolves the
circular boundary and the $1/r$ field between the conductors ([Figure 4.7](#figure-4-7)).
$Z_0$ is an integral over that field, which is why a cross-section resolved to
a few cells is already 6% out. [Table 4.1](#table-4-1) adds two uniformly finer meshes.

<a id="figure-4-6"></a><a id="figure-4-7"></a>
<table>
<tr>
<td align="center" width="50%"><img src="images/coax-mode-20-cells.png" width="349" alt="Mode at 20 cells per wavelength"><br><em>Figure 4.6: 20 cells/λ: about two cells between the conductors, Z<sub>0</sub> = 52.87 Ω.</em></td>
<td align="center" width="50%"><img src="images/coax-mode-refined.png" width="349" alt="Mode on the refined mesh"><br><em>Figure 4.7: Refined: 0.5 mm cells, Z<sub>0</sub> = 50.17 Ω.</em></td>
</tr>
</table>

<a id="table-4-1"></a>
*Table 4.1: $Z_0$ against mesh, from <kbd>Compute Mode</kbd>.*

| Mesh | Grid | Cells | $Z_0$ (Ω) | Error |
|---|--:|--:|--:|--:|
| 20 cells/λ | 11 × 11 × 32 | 3,872 | 52.87 | +5.87% |
| 40 cells/λ | 22 × 22 × 64 | 30,976 | 49.61 | −0.66% |
| 80 cells/λ | 44 × 44 × 128 | 247,808 | 49.93 | −0.02% |
| 20 cells/λ + refinement | 46 × 46 × 32 | 67,712 | 50.17 | +0.46% |

The first three rows converge to the analytic value, reaching 0.02% at 80 cells
per wavelength. The refined mesh comes within 0.5% with 3.7 times fewer cells
than that, because its fine cells lie only across the line, where the field
varies fastest.

Refinement saves cells but hardly any time steps: the time step follows the
smallest cell anywhere in the grid, so it falls as soon as 0.5 mm cells exist.
The refined mesh runs 1,927 steps against 2,181 at 80 cells per wavelength, 12%
fewer, while its cell count is 3.7 times smaller ([Section 6.8](06-domain-and-mesh.md#68-the-cost-of-a-fine-cell)).

### 4.1.4 The run

1. **Add a snapshot monitor.** Press <kbd>Add Snapshot</kbd>, set `Field:` to
   `E`, `Slice plane:` to `XZ` at offset **0** and `Record every:` to about
   **0.02 ns**. The panel converts that to a step count and a frame count
   ([Section 8.5](08-full-wave.md#85-monitors)).
2. **Add an energy monitor.** Press <kbd>Add Energy Monitor</kbd> and leave it
   on the interior of the domain. It records the total electromagnetic energy
   at every step, from which the decay of the excitation can be read
   afterwards.
3. **Run.** Press <kbd>Run Simulation</kbd>. The solver runs in a console
   window of its own, which shows its progress; FreeCAD stays usable meanwhile
   ([Section 8.6](08-full-wave.md#86-running-a-simulation)). The summary window ([Figure 4.8](#figure-4-8)) reports the grid, the time
   step, the step count and the wall time.
4. **Read the results.** The Results group holds one entry per monitor, and a
   group per port containing its mode shape, its voltage and current, and
   $Z(f)$ ([Chapter 11](11-results.md)).

The port's group in Results holds $Z(f)$, which is not a separate measurement:
the port records the modal voltage and current on its plane at every step, and
the entry is the ratio of their Fourier transforms over the band the pulse
carried ([Section 11.4](11-results.md#114-frequency-domain-impedance)). A single run therefore gives the impedance across
0–8 GHz.

The full-wave $|Z(f)|$ ([Figure 4.9](#figure-4-9)) lies between 50.1 and 51.0 Ω across that
band, at a phase of a few degrees: the flat, real impedance of a matched line.
The range contains the 50.17 Ω the mode solver reported on the same mesh, and
sits 0.3–2% above the analytic 49.94 Ω. The ripple has a period of about
2.5 GHz $= c/(2 \times 60\ \mathrm{mm})$, the round-trip resonance of the
60 mm line rather than numerical noise: the two port planes are not perfectly
matched to each other, and what little they reflect interferes along the line.

<a id="figure-4-8"></a><a id="figure-4-9"></a>
<table>
<tr>
<td align="center" width="50%"><img src="images/run-summary.png" width="349" alt="The run summary"><br><em>Figure 4.8: The run summary.</em></td>
<td align="center" width="50%"><img src="images/coax-impedance-bode.png" width="349" alt="Z(f) at port 1, Bode view"><br><em>Figure 4.9: Z(f) at port 1, Bode view.</em></td>
</tr>
</table>

A run always ends at the maximum simulation time, whatever the fields are
doing; the energy monitor is what distinguishes a run that ended with the
domain empty from one cut off while it still held energy. Here its entry falls
from a peak of 7.7 × 10<sup>−13</sup> J, as the pulse enters, to
1.8 × 10<sup>−23</sup> J at 2 ns — eleven orders of magnitude, so the pulse
left through the ports and nothing is still ringing in the domain. An energy
that levels off instead indicates a field still trapped in the domain, which
truncates the transform and makes $Z(f)$ unreliable at the low end
([Section 8.6](08-full-wave.md#86-running-a-simulation)).

[Chapter 6](06-domain-and-mesh.md) covers the mesh controls used here, [Chapter 8](08-full-wave.md) the ports and
monitors, and [Chapter 11](11-results.md) the result windows.

## 4.2 A parallel-plate capacitor

The second model is two square plates, each 10 × 10 × 1 mm, facing each other
across a 1.0 mm vacuum gap centred on $z = 0$ ([Figure 4.10](#figure-4-10)). The textbook
answer is

```math
C = \varepsilon_0 \frac{A}{d} = \frac{8.854\times 10^{-12} \cdot 10^{-4}}{10^{-3}} = 0.885\ \mathrm{pF}
```

That formula is a lower bound. It assumes the field stops at the plate edges;
in fact the field bulges past them, and this fringing field stores extra
charge. The size of that excess is what the solve provides and a hand
calculation cannot.

### 4.2.1 The model

1. **Draw the geometry.** In a new document, create two Part boxes of
   **10 × 10 × 1 mm**: `Bottom` at (−5, −5, −1.5) mm and `Top` at
   (−5, −5, 0.5) mm. Save the document.
2. **Create the simulation.** Press <kbd>New Simulation</kbd>, double-click
   **Simulation** and set `Solve:` to `Electrostatic`. The panel hides the time
   and frequency rows and shows `Extract the capacitance matrix`, which is on
   by default ([Section 9.2](09-electrostatic.md#92-switching-modes-and-what-changes)).
3. **Assign both plates to PEC.** Drag both boxes onto **PEC**. The cell size
   becomes 0.1 mm: the thinnest dimension of any body, the 1 mm plate
   thickness, divided by the default 10 cells per feature ([Section 6.4](06-domain-and-mesh.md#64-what-sets-the-cell-size)).
4. **Clear the plates from the box.** In the Domain panel, set the background
   spacing to **3 mm** on all faces and leave every face on `Ground`. A plate
   touching a Ground face would be shorted to it ([Section 9.4](09-electrostatic.md#94-boundaries-and-mesh-in-electrostatic-mode)). This gives a
   160 × 160 × 90 grid of 2.3 M cells.

<a id="figure-4-10"></a>
<p align="center"><img src="images/plates.png" width="331" alt="The two plates"></p>
<p align="center"><em>Figure 4.10: The two plates.</em></p>

### 4.2.2 The potentials and monitors

1. **Set the potentials.** Press <kbd>Set Potential</kbd>, set `Top` to
   `Potential` at 1 V and `Bottom` to `Potential` at 0 V, and press OK
   ([Section 9.3](09-electrostatic.md#93-conductor-conditions-the-set-potential-panel)).
2. **Add two snapshot monitors.** Press <kbd>Add Snapshot</kbd> twice, both on
   the `XZ` plane at offset **0**, one with `Field:` set to `phi` and the other
   to `E`.

### 4.2.3 The run

Press <kbd>Run Simulation</kbd>. The Results group gains the two slices and a
**Capacitance matrix** entry, which opens the window of [Figure 4.11](#figure-4-11)
([Section 9.5](09-electrostatic.md#95-running-and-reading-the-capacitance-matrix)).

<a id="figure-4-11"></a>
<p align="center"><img src="images/capacitance-window.png" width="551" alt="The capacitance window"></p>
<p align="center"><em>Figure 4.11: The capacitance window for the parallel-plate capacitor.</em></p>

The window gives the **mutual** capacitance between the plates as
**1.024 pF**, 16% above $\varepsilon_0 A/d$. The Maxwell diagonal, 1.742 pF for
`Top`, is not the capacitor: it adds the 0.72 pF between `Top` and the grounded
box ([Section 9.1](09-electrostatic.md#91-the-static-problem-and-capacitance)).

The slices can be checked by eye. In [Figure 4.12](#figure-4-12), φ falls linearly from 1 V to
0 V across the gap and wraps around the plate ends, and the field lines leave
`Top` for `Bottom` and for the box. In [Figure 4.13](#figure-4-13) the field in the gap is a
flat 1 V / 1 mm = 1000 V/m, and above `Top` about 330 V/m: 1 V over the 3 mm
to the grounded lid. Below `Bottom` it is close to zero, because that plate and
the floor are both at 0 V. The field peaks at the plate corners, where it is
singular in theory and limited in practice by the mesh. The field energy in the
window's header, 0.871 pJ, equals $\frac{1}{2} Q_{\mathrm{Top}} V_{\mathrm{Top}}$
to the last digit.

<a id="figure-4-12"></a><a id="figure-4-13"></a>
<table>
<tr>
<td align="center" width="50%"><img src="images/plates-phi.png" width="349" alt="The potential on the XZ plane"><br><em>Figure 4.12: The potential φ on the XZ plane through the centre, with its field lines.</em></td>
<td align="center" width="50%"><img src="images/plates-e.png" width="349" alt="The field magnitude on the XZ plane"><br><em>Figure 4.13: The field magnitude |E| on the same plane.</em></td>
</tr>
</table>

### 4.2.4 The mesh

Running the same document at three resolutions shows whether 1.024 pF belongs
to the mesh or to the geometry ([Table 4.2](#table-4-2)):

<a id="table-4-2"></a>
*Table 4.2: Mutual capacitance against resolution, parallel-plate example.*

| Resolution | Grid | Cells | Mutual C | vs. $\varepsilon_0 A/d$ |
|--:|--:|--:|--:|--:|
| 5 | 80 × 80 × 45 | 0.29 M | 1.030 pF | +16.4% |
| 10 | 160 × 160 × 90 | 2.3 M | 1.024 pF | +15.6% |
| 15 | 237 × 237 × 130 | 7.3 M | 1.022 pF | +15.4% |

The value falls steadily, and ever more slowly, towards about **1.020 pF**: a
15% fringing correction, which the default resolution reaches to within 0.4%.
The closed form is not wrong; it describes a simpler configuration than these
plates.

Unlike the coax, this model needs no refinement. The plates lie exactly on grid
lines, so the Report view states that conformal PEC is not in effect: no cell
is cut, and the staircase is already exact ([Section 7.4](07-materials.md#74-conformal-pec-and-subpixel-smoothing)).

[Chapter 9](09-electrostatic.md) covers the electrostatic solver, the Set Potential panel and the
capacitance window in full.

## 4.3 A ring with a resistor

The third model is a square ring of PEC, 30 mm on a side with a 3 × 3 mm
cross-section ([Figure 4.14](#figure-4-14)). A 1.5 mm gap in one side holds a **Current
Port**, which drives a DC current around the ring. A 9 mm gap in the opposite
side is filled with a carbon block of $\sigma = 100$ S/m, whose resistance
follows from its dimensions:

```math
R = \frac{\ell}{\sigma A} = \frac{9\ \mathrm{mm}}{100\ \mathrm{S/m} \times 9\ \mathrm{mm}^2} = 10\ \Omega
```

The run must reproduce that value. The inductance has no such closed form, and
it depends on how far away the walls of the box are; the second half of the
example measures that.

### 4.3.1 The model

1. **Draw the geometry.** In a new document, create a **30 × 30 × 3 mm** Part
   box at the origin and cut a **24 × 24 × 3 mm** box at (3, 3, 0) mm out of
   it. Cut the port gap out of the left side, from y = 14.25 to 15.75 mm, and
   the resistor gap out of the right side, from y = 10.5 to 19.5 mm. Name the
   result `Ring`. Create a **3 × 9 × 3 mm** box at (27, 10.5, 0) mm,
   `Resistor`, which fills the second gap. Save the document.
2. **Create the simulation.** Press <kbd>New Simulation</kbd>, double-click
   **Simulation** and set `Solve:` to `Magnetostatic`.
   `Extract the inductance matrix` is on by default ([Section 10.2](10-magnetostatic.md#102-switching-modes-and-what-changes)).
3. **Assign the materials.** Drag `Ring` onto **PEC**. Press
   <kbd>New Material</kbd>, name it **Carbon**, set `Conductivity (S/m):` to
   100 and `Carries current:` to `Conductor`, and drag `Resistor` onto it. At
   100 S/m the default, `Auto`, would leave the block out of the circuit
   ([Section 10.5](10-magnetostatic.md#105-conductors-and-resistors)).
4. **Set the box.** In the Domain panel, set the background spacing to
   **6 mm** on all faces and leave every face on `Flux wall` ([Section 10.6](10-magnetostatic.md#106-boundaries-and-box-size)).

<a id="figure-4-14"></a>
<p align="center"><img src="images/ring.png" width="514" alt="The ring"></p>
<p align="center"><em>Figure 4.14: The ring. The port gap is on the left, its face B tinted red; the carbon block is on the right, inside the circle of the current monitor.</em></p>

### 4.3.2 The port and monitors

1. **Add the port.** Select the end face of the ring at y = 14.25 mm and,
   holding Ctrl, the one at y = 15.75 mm, and press
   <kbd>Add DC Current Port</kbd>. Keep `Drive:` at `Current` and `Current:` at
   1 A ([Section 10.4](10-magnetostatic.md#104-currents-through-a-conductor-the-dc-current-port)).
2. **Add a current monitor.** Draw a circle of 3 mm radius around the block,
   normal to y and centred on (28.5, 15, 1.5) mm. Press
   <kbd>Add Current Monitor</kbd> and drag the circle onto it.
3. **Add two snapshot monitors.** Press <kbd>Add Snapshot</kbd> twice, both on
   the `XY` plane at offset **1.5 mm**, one with `Field:` set to `B` and the
   other to `J`.

### 4.3.3 The run

Press <kbd>Run Simulation</kbd>. At the default resolution the cells are
0.3 mm and the grid has 1.2 M of them. The **Inductance matrix** entry in
Results ([Section 10.7](10-magnetostatic.md#107-running-and-reading-the-inductance-matrix)) reports $R$ = **10.000 Ω**, equal to $\ell/(\sigma A)$
to every printed digit, and an inductance of 31.95 nH. The current monitor
reads −1.006 A: the port's 1 A, negative because the block carries it in −y,
and 0.6% off because the circle does not follow the grid. The field energy,
15.98 nJ, is $\frac{1}{2} L I^2$.

Setting the port's `Drive:` to `Voltage`, at 1 V, gives $I = V/R$ = 0.100 A.
The energy is a hundred times smaller, and $R$ and $L$ are unchanged.

The slices show the two kinds of conductor ([Figure 4.15](#figure-4-15) and [Figure 4.16](#figure-4-16)). PEC
expels the field, and its current flows on the surface, so J shows nothing in
the ring and B is strongest just inside it. In the block the 1 A spreads evenly
over the 3 × 3 mm section, 1.1 × 10<sup>5</sup> A/m<sup>2</sup>, with the
arrows pointing along −y, and B falls through zero near the block's centre. The
port gap carries the source current in the same way.

<a id="figure-4-15"></a><a id="figure-4-16"></a>
<table>
<tr>
<td align="center" width="50%"><img src="images/ring-b.png" width="349" alt="|B| on the mid-plane of the ring"><br><em>Figure 4.15: |B| on the mid-plane of the ring, in the 24 mm box used below. The PEC is masked white.</em></td>
<td align="center" width="50%"><img src="images/ring-j.png" width="349" alt="|J| on the mid-plane of the ring"><br><em>Figure 4.16: |J| on the same plane, with Vectors on.</em></td>
</tr>
</table>

### 4.3.4 The box

The 31.95 nH belongs to **this box**. With every face on `Symmetry` the same
run gives 58.4 nH, nearly twice as much: a flux wall lowers an inductance and a
symmetry wall raises it, and the free-space value lies between the two
([Section 10.6](10-magnetostatic.md#106-boundaries-and-box-size)). The remedy is a larger box. To afford one, set the Domain's
`Resolution:` to 2, which makes the background cell 1.5 mm, and keep 0.3 mm
cells on the two bodies with <kbd>Refine Body Mesh</kbd>: 100 × 100 × 10 cells
across `Ring` and 10 × 30 × 10 across `Resistor` ([Section 6.6](06-domain-and-mesh.md#66-refining-one-body)). [Table 4.3](#table-4-3) gives
the result; $R$ is 10.000 Ω in every row.

<a id="table-4-3"></a>
*Table 4.3: The ring's inductance against the background spacing, on the graded mesh.*

| Spacing | Cells | Flux wall | Symmetry | Difference |
|--:|--:|--:|--:|--:|
| 6 mm | 0.31 M | 30.30 nH | 60.86 nH | 101% |
| 12 mm | 0.47 M | 37.45 nH | 48.48 nH | 29% |
| 24 mm | 0.90 M | 41.07 nH | 43.78 nH | 6.6% |
| 48 mm | 2.28 M | 42.17 nH | 42.66 nH | 1.2% |

At 48 mm the walls confine the free-space value to between 42.2 and 42.7 nH.
The mesh adds an error of similar size: in the 24 mm box with flux walls,
conductor cells of 0.6, 0.3 and 0.15 mm give 40.75, 41.07 and 41.21 nH, a
sequence that puts the 0.3 mm mesh about 0.6% low. Together they give the
ring's inductance as about **42.7 nH**, to 1%.

The 6 mm row differs by about 5% from the 31.95 and 58.4 nH of the uniform
mesh, although the conductors are meshed alike. A static solve ends one grid
line short of the box on the high side of each axis ([Section 10.6](10-magnetostatic.md#106-boundaries-and-box-size)), and with
1.5 mm background cells that brings three walls of so small a box noticeably
closer.

The saved document holds the 24 mm box with flux walls. [Chapter 10](10-magnetostatic.md) covers the
magnetostatic solver, its sources and the inductance window in full.

[Contents](README.md) · Previous: [3 Concepts and the document tree](03-concepts.md) · Next: [5 Command reference](05-command-reference.md)
