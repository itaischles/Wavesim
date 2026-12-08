[Contents](README.md) · Previous: [9 Electrostatic simulations](09-electrostatic.md) · Next: [11 Results and post-processing](11-results.md)

# 10 Magnetostatic simulations

A magnetostatic run finds the steady magnetic field of DC currents, and the
inductances and resistances of the circuits that carry them. Like an
electrostatic run it uses the same document, geometry, materials and mesh as a
full-wave run, has no time axis and no absorber, and finds the field in a
single solve. The currents are set in two ways: around a closed curve in space
([Section 10.3](#103-currents-around-a-curve-set-current)), or across a gap in a conductor, returning through the conductor
itself ([Section 10.4](#104-currents-through-a-conductor-the-dc-current-port)). [Section 4.3](04-quick-start.md#43-a-ring-with-a-resistor) works through a ring with a resistor from
start to finish.

## 10.1 The static magnetic problem and inductance

> [!NOTE]
> **The physics (skippable): the vector potential, two kinds of conductor, the inductance matrix**
>
> With nothing changing in time, $\nabla\cdot\boldsymbol{B} = 0$ makes the
> field the curl of a vector potential,
> $\boldsymbol{B} = \nabla\times\boldsymbol{A}$, and Ampère's law becomes
>
> ```math
> \nabla\times\left(\frac{1}{\mu}\nabla\times\boldsymbol{A}\right) = \boldsymbol{J}
> ```
>
> solved on the same grid as a full-wave run. $\boldsymbol{J}$ is the imposed
> DC current density. Only the curl of $\boldsymbol{A}$ is physical; the solve
> fixes the rest of it internally, so a picture of $\boldsymbol{A}$ shows one
> of many equivalent choices.
>
> A conductor is one of two kinds. **PEC expels the field**: no flux enters it,
> the current it carries flows on its surface, and the inductance found is the
> **external** one, the high-frequency limit in which the skin depth is
> negligible. A **conductive body** of finite σ carries its DC current through
> its whole cross-section, so the field also fills it. The inductance then
> includes the **internal** part, the DC value, and the body has a DC
> resistance. These are two different inductances of one circuit, not two
> estimates of one number. A round wire's internal inductance is $\mu_0/8\pi$
> per unit length, 50 nH/m.
>
> **The inductance matrix** links the flux each source links to the currents
> of all of them:
>
> ```math
> \Phi_i = \sum_j L_{ij} I_j, \qquad W = \frac{1}{2}\sum_{ij} I_i L_{ij} I_j
> ```
>
> $L_{ii}$ is a source's self-inductance and $L_{ij}$ the mutual inductance,
> the flux source $i$ links per ampere in source $j$; the matrix is symmetric.
> The **coupling coefficient** $k_{ij} = L_{ij}/\sqrt{L_{ii}L_{jj}}$ lies
> between −1 and 1. The field energy
> $W = \frac{1}{2}\int \boldsymbol{B}\cdot\boldsymbol{H}\, dV$ is computed
> independently of the matrix, a check on any run.
>
> A current around a curve of zero thickness has an infinite self-inductance:
> the field diverges as $1/r$ at the curve. On the grid it behaves like a wire
> a fraction of a cell thick, so its self-inductance grows as the mesh is
> refined. Its **mutual** inductance with other sources is unaffected.

## 10.2 Switching modes, and what changes

Set `Solve:` to `Magnetostatic` in the Simulation panel ([Section 3.1](03-concepts.md#31-the-simulation-container-and-its-groups)). As in
electrostatic mode, the panel hides the time rows and the maximum frequency,
and it shows the checkbox `Extract the inductance matrix`, on by default.
[Table 10.1](#table-10-1) lists the other differences.

<a id="table-10-1"></a>
*Table 10.1: What differs between a full-wave and a magnetostatic run.*

| | Full wave | Magnetostatic |
|---|---|---|
| Box faces | PML or PEC | Flux wall or Symmetry ([Section 10.6](#106-boundaries-and-box-size)) |
| Absorber | a PML layer inside the box | none |
| Cell size from | cells per wavelength at the max frequency | cells across the thinnest feature, as in electrostatics ([Section 9.4](09-electrostatic.md#94-boundaries-and-mesh-in-electrostatic-mode)) |
| Driven by | sources and ports | <kbd>Set Current</kbd> loops and DC Current Ports ([Section 10.3](#103-currents-around-a-curve-set-current), [Section 10.4](#104-currents-through-a-conductor-the-dc-current-port)) |
| Records | time series, field animations, spectra | one B, H, A or J slice per snapshot monitor, each Current Monitor's $\oint \boldsymbol{H}\cdot d\boldsymbol{l}$, each source's flux linkage and resistance, the inductance matrix |
| Compute backend | the Settings choice | always the CPU (Numba) |

Point sources, waveguide ports, lumped ports and probes stay in the document but
are ignored, and the run says so in the Report view. Their buttons are greyed
out, as is <kbd>Set Potential</kbd>, and <kbd>Set Current</kbd> and
<kbd>Add DC Current Port</kbd> become available (<a href="05-command-reference.md#52-sources-and-ports">Section 5.2</a>). The energy and
voltage monitors record nothing, since there is no time axis. A snapshot
monitor's panel offers `B`, `H`, `A` and `J`. The three solver modes keep
separate boundary settings, so switching between them loses nothing.

With one source, the inductance comes from the field solve itself and
extraction costs nothing. With several, each source is driven at 1 A in turn
with the others carrying no current, and the field shown in the slices is the
sum of those solves at the sources' own currents: $N$ sources take $N$ solves.
A magnetostatic solve is heavier than an electrostatic one on the same mesh,
because it has three unknowns per grid node instead of one, and its iteration
count rises with the number of cells across the field region. The run's status
line says how many solves it needs.

## 10.3 Currents around a curve: Set Current

<kbd>Set Current</kbd> drives a DC current around a closed curve: a sketch, a
Draft wire, a circle, any object with edges and no solid. Select the curve
before pressing the button, or drag it onto the new object in the tree
afterwards. The object sits in the Sources group, and an amber arrow on the
curve shows the direction of positive current. Its panel has two rows:
`Current:` in amperes, default **1 A**, and the checkbox
`Reverse (run against the curve's direction)`.

The current flows in the curve's own direction, the order its points come in. A
Current Monitor uses the same convention for its sign, so a monitor drawn on
the same sketch, or around the loop's wire by the right-hand rule, reads +I.
The panel refuses an open curve, and says so in its status line.

The loop is carried as a filament with no thickness. Its self-inductance
therefore depends on the mesh ([Section 10.1](#101-the-static-magnetic-problem-and-inductance)), and the inductance window greys
it out ([Section 10.7](#107-running-and-reading-the-inductance-matrix)). Use a Set Current loop for the field of a known current,
and for the **mutual** inductance between separate circuits. For the
inductance of a real conductor, use a DC Current Port.

## 10.4 Currents through a conductor: the DC Current Port

A **DC Current Port** drives a DC current through the model's own conductors. Cut
a gap in the conductor path, then give the port the two flat faces facing each
other across it:

1. **Pick the two faces.** Select the face on one side of the gap, then the
   face on the other, and press <kbd>Add DC Current Port</kbd>. The panel also
   sets each face with <kbd>Set from selection</kbd>, clears it with
   <kbd>Clear</kbd>, and exchanges the two with <kbd>Swap A / B</kbd>
   ([Figure 10.1](#figure-10-1)).
2. **Set the drive.** `Drive:` is **Current**, with the current in `Current:`
   (default **1 A**), or `Voltage`, with the EMF in `Voltage:` ([Section 10.5](#105-conductors-and-resistors)).

<a id="figure-10-1"></a>
<p align="center"><img src="images/current-port.png" width="735" alt="The DC Current Port panel beside the port gap"></p>
<p align="center"><em>Figure 10.1: The DC Current Port panel of the ring example, beside the port gap. Face B is tinted red, and the tip of the amber arrow from A to B shows in the gap. Face A, green, faces away from the viewer.</em></p>

Positive current leaves terminal A, crosses the gap to terminal B, and returns
from B to A through the conductor. The 3-D view tints face A green and face B
red, and draws an amber arrow across the gap from A to B ([Figure 10.1](#figure-10-1)). Both
faces must be flat; the panel refuses a curved one, and two faces that lie in
one plane.

The **gap volume** between the two faces carries the source current. It is
built automatically, as a solid joining the outlines of the two faces, and the
current is spread evenly across it. It must hold no metal. The panel's status
line gives the gap length. A gap thinner than one cell is rounded to one layer
of cells, and a gap that holds no whole cell leaves the port out of the run;
both are warned about before the run starts.

The current returns from B to A through PEC, through bodies whose material
carries current ([Section 10.5](#105-conductors-and-resistors)), or through the flux walls of the box, which
count as one conductor. Before the run starts, the workbench checks the circuit
on the CAD solids and names the problem in the Report view: a terminal that
touches no conductor, or two terminals whose conductors never meet. The solver
checks it again on the mesh, and refuses a port with no return path, naming the
bodies at each terminal.

## 10.5 Conductors and resistors

Whether a non-PEC body carries a port's current is set by its material's
`Carries current:` row, shown in magnetostatic mode only ([Section 7.2](07-materials.md#72-permittivity-permeability-conductivity-pec),
[Figure 10.2](#figure-10-2)):

- **Auto** (the default) — carries current only above 1000 S/m: a metal.
- **Conductor** — carries current at any conductivity. This is how a resistor
  is made. The panel refuses Conductor at 0 S/m, which would be an open
  circuit.
- **Insulator** — never carries current, whatever its conductivity.

In series with a DC Current Port, a body's current is the port's current whatever
its conductivity is. σ sets the circuit's resistance, which the results report
as R, and how the current spreads inside the body, not how much flows. A PEC
path contributes no resistance, so a circuit closed by PEC alone reports none.

**Voltage drive** sets the port's current to $I = V/R$, with $R$ the circuit's
own DC resistance and $V$ positive driving current from A to B. It therefore
needs a conductive body in the circuit. With PEC alone, $R = 0$ and the current
would be infinite, and the run refuses the port by name. With the port as the
only source, the run solves once at 1 A and scales the results by $V/R$. With
other sources it first needs $R$, which costs one extra solve unless the
inductance matrix is extracted anyway. The port panel says so when the model
has other sources.

<a id="figure-10-2"></a>
<p align="center"><img src="images/material-carbon.png" width="367" alt="The material panel of the carbon block"></p>
<p align="center"><em>Figure 10.2: The material panel of the ring example's carbon block.</em></p>

> [!CAUTION]
> **A conductor no DC Current Port's circuit reaches carries no current**
>
> A static field induces no current. A closed loop of PEC and resistors with no
> DC Current Port in it carries nothing, and so does a resistor beside the circuit
> rather than in it, whatever current flows nearby. Before the run, the
> workbench names each conducting body that no port's circuit reaches. A ring
> meant to carry current needs a gap with a DC Current Port across it.

## 10.6 Boundaries and box size

Each box face is `Flux wall`, the default, or `Symmetry`. A **flux wall** is a
perfectly conducting wall: no flux crosses it, and anything touching it is
electrically joined to it and to every other flux wall, so a port can return
its current through the box. A **symmetry** face is a magnetic mirror that the
field lines cross at right angles. It halves a mirror-symmetric model.

On the high side of each axis the solve ends at the last grid line but one, so
the wall lies one background cell inside the drawn box. The effect matters only
when that cell is a sizeable part of the background spacing, as in a small box
with a coarse mesh ([Table 4.3](04-quick-start.md#table-4-3)).

> [!CAUTION]
> **A flux wall lowers the inductance, a symmetry wall raises it**
>
> There is no open boundary. A flux wall squeezes the returning field and
> **lowers** every inductance; a symmetry wall **raises** it. The free-space
> value lies between the two, so run the model once with each and grow the
> background spacing until the two agree to the accuracy needed. The ring of
> [Section 4.3](04-quick-start.md#43-a-ring-with-a-resistor) needs a clearance of about 1.5 times its own size for 1%
> ([Table 4.3](04-quick-start.md#table-4-3)). A graded mesh keeps the larger box affordable: a low
> `Resolution:`, with <kbd>Refine Body Mesh</kbd> holding the conductors fine
> ([Section 6.6](06-domain-and-mesh.md#66-refining-one-body)).

The cell size is set as in electrostatic mode: the thinnest bounding-box
dimension of any material body divided by `Resolution:`, default **10**
([Section 9.4](09-electrostatic.md#94-boundaries-and-mesh-in-electrostatic-mode)).

## 10.7 Running, and reading the inductance matrix

<kbd>Run Simulation</kbd> works as for an electrostatic run (<a href="09-electrostatic.md#95-running-and-reading-the-capacitance-matrix">Section 9.5</a>), with
the progress as a percentage of the whole run and no
<kbd>Refresh Results</kbd>. The completion summary lists each source with its
current, a voltage drive's volts, and its resistance where it has one, then the
field energy and the size of the inductance matrix. The Results group gets one
entry per snapshot monitor and one entry named **Inductance matrix**
(**Magnetostatic solution** when extraction was off), which opens the window of
[Figure 10.3](#figure-10-3).

<a id="figure-10-3"></a>
<p align="center"><img src="images/inductance-window.png" width="625" alt="The inductance window"></p>
<p align="center"><em>Figure 10.3: The inductance window for the ring of <a href="04-quick-start.md#43-a-ring-with-a-resistor">Section 4.3</a>, in the 24 mm box with flux walls.</em></p>

The window has four parts. The header gives the field energy computed two ways,
$\frac{1}{2}\int \boldsymbol{B}\cdot\boldsymbol{H}\, dV$ and
$\frac{1}{2}\int \boldsymbol{A}\cdot\boldsymbol{J}\, dV$, which agree to the
solver's accuracy, and the solver's own report: the method, the unknowns, the
iterations and the number of solves. **Sources** lists each source with its
kind, its current, a voltage drive's volts, its resistance and the flux it
links. A port is labelled **DC (sigma path)** when its current returns through
a conductive body and **HF (PEC only)** when it returns through PEC alone. The
**inductance matrix** follows in automatic units (nH, µH, …), and with two or
more sources the **coupling coefficients**. Entries that use a Set Current
loop's self-inductance are greyed out, with a tooltip saying why. Last,
**Current Monitors** lists each Current Monitor's loop integral of H, which by
Ampère's law is the current its curve encloses: a direct check of the run
against its sources. A monitor whose curve follows the grid's cell centres
gives the enclosed current exactly. A circle, or any other curve off the grid,
is off by a few percent of the strongest currents near it.

The B, H, A and J slices open in the snapshot viewer ([Section 11.5](11-results.md#115-the-snapshot-viewer)), with one
frame and no Play button. J shows the imposed current: in the gap volume,
inside conductive bodies, and along Set Current loops. The surface current on
PEC is not part of it.

[Contents](README.md) · Previous: [9 Electrostatic simulations](09-electrostatic.md) · Next: [11 Results and post-processing](11-results.md)
