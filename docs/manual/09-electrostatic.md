[Contents](README.md) · Previous: [8 Full-wave (FDTD) simulations](08-full-wave.md) · Next: [10 Magnetostatic simulations](10-magnetostatic.md)

# 9 Electrostatic simulations

An electrostatic run finds the charges on conductors held at fixed potentials,
and the capacitances between them. It uses the same document, geometry,
materials and mesh as a full-wave run, but has no time axis, no waveform and no
absorber, and finds the potential in a single solve. [Section 4.2](04-quick-start.md#42-a-parallel-plate-capacitor) works through
a parallel-plate capacitor from start to finish.

## 9.1 The static problem and capacitance

> [!NOTE]
> **The physics (skippable): Laplace's equation, two kinds of conductor, two kinds of capacitance**
>
> With nothing changing in time, the electric field is the gradient of a
> potential, $\boldsymbol{E} = -\nabla\varphi$, and Gauss's law in a
> charge-free dielectric becomes
>
> ```math
> \nabla\cdot(\varepsilon\nabla\varphi) = 0
> ```
>
> solved on the same grid as a full-wave run. A PEC body is an
> **equipotential**: $\varphi$ is one constant throughout it. Each face of the
> box is either **Ground**, $\varphi = 0$ (a Dirichlet condition), or
> **Symmetry**, $\partial\varphi/\partial n = 0$ (a Neumann condition, meaning
> no field line crosses it).
>
> A conductor has one of two conditions, never both. A **driven** conductor is
> held at a potential and draws whatever charge that requires; the charge is
> the result. A **floating** conductor is held at a fixed total charge, usually
> zero, and the potential it settles at is the result. An unconnected trace
> beside a driven one is floating; a shield tied to the chassis is driven, at
> 0 V.
>
> **The Maxwell capacitance matrix** links the charges to the potentials of $N$
> conductors:
>
> ```math
> Q_i = \sum_j C_{ij} V_j, \qquad C_{ij} = \frac{\partial Q_i}{\partial V_j}
> ```
>
> with every other conductor at 0 V. This is the quantity a field solve
> measures. Its diagonal is positive, its off-diagonal entries negative, and
> each row sums to that conductor's capacitance to **ground**, here the Ground
> faces of the box.
>
> **The mutual (two-terminal) capacitance** is the lumped capacitor drawn
> between two pins in a circuit:
>
> ```math
> C^{\mathrm{m}}_{ij} = -C_{ij} \quad (i \ne j), \qquad C^{\mathrm{m}}_{ii} = \sum_j C_{ij}
> ```
>
> so that the off-diagonal entries change sign and the diagonal becomes the
> capacitor to ground. The two matrices carry the same information, but their
> entries are not interchangeable: a Maxwell diagonal quoted as the capacitance
> of a two-plate capacitor also includes that plate's capacitance to the
> surroundings. The workbench reports both, under their own names.
>
> **The field energy** is $W = \frac{1}{2}\sum_i Q_i V_i$, a check on any run.

## 9.2 Switching modes, and what changes

Set `Solve:` to `Electrostatic` in the Simulation panel ([Section 3.1](03-concepts.md#31-the-simulation-container-and-its-groups)). The panel
hides the time rows and the maximum frequency, which have no meaning in a
static problem, and shows the checkbox `Extract the capacitance matrix`, on by
default ([Figure 9.1](#figure-9-1)). Everything else follows from that one setting.
Particle tracking mode solves this same electrostatic problem first, so the rest
of this chapter applies to it too, capacitance excepted
([Chapter 11](11-particle-tracking.md)).

<a id="table-9-1"></a>
*Table 9.1: What differs between a full-wave and an electrostatic run.*

| | Full wave | Electrostatic |
|---|---|---|
| Box faces | PML or PEC | Ground or Symmetry ([Section 9.4](#94-boundaries-and-mesh-in-electrostatic-mode)) |
| Absorber | a PML layer inside the box | none |
| Cell size from | cells per wavelength at the max frequency | cells across the thinnest feature |
| Driven by | sources and ports | potentials on the PEC bodies ([Section 9.3](#93-conductor-conditions-the-set-potential-panel)) |
| Records | time series, field animations, spectra | one φ, E or D slice per snapshot monitor, φ, E or D along a curve ([Section 9.6](#96-fields-along-a-curve)), the conductor charges, the capacitance matrix |
| Compute backend | the Settings choice | always the CPU (Numba) |

Point sources, waveguide ports, lumped ports and probes stay in the document but
are ignored, and the run says so in the Report view. Their buttons are greyed
out and <kbd>Set Potential</kbd> becomes available ([Section 5.2](05-command-reference.md#52-sources-and-ports)). The energy,
voltage and current monitors record nothing, since there is no time axis. A
snapshot monitor's panel offers `phi`, `E` or `D` and hides its recording
interval. Switching back to full wave restores all of it, because the solver
modes keep separate boundary settings and resolutions ([Section 6.2](06-domain-and-mesh.md#62-boundary-conditions)).

Capacitance extraction costs one extra solve per conductor: each is driven to
1 V in turn, with the others at 0 V. The matrix is therefore independent of the
potentials set on the bodies, which determine only the field shown in the
slices and the charges in the conductor table. Extraction needs at least two
separate conductors. With one, the run skips it and says why; that conductor's
capacitance to ground is its charge at 1 V.

<a id="figure-9-1"></a>
<p align="center"><img src="images/simulation-panel-electrostatic.png" width="367" alt="The Simulation panel in electrostatic mode"></p>
<p align="center"><em>Figure 9.1: The Simulation panel in electrostatic mode.</em></p>

## 9.3 Conductor conditions: the Set Potential panel

<kbd>Set Potential</kbd> opens a panel that lists every PEC body in the
document, whichever PEC material it belongs to, in four columns: `Conductor`,
`Condition`, `Value` and `Held at` ([Figure 9.2](#figure-9-2)). Each body's `Condition` is one
of three:

- **Potential** — held at the voltage in `Value`.
- **Floating** — held at the charge in `Value`, in picocoulombs (normally
  **0**). Its potential is an output of the run.
- **Default** — no request of its own (the default for a new conductor).

A body on Default is never left undefined. If it touches a body that was set,
it inherits that body's condition: two solids in contact are one piece of
metal, with one potential. If it touches nothing that was set, it takes the
document's fallback, chosen at the foot of the panel: `Conductors nobody set:`
is **Grounded (0 V)** or Floating (0 C). The `Held at` column shows each body's
resolved condition and where it came from. Because of this inheritance, an
enclosure built from several parts needs only one of them set: that part fixes
the whole lump in contact with it.

<a id="figure-9-2"></a>
<p align="center"><img src="images/set-potential.png" width="735" alt="The Set Potential panel beside the 3-D view coloured by potential"></p>
<p align="center"><em>Figure 9.2: The Set Potential panel, with the 3-D view coloured by potential: <code>Top</code> at 1 V (red), <code>Bottom</code> at 0 V (blue).</em></p>

While the panel is open, the 3-D view colours every conductor by its resolved
potential, blue through light grey to red, with the scale beneath the table. A
floating conductor is drawn in dark slate, a colour not on the scale, because
its potential is an output of the run. The original colours return when the
panel closes.

The panel flags three contradictions in red: touching bodies held at different
potentials, touching bodies floating with different charges, and one lump both
driven and floating. The row then reads `conflict`, and the solver refuses all
three.

The panel creates no object. The conditions are properties of the bodies,
visible in each body's property editor. Nothing is written until OK; Cancel
leaves the document as it was.

## 9.4 Boundaries and mesh in electrostatic mode

Each box face is `Ground`, the default, or `Symmetry`. **Ground** makes the box
the reference conductor against which every capacitance to ground is measured.
**Symmetry** lets no field line cross the face. It halves a mirror-symmetric
model, and closes a shielded structure that has no ground of its own. With
every face on Symmetry, each Maxwell row sums to zero, and the capacitance
window says so; the mutual capacitances remain exact.

> [!CAUTION]
> **A conductor touching a Ground face is shorted to it**
>
> A body that reaches a grounded face is electrically part of the box. The
> potential solve can still succeed if that body is at 0 V anyway, but
> capacitance extraction drives it to 1 V and fails. The run warns before it
> starts, names the body and the faces, and gives three remedies: set those
> faces to Symmetry, which suits a shielded structure and leaves the mutual
> capacitances exact; add background spacing; or untick
> `Extract the capacitance matrix`. A floating body on a Ground face cannot
> float at all, and the run refuses even the first solve. For an enclosure
> drawn up to the box edge, Symmetry is the usual remedy.

The cell size is the thinnest bounding-box dimension of any material body,
conductors included, divided by `Resolution:` in cells per smallest feature,
**10** by default ([Section 6.4](06-domain-and-mesh.md#64-what-sets-the-cell-size)). It is derived again whenever the set of
assigned bodies changes, so it does not matter whether the mode is switched
before or after the materials are assigned. It also means that, in a static
mode, a typed cell size is replaced whenever a body is assigned or removed.

With no time step to protect, a fine cell costs only its share of the solve
([Section 6.8](06-domain-and-mesh.md#68-the-cost-of-a-fine-cell)), so resolution is cheaper here than in full wave. The graded mesh
and <kbd>Refine Body Mesh</kbd> behave as in [Chapter 6](06-domain-and-mesh.md).

## 9.5 Running, and reading the capacitance matrix

<kbd>Run Simulation</kbd> works as it does for a full-wave run (<a href="08-full-wave.md#86-running-a-simulation">Section 8.6</a>),
except that the progress is shown as a percentage of the whole solve, with an
estimate of the time left, and <kbd>Refresh Results</kbd> is not available: a
static solve has no partial result. The completion summary lists each
conductor's potential and charge, the field energy and the number of conductors
in the matrix. The Results group gets one entry per snapshot monitor, and one
entry named **Capacitance matrix** (**Electrostatic solution** when extraction
was off or skipped) that opens the window of [Figure 4.11](04-quick-start.md#figure-4-11), shown for the
parallel-plate capacitor of [Section 4.2](04-quick-start.md#42-a-parallel-plate-capacitor).

The window has three parts. The header gives the field energy and the solver's
own report: the method (`cg` for conjugate gradient), the number of unknowns
and the iterations taken. **Conductors** lists each conductor, driven or
floating, with its potential and charge; for a floating conductor the charge is
the input and the potential the output, as a note under the table says. Below
it are the two matrices of [Section 9.1](#91-the-static-problem-and-capacitance), each with its name and definition
written above it. The **mutual** matrix gives the capacitor between two
conductors; the **Maxwell** matrix is the one the field solve measures
directly.

The φ, E and D slices open in the snapshot viewer ([Section 12.5](12-results.md#125-the-snapshot-viewer)), without the
Play button or frame slider: a static solve has one frame. A φ slice is drawn
with white field lines along $\boldsymbol{E} = -\nabla\varphi$ and with arrows
for that field, both on by default. The lines leave one conductor at right
angles to its surface and end on another.

## 9.6 Fields along a curve

A **Field Along Curve** monitor plots φ, E or D against the distance travelled
along a sketch curve. It answers questions a slice answers only approximately:
the field strength along a gap, the potential across a dielectric layer, or the
charge per unit length enclosed by a loop around a conductor in a
cross-section.

1. **Draw the curve.** Draw a sketch. It may be open or closed, and may have
   any number of edges.
2. **Add the monitor.** Press <kbd>Add Field Along Curve</kbd>, available in
   electrostatic mode only, and drag the sketch onto the monitor in the tree. A
   sketch selected before the button is pressed is attached at once.
3. **Choose the field and the stretch.** Double-click the monitor. The panel
   sets `Field:` to `phi`, `E` (the default) or `D`, and chooses
   `Start (0 mm):` and `End:` from the curve's vertices, so the path may be
   only part of the sketch. <kbd>Swap start and end</kbd> reverses the path. On
   a closed curve, `Go round the curve the other way` chooses between the two
   arcs, and the same vertex as start and end gives one full loop. The panel
   shows the `Path length:`, and the 3-D view marks the start with a filled dot
   and the end with a ring.

After the run, the monitor's entry in the Results group opens a plot of the
field against the distance along the path, from 0 mm at the start vertex.
Dotted vertical lines mark the vertices the path passes. For E or D, a
`Component:` box selects what is plotted:

- `|E|`, or one of `Ex`, `Ey`, `Ez`;
- the component **along the curve**, $\boldsymbol{E}\cdot\hat{\boldsymbol{t}}$,
  positive in the direction of travel;
- for a curve that lies in one plane, the **in-plane perpendicular** component
  $\boldsymbol{E}\cdot\hat{\boldsymbol{n}}$, with
  $\hat{\boldsymbol{n}} = \widehat{\boldsymbol{N}}\times\hat{\boldsymbol{t}}$
  and $\widehat{\boldsymbol{N}}$ the normal of the curve's plane, so that
  $\hat{\boldsymbol{n}}$ points to the left of the direction of travel;
- the magnitude of the perpendicular part,
  $|\boldsymbol{E} - (\boldsymbol{E}\cdot\hat{\boldsymbol{t}})\hat{\boldsymbol{t}}|$.

Two of these views carry an integral over the whole path, printed in the corner
of the plot. For E along the curve it is
$\int \boldsymbol{E}\cdot d\boldsymbol{l} = \varphi_{\mathrm{start}} - \varphi_{\mathrm{end}}$,
in volts. For D perpendicular to the curve it is
$\int \boldsymbol{D}\cdot\hat{\boldsymbol{n}}\, dl$, in coulombs per metre: on
a closed loop in the cross-section of a structure that is uniform along
$\widehat{\boldsymbol{N}}$, this is the charge per unit length enclosed, by
Gauss's law, with the sign fixed by the direction of $\hat{\boldsymbol{n}}$.

[Contents](README.md) · Previous: [8 Full-wave (FDTD) simulations](08-full-wave.md) · Next: [10 Magnetostatic simulations](10-magnetostatic.md)
