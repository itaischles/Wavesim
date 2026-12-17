[Contents](README.md) · Previous: [7 Materials](07-materials.md) · Next: [9 Electrostatic simulations](09-electrostatic.md)

# 8 Full-wave (FDTD) simulations

A full-wave run steps Maxwell's equations through time on the grid built in
[Chapter 6](06-domain-and-mesh.md). Energy enters through a **source** or a **port**, **monitors**
record what follows, and <kbd>Run Simulation</kbd> starts the run. This chapter
covers each of those objects, the quantities its panel takes, and the few rules
that, when broken, give a plausible wrong answer rather than an error.

## 8.1 What the solver is doing

> [!NOTE]
> **The physics (skippable): the Yee grid, leapfrog stepping and the CFL limit**
>
> An FDTD solver works from Maxwell's two curl equations alone:
>
> ```math
> \nabla\times\boldsymbol{E} = -\mu\frac{\partial\boldsymbol{H}}{\partial t},
> \qquad
> \nabla\times\boldsymbol{H} = \varepsilon\frac{\partial\boldsymbol{E}}{\partial t} + \sigma\boldsymbol{E}
> ```
>
> The Yee grid stores each field component where its curl is easiest to take.
> The three components of $\boldsymbol{E}$ sit on the midpoints of the cell
> edges; the three of $\boldsymbol{H}$ sit on the centres of the cell faces,
> half a cell away in every direction. Each face is then ringed by exactly the
> four $\boldsymbol{E}$ edges whose circulation gives the curl through it, and
> vice versa. Nothing is interpolated to take a derivative: the staggering is
> itself the discretisation.
>
> The same staggering is applied in time. $\boldsymbol{E}$ is stored at whole
> steps and $\boldsymbol{H}$ at half steps, so each update is a centred
> difference of the other field:
>
> - advance $\boldsymbol{H}$ half a step, from the curl of the $\boldsymbol{E}$
>   around each face;
> - advance $\boldsymbol{E}$ a whole step, from the curl of the new
>   $\boldsymbol{H}$ around each edge.
>
> The time loop is nothing more than this. No matrix is assembled and nothing
> is inverted, so the cost of a run is cells × steps, while memory scales with
> the cells alone.
>
> The grid limits the step. A disturbance moves at most one cell per step, so
> the step is bounded by the Courant–Friedrichs–Lewy condition,
>
> ```math
> \Delta t \le \frac{1}{c\sqrt{(1/\Delta x)^2 + (1/\Delta y)^2 + (1/\Delta z)^2}}
> ```
>
> which follows the smallest cell in the grid, wherever it lies: one fine cell
> in a corner sets the step for every cell. [Section 6.8](06-domain-and-mesh.md#68-the-cost-of-a-fine-cell) works through the
> numbers.
>
> **Numerical dispersion** is a consequence of the discretisation: on a grid a
> wave travels slightly slower than $c$, by an amount that depends on its
> frequency and direction. The error falls as the square of the cell size,
> which is where the customary 10 to 20 cells per wavelength comes from. At the
> default 20, the phase velocity is off by a few tenths of a percent.
>
> A short pulse contains every frequency up to roughly its own bandwidth, so
> the Fourier transform of a single transient run gives the response at every
> frequency at once. Each impedance curve of [Chapter 11](11-results.md) is therefore one run,
> not one run per frequency.
>
> The absorber, a convolutional PML, is a lossy layer that attenuates what
> enters it without reflecting at its front face. It absorbs a wave leaving the
> domain; it does not cleanly absorb a structure that stops inside it, an
> evanescent field that has not yet decayed, or a mode it was not designed for.
> A PEC face is the opposite and far simpler: it forces tangential
> $\boldsymbol{E}$ to zero, making a perfect mirror.
>
> A snapshot frame is not the raw staggered field. Each frame is interpolated
> to cell centres and to a common instant, so its three components are
> simultaneous and co-located, and
> $\boldsymbol{S} = \boldsymbol{E}\times\boldsymbol{H}$, formed from E and H
> frames of the same instant, is a true Poynting vector.

## 8.2 Sources and excitation waveforms

A **point source** drives one field component at one point. Its panel has four
rows: `Field component:`, one of `Ex`…`Hz` (default **Ez**), and
`Position X/Y/Z:`, a point in world coordinates that is snapped to the nearest
grid cell at run time. A point source suits illuminating a resonator or probing
a structure's response. It does not suit driving a transmission line: that
calls for a waveguide port ([Section 8.3](#83-waveguide-ports)), which launches a known mode at a known
impedance.

Below those rows is the waveform, which every drivable object shares.
`Excitation:` selects a family, and the parameter rows beneath it change to
match:

<a id="table-8-1"></a>
*Table 8.1: The excitation waveform families.*

| Family | Shape | Parameters | What it is for |
|---|:-:|---|---|
| Gaussian Pulse | <img src="images/waveform-gaussian-pulse.png" width="104" alt="Gaussian pulse"> | Max frequency, Amplitude | Broadband. The default, and the usual choice for a port: one run covers the band. |
| Sine Wave | <img src="images/waveform-sine.png" width="104" alt="Sine wave"> | Frequency, Amplitude, Phase offset | Steady state at one frequency. Switches on abruptly, so it rings. |
| Sinusoid (ramped CW) | <img src="images/waveform-ramped-sine.png" width="104" alt="Ramped sinusoid"> | Frequency, Amplitude, Phase offset, Ramp-up cycles | The same, eased in over **3** cycles so the turn-on does not ring. |
| Rectangular Pulse | <img src="images/waveform-rectangular.png" width="104" alt="Rectangular pulse"> | Amplitude, Start / Rise / Flat-top / Fall time | A shaped gate: step responses, time-domain reflectometry. |
| Gaussian + Sine | <img src="images/waveform-gaussian-sine.png" width="104" alt="Gaussian-modulated sine"> | Carrier frequency, Envelope bandwidth, Amplitude, Phase | A narrow band around a carrier: one region of the spectrum at low cost. |

The shapes are indicative: they are drawn from each family's formula, not to
scale and not by the solver. <kbd>Plot excitation vs. time…</kbd> draws the
actual waveform, with its own parameters, before any run.

The max-frequency row sets the pulse width, since a Gaussian's bandwidth and
duration are reciprocal: a higher maximum frequency gives a shorter pulse that
carries energy further up the spectrum. Any part of the band above what the
mesh resolves is under-resolved, and nothing in the run reports it.

`Max frequency` on a waveform is a property of its own and does not follow the
Simulation's. Meshing for 8 GHz while the pulse stays at a higher value puts
most of the injected energy above the band the grid can carry, so set the two
together.

Waveform parameters are stored in seconds and hertz, whatever the display
units. An expression on one of them is therefore written in SI: `8e9`, not `8`
([Section 3.2](03-concepts.md#32-units-cad-length-units-and-the-solvers-si)).

## 8.3 Waveguide ports

A **waveguide port** covers a whole domain face and terminates it with the TEM mode
of the conductor cross-section on that face. It launches that mode inward and
absorbs what comes back, exactly and down to DC. For the mode it solved, it is
a matched load, not an approximation of one. Because the port itself
terminates the face, the face has no absorber, no PEC wall and no background
spacing ([Section 6.2](06-domain-and-mesh.md#62-boundary-conditions)). [Figure 4.5](04-quick-start.md#figure-4-5) shows its panel.

A waveguide port and a PML both terminate a face, but they are different kinds of
object.

At each step the port sets the magnetic field just outside its face to the
value that a matched continuation of the line would carry. That value is built
from the **modal projection** of the field on the plane — the overlap of E with
the solved mode profile — so the port terminates the mode and nothing else. For
that mode the termination is exact and frequency-independent, down to and
including DC, which is where a PML is at its worst. Field on the face that does
not project onto the mode is not absorbed at all. On a closed cross-section
well below the first higher-order cut-off there is nothing else to absorb, so
the difference does not matter. It matters on a face that also carries
radiation or an evanescent field; such a face is better terminated by a PML
behind the structure.

The two also differ in what the face records. A PML is a passive absorber: it
reports nothing and cannot be driven. A waveguide port carries the mode's field
distribution, its characteristic impedance and its
$\varepsilon_{\mathrm{eff}}$, and integrates the modal voltage and current on
its plane at every step. Those two series give $Z(f)$ ([Section 11.4](11-results.md#114-frequency-domain-impedance)) and the
entries of a port-matrix sweep ([Section A.3](a-advanced-features.md#a3-the-port-matrix-z--y)). When the port is driven, the same
plane also launches the mode inward. A PML therefore suits a face that a wave
only has to leave, and a waveguide port a face at which a line is driven or
measured.

> [!CAUTION]
> **The line must reach the port face, and end there**
>
> Breaking either rule gives a plausible wrong answer, not an error.
>
> - **The geometry must reach the port face.** With no background spacing, the
>   domain face lies on the end of the line, so the port plane cuts the real
>   cross-section. A line that stops short leaves the port solving the mode of
>   empty space.
> - **The conductors must end at the port, not pass through it.** A line
>   carried past its own port puts a second characteristic impedance in
>   parallel with the first, and the run rings for many round trips instead of
>   settling.

### 8.3.1 Computing the mode

<kbd>Compute Mode</kbd> solves the cross-section without an FDTD run. It is a
2-D electrostatic solve on the run's own grid. It needs no time stepping and
returns far sooner than a full run, which makes it the quickest way to choose a
mesh ([Section 4.1.3](04-quick-start.md#413-the-mesh)). For the energised conductor it reports:

<a id="table-8-2"></a>
*Table 8.2: The quantities reported by <kbd>Compute Mode</kbd>.*

| Quantity | Meaning |
|---|---|
| $Z_0$ | Characteristic impedance, $\sqrt{L/C}$. |
| $\varepsilon_{\mathrm{eff}}$ | Effective permittivity of the mode; 1.000 for an air line. |
| $C$, $L$ | Capacitance and inductance per unit length. |
| $v$ | Phase velocity, also reported as a percentage of $c$. |
| $f_{\max}$ | The waveform's max frequency, repeated so the plot is self-contained. |

> [!IMPORTANT]
> **$C$ is the only quantity measured.** The solver derives
> $L = 1/(c_0^2 C_{\mathrm{air}})$ from the capacitance of the same
> cross-section in air, and $Z_0 = \sqrt{L/C}$ from the two. $Z_0$,
> $\varepsilon_{\mathrm{eff}}$, $L$ and $v$ are therefore one result in several
> forms. One consequence is that the mode solver ignores $\mu_r$: a magnetic
> material leaves the derived $L$ unchanged. This is a known limitation of the
> solver, not of the physics ([Section 7.2](07-materials.md#72-permittivity-permeability-conductivity-pec)).

The mode window plots $\varphi$ over the cross-section with $\boldsymbol{E}$
arrows on top, in model coordinates: the axes are those of the 3-D view. A full
run also saves the mode shapes, and they can be reopened from the Results tree
([Section 11.6](11-results.md#116-mode-results)).

### 8.3.2 The conductor table

The table lists one row per conductor region the port plane cuts, named after
the body it belongs to. Each row has its own `Drive` tick, waveform and
amplitude, and the port launches the sum of its driven rows. Each row also
records its own $V(t)$ and $I(t)$, which is what lets each conductor of a
multi-conductor port enter a port matrix.

One conductor never receives a row: the **reference**, which the panel names
beneath the table. A conductor that touches the edge of the solve region
carries no mode of its own. It is the reference the others are measured
against, because a mode is a potential difference between conductors.

<kbd>Refresh from geometry</kbd> rebuilds the table after the geometry changes.
<kbd>Add selected face</kbd> adds a conductor the automatic scan missed; select
its face in the 3-D view first. <kbd>Remove</kbd> deletes a row.

> [!CAUTION]
> **An undriven row is not an absent row**
>
> Unticking `Drive` sets a row's amplitude to 0: the row launches nothing but
> still terminates its mode. Deleting the row instead leaves that mode with no
> absorber, on a face that has no PML, and the mode reflects off the boundary.
>
> A passive, receive-only port is therefore a valid object, and it is how the
> far end of a line is terminated: add the port and leave its drive unticked.
> It still records $V(t)$ and $I(t)$.

A port with two conductors is driven differentially by ticking both rows, at
amplitudes +1 and −1 ([Figure 8.1](#figure-8-1)).

`Solve bounds:` confines the mode solve to a rectangle within the face, taken
from the bounding box of a selected edge or face; <kbd>Clear</kbd> restores
`Whole face (no bounds)`. It is for a face that carries two structures which
should not be solved as one system.

### 8.3.3 What a port records

The port records $V(t)$ and $I(t)$ for each row. $V$ is the modal projection of
$\boldsymbol{E}$ on the plane, and $I$ the projection of $\boldsymbol{H}$ one
cell inside it, paired with $V$ so that $VI$ is the power the mode carries.
Both are taken at the same instant and counted positive into the domain. They
are stored with a **reference impedance** $Z_{\mathrm{ref}}$, which turns them
into a wave pair: the incident and outgoing amplitudes are
$a = (V + Z_{\mathrm{ref}} I)/2$ and $b = (V - Z_{\mathrm{ref}} I)/2$.
$Z_{\mathrm{ref}}$ is the mode's own $Z_0$, and the impedance plots mark it
([Section 11.4](11-results.md#114-frequency-domain-impedance)).

<a id="figure-8-1"></a>
<p align="center"><img src="images/waveguide-port-differential.png" width="367" alt="A two-conductor port driven differentially"></p>
<p align="center"><em>Figure 8.1: A two-conductor port driven differentially. The reference conductor is named beneath the table.</em></p>

## 8.4 Lumped ports

A **lumped port** is an R/L/C element on a line across a gap, with an optional
ideal source. It adds a termination, a feed or a discrete component to a
structure without modelling the component's physical form.

The geometry comes from the selection. The `+` and `-` terminals are set from
two vertices, two parallel flat faces or an edge, and the element is the
straight line between them. Positive port current leaves at the `+` terminal;
<kbd>Swap + / -</kbd> exchanges the two.

The three branches are independent, each with a tick and a value:

<a id="table-8-3"></a>
*Table 8.3: The three branches of a lumped port.*

| Branch | Default | State | Unticked means |
|---|---|---|---|
| Resistance | **50 Ω** | on | a short (series) or an open (parallel) |
| Inductance | 1 nH | off | the same |
| Capacitance | 1 pF | off | the same |

`Branches wired:` is `Series` or `Parallel`, and has no effect with a single
branch. `Drive:` defaults to **None (passive load)**; the alternatives are
`Voltage source` (Thévenin, in series with the load) and `Current source`
(Norton, in parallel with it), each taking a waveform from [Section 8.2](#82-sources-and-excitation-waveforms), and
`External SPICE circuit`, where an ngspice netlist replaces the load and the
source ([Section A.2](a-advanced-features.md#a2-spice-co-simulation)).

> [!CAUTION]
> **An unticked branch is absent, not zero**
>
> In series, an unticked branch is a **short**; in parallel, an **open**.
> Unticking the resistance of a parallel R–C port leaves the capacitor alone;
> it does not put 0 Ω across the capacitor, which would short it. The tick says
> whether the component is present, not what its value is.

Two placement rules decide which Yee edges the line covers:

- **The line stays out of the metal.** Select the faces that bound the gap — a
  trace's underside, a ground plane's top — not the far side of either
  conductor. On an edge inside a conductor, the metal wipes the element's
  charge at every step. This reads back as a large spurious series capacitance,
  and nothing looks wrong.
- **The line reaches both conductors.** An element that stops short of the
  metal puts the remaining sliver of gap in series with it: a few femtofarads,
  which is kilohms at 10 GHz.

Beyond these two rules the line needs no adjustment: each Yee edge is weighted
by the length of line inside its own cell, so an uneven mesh is handled
correctly.

> [!IMPORTANT]
> **The element delivers exactly the value typed**, with nothing to subtract or
> compensate. What does lie across it is the gap's own capacitance: the cells
> the line bridges hold $C_{\mathrm{cell}} = \varepsilon\, dA/dl$ in parallel,
> the real capacitance of a real gap of that shape, present with or without the
> element. The panel reports it as a fraction of the load. It is an artefact
> only where the component's footprint is smaller than one cell; the remedy is
> then a finer mesh across the line, never a change to the value.

The panel's `Geometry:` row is a live report: the endpoints it found, the
length, whether the line runs along a grid axis, and $C_{\mathrm{cell}}$ as a
fraction of the load. It warns when that fraction is large ([Figure 8.2](#figure-8-2)).

<a id="figure-8-2"></a>
<p align="center"><img src="images/lumped-port-panel.png" width="404" alt="The Lumped Port panel"></p>
<p align="center"><em>Figure 8.2: The Lumped Port panel, with its live geometry report.</em></p>

## 8.5 Monitors

Monitors decide what the run records. Apart from what the ports record
themselves, nothing is saved that no monitor asked for. [Figure 8.3](#figure-8-3) and
[Figure 8.4](#figure-8-4) show two of their panels, and [Figure 8.5](#figure-8-5) how they appear in the
model.

<a id="figure-8-3"></a><a id="figure-8-4"></a>
<table>
<tr>
<td align="center" valign="top" width="50%"><img src="images/snapshot-panel.png" width="349" alt="The Snapshot panel"><br><em>Figure 8.3: The Snapshot panel.</em></td>
<td align="center" valign="top" width="50%"><img src="images/energy-panel.png" width="349" alt="The Energy panel"><br><em>Figure 8.4: The Energy panel.</em></td>
</tr>
</table>

**Probe** — one field component, or a magnitude, at one point.
`Field quantity:` offers `Ex`…`Hz` plus $|E|$ and $|H|$ (default **Ez**), and
the three position rows give a point in world coordinates. It is the cheapest
monitor.

**Snapshot** — a 2-D slice, recorded as a movie. The choice is a **field**, not
a component: `Field:` is `E`, `H` or `S`, the Poynting vector
$\boldsymbol{E}\times\boldsymbol{H}$. All three components are recorded, and
the component to display is chosen in the results window, so one monitor per
field is enough. `Slice plane:` is `XY`, `YZ` or `XZ`, with an offset along its
normal, or `Custom` for a tilted plane. A Custom plane is set by `Centre`, a
point on it, and `Normal`, its direction. `Up` (optional) chooses the in-plane
direction drawn upwards in the results; leave it at (0, 0, 0) for z, or y
when the plane is closer to horizontal. The 3-D view draws the polygon where
the plane cuts the domain. An axis-aligned slice is read straight off the grid
cells. A Custom plane does not line up with them, so it is sampled by
interpolation on a square lattice of about the smallest cell size, which
smooths a sharp interface such as a metal surface over about one cell. On a
strongly graded mesh the lattice is coarser, so the slice stays about as large
as an axis-aligned one rather than carrying the finest cell across the whole
plane.
`Record every:` is a simulated time, not a step count. The panel
converts it and shows the equivalent step and frame counts beneath, which is
the amount of data the run will write.

**Energy** and **Dissipation** have no position: they sum over a volume. Two
checkboxes choose which:

- `Interior only — exclude the PML volume`, default **on**;
- `Whole domain — include the PML volume`, default off.

Both can be ticked, and both series are then recorded. Unticking the only
ticked box ticks the other, since a monitor with neither would record nothing.

The energy monitor shows whether a run behaved. In a stable model the interior
energy rises as the pulse is launched, and decays to nothing once the pulse has
left through the ports and absorbers ([Section 4.1.4](04-quick-start.md#414-the-run)). Dissipation records the
ohmic power $P = \sum \sigma |\boldsymbol{E}|^2\, dV$. Its panel says so when
no material in the document is lossy, since the series is then zero throughout.

<a id="figure-8-5"></a>
<p align="center"><img src="images/source-probe-snapshot.png" width="404" alt="A point source, a probe point and a snapshot plane in the 3-D view"></p>
<p align="center"><em>Figure 8.5: A point source (amber), a probe point and a snapshot plane (both teal) in one 3-D view, inside the domain box.</em></p>

**Voltage** and **Current** integrate along a drawn curve: voltage is
$\int \boldsymbol{E}\cdot d\boldsymbol{l}$ along an **open** curve, current
$\oint \boldsymbol{H}\cdot d\boldsymbol{l}$ around a **closed** one. Neither has
a panel. Draw the sketch first and add the monitor, then drag the sketch onto
the monitor in the tree to assign it.

## 8.6 Running a simulation

<kbd>Run Simulation</kbd> goes through four stages, each with its own window.

**The overwrite prompt** appears when results for the document already exist
on disk. It names the folder and offers <kbd>Overwrite and Run</kbd>. There is
no versioning: a new run replaces the previous results, and the only way to
keep them is to move or rename the folder first.

**Voxelisation** maps the geometry onto the grid, with a progress window and a
<kbd>Cancel</kbd> button. It runs inside FreeCAD and is the slowest part of
setting up a large model, so the workbench keeps the last voxelisation and
reuses it when nothing that affects it has changed: the geometry, the
materials, the mesh, the background, and the subpixel and conformal settings. A
change to a monitor inside the domain, the run time or a port's drive leaves it
valid, and the solver then starts at once. The Report view says so, with
`Wavesim: model unchanged since the last voxelisation; reusing it`. The last
voxelisation of each solver mode is kept separately and survives closing the
document; the full-wave one is shared with <kbd>Port Matrix (Z / Y)</kbd> and
<kbd>Compute Mode</kbd>. Setting `Voxelisation reuse:` to
`Always voxelise again` ([Section 2.3](02-installation-and-setup.md#23-the-settings-dialog)) turns this off.

**The solver** runs in a console window of its own, whose title gives the
document's label and the percentage done ([Figure 8.6](#figure-8-6)). The window prints the
solver's stages as time-stamped lines, and a progress bar with the elapsed
time, an estimate of the time remaining and the rate in steps per second. The
first run of a session may pause for a while on
`Loading solver (first run may compile, please wait)...` while the solver
compiles its code. This happens once per session.

<a id="figure-8-6"></a>
<p align="center"><img src="images/console-window.png" width="551" alt="The solver's console window mid-run"></p>
<p align="center"><em>Figure 8.6: The solver's console window mid-run.</em></p>

FreeCAD stays usable during the run. The model can be edited, saved, or
prepared for the next run, but the run in progress uses the job it was given
when it started, so an edit takes effect only at the next run.
<kbd>Run Simulation</kbd> is greyed out until the run ends. If a task panel or
a dialog is open when the run ends, the results are loaded once it is closed.

> [!CAUTION]
> **Closing the console window cancels the run**
>
> The window has no <kbd>Cancel</kbd> button: closing it stops the solver. A
> cancelled run has already deleted the previous results from disk, so a
> cancellation leaves neither the old results nor new ones. A run that fails
> leaves its window open, with the solver's error message, until a key is
> pressed.

Setting `Solver run:` to `In a progress dialog (FreeCAD waits)` ([Section 2.3](02-installation-and-setup.md#23-the-settings-dialog))
replaces the console window with a progress window titled `Wavesim Run`
([Figure 8.7](#figure-8-7)), which shows the same information and has a <kbd>Cancel</kbd>
button. FreeCAD then does not respond until the run finishes or is cancelled.
The progress dialog is always used on platforms other than Windows, and for
<kbd>Port Matrix (Z / Y)</kbd> and <kbd>Compute Mode</kbd>.

<a id="figure-8-7"></a>
<p align="center"><img src="images/progress-window.png" width="551" alt="The solver progress window"></p>
<p align="center"><em>Figure 8.7: The solver progress window, used when the console window is switched off.</em></p>

**The completion summary** ([Figure 4.8](04-quick-start.md#figure-4-8)) reports the grid, the time step, the
steps and simulated time, the wall time, the backend, the PEC and dielectric
cell counts and the output folder. A cell count or time step far from what was
expected means the mesh is not the one intended, and this is the cheapest place
to notice it.

The results then appear in the Results group of the tree. [Chapter 11](11-results.md) covers
reading them, and [Chapter 12](12-workbench-and-solver.md) what was written to disk.

**Results before the run ends.** While a full-wave run is going in a console
window, <kbd>Refresh Results</kbd> loads what the monitors have recorded so far
into the Results tree, and the run continues. A long run can therefore be
checked early, and stopped if it has been set up wrongly. [Section 11.2](11-results.md#112-results-before-the-run-ends)
describes what such a partial tree shows.

> [!IMPORTANT]
> **Local refinement saves cells, not steps.** $\Delta t$ follows the smallest
> cell anywhere in the grid ([Section 8.1](#81-what-the-solver-is-doing)), so refining one region gives a
> smaller model at nearly the same step count. On the coaxial line of
> [Chapter 4](04-quick-start.md), refining the conductors instead of the whole domain cut the cells
> by 3.7× but the steps by only 12%; the total work fell by 4.1×, almost all of
> it from the cell count.

[Contents](README.md) · Previous: [7 Materials](07-materials.md) · Next: [9 Electrostatic simulations](09-electrostatic.md)
