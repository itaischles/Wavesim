[Contents](README.md) · Previous: [10 Magnetostatic simulations](10-magnetostatic.md) · Next: [12 Results and post-processing](12-results.md)

# 11 Particle tracking

A particle tracking run follows a steady beam of electrons, protons or ions
through the static fields of a model: the electric field of conductors held at
potentials and, optionally, the magnetic field of current loops. It reports the
paths, the current and beam power that land on each electrode, and where and
with what energy the beam crosses chosen planes. Electron guns, deflection
systems, magnetic lenses and collectors are its natural subjects.

It finds the **steady state of a DC beam**. There is no time axis: bunches,
RF fields, transients and instabilities are outside its reach, as are
collisions, secondary electrons and reflection from surfaces.

## 11.1 The method

The motion is the relativistic Lorentz force,

$$
\frac{d(\gamma m\boldsymbol{v})}{dt} =
q\left(\boldsymbol{E}+\boldsymbol{v}\times\boldsymbol{B}\right),
$$

and a beam of appreciable current also changes the field it moves in. With
space charge on, the beam and its fields are iterated until they agree, the
*Gun iteration* of electron-gun codes:

1. solve the electrostatic field of the conductors and of the beam's charge so
   far (none, at first);
2. from that field, set the current of every source whose emission depends on
   it;
3. track every trajectory, depositing the charge and current it carries on the
   grid;
4. move the space charge part of the way towards the new deposit, and repeat
   until the charge and the emitted current stop changing.

> **The physics (skippable)**
>
> **Trajectories.** Each one carries a fixed share of the beam current and is
> advanced with its own time step by a kick–drift–kick Boris scheme, which
> keeps the momentum of a particle in a pure magnetic field to rounding. The
> step is the smallest of a quarter of the local cell at the present speed, the
> time to cover that distance under the present acceleration, and 1/40 of the
> local gyration period.
>
> **Fields.** $\boldsymbol{E}$ and $\boldsymbol{B}$ are interpolated on their
> own Yee positions, as solved in [Chapter 9](09-electrostatic.md) and
> [Chapter 10](10-magnetostatic.md).
>
> **The emission layer.** The space charge in front of a space-charge-limited
> cathode varies as $x^{-2/3}$, steeper than any mesh can resolve. The solver
> treats a layer two cells thick analytically: particles start at its far edge
> with the energy gained across it, and the layer's charge is deposited with
> the Child–Langmuir profile. This is why trajectories begin a little way off
> the cathode, already with some energy.

## 11.2 Switching modes, and what changes

Set `Solve:` to `Particle tracking` in the Simulation panel
([Section 3.1](03-concepts.md#31-the-simulation-container-and-its-groups)).
The panel gains a **Particle tracking** group ([Section 11.6](#116-run-settings-and-convergence)) and,
as in the other static modes, hides the time rows and the maximum frequency.

The electrostatic part of the model is set up exactly as in
[Chapter 9](09-electrostatic.md): <kbd>Set Potential</kbd> for the conductors
(floating conductors included), the `Ground` and `Symmetry` faces on the
Domain, the static mesh rules, and φ, E and D snapshot monitors and Field Along
Curve monitors. No capacitance matrix is extracted. Two buttons are new in this
mode, <kbd>Add Particle Source</kbd> and <kbd>Add Particle Monitor</kbd>, and
<kbd>Set Current</kbd> is available too ([Figure 5.1](05-command-reference.md#figure-5-1)).
The run is always on the CPU.

### Magnetic fields

Each <kbd>Set Current</kbd> loop ([Section 10.3](10-magnetostatic.md#103-currents-around-a-curve-set-current))
adds its static field to the beam. The `Current:` of a loop is in amperes, so a
coil of $N$ turns is one loop carrying $NI$. The loops are solved with the
Domain's **magnetostatic** boundaries, `Flux wall` unless changed; to change
them, switch to magnetostatic mode, set them on the Domain and switch back.

> [!CAUTION]
> **Coils see walls and conductors that a real coil may not**
>
> - A flux wall close to a coil squeezes its field. Leave room around the
>   coils, as for a magnetostatic run ([Section 10.6](10-magnetostatic.md#106-boundaries-and-box-size)).
> - PEC expels the coil's field, as it does in magnetostatic mode. A copper
>   electrode is transparent to a DC magnetic field, so a PEC plate between a
>   coil and the beam shields the beam far more than the real part would.
> - A DC Current Port does not act on particles; the run warns and ignores it.

### Where particles stop

A trajectory ends when it enters a conductor or leaves the domain. Its current
is credited to that body, or to the domain face (`xmin` … `zmax`). Particles see
the voxelised, staircase surface of a conductor, even with conformal PEC on. A
`Symmetry` face does **not** reflect particles: model the whole beam.

> [!CAUTION]
> **Keep one cell clear on the +x, +y and +z faces**
>
> The field used for tracking ends one cell short of the domain box on each high
> face. A particle that reaches that last cell is counted as leaving the domain,
> and an emitting surface that extends into it emits a wrong current — in a test
> diode, 40 % low. Keep emitting surfaces and the beam at least one cell inside
> the high faces.

## 11.3 The Particle Source

Select one or more faces of the model, then press <kbd>Add Particle Source</kbd>.
A face of a conductor emits along its outward normal. The source sits in the
Sources group, draws amber arrows on its faces, and opens its panel
([Figure 11.1](#figure-11-1)). A document may hold several sources, of different
species.

<a id="figure-11-1"></a>
<p align="center"><img src="images/particle-source-panel.png" width="420" alt="The Particle Source panel"></p>
<p align="center"><em>Figure 11.1: The Particle Source panel.</em></p>

<a id="table-11-1"></a>
*Table 11.1: The rows of the Particle Source panel.*

| Row | Meaning |
|---|---|
| `Faces:` | The emitting faces. <kbd>Use selected faces</kbd> replaces them with the current selection. |
| `Species:` | `Electron`, `Proton` or `Ion`. An ion adds `Ion charge state:` (in elementary charges, negative for a negative ion) and `Ion mass:` (in u). |
| `Emission:` | The model that sets the current ([Table 11.2](#table-11-2)). |
| `Start energy (eV):` | Kinetic energy at emission, default 0.1 eV. |
| `Start points per cell:` | Trajectories started per square of the local grid cell, spread evenly over the faces. The panel shows about how many that makes. |
| `Show start points` | Draws a dot at every start point. |
| `Cone half-angle:`, `Cone rings:` | With one or more rings, every start point emits over a cone of directions around the normal, sharing its current equally between them. 0 rings emits along the normal only. |
| `Emit against the outward normal` | Turns the emission round, for a face whose normal points the wrong way. |

<a id="table-11-2"></a>
*Table 11.2: The emission models.*

| `Emission:` | Current | Rows it adds |
|---|---|---|
| `Fixed current` | The value given, shared over the faces by area. | `Current (A):` |
| `Space-charge limited` | As much as the field allows: the Child–Langmuir law applied locally, found by iteration. | none |
| `Thermionic` | Richardson–Dushman, $J = A_R T^2 e^{-(W-\Delta W)/kT}$, with the Schottky lowering $\Delta W = \sqrt{eE/4\pi\varepsilon_0}$, and never above the space-charge limit. | `Temperature (K):`, `Work function (eV):` |
| `Field emission (Fowler-Nordheim)` | The Murphy–Good form of Fowler–Nordheim emission at the surface field times the enhancement factor $\beta$. | `Work function (eV):`, `Field enhancement:` |

The thermionic and field-emission laws are electron laws. With the last three
models the current is computed from the solved field, separately at each point
of the surface.

> [!CAUTION]
> **Space-charge-limited emission needs space charge**
>
> The space-charge limit *is* the effect of the beam's charge. With
> `Space charge` unticked, the current of a `Space-charge limited` source, or the
> limit on a `Thermionic` one, is computed from the field without the beam, and
> is meaningless.

## 11.4 The Particle Monitor

<kbd>Add Particle Monitor</kbd> adds a plane that records every particle
crossing it: where, with what energy, carrying what current. It appears in the
3-D view as a teal square or disc, in the Monitors group. Its panel
([Figure 11.2](#figure-11-2)) sets the normal (±X, ±Y or ±Z), the centre and a
radius. A radius of 0 records the whole plane; a larger one, only the disc.
Crossings along the normal count as positive current, crossings against it as
negative. The monitor does not stop particles.

<a id="figure-11-2"></a>
<p align="center"><img src="images/particle-monitor-panel.png" width="420" alt="The Particle Monitor panel"></p>
<p align="center"><em>Figure 11.2: The Particle Monitor panel.</em></p>

## 11.5 A worked example: an electron gun

This example is saved as
[manual_gun.FCStd](examples/manual_gun.FCStd). A round cathode, set flush in a
flat focusing plate, faces an anode with a hole. The beam passes through the
hole, is held together by three coils, and lands on a collector
([Figure 11.3](#figure-11-3)).

<a id="figure-11-3"></a>
<p align="center"><img src="images/gun-model.png" width="260" alt="The electron gun: cathode in its focusing plate, anode, three coils, monitor plane and collector"></p>
<p align="center"><em>Figure 11.3: The gun, with its plates drawn transparent. Bottom to top: the cathode in the focusing plate, the anode, three coils, the monitor plane (teal) and the collector.</em></p>

1. In a new document, make four conductors on the z axis (all in mm):
   - `Cathode`: a cylinder of radius 1.5 and height 1, from z = −1 to 0;
   - `Focus`: a 14 × 14 × 1 plate, also from z = −1 to 0, with a hole of
     radius 1.5 cut out to seat the cathode;
   - `Anode`: a 14 × 14 × 1 plate from z = 6, with a hole of radius 2;
   - `Collector`: a 14 × 14 × 1 plate from z = 30.
2. Press <kbd>New Simulation</kbd>, set `Solve:` to `Particle tracking`, and
   drag the four bodies onto `PEC`.
3. With <kbd>Set Potential</kbd>, hold `Cathode` and `Focus` at 0 V, `Anode`
   and `Collector` at 5000 V.
4. In the Domain panel, set the background spacing to 0 and all six
   electrostatic faces to `Symmetry`, and set the cell to 0.3 mm.
5. Select the top face of the cathode and press
   <kbd>Add Particle Source</kbd>. Choose `Space-charge limited` and set
   `Start points per cell:` to 2.
6. Draw three circles of radius 5 centred on the axis at z = 11, 18 and 25,
   and give each a <kbd>Set Current</kbd> of 350 A.
7. Press <kbd>Add Particle Monitor</kbd>: normal `+Z`, centre z = 27, radius 7.
8. Press <kbd>Run Simulation</kbd>.

The run takes about two minutes on 200 000 cells. It converges in 24
iterations.

### The result

The trajectories are drawn in the 3-D view, coloured by kinetic energy
([Figure 11.4](#figure-11-4)). Without the coils the beam spreads under its own
charge. With them it stays narrow: the RMS radius at the monitor is 4.5 mm with
no current, 3.2 mm at 250 A and 2.1 mm at 350 A.

<a id="figure-11-4"></a>
<table>
<tr>
<td align="center" valign="top" width="50%"><img src="images/gun-beam-nocoil.png" width="349" alt="The beam without the coils, spreading to the collector"><br><em>Figure 11.4a: Without the coils.</em></td>
<td align="center" valign="top" width="50%"><img src="images/gun-beam-coil.png" width="349" alt="The beam held narrow by the three coils"><br><em>Figure 11.4b: With 350 A in each coil.</em></td>
</tr>
</table>

The views are cut on the plane y = 0 ([Section 5.6](05-command-reference.md#56-the-cross-section-toolbar)),
with the cathode on the left and the three coils seen edge-on.

Of the **293 mA** the cathode emits, 258 mA (1.29 kW) reaches the collector and
35 mA (171 W) strikes the anode around its hole.

### Is it right?

The powers add to 1.46 kW, which is the emitted current times 5 kV, as energy
conservation requires. For the current there is only an estimate. The
one-dimensional Child–Langmuir law for a 6 mm gap,

$$
J = \frac{4\varepsilon_0}{9}\sqrt{\frac{2e}{m}}\,\frac{V^{3/2}}{d^2},
$$

gives 162 mA on this cathode. A beam of finite radius $R$ carries more,
because there is no charge beside it: Lau's two-dimensional estimate for a
round emitter in a plane diode is a factor of about $1 + d/4R = 2$, or
324 mA. The hole in the anode then weakens the field at the cathode slightly.

The focusing plate matters. Without it the cathode is a small post standing
free, the field at its surface is several times larger, and it emits over 1 A.

A sharper test is a **planar diode**, where the one-dimensional law is exact:
plates 10 × 10 mm, 5 mm apart, 1 kV, all faces `Symmetry`, and the cathode made
one cell narrower than the box ([Section 11.2](#where-particles-stop)).
[Table 11.3](#table-11-3) shows the current converging on the theory as the mesh
is refined.

<a id="table-11-3"></a>
*Table 11.3: A space-charge-limited planar diode against the Child–Langmuir law.*

| Cell | Cells across the gap | Current | Theory | Difference |
|---|---|---|---|---|
| 0.5 mm | 10 | 261.7 mA | 266.4 mA | −1.8 % |
| 0.25 mm | 20 | 277.2 mA | 280.6 mA | −1.2 % |
| 0.125 mm | 40 | 285.8 mA | 287.9 mA | −0.7 % |

(The theory column changes because the cathode's width follows the cell.)

## 11.6 Run settings and convergence

The **Particle tracking** group of the Simulation panel
([Figure 11.5](#figure-11-5)) holds the settings of the run.

<a id="figure-11-5"></a>
<p align="center"><img src="images/simulation-panel-particles.png" width="420" alt="The Simulation panel in particle tracking mode"></p>
<p align="center"><em>Figure 11.5: The Simulation panel in particle tracking mode.</em></p>

<a id="table-11-4"></a>
*Table 11.4: The particle tracking settings.*

| Setting | Default | Meaning |
|---|---|---|
| `Space charge` | on | Iterate the beam and the field to agreement. Off: one pass through the conductors' field, right for a beam too weak to matter. |
| `Beam's own magnetic field` | on | Include the field of the beam current. Its force is $\beta^2$ times the space-charge force and opposes it, so it matters for fast beams. |
| `Relaxation:` | 0.3 | The fraction of each iteration's change that is taken. Lower it if the iteration oscillates. |
| `Tolerance:` | 0.001 | Stop when the charge and the emitted current change by less than this fraction. |
| `Max iterations:` | 30 | The iteration limit. |
| `Step (cell fraction):` | 0.25 | The largest trajectory step, as a fraction of the local cell. |
| `Trajectories shown:` | 500 | How many trajectories are kept for drawing, sampled evenly. All are tracked. |

> [!CAUTION]
> **Check that the run converged**
>
> A run that reaches `Max iterations:` still produces results. The particle
> report's label then ends in `not converged`. Raise the limit, or lower the
> relaxation, and run again. Then refine the mesh, and the start points, until
> the answer stops changing.

Run time grows with the number of iterations, the number of trajectories and
the number of cells. The console window reports each iteration's emitted
current and change.

## 11.7 Reading the results

A particle tracking run adds to the Results group an **Electrostatic solution**
entry, one entry per snapshot or Field Along Curve monitor
([Section 12.7](12-results.md#127-electrostatic-results)) — these fields include
the beam's space charge — and two particle entries.

**Trajectories** draws the paths in the 3-D view. Its `EnergyMin`, `EnergyMax`
and `LineWidth` properties set the colour scale and the line width.
Double-clicking it opens a side view and the energy along each path
([Figure 11.6](#figure-11-6)). The dip in energy after the anode is the beam's
own space charge lowering the potential along the drift region.

<a id="figure-11-6"></a>
<p align="center"><img src="images/particle-trajectories-window.png" width="700" alt="The trajectories window: side view and energy along each path"></p>
<p align="center"><em>Figure 11.6: The trajectories window.</em></p>

**Particle report** opens a window with a tab for each view. `Summary`
([Figure 11.7](#figure-11-7)) lists each source and its current, what each
conductor or domain face collects, the convergence, and the monitors.
Trajectories that neither hit anything nor left the domain — trapped or stalled
— are listed as *unfinished*, with their current.

<a id="figure-11-7"></a>
<p align="center"><img src="images/particle-report-summary.png" width="700" alt="The particle report's Summary tab"></p>
<p align="center"><em>Figure 11.7: The particle report: Summary.</em></p>

`Collected current` charts the current and power per target
([Figure 11.8](#figure-11-8)), and `Space-charge iteration` shows how the
emitted current settled ([Figure 11.9](#figure-11-9)).

<a id="figure-11-8"></a><a id="figure-11-9"></a>
<table>
<tr>
<td align="center" valign="top" width="50%"><img src="images/particle-report-collected.png" width="349" alt="Collected current and beam power per electrode"><br><em>Figure 11.8: Collected current.</em></td>
<td align="center" valign="top" width="50%"><img src="images/particle-report-iteration.png" width="349" alt="Emitted current and relative change against iteration"><br><em>Figure 11.9: Space-charge iteration.</em></td>
</tr>
</table>

Each particle monitor has a tab of its own name: where the beam crosses the
plane, coloured by energy, and the energy spectrum weighted by current
([Figure 11.10](#figure-11-10)). The map's axes, `u` and `v`, lie in the plane.

<a id="figure-11-10"></a>
<p align="center"><img src="images/particle-report-monitor.png" width="700" alt="A particle monitor's crossing map and energy spectrum"></p>
<p align="center"><em>Figure 11.10: A particle monitor's tab.</em></p>

The trajectories, hits and crossings are in `results.npz`
([Appendix B](b-run-files.md)). The results exporter does not export them.

[Contents](README.md) · Previous: [10 Magnetostatic simulations](10-magnetostatic.md) · Next: [12 Results and post-processing](12-results.md)
