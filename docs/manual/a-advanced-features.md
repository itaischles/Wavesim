[Contents](README.md) · Previous: [12 How the workbench uses the solver](12-workbench-and-solver.md) · Next: [Appendix B: Files a run writes](b-run-files.md)

# Appendix A: Advanced features

> [!IMPORTANT]
> **These features are experimental.** They work, but they are less exercised
> than the rest of the workbench. Check their results against a case whose
> answer is already known before relying on them.

## A.1 Gaussian beam sources

A **Gaussian beam** launches a beam with a Gaussian transverse profile from one
domain face into the domain. It needs no geometry on the face, which makes it
the source for illuminating a scatterer, an aperture or a lens with a known
polarisation.

<kbd>Add Gaussian Beam</kbd> creates the beam on the Z min face and opens its
panel. The panel has four rows of its own, followed by the waveform rows of
Section 8.2:

- `Launch face:` — one of the six faces, each labelled with the direction the
  beam travels, such as `Z min (z0) → +Z`.
- `Polarization angle:` — the direction of $\boldsymbol{E}$ within the face, in
  degrees (default **0**).
- `Beam waist w0:` — the waist, in millimetres (default **auto**).
- `Directional (one-way launch into the domain)` — **on**. Off, the source is a
  bare E sheet that radiates both ways, half of it into the absorber behind.

On OK the launch face is set to PML, and the Domain panel shows it as
`Gaussian beam (absorbing)` ([Section 6.2](06-domain-and-mesh.md#62-boundary-conditions)). The beam starts from a plane one
absorber depth inside the face, and the absorber behind it takes the backward
radiation.

**Polarisation.** The angle is measured in the face's own transverse frame,
from its first axis towards its second; with the inward normal the two axes
form a right-handed set. The panel names both axes for the selected face; on
Z min, 0° points $\boldsymbol{E}$ along $+x$ and 90° along $+y$. The same
physical polarisation therefore takes a different angle on opposite faces:
$\boldsymbol{E}$ along $z$ is 90° on X min but 0° on X max.

<a id="table-a-1"></a>
*Table A.1: The transverse axes of each launch face (angle 0°, then 90°).*

| X min | X max | Y min | Y max | Z min | Z max |
|:-:|:-:|:-:|:-:|:-:|:-:|
| *y*, *z* | *z*, *y* | *z*, *x* | *x*, *z* | *x*, *y* | *y*, *x* |

**Waist.** $w_0$ is the radius at which the E amplitude falls to $1/e$
(intensity to $1/e^2$). The beam starts with a flat phase front, so the waist
sits on the launch plane. It stays collimated over the Rayleigh range
$z_R = \pi w_0^2/\lambda$ and diverges beyond it at
$\theta \approx \lambda/(\pi w_0)$; a waist many wavelengths across
approximates a plane wave. A waist of 0, shown as
`auto (half the face half-width)`, takes half of the smaller half-width of the
face inside the absorber. Beneath the rows, the panel reports the resolved
$w_0$, $z_R$ at the waveform's frequency, and the fraction of the on-axis
amplitude still present at the edge of the absorber.

> [!CAUTION]
> **The beam must fit inside the face**
>
> The launch sheet is set to zero over the absorber cells at the edges of the
> face. A beam that still carries amplitude there is cut off sharply, and
> diffracts from the cut. At the automatic waist the amplitude at the edge is
> $e^{-4} \approx 1.8\%$. Where a wider beam is needed, widen the domain rather
> than enlarge the waist, and check the panel's edge figure.

The launched amplitude is proportional to the waveform's `Amplitude`, but is
not calibrated to a field strength. Measure the level with a probe where an
absolute value is needed.

## A.2 SPICE co-simulation

A SPICE drive couples the full-wave run to a circuit in ngspice. The two
advance together: at each time step the circuit sees the port as a voltage
source, taken from the fields, behind a small series resistance, and returns
the current that flows, which the port injects into the grid. This suits a
nonlinear or many-component circuit. A plain R, L or C needs no ngspice: give
it to the lumped port's own network ([Section 8.4](08-full-wave.md#84-lumped-ports)). A SPICE drive needs `PySpice`
and the ngspice shared library, whose path is set in Settings ([Section 2.3](02-installation-and-setup.md#23-the-settings-dialog)).

Two kinds of port take a SPICE drive:

- **Lumped port.** In the Lumped Port panel, set `Drive:` to
  `External SPICE circuit`. The circuit takes the place of the R/L/C network,
  whose rows are hidden; the port line comes from the two terminals as for any
  lumped port ([Section 8.4](08-full-wave.md#84-lumped-ports)), the `+` terminal being the netlist's plus node.
- **Waveguide port.** In the Waveguide Port panel, set `Drive:` to
  `External SPICE circuit`. The circuit is connected across the port plane: it
  drives the mode of the conductor ticked under **Drive** in the conductor table,
  whose waveform columns are hidden, and every other row still terminates its
  own mode. Tick exactly one row. The face is still the port, as with the
  waveform drive: no PML, no PEC wall, no background spacing, and exact at DC
  ([Section 8.3](08-full-wave.md#83-waveguide-ports)). A matched generator in the netlist, an EMF behind a
  resistance equal to the port's $Z_0$, launches half its EMF as the forward
  wave and absorbs what returns, as a real matched source does.

Both take the same three rows: `Netlist:`, with a <kbd>Browse…</kbd> button;
`Node + :`, default **port1p**; and `Node - :`, default **0**. The netlist must
follow four rules:

1. **Both nodes already exist in the netlist.** The workbench connects its own
   port element between them; add no source or port element for the port.
2. **Each node has a DC path to ground node `0`.** Using `0` as the minus node
   is the simplest way.
3. **The workbench runs the analysis.** Analysis and output cards (`.tran`,
   `.ac`, `.op`, `.print`, `.meas`, `.end` and the like) are removed, and a
   transient stepped at the FDTD time step is added. The first line is the
   title, as in any SPICE deck.
4. **One netlist drives one port.** Several SPICE-driven ports run separate circuits,
   not one shared circuit.

A netlist that satisfies all four, for a 1 V pulse generator with 50 Ω source
resistance and a diode limiter across the port:

```spice
* Pulse generator with a diode limiter across the port
V1  src     0       PULSE(0 1 0 50p 50p 1n 2n)
R1  src     port1p  50
D1  port1p  0       DLIM
.model DLIM D(IS=1e-14 N=1)
.tran 1p 5n
.end
```

Node `port1p` and ground exist, and `port1p` reaches ground through `R1` and
`V1`. The `.tran` and `.end` lines are removed at run time, so the same file
still runs on its own in ngspice. Each SPICE-driven port records its voltage and
current ([Section 11.1](11-results.md#111-the-results-tree)). Two properties appear only in the property editor, both
**off**: `UseInitialConditions` starts the transient from the netlist's initial
conditions instead of its DC solution, and `InvertPortCurrent` reverses the
sign of the port current.

## A.3 The port matrix (Z / Y)

A single run gives each port's impedance with every other port terminated as it
is, so the answer changes when a termination changes. The **impedance matrix**
$\boldsymbol{Z}$, defined by $\boldsymbol{V} = \boldsymbol{Z}\boldsymbol{I}$
over the port voltages and currents, does not: it is a property of the
structure, from which the response to any set of terminations follows.

Each run supplies one voltage and one current per port: $N$ equations against
the $N^2$ entries of $\boldsymbol{Z}$. An $N$-port matrix therefore needs $N$
independent excitations, and <kbd>Port Matrix (Z / Y)</kbd> runs the solver
once per selected port, driving that port while every other source in the
document is silenced. The geometry is voxelised once for the whole sweep; only
the solve repeats.

Waveform-driven waveguide ports, one entry per conductor row, and lumped ports can
take part. The command opens the `Wavesim: Port Matrix` dialog, which lists
them with every one ticked, states the size and cost
(`N ports → an N×N matrix, N solver runs.`), and starts with
<kbd>Run sweep</kbd>. The overwrite question follows (<a href="05-command-reference.md#54-solving">Section 5.4</a>), and each
run shows its own progress window, `Drive k of N: …`.

Ports left out stay in their terminations and become part of the network the
matrix describes. A 2 × 2 block of a six-port structure costs two runs, and
gives the two-port matrix of the structure **including** the other four
terminations, which is usually the quantity wanted. Every run presents the same
terminations: a lumped port with no drive is given a voltage source in series
with its load, which at zero amplitude leaves the load unchanged. All runs use
one waveform, that of the first selected port that carries one.

The result is a **Port Matrix** group beside Results, written to the `matrix`
folder ([Section 12.2](12-workbench-and-solver.md#122-what-is-written-to-disk)). It holds `Z matrix (N×N)` and one group per run,
`Drive k: …`, with every port's voltage and current in that run. The matrix
window draws each entry in an $N \times N$ grid on one shared scale, with these
controls:

- **View** — **R and X**, `Magnitude |Z| (log)`, `Equivalent L (Im/ω)` or
  `Equivalent C (−1/ω·Im)`. An entry whose equivalent L or C is flat across the
  band behaves as a lumped element there.
- **Quantity** — `Z (impedance)` or `Y = Z⁻¹ (admittance)`, the same
  measurement inverted frequency by frequency. A shunt element is easier to
  read in $\boldsymbol{Y}$.
- **Window** — the tapers of [Section 11.3](11-results.md#113-time-series-windows), applied to every record of the
  sweep.
- **Read at** — a frequency slider, marked on every plot, with the matrix at
  that frequency in a table beneath.

Under the grid, a **quality strip** plots two curves. The solid one is the
reciprocity error $\max|Z_{ij} - Z_{ji}| / \max|Z|$, which is small for a
passive, reciprocal structure. The dashed one is the conditioning of the $N$
drives, 1 being ideal. Frequencies where the conditioning exceeds $10^{10}$, or
where a drive put in almost no energy, are not reported, and appear as gaps. A
band where either curve climbs is a band where the runs did not measure one
linear network, and the matrix there is not to be trusted.

> [!CAUTION]
> **What the matrix is not**
>
> The matrix is reported **at the port planes** and is not de-embedded: it
> includes any line between a plane and the component, and a lumped port's own
> cell capacitance ([Section 8.4](08-full-wave.md#84-lumped-ports)). No equivalent circuit, T or Π, is fitted to
> it. It is not an $S$-parameter matrix; the results exporter derives one from
> it, against a chosen reference impedance, and writes it as a Touchstone file
> ([Section C.3](c-scripting-and-agent-bridge.md#c3-the-results-exporter)). A document that contains a SPICE-driven port is refused, because a
> circuit-driven source cannot be silenced between runs.

[Contents](README.md) · Previous: [12 How the workbench uses the solver](12-workbench-and-solver.md) · Next: [Appendix B: Files a run writes](b-run-files.md)
