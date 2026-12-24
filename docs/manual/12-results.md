[Contents](README.md) · Previous: [11 Particle tracking](11-particle-tracking.md) · Next: [13 How the workbench uses the solver](13-workbench-and-solver.md)

# 12 Results and post-processing

A completed run's output appears in the tree under **Results**, one entry per
recorded quantity. Double-clicking an entry opens its window. This chapter
covers the entries, the windows they open and the controls those windows carry.

## 12.1 The Results tree

Each monitor gives one entry, named after the monitor, and each port gives the
entries its kind calls for:

- **Snapshot** — a field-slice movie, or a single slice from a static run
  ([Section 12.5](#125-the-snapshot-viewer)).
- **Energy**, **Dissipation**, **Probe**, **Voltage**, **Current** — a time
  series ([Section 12.3](#123-time-series-windows)).
- **Waveguide port** — a **group** of its own, holding the port's mode shape, its
  voltage and current, and the impedance $Z(f)$ computed from them. They are
  grouped because they are one measurement of one plane.
- **Lumped port** — no plane and so no mode: its
  voltage, current and impedance entries sit directly under Results.
- **Field Along Curve** — a plot against the distance along the curve
  ([Section 9.6](09-electrostatic.md#96-fields-along-a-curve)).
- **Electrostatic run** — one **Capacitance matrix** entry ([Section 12.7](#127-electrostatic-results)).
- **Magnetostatic run** — one **Inductance matrix** entry ([Section 12.8](#128-magnetostatic-results)).
- **Particle tracking run** — **Trajectories** and **Particle report** entries
  ([Section 11.7](11-particle-tracking.md#117-reading-the-results)).

[Figure 3.1](03-concepts.md#figure-3-1) shows the Results group of the coax example.

<kbd>Run Simulation</kbd> discards the whole Results group and builds a new
one, so save anything worth keeping from a run — a figure, a number — before
starting the next. The **Port Matrix** group ([Section A.3](a-advanced-features.md#a3-the-port-matrix-z--y)) is separate, sits
beside Results, and survives a run.

> [!CAUTION]
> **Results live in the run folder, not in the document**
>
> An entry holds only a pointer to the run folder ([Section 13.2](13-workbench-and-solver.md#132-what-is-written-to-disk)) and the name
> of its data there; each window reads that data when it opens. If the folder
> has been moved, deleted or overwritten — by another document with the same
> file name, or by a new run that was started and cancelled — the entry stays
> in the tree but opens a warning, *“The result data is missing. The run output
> may have been moved or deleted”*. The electrostatic and magnetostatic
> summaries are the exceptions: their numbers are stored on the entry itself.

Every plot window has the standard matplotlib toolbar: home, back and forward,
pan, zoom, subplot spacing, axis settings and **Save**. **Save** writes the
figure as PNG, PDF or SVG at the window's current zoom and settings. Changing a
box or a checkbox in a window keeps the zoom and pan. The numbers themselves
are in the run folder's `results.npz` ([Appendix B](b-run-files.md)); the results exporter writes
a whole run to CSV tables, PNG plots and GIF animations in one step
([Section C.3](c-scripting-and-agent-bridge.md#c3-the-results-exporter)).

## 12.2 Results before the run ends

While a full-wave run is going in a console window ([Section 8.6](08-full-wave.md#86-running-a-simulation)),
<kbd>Refresh Results</kbd> asks the solver for what its monitors have recorded
so far. The solver writes it at its next time step, without stopping, and the
Results group is rebuilt from it and labelled with the progress, for example
**Results (partial: 23%, t = 1.12 of 4.8 ns)**. The command can be repeated as
often as wanted; each answer replaces the last.

A partial tree shows the record up to the current time. Snapshots animate up
to it, and probes, voltages, currents, energy and port voltages and currents
are plotted up to it. These windows offer the time view only: the spectrum of
a record cut off before it has rung down is not the structure's. Impedance
entries are left out for the same reason, and appear only when the run
finishes. A window opened from a partial tree carries a yellow banner saying
so, and keeps showing what it loaded; reopen the entry for newer data.

When the run finishes, its results replace the partial tree, and the run folder
is left exactly as it would have been without a refresh. A run that is
cancelled or fails after a refresh leaves the last partial tree in place until
the next run.

## 12.3 Time-series windows

Energy, dissipation and probe entries open a single plot against time. Voltage
and current entries — from a voltage or current monitor, a waveguide port or a
lumped port — add a row of two boxes beneath the plot ([Figure 12.1](#figure-12-1)):

- **View** switches the record between `Time domain` and three frequency views:
  `Spectrum |X(f)|`, `Spectrum |X(f)| (dB)` and `Spectrum phase`.
- **Window** selects the taper applied before the transform: **none (as
  recorded)**, Tukey, Exponential, Hann or Hamming. It is greyed out in the
  time view.

A spectrum's frequency axis opens on the band where the signal is above
one-thousandth of its peak. For a Gaussian pulse this reaches well past the
meshed band: an 8 GHz pulse opens on about 30 GHz. Use the toolbar's zoom to
return to the band of interest.

## 12.4 Frequency domain: impedance

An impedance entry divides the voltage spectrum by the current spectrum. Its
View box offers two presentations. Its Window box is always available, because
both series receive the same taper, which largely cancels in the ratio:

- **Bode (|Z| and phase)** — magnitude above, phase below. Read a resonance and
  its Q here; a phase of ±90° means a purely reactive impedance.
- **R and X** — real and imaginary parts on one linear axis ([Figure 12.2](#figure-12-2)). The
  lumped content is easy to read here: a series inductance appears as the
  straight line $X = 2\pi f L$, and a zero crossing of $X$ marks a resonance.

A waveguide port's impedance plot has a dotted guide line and a corner label at the
port's **reference impedance** $Z_{\mathrm{ref}}$, the $Z_0$ of its mode
([Section 8.3](08-full-wave.md#83-waveguide-ports)), so the departure of the measured $Z(f)$ from it can be read
directly. In [Figure 12.2](#figure-12-2), R lies on the 50.17 Ω line across the band.

Gaps in an impedance curve are not missing data. They are frequencies where the
excitation put in almost no energy, so the ratio would be one round-off error
divided by another; these points are left out. If a plot is mostly gaps, the
spectrum view of the voltage or current entry shows the band the drive actually
covered.

<a id="figure-12-1"></a><a id="figure-12-2"></a>
<table>
<tr>
<td align="center" valign="top" width="50%"><img src="images/port-voltage-view-box.png" width="349" alt="A port voltage with the View box open"><br><em>Figure 12.1: A port voltage with the View box open.</em></td>
<td align="center" valign="top" width="50%"><img src="images/coax-impedance-r-x.png" width="349" alt="The coax impedance in the R and X view"><br><em>Figure 12.2: The coax impedance in the <code>R and X</code> view.</em></td>
</tr>
</table>

## 12.5 The snapshot viewer

A snapshot entry opens the viewer of Figure 12.3: one colour map of the field
on the monitor's plane, in model coordinates, with a row of controls beneath. A
control with nothing to act on is left out: **Mask PEC** appears only where the
slice contains conductors, **Mask PML** only with an absorber, **Geometry**
only where there are outlines to draw, **Vectors** only for a vector field or a
potential, and **Field lines** only for a potential.

<a id="figure-12-3"></a><a id="figure-12-4"></a>
<table>
<tr>
<td align="center" valign="top" width="50%"><img src="images/snapshot-viewer.png" width="349" alt="The snapshot viewer on the coax's E-field slice"><br><em>Figure 12.3: The snapshot viewer on the coax's E-field slice.</em></td>
<td align="center" valign="top" width="50%"><img src="images/snapshot-viewer-vectors.png" width="349" alt="The same frame zoomed in, with Vectors on"><br><em>Figure 12.4: The same frame zoomed in, with Vectors on.</em></td>
</tr>
</table>

<a id="table-12-1"></a>
*Table 12.1: The snapshot viewer's controls.*

| Control | What it does — and when to change it |
|---|---|
| Component | `Ex`, `Ey`, `Ez` or the magnitude `\|E\|`, the default, and likewise for the other vector fields. Signed components use a blue–red map symmetric about zero, magnitudes a sequential one. Each is scaled on its own peak, so a weak component is not washed out. A tilted (Custom) slice also offers `Eu` and `Ev`, the parts along the plane's two plot axes, and `En`, the part through it. Its axes are `u` and `v` in millimetres from the plane's centre, each labelled with its world direction, and the area outside the domain is left blank. |
| Play, slider | Animate or step through the frames. Hidden for a static slice, which has only one. |
| Clip | The percentile of the field mapped to the top of the colour scale: **99.5%**, 99.9, 99, 98, 95 or `peak`. Below `peak`, the few hottest cells (a source point, a conductor edge) saturate, so the rest of the slice uses the full colour range. A lower value helps a slice that shows almost one colour; `peak` shows the true maximum. |
| Log scale | A logarithmic colour scale, for fields spanning decades — decay into an absorber, leakage through a gap. Clip greys out: a log scale needs no clipping. |
| Smooth | Shades between neighbouring cells instead of painting each cell flat; it adds no data. Switched off, it shows the actual cells and speeds up playback on a fine grid. |
| Banding | Off by default. It cuts the colour map into flat bands, so that equal steps of the field read as steps of colour, like contour lines. The number of bands is set under `Colour map bands:` in Settings (**12**, [Section 2.3](02-installation-and-setup.md#23-the-settings-dialog)). |
| Field lines | Potential slices only, on by default. It draws white lines along the in-plane electric field $\boldsymbol{E} = -\nabla\varphi$, derived from the slope of the potential. They run from conductor to conductor and cross the equipotentials at right angles. |
| Mask PEC | On by default, with two effects: it blanks the metal, cut at the CAD surface rather than the staircase, and it keeps the zeros inside the metal out of the smoothing, which would otherwise paint a false dark fringe along every conductor. Switched off, it shows what the run holds there. |
| Mask PML | On by default. It blanks the absorbing layer, where the field is absorbed by design. The dashed line marking the start of the absorber is drawn either way, and with the mask off a wave can be seen decaying into it. |
| Geometry | On by default. It outlines each material's cross-section in its own colour. The outlines are cut from the current CAD model, not from the voxels, so they show the true shape rather than the staircase; a body moved since the run is drawn where it is now. |
| Vectors | Overlays the in-plane field as arrows ([Figure 12.4](#figure-12-4)). Arrow length follows the field up to a cap, and arrows too short to show a direction are left out, so weak regions fade to plain colour rather than filling with dots. On a potential slice the arrows show $\boldsymbol{E} = -\nabla\varphi$ and are on by default, since they give the field lines their direction. |

## 12.6 Mode results

A waveguide port's mode entry opens the transverse mode shape the port launched and
absorbed ([Figure 12.5](#figure-12-5)): the potential φ across the port plane in colour, the
transverse E field as arrows, and the conductors outlined. The box in the upper
left lists the energised conductor, the plane's position, $Z_0$,
$\varepsilon_{\mathrm{eff}}$, the per-unit-length $C$ and $L$, the phase
velocity and the band. These are the quantities <kbd>Compute Mode</kbd> reports
before a run ([Section 8.3](08-full-wave.md#83-waveguide-ports)), stored with the result. The window has **Smooth**
and **Mask PEC** controls, which behave as in the snapshot viewer.

<a id="figure-12-5"></a>
<p align="center"><img src="images/mode-result.png" width="478" alt="A stored mode result: the coax's TEM mode"></p>
<p align="center"><em>Figure 12.5: A stored mode result: the coax's TEM mode, with its parameter box.</em></p>

## 12.7 Electrostatic results

An electrostatic run adds one entry per snapshot monitor, each a single φ, E or
D frame in the viewer above, with no Play button or slider, and one entry per
Field Along Curve monitor ([Section 9.6](09-electrostatic.md#96-fields-along-a-curve)). It also adds one **Capacitance
matrix** entry, named **Electrostatic solution** when no matrix was extracted.
Its window ([Section 9.5](09-electrostatic.md#95-running-and-reading-the-capacitance-matrix)) lists each conductor's condition, potential and
charge, then the Maxwell and mutual capacitance matrices, each labelled with
its convention and printed in automatic units (fF, pF, …). It is a plain table
window, with no plot toolbar; the results exporter writes the matrices to CSV
([Section C.3](c-scripting-and-agent-bridge.md#c3-the-results-exporter)). Its numbers are stored in the document, so it still opens after
the run folder is gone.

## 12.8 Magnetostatic results

A magnetostatic run adds one entry per snapshot monitor, each a single B, H, A
or J frame in the viewer above, with no Play button or slider, and one
**Inductance matrix** entry, named **Magnetostatic solution** when no matrix
was extracted. Its window ([Section 10.7](10-magnetostatic.md#107-running-and-reading-the-inductance-matrix)) lists each source with its current,
voltage, resistance and flux linkage, then the inductance matrix and, with two
or more sources, the coupling coefficients, in automatic units (nH, µH, …).
Entries that depend on a Set Current loop's self-inductance are greyed out. The
last table gives each Current Monitor's loop integral of H. A magnetostatic run
has no time series, so a Current Monitor gives no entry of its own. Like the
capacitance window, this is a plain table window whose numbers are stored in
the document; the results exporter writes them to CSV ([Section C.3](c-scripting-and-agent-bridge.md#c3-the-results-exporter)).

[Contents](README.md) · Previous: [11 Particle tracking](11-particle-tracking.md) · Next: [13 How the workbench uses the solver](13-workbench-and-solver.md)
