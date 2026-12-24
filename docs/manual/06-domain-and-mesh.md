[Contents](README.md) · Previous: [5 Command reference](05-command-reference.md) · Next: [7 Materials](07-materials.md)

# 6 The domain and the mesh

The **Domain** defines the region that is solved: the extent of the box, the
condition on each of its six faces, and the grid of cells inside it. It is
created with the Simulation and listed first beneath it, and double-clicking it
opens its panel ([Figure 6.1](#figure-6-1) and [Figure 6.2](#figure-6-2)). Edits take effect immediately: the
cell counts and the grid in the 3-D view follow each change. Cancel restores
the state the panel opened with.

## 6.1 The domain box and background spacing

The box is the smallest box that contains the contents of the simulation
([Section 3.3](03-concepts.md#33-automatic-domain-sizing)), extended on each face by a **background spacing**. The panel has
one spacing row per face under **Background spacing**, each default **0 mm**,
and `Same background spacing on all faces` drives all six from the first. The
spacing is filled with the **background material** selected in the same panel
([Chapter 7](07-materials.md)).

The 3-D view draws the box as a blue wireframe. It encloses the entire grid,
and nothing outside it is solved. An orange box inside it marks the inner edge
of the absorber ([Section 6.3](#63-position-of-the-absorber)). The Domain's eye icon hides both boxes and
leaves the mesh drawn, so the mesh can be compared with the geometry alone.

<a id="figure-6-1"></a><a id="figure-6-2"></a>
<table>
<tr>
<td align="center" valign="top" width="50%"><img src="images/domain-panel-full-wave.png" width="349" alt="The Domain panel, full wave"><br><em>Figure 6.1: The Domain panel, full wave.</em></td>
<td align="center" valign="top" width="50%"><img src="images/domain-panel-electrostatic.png" width="349" alt="The Domain panel, electrostatic"><br><em>Figure 6.2: The Domain panel, electrostatic. In magnetostatic mode the choices at its foot are <code>Flux wall</code> and <code>Symmetry</code>.</em></td>
</tr>
</table>

Unlike the other panels, the Domain panel does not grey out a row bound to an
expression ([Section 3.4](03-concepts.md#34-parametric-models-expressions-and-varsets)). Edit such a property through its expression: a value
typed into the panel is replaced at the next recompute.

## 6.2 Boundary conditions

Each face has its own condition, chosen from the set the solver mode offers:

<a id="table-6-1"></a>
*Table 6.1: The boundary conditions offered in each solver mode.*

| Mode | Choices | Default | Meaning |
|---|---|---|---|
| Full wave | `PML`, `PEC` | **PML** | PML absorbs outgoing waves. PEC is a perfectly conducting wall. |
| Electrostatic | `Ground`, `Symmetry` | **Ground** | Ground holds φ = 0 and makes the box the reference conductor. Symmetry lets no field line cross the face: a mirror plane. |
| Magnetostatic | `Flux wall`, `Symmetry` | **Flux wall** | A flux wall is a perfect conductor that no flux crosses, and joins whatever touches it. Symmetry is a magnetic mirror ([Section 10.6](10-magnetostatic.md#106-boundaries-and-box-size)). |

All three sets are stored, so switching mode loses none. Particle tracking uses
the electrostatic set for the field and the magnetostatic set for the coils
([Section 11.2](11-particle-tracking.md#112-switching-modes-and-what-changes)).
`PML thickness:` sets
the absorber depth, default **8 cells**; no static mode has an absorber,
and they all hide the row. `Same condition on all faces` drives every face from the
first.

Two further conditions are set by an object on the face rather than chosen, and
appear as greyed-out entries:

- `Waveguide port` — a face that carries a waveguide port. The port itself terminates
  the face, so the face has no PML, no PEC wall and no background spacing; its
  spacing row is taken as zero whatever it holds. Deleting the port returns the
  face to the ordinary conditions.
- `Gaussian beam (absorbing)` — a face from which a Gaussian beam launches
  ([Section A.1](a-advanced-features.md#a1-gaussian-beam-sources)). The beam starts from a plane just inside the face, so the
  face behind it is always absorbing. Deleting the beam returns the face to the
  ordinary conditions.

## 6.3 Position of the absorber

> [!CAUTION]
> **The absorber is inside the box, not around it**
>
> The PML occupies the outermost cells of the drawn box, **8** of them by
> default; it is not a shell added outside it. Three consequences follow.
>
> - The background spacing is the only clearance between the geometry and the
>   absorber, and it is 0 mm until set. On a PML face without spacing, the
>   outer surface of the model lies inside the absorber. Such a face needs
>   spacing greater than the absorber depth, plus a margin in which the near
>   field of the structure can decay.
> - Geometry carried straight out through a face at constant cross-section is
>   absorbed as though it continued to infinity. This is what zero spacing is
>   for: it is how a line, substrate or trace is made infinitely long.
> - A body that ends, bends or changes cross-section inside the absorber
>   reflects from its own discontinuity. The result looks like a poor absorber,
>   not like a modelling error.
>
> The workbench checks for this twice. The Domain panel shows a live red notice
> beginning `In the PML:`, judged from the bodies' bounding boxes:
>
> ```
> In the PML: Trace ends inside the x1 absorber (42 to 50 mm). A PML terminates what runs straight out
> through it; a body that stops or changes section in there reflects. Carry it out to the face, or raise
> that face's background spacing past 8 mm.
> ```
>
> At run time the Report view repeats the check on the voxelised cells, which
> also catches a cross-section that varies inside the absorber:
>
> ```
> Wavesim: the x1 absorber is not invariant along x: … cells in its 8-cell shell differ from the section at
> its inner edge …
> ```

## 6.4 What sets the cell size

In full wave the cell size follows from the wavelength:

```math
\Delta = \frac{c}{f_{\max} \cdot N_\lambda \cdot \sqrt{\varepsilon_r \mu_r}},
```

where $f_{\max}$ is the Simulation's maximum frequency and $N_\lambda$ the
`Resolution:` row, in cells per wavelength (default **20**). With the graded
mesh ([Section 6.5](#65-the-graded-mesh-and-its-controls)), ε<sub>r</sub> and μ<sub>r</sub> are those of the
background material, and each dielectric body is meshed at its own, shorter
wavelength. The grid is rectilinear, so that finer spacing runs across the
whole slab the body spans on each axis, not across the body alone. With a
uniform grid, ε<sub>r</sub> and μ<sub>r</sub> are those of the highest-index
non-PEC material, so the one cell size is fine enough everywhere.

A static run, electrostatic or magnetostatic, has no frequency, and therefore
no wavelength. The field varies fastest across the thinnest part of the model,
so the cell size is the thinnest bounding-box dimension of any material body,
conductors included, divided by the `Resolution:` row, here in cells per
smallest feature (default **10**). A body with no thickness along an axis, such
as a flat sheet, is judged by its other two dimensions.

Both resolutions are stored, so switching mode loses neither. The cell size is
derived again whenever one of its inputs changes: the resolution, the
background material or the grid mode in the Domain panel; the maximum frequency
or the solver mode, when the Simulation panel is accepted; and, in either
static mode, the set of bodies assigned to materials. The
<kbd>Default from max frequency</kbd> button (<kbd>Default from geometry</kbd>
in a static mode) repeats the same derivation on demand; it is never required.

With the graded mesh, the `Cell size dx/dy/dz:` rows are greyed out and show
the derived background size. With a uniform grid a size can be typed in, and
`Uniform cubic cells (dy = dz = dx)` keeps the three equal. A typed size is
replaced whenever one of the inputs above changes.

## 6.5 The graded mesh and its controls

`Non-uniform grid (snap to features)` is **on** in a new Domain. Grid lines are
then placed on the geometry itself, so no cell is half metal:

- on every face of each body's bounding box;
- on flat faces normal to an axis: the walls of a slot, pocket or step;
- on the silhouettes of cylinders parallel to an axis;
- on the outlines where two faces meet, such as the circles bounding a bevel;
- through the centre of a full circle, where this adds no cells.

The intervals between these lines are filled with cells no larger than the
target size, graded up to the background size away from fine features.
Absorber cells stay uniform at the background size: nothing is snapped or
refined inside the absorber. Three rows set the balance between accuracy and
cost:

<a id="table-6-2"></a>
*Table 6.2: The graded-mesh controls.*

| Row | Default | What it does |
|---|---|---|
| `Max grading ratio:` | **1.5** | The largest size ratio between neighbouring cells. A larger ratio grades faster and uses fewer cells. |
| `Min cell size:` | **0 mm** (no limit) | The smallest cell the mesher may make. Feature lines closer together than this are merged, which moves an interface by up to half this size. It protects the time step ([Section 6.8](#68-the-cost-of-a-fine-cell)). |
| `Refine at curved surfaces:` | **up to 1.0x finer** (off) | A gently curved surface tangent to a grid plane — a sphere's pole, a cylinder's side — otherwise collapses into a single flat step. Values above 1 allow cells that much finer there. The refinement adds whole planes of cells, so modest values are best. |

## 6.6 Refining one body

Where the automatic mesh is too coarse across a body — usually the
cross-section of a transmission line — <kbd>Refine Body Mesh</kbd> sets the
cell count across the selected body directly ([Figure 6.3](#figure-6-3)). The panel takes
`Cells across X:`, `Y:` and `Z:`, counted across the body's bounding box, and
opens with the counts the body already holds. A count of 0 reads `off` and
makes no request on that axis. As the counts are typed, the panel reports the
resulting target `Cell size:` and the whole `Grid:` — cell counts, finest cell
and time step `dt`. <kbd>Clear refinement</kbd> returns all three to 0.

The request is stored on the body, as the properties `WavesimCellsX`, `Y` and
`Z`. It moves with the body, survives reassignment to another material, and can
be bound to an expression for a sweep. Bodies selected together receive the
same request. OK is a single undo step; Cancel restores the previous requests.

The count is a lower bound. Interior features such as holes or slots divide a
body with their own grid lines, and each part receives at least its share, so
the body can end up with more cells than requested. A request can make a
body's cells finer, never coarser. The panel warns in orange when the request
cannot be met as stated: when `Min cell size` is coarser than the requested
cells, when the graded mesh is off (the request is then ignored), and when
interior features give more cells than asked.

<a id="figure-6-3"></a>
<p align="center"><img src="images/refine-body-mesh-panel.png" width="367" alt="The Refine Body Mesh panel"></p>
<p align="center"><em>Figure 6.3: The Refine Body Mesh panel, with its grid readout.</em></p>

## 6.7 Looking at the mesh

The Domain draws its grid on three planes, one normal to each axis, placed by
the properties `GridPlaneX`, `Y` and `Z` and switched on by `ShowGridPlaneX`,
`Y` and `Z`, all **off**. The cross-section toolbar ([Section 5.6](05-command-reference.md#56-the-cross-section-toolbar)) drives these
properties: it cuts the model open on one plane and draws that plane's grid, so
the cells are seen against the true cross-section ([Figure 6.4](#figure-6-4) and [Figure 6.5](#figure-6-5)).

<a id="figure-6-4"></a><a id="figure-6-5"></a>
<table>
<tr>
<td align="center" valign="top" width="50%"><img src="images/grid-tilted-body.png" width="349" alt="A grid plane through a tilted body"><br><em>Figure 6.4: A grid plane through a tilted body. The blue box is the domain, the orange box the inner edge of the absorber. The graded cells lie on the body's bounding box, not on its inclined faces.</em></td>
<td align="center" valign="top" width="50%"><img src="images/coax-cross-section.png" width="349" alt="A cross-section of the coax with the mesh drawn on the cut"><br><em>Figure 6.5: A cross-section of the coax, with the mesh drawn on the cut.</em></td>
</tr>
</table>

The line colour shows where each line comes from: **dark** lines are placed on
geometry, **grey** lines fill the intervals between them, and **orange** lines
lie in the absorber, whose cells are uniform at the background size. Past 400
lines along an axis, the drawing shows only every few lines, so a dense grid
can look coarser than it is. The lines placed on geometry have an allowance of
their own, so the thinning never drops one of them. Only the drawing is
thinned, never the mesh.

## 6.8 The cost of a fine cell

A full-wave run advances in fixed time steps $\Delta t$, and the grid limits
the step ([Section 8.1](08-full-wave.md#81-what-the-solver-is-doing)):

```math
\Delta t = \frac{0.99}{c\sqrt{\dfrac{1}{(\Delta x_{\min})^2} + \dfrac{1}{(\Delta y_{\min})^2} + \dfrac{1}{(\Delta z_{\min})^2}}},
```

where each $\Delta_{\min}$ is the narrowest cell anywhere along that axis. A
single fine cell therefore sets the step for the whole domain. With 1 mm cubic
cells, $\Delta t = 1.91$ ps. A single layer of 0.1 mm cells anywhere in the
domain reduces it to 0.33 ps, so the same simulated time takes 5.8 times as
many steps, in every cell of the model. Run time scales as the number of cells
times the number of steps.

This is why the graded mesh refines only where the geometry needs it, why
curvature refinement is off by default, and why `Min cell size` exists. The
Simulation panel's `Time steps:` row and the Refine panel's `dt` both report
the cost before a run. A static solve has no time step, so there a fine cell
costs only its share of the cell count.

The graded mesh is capped at 10 million cells. A graded mesh over the cap is
coarsened as a whole, step by step, until it fits. No message is printed; the
cell count in the Domain panel is the only sign. A uniform grid over the cap
stops the run instead, with this error in the Report view:

```
Voxel grid too large: … cells (limit 10,000,000). Use a coarser grid or smaller geometry.
```

[Contents](README.md) · Previous: [5 Command reference](05-command-reference.md) · Next: [7 Materials](07-materials.md)
