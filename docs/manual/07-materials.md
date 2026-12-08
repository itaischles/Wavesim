[Contents](README.md) · Previous: [6 The domain and the mesh](06-domain-and-mesh.md) · Next: [8 Full-wave (FDTD) simulations](08-full-wave.md)

# 7 Materials

A **material** is a set of electromagnetic constants together with the bodies
made of it. A body not assigned to a material takes no part in the simulation
([Section 3.3](03-concepts.md#33-automatic-domain-sizing)).

## 7.1 Creating a material and assigning bodies

<kbd>New Material</kbd> opens the material panel, which takes a name, a colour
and the constants. The material is created only on OK; Cancel leaves nothing
behind. Every new Simulation starts with two, **Vacuum** and **PEC**
([Section 3.1](03-concepts.md#31-the-simulation-container-and-its-groups)).

A body is assigned by dragging it onto the material in the model tree. No
selection is needed beforehand, and only solids are accepted. An assigned body
is listed beneath the material, as in [Figure 4.4](04-quick-start.md#figure-4-4), and takes its colour. A body
belongs to one material at a time: dropping it onto a second material moves it
there. Dragging it out of the material and back into the document leaves it
unassigned and grey. The material's eye icon shows and hides all its bodies
together.

Where bodies of different materials overlap, the shared cells take the material
of whichever body is later in the tree. That rule is not guaranteed; a Part
boolean that cuts one body out of the other gives each cell a single owner.

## 7.2 Permittivity, permeability, conductivity, PEC

<a id="table-7-1"></a>
*Table 7.1: The material properties, their panel rows and defaults.*

| Property | Panel row | Default | Notes |
|---|---|---|---|
| `Eps` | `Relative permittivity (eps_r):` | **1.0** | The panel accepts 1 and above. |
| `Mu` | `Relative permeability (mu_r):` | **1.0** | |
| `Sigma` | `Conductivity (S/m):` | **0.0** | Makes a lossy dielectric ([Section 7.3](#73-lossy-dielectrics-and-the-accuracy-limit)). |
| `Pec` | `Perfect electric conductor (PEC)` | **off** | Greys out the three rows above. |
| `MSConductor` | `Carries current:` | **Auto** | Magnetostatic mode only, and not for PEC: `Auto`, `Conductor` or `Insulator` ([Section 10.5](10-magnetostatic.md#105-conductors-and-resistors)). |

The conductivity box accepts 0 to 10<sup>8</sup> S/m.

The constants are frequency-independent; there is no dispersion model. A PEC
body holds E = 0 inside it. In a full-wave run it acts as a boundary condition;
in an electrostatic run it is a conductor held at a potential; in a
magnetostatic run it expels the magnetic field. The potential is a property of
the **body**, not of the material, because one PEC material commonly holds both
a trace and its ground plane, which must be at different potentials. Potentials
are set with <kbd>Set Potential</kbd> ([Section 9.3](09-electrostatic.md#93-conductor-conditions-the-set-potential-panel)), which the
<kbd>Set potentials…</kbd> button on a PEC material's panel also opens. In a
magnetostatic run a body with a conductivity can carry a DC current;
`Carries current:` decides whether it does ([Section 10.5](10-magnetostatic.md#105-conductors-and-resistors)).

> [!IMPORTANT]
> **μ<sub>r</sub> and waveguide ports.** The mode solve behind a waveguide port
> ([Section 8.3](08-full-wave.md#83-waveguide-ports)) assumes μ<sub>r</sub> = 1 on the port plane, so a magnetic
> material there leaves the reported $Z_0$, $L$ and $v$ unchanged. The
> full-wave run itself does use μ<sub>r</sub>.

## 7.3 Lossy dielectrics and the accuracy limit

A non-zero conductivity gives a lossy dielectric: silicon, soil, tissue, sea
water. A good conductor, however, is modelled as PEC, not as a large
conductivity, because of how the time-stepping treats loss. Each step damps E
in a lossy cell by the factor $(1-k)/(1+k)$, with

```math
k = \frac{\sigma \Delta t}{2 \varepsilon_0 \varepsilon_r},
```

that is, half a time step measured in units of the relaxation time
$\varepsilon_0 \varepsilon_r / \sigma$. Above $k = 1$ the factor is negative:
the field flips sign at every step instead of decaying, and dies away only very
slowly. The run completes and looks normal, but is wrong. The conductivity of a
metal lies far inside that regime. With 1 mm cells ($\Delta t$ = 1.91 ps,
[Section 6.8](06-domain-and-mesh.md#68-the-cost-of-a-fine-cell)) the limit is σ ≈ 9 S/m at ε<sub>r</sub> = 1 and about 740 S/m at
ε<sub>r</sub> = 80, while copper, at 5.8 × 10<sup>7</sup> S/m, gives
k ≈ 6 × 10<sup>6</sup>.

The material panel computes k on the current grid as the constants are typed.
Below the limit it shows

```
Lossy dielectric: sigma*dt/(2*eps0*eps_r) = … (must stay under 1). Conductivity does not affect the timestep.
```

Above it, the line turns red and begins

```
Material '…': sigma=… S/m at eps_r=… gives sigma*dt/(2*eps0*eps_r) = … > 1 on this grid's timestep.
```

The same sentence appears in the Report view at run time, but the run is not
stopped. A finer grid lowers Δt, and with it k; for a real metal, the remedy is
PEC. None of this applies to a magnetostatic run, which has no time step:
there, a copper body at 5.8 × 10<sup>7</sup> S/m is a conductor like any other,
and the panel shows no k.

Loss does not shorten the time step. A lossy material restricts the run to the
CPU ([Section 12.3](12-workbench-and-solver.md#123-compute-backends)).

## 7.4 Conformal PEC and subpixel smoothing

A body's surface rarely coincides with cell faces. Without correction, each
cell is assigned wholly to one material or the other, which renders the surface
as a staircase. Each field component then takes its material from the cells
around its own position on the grid, so a boundary that lies on a cell face is
placed exactly. Two options on the Simulation panel reduce the error of
boundaries that cut through cells:

- `Conformal (cut-cell) PEC conductors`, **on** in a new simulation. A cell
  face partly covered by a conductor is integrated over its open area, rather
  than counted as wholly metal or wholly open. This removes the first-order
  error in a line's impedance, and the spurious higher-order mode that a
  staircased conductor launches at a waveguide port. In return, voxelisation takes
  longer, because conductor surfaces are sampled finely, and the run may take
  more time steps. The smallest cut faces make the run unstable at the usual
  time step, so the solver measures each run and shortens the step as needed
  (typically to 70–85% of the usual step). The run summary reports the step
  used. Faces that a conductor barely clips (below 10% open) are also clamped,
  at a threshold the run summary reports.
- `Subpixel smoothing of dielectric interfaces`, **off** in a new simulation. A
  cell cut by a dielectric or magnetic boundary receives an averaged,
  direction-dependent permittivity and permeability, so results vary smoothly
  as the geometry moves. PEC is unaffected.

Conformal PEC also restricts the run to the CPU ([Section 12.3](12-workbench-and-solver.md#123-compute-backends)).

## 7.5 The background material

Every cell that no body fills, including the background spacing ([Section 6.1](06-domain-and-mesh.md#61-the-domain-box-and-background-spacing)),
holds the Domain's **background material**, selected in the Domain panel. A new
Simulation uses **Vacuum**. Any material can be selected. Where the document
has no vacuum material (ε<sub>r</sub> = μ<sub>r</sub> = 1, not PEC), the list
also offers `Vacuum (eps=1, mu=1)`. The background sets the coarse cell size of
the graded mesh ([Section 6.4](06-domain-and-mesh.md#64-what-sets-the-cell-size)).

A PEC background fills the box with metal, which dielectric bodies then
displace where they sit: one way of modelling the interior of a waveguide or
cavity. Conformal PEC does not apply to a metal background, whose walls follow
the cells as a staircase.

[Contents](README.md) · Previous: [6 The domain and the mesh](06-domain-and-mesh.md) · Next: [8 Full-wave (FDTD) simulations](08-full-wave.md)
