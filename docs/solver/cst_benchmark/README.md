# Wavesim compared with CST Studio Suite 2026

A few small problems, each exercising a different part of Wavesim, solved by
Wavesim and by CST. The **reference** is CST's adaptive tetrahedral solve.
Wavesim (conformal cut cells) and CST's Cartesian (hexahedral) solver run on
**the same three uniform grids**, each 1.5 times finer than the last, so the
graphs show how each solver approaches the reference as the grid is refined.

## Electrostatics

Capacitance error against CST tetrahedral, on each test's finest grid.

| test | quantity | CST tetrahedral | finest cell | Wavesim | CST hex, same grid |
|---|---|---|---|---|---|
| ES-1 | C(sphere) | 4.4513 pF | 0.611 mm | +0.45% | +0.82% |
| ES-2 | C(top plate) | 3.028 pF | 0.444 mm | -1.83% | -1.83% |
| ES-2 | C(top plate, bottom plate) | -2.0206 pF | 0.444 mm | -1.95% | -1.95% |
| ES-2 | C(bottom plate) | 3.0307 pF | 0.444 mm | -1.92% | -1.92% |

### ES-1: Sphere in a shell with a dielectric layer

A 10 mm sphere at 1 V inside a grounded shell of inner radius 20 mm; the inner half of the gap is a dielectric with εr = 4. *Exercises:* curved metal, curved dielectric boundary. Finest cell 0.611 mm; run time Wavesim 4 s, CST 193 s.

![ES-1: Sphere in a shell with a dielectric layer](img/es_01_sphere_dielectric.png)

### ES-2: Parallel plates with fringing

Two 20 × 20 × 1 mm plates with a 2 mm gap in a grounded 32 mm box; each plate is driven in turn for the capacitance matrix, and the top plate at 1 V for the fields. *Exercises:* sharp metal edges, fringing field, 2 × 2 capacitance matrix. Finest cell 0.444 mm; run time Wavesim 8 s, CST 161 s.

![ES-2: Parallel plates with fringing](img/es_02_plates_fringing.png)

The plate faces sit at a different position within the cells on each grid (on a grid line, half-way, a quarter of the way), so neither Cartesian solver converges smoothly here. On the finest grid Wavesim and CST's hexahedral solver agree to about 1e-7: for box-shaped metal at that position the two cut-cell schemes reduce to the same equations.

## Full wave (FDTD)

Error against CST's tetrahedral reference (frequency-domain solver for S-parameters, eigenmode solver for resonances), on each test's finest grid. CST hex is CST's time-domain or eigenmode solver on the same grid.

| test | quantity | finest cell | Wavesim | CST hex, same grid |
|---|---|---|---|---|
| FD-1 | S11: max complex error, 0.5–10 GHz | 0.222 mm | 0.035 | 0.002 |
| FD-1 | S21: max complex error, 0.5–10 GHz | 0.222 mm | 0.008 | 0.002 |
| FD-2 | 7 resonances, 6–15 GHz: max frequency error | 0.444 mm | 0.26% | 0.34% |

### FD-1: Coax with a dielectric bead

A 30 mm air coax (inner radius 2 mm, outer 5 mm) with a 10 mm long εr = 4 bead filling the gap in the middle; TEM ports at both ends, S-parameters referenced to the line impedance, 0.5–10 GHz. *Exercises:* TEM ports, S-parameters, curved metal, dielectric. Finest cell 0.222 mm; run time Wavesim 17 s, CST 239 s.

![FD-1: Coax with a dielectric bead](img/fd_01_coax_bead.png)

S21 agrees to within 0.01, but Wavesim's S11 phase is off as if the bead sat about 0.9 cells closer to port 1 than it does, on every grid (0.46, 0.30, 0.20 mm at 0.5, 0.33, 0.22 mm cells), so the S11 error falls only in proportion to the cell size and grows with frequency. CST's Cartesian solver on the same grids shows no such shift. The likely cause is the one also seen in the electrostatic sphere test: Wavesim stores one permittivity per cell, while the transverse electric field sits on the cell faces along the line, so each dielectric boundary normal to the field is displaced by about half a cell. Placing the bead without smoothing only reduces the shift to about 0.7 cells.

### FD-2: Cavity with a dielectric sphere

A 24 × 20 × 16 mm metal cavity holding an off-centre εr = 4 sphere of radius 4 mm; resonant frequencies between 6 and 15 GHz. *Exercises:* closed metal cavity, resonant frequencies, curved dielectric. Finest cell 0.444 mm; run time Wavesim 18 s, CST 110 s.

![FD-2: Cavity with a dielectric sphere](img/fd_02_cavity_sphere.png)

Grey bands on the line plots: points within two cells of metal (or, for the electric field, of a dielectric boundary), left out of the RMS difference.
