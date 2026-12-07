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

Grey bands on the line plots: points within two cells of metal (or, for the electric field, of a dielectric boundary), left out of the RMS difference.
