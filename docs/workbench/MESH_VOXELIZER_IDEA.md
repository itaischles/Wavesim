# Idea: a faster voxeliser built on a triangle mesh ("Option B")

Status: **not implemented**. This note records the idea so it can be picked up
later. It is written in plain language on purpose.

## What the voxeliser does today

The solver cannot read CAD shapes. It needs the space split into a 3D grid of
small boxes (cells), with each cell labelled: metal, plastic, gas and so on.
The voxeliser does that labelling.

It works like a bread slicer. For each body it:

1. **Cuts** the exact CAD shape with a flat plane at one height. FreeCAD's
   geometry engine (OpenCascade) returns the outline of the shape at that
   height.
2. **Checks** every grid point on that slice: inside the outline or outside?
3. Moves up one step and repeats, thousands of times.

Metal surfaces are sliced extra finely so the solver knows how much of each
boundary cell is covered (the "conformal" option).

## Why it is still slow

Each cut works on the exact curved CAD surfaces and costs about **0.1 s**.
A large model needs thousands of cuts. On the spark-gap cross model
(`sim\cross\v2.3.0\coarse\setup_td.FCStd`, about 4 million cells) that is
about 5,000 cuts, close to **9 minutes** if done one at a time.

Wavesim already spreads the cuts over several CPU cores, and the
inside/outside checks were made faster too (Option A, December 2026). That
brought the model from 256 s to about 147 s. Most of what remains is the
cutting itself, which those changes cannot speed up.

## What Option B is

Instead of cutting the exact CAD shape thousands of times:

1. FreeCAD converts each body **once** into a triangle mesh: a surface made
   of many small flat triangles, like a 3D-printing (STL) file.
2. A separate voxeliser, still part of Wavesim, slices that mesh. Slicing a
   triangle mesh is simple arithmetic, not a CAD operation.

FreeCAD is then only needed to produce the meshes, the "ground truth" shape.
The slicing could run outside FreeCAD (for example in the solver's Python,
which has numba) and use every core.

## How much faster it could be

Measured on the cross model's 11 bodies:

| Body | One exact CAD cut | Make the mesh (once) | One mesh cut |
|---|---|---|---|
| Outer casing | 162 ms | 0.2 s | 1.6 ms |
| Cathode / anode | 94-103 ms | 0.12 s | 1.0-1.2 ms |
| Gas / PEEK | 91-150 ms | 0.3-1.2 s | 0.4-1.5 ms |
| Simple rods | 5 ms | ~0 s | 0.1 ms |

That is roughly **60-100 times faster per cut**. The cutting part of a run
would go from minutes to seconds.

## The catches

- **Round parts become slightly faceted.** Triangles only approximate curved
  surfaces. Today circles are handled exactly, which keeps the grid
  mirror-symmetric (important for coax lines and the conformal option). A mesh
  brings back a small error, so the accuracy checks
  (`tools/check_mask_symmetry.py`, `tools/check_conformal_fractions.py`) would
  need re-validating. A middle way is to keep exact handling for circles and
  use the mesh for everything else.
- **Results change slightly.** Models would no longer voxelise to exactly the
  same numbers as before, and old cached voxelisations would be thrown away
  once.
- **Mesh fineness must be set deliberately.** FreeCAD's quick mesh call
  (`Shape.tessellate`) barely got finer when asked to. The fine meshes needed
  here would use `MeshPart.meshFromShape` with explicit tolerances.
- **It moves work between components.** `CONTRIBUTING.md` says voxelisation
  belongs to the workbench. Running it outside FreeCAD adds a new file to the
  job folder (the meshes) and a new step, so it is a design decision, not just
  a code change.

## Using a GPU

Not worth it, before or after Option B. After Option B only seconds of work
remain. The laptop GPU (NVIDIA T1200) also has no CUDA setup for Python and is
slow at the high-precision maths the exact rules rely on. A GPU only makes
sense for grids far finer than the ones used today.

## If you want to pick this up

Ask for something like:

> "Implement Option B from `docs/workbench/MESH_VOXELIZER_IDEA.md`: tessellate
> each body once in FreeCAD and slice the mesh instead of calling
> `Shape.slice`. Keep exact handling for circular sections, compare against
> the current voxeliser on the cross v2.3.0 model and report how much the
> arrays change."

A safe way to start is a side-by-side prototype that does not replace
anything, so the two voxelisers can be compared on real models before
deciding.
