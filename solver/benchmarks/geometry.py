"""Analytic shapes from a case JSON -> a ``wavesim_solver`` grid.

Each conductor becomes a named PEC part (staircase: the cells whose centre is
inside it) and, for the conformal path, contributes to the six Dey-Mittra open
fractions. Dielectrics are placed with subpixel smoothing on both paths
(``wavesim.eps_smoothing = "subpixel"``, the default) or snapped to whole
cells (``"none"``), so the staircase/conformal switch changes only the conductors.

Open fractions are computed from exact chords. Every primitive's intersection
with an axis-parallel line is one closed-form interval, so an edge's covered
length is exact; a face's covered area integrates those exact chords at
``face_subsamples`` offsets across it. The array convention is the solver's:
``pec_edge_open_x[i, j, k]`` is the Ex edge from ``x[i]`` to ``x[i+1]`` at
``(y[j], z[k])`` and ``pec_face_open_x[i, j, k]`` the Hx face at ``x[i]``
spanning cell ``(j, k)`` (see ``solver/tests/conformal_shapes.py``).

Box mapping: the electrostatic solver's box runs from node 0 to node N-1 on
each axis (``electrostatics._boundary_layer``). A domain of length L at spacing
h is therefore built with ``L/h + 1`` cells, the domain minimum on node 0 and
its maximum on the last carried node.
"""

import numpy as np

import wavesim_solver as ws

AXES = "xyz"


def _others(a):
    return tuple(b for b in range(3) if b != a)


# ---------------------------------------------------------------------- #
# Shapes
# ---------------------------------------------------------------------- #

def inside(shape, X, Y, Z, tol=0.0):
    """Boolean mask of points inside ``shape`` (closed, grown by ``tol``)."""
    P = (X, Y, Z)
    t = shape["type"]
    if t == "box":
        out = np.ones(np.broadcast(X, Y, Z).shape, dtype=bool)
        for a in range(3):
            out &= (P[a] >= shape["min"][a] - tol) & (P[a] <= shape["max"][a] + tol)
        return out
    if t == "sphere":
        c, r = shape["center"], shape["radius"] + tol
        return sum((P[a] - c[a]) ** 2 for a in range(3)) <= r * r
    if t == "cylinder":
        A = AXES.index(shape["axis"])
        c, r = shape["center"], shape["radius"] + tol
        o1, o2 = _others(A)
        radial = (P[o1] - c[o1]) ** 2 + (P[o2] - c[o2]) ** 2 <= r * r
        return radial & (np.abs(P[A] - c[A]) <= 0.5 * shape["length"] + tol)
    out = inside(shape["base"], X, Y, Z, tol)
    for m in shape["minus"]:
        out &= ~inside(m, X, Y, Z, -tol)
    return out


def bbox(shape):
    """``(lo, hi)`` corner arrays of the shape's bounding box."""
    t = shape["type"]
    if t == "box":
        return np.array(shape["min"], float), np.array(shape["max"], float)
    if t == "sphere":
        c, r = np.array(shape["center"], float), shape["radius"]
        return c - r, c + r
    if t == "cylinder":
        A = AXES.index(shape["axis"])
        c = np.array(shape["center"], float)
        half = np.full(3, shape["radius"])
        half[A] = 0.5 * shape["length"]
        return c - half, c + half
    return bbox(shape["base"])


def _chord(shape, a, coords, tol):
    """Interval ``(lo, hi)`` where a line along axis ``a`` crosses a primitive.

    ``coords`` maps each of the other two axis indices to (broadcastable)
    arrays of the line's transverse position. ``lo > hi`` means no crossing.
    """
    o1, o2 = _others(a)
    p, q = coords[o1], coords[o2]
    t = shape["type"]
    if t == "box":
        lo_, hi_ = shape["min"], shape["max"]
        hit = ((p >= lo_[o1] - tol) & (p <= hi_[o1] + tol)
               & (q >= lo_[o2] - tol) & (q <= hi_[o2] + tol))
        return (np.where(hit, lo_[a], np.inf), np.where(hit, hi_[a], -np.inf))
    if t == "sphere":
        c, r = shape["center"], shape["radius"]
        d2 = r * r - (p - c[o1]) ** 2 - (q - c[o2]) ** 2
        half = np.sqrt(np.maximum(d2, 0.0))
        hit = d2 > 0.0
        return (np.where(hit, c[a] - half, np.inf), np.where(hit, c[a] + half, -np.inf))
    if t == "cylinder":
        A = AXES.index(shape["axis"])
        c, r, L = shape["center"], shape["radius"], shape["length"]
        if a == A:
            hit = (p - c[o1]) ** 2 + (q - c[o2]) ** 2 <= r * r
            return (np.where(hit, c[a] - 0.5 * L, np.inf),
                    np.where(hit, c[a] + 0.5 * L, -np.inf))
        s_ax = o1 if o2 == A else o2              # transverse axis in the disc plane
        along = coords[A]
        d2 = r * r - (coords[s_ax] - c[s_ax]) ** 2
        half = np.sqrt(np.maximum(d2, 0.0))
        hit = (d2 > 0.0) & (np.abs(along - c[A]) <= 0.5 * L + tol)
        return (np.where(hit, c[a] - half, np.inf), np.where(hit, c[a] + half, -np.inf))
    raise ValueError(f"_chord: {t!r} is not a primitive")


def _overlap(lo, hi, u0, u1):
    return np.maximum(np.minimum(hi, u1) - np.maximum(lo, u0), 0.0)


def covered_length(shape, a, coords, u0, u1, tol=0.0):
    """Length of the segment ``[u0, u1]`` along axis ``a`` inside ``shape``."""
    if shape["type"] != "difference":
        return _overlap(*_chord(shape, a, coords, tol), u0, u1)
    blo, bhi = _chord(shape["base"], a, coords, tol)
    out = _overlap(blo, bhi, u0, u1)
    for m in shape["minus"]:
        mlo, mhi = _chord(m, a, coords, 0.0)
        out = out - _overlap(np.maximum(blo, mlo), np.minimum(bhi, mhi), u0, u1)
    return np.maximum(out, 0.0)


def _check_primitive_difference(shape):
    if shape["type"] == "difference":
        for s in [shape["base"]] + shape["minus"]:
            if s["type"] == "difference":
                raise ValueError("difference: base and minus must be primitives")


# ---------------------------------------------------------------------- #
# Grid
# ---------------------------------------------------------------------- #

def mesh_spacings(case):
    """The wavesim mesh sweep as a list of spacings in metres, coarse first."""
    mesh = case["wavesim"]["mesh"]
    a = AXES.index(mesh["axis"])
    L = case["domain"]["max"][a] - case["domain"]["min"][a]
    return [L / n for n in sorted(mesh["cells_across"])]


def _cells(case, h, pad_lo=(0, 0, 0), pad_hi=(1, 1, 1)):
    lo, hi = case["domain"]["min"], case["domain"]["max"]
    out = []
    for a in range(3):
        n = (hi[a] - lo[a]) / h
        if abs(n - round(n)) > 1e-6:
            raise ValueError(f"domain length along {AXES[a]} is not a whole "
                             f"number of cells at h = {h:g} m ({n:.6f})")
        out.append(int(round(n)) + pad_lo[a] + pad_hi[a])
    return out


def world_nodes(grid, case):
    """Node coordinates in the case frame, all N+1 per axis."""
    lo = getattr(grid, "bench_origin", case["domain"]["min"])
    return tuple(np.asarray(getattr(grid, c)) + lo[a] for a, c in enumerate(AXES))


def open_fractions(grid, case, subsamples=16):
    """The six open-fraction arrays for all conductors of ``case``."""
    nodes = world_nodes(grid, case)
    shape = (grid.Nx, grid.Ny, grid.Nz)
    tol = 1e-9 * max(n[-1] - n[0] for n in nodes)
    lo = [n[:-1] for n in nodes]                  # N per axis: node i
    hi = [n[1:] for n in nodes]                   # node i+1

    def bc(arr, axis):
        s = [1, 1, 1]
        s[axis] = -1
        return arr.reshape(s)

    conductors = [c["shape"] for c in case["conductors"]]
    for s in conductors:
        _check_primitive_difference(s)

    edges, faces = [], []
    for a in range(3):
        o1, o2 = _others(a)
        coords = {o1: bc(lo[o1], o1), o2: bc(lo[o2], o2)}
        u0, u1 = bc(lo[a], a), bc(hi[a], a)
        cov = sum(covered_length(s, a, coords, u0, u1, tol) for s in conductors)
        frac = 1.0 - np.broadcast_to(cov, shape) / (u1 - u0)
        edges.append(np.clip(frac, 0.0, 1.0))

    q = (np.arange(subsamples) + 0.5) / subsamples
    for n in range(3):
        a, b = _others(n)                         # chords along a, sampled across b
        u0, u1 = bc(lo[a], a), bc(hi[a], a)
        acc = np.zeros(shape)
        for t in q:
            coords = {n: bc(lo[n], n), b: bc(lo[b] + t * (hi[b] - lo[b]), b)}
            acc += np.broadcast_to(
                sum(covered_length(s, a, coords, u0, u1, tol) for s in conductors),
                shape)
        faces.append(np.clip(1.0 - acc / subsamples / (u1 - u0), 0.0, 1.0))

    # Node coordinates carry round-off (lo + i*h), which would leave ULP-sized
    # slivers on edges a grid-aligned surface fully covers or just misses.
    for arr in edges + faces:
        arr[arr < 1e-9] = 0.0
        arr[arr > 1.0 - 1e-9] = 1.0

    return dict(pec_edge_open_x=edges[0], pec_edge_open_y=edges[1],
                pec_edge_open_z=edges[2], pec_face_open_x=faces[0],
                pec_face_open_y=faces[1], pec_face_open_z=faces[2])


def cell_centres(grid, case):
    nodes = world_nodes(grid, case)
    return tuple(0.5 * (n[:-1] + n[1:]) for n in nodes)


def build_grid(case, h, geometry="conformal", pad_lo=(0, 0, 0), pad_hi=(1, 1, 1)):
    """Grid for ``case`` at spacing ``h``: named conductors, dielectrics, and
    (``geometry == 'conformal'``) the cut-cell fractions.

    ``pad_lo``/``pad_hi`` add whole cells beyond the domain per axis. The
    default suits the electrostatic solver (domain from node 0 to node N-1).
    A full-wave grid spans the domain with nodes 0..N (``pad_hi=0``), and a
    port face gets one extra cell on each side so the port plane, which sits
    one cell inside the grid, lands on the domain face."""
    if geometry not in ("staircase", "conformal"):
        raise ValueError(f"geometry must be staircase|conformal, got {geometry!r}")
    nx, ny, nz = _cells(case, h, pad_lo, pad_hi)
    grid = ws.set_vacuum(ws.create_grid(nx, ny, nz, h, h, h))
    lo = np.asarray(case["domain"]["min"], float) - h * np.asarray(pad_lo, float)
    grid.bench_origin = lo

    eps_bg = float(case.get("background_eps_r", 1.0))
    if eps_bg != 1.0:
        for arr in (grid.eps_x, grid.eps_y, grid.eps_z):
            arr[...] = eps_bg

    oversample = int(case["wavesim"].get("eps_oversample", 4))
    smoothing = case["wavesim"].get("eps_smoothing", "subpixel")
    if smoothing not in ("subpixel", "none"):
        raise ValueError(f"eps_smoothing must be subpixel|none, got {smoothing!r}")
    if smoothing == "none" and case.get("dielectrics"):
        # Staircase permittivity: each cell takes the eps_r of whatever holds its centre.
        xc, yc, zc = cell_centres(grid, case)
        X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
        for d in case["dielectrics"]:
            m = inside(d["shape"], X, Y, Z)
            for arr in (grid.eps_x, grid.eps_y, grid.eps_z):
                arr[m] = float(d["eps_r"])
    for d in case.get("dielectrics", []) if smoothing == "subpixel" else []:
        s = d["shape"]
        blo, bhi = bbox(s)
        blo, bhi = blo - lo, bhi - lo
        ws.smooth_shape_region(
            grid, lambda X, Y, Z, s=s: inside(s, X + lo[0], Y + lo[1], Z + lo[2]),
            float(d["eps_r"]), (blo[0], bhi[0]), (blo[1], bhi[1]), (blo[2], bhi[2]),
            oversample=oversample)
    for d in case.get("magnetics", []):
        # Same smoothing as a dielectric (mu averaged over each H component's
        # own box); the permittivity stays the background's.
        s = d["shape"]
        blo, bhi = bbox(s)
        blo, bhi = blo - lo, bhi - lo
        ws.smooth_shape_region(
            grid, lambda X, Y, Z, s=s: inside(s, X + lo[0], Y + lo[1], Z + lo[2]),
            eps_bg, (blo[0], bhi[0]), (blo[1], bhi[1]), (blo[2], bhi[2]),
            oversample=oversample, mu_r=float(d["mu_r"]))

    xc, yc, zc = cell_centres(grid, case)
    X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
    for c in case["conductors"]:
        mask = inside(c["shape"], X, Y, Z)
        if not mask.any():
            raise ValueError(f"conductor {c['name']!r} contains no cell centre at "
                             f"h = {h:g} m; refine the mesh")
        ws.name_pec_region(grid, mask, c["name"])

    if geometry == "conformal":
        fr = open_fractions(grid, case, int(case["wavesim"].get("face_subsamples", 16)))
        ws.set_material_arrays(grid, grid.eps_x, grid.eps_y, grid.eps_z,
                               grid.mu_x, grid.mu_y, grid.mu_z, **fr)
    return grid
