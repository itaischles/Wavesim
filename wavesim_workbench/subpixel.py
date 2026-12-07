# -*- coding: utf-8 -*-
"""Subpixel smoothing of the permittivity at dielectric interfaces (FreeCAD side).

Motivation
----------
A staircased (piecewise-constant, per-cell) permittivity makes the FDTD spatial
error only *first order* whenever a material boundary does not fall on a cell
edge, and makes derived quantities (resonances, S-params) jump discontinuously as
the geometry is nudged by less than a cell -- fatal for shape studies. Replacing
the boundary cells with an *anisotropic effective permittivity* restores (close
to) second-order accuracy and makes results vary smoothly with geometry. This is
the Kottke/Meep technique: https://meep.readthedocs.io/en/latest/Subpixel_Smoothing/

    eps_eff^-1 = <eps^-1> (n n^T) + <eps>^-1 (I - n n^T)

with ``<.>`` the volume average over the cell and ``n`` the unit interface normal.
The component *perpendicular* to the interface sees the harmonic mean; the
components *parallel* see the arithmetic mean. Both limits are exact.

This solver stores only a **diagonal** (per-axis) permittivity -- ``eps_x`` seen
by ``Ex`` etc. -- so we carry the diagonal of the inverse tensor:

    1/eps_d = <eps^-1> n_d^2 + <eps>^-1 (1 - n_d^2)          (d = x, y, z)

The two physically exact limits are reproduced regardless; only obliquely-cut
cells (a genuinely non-diagonal tensor no diagonal solver can represent) are
approximated. The interface normal is estimated from the gradient of the finely
sampled permittivity, averaged over the cell.

Each component is averaged over **its own Yee box**, not over the cell:
``eps_x[i,j,k]`` belongs to the edge ``Ex[i,j,k]`` at ``(xc[i], y[j], z[k])``, so its
box spans the cell along x and the dual interval around the node along y and z;
``mu_x`` belongs to the face ``Hx`` at ``(x[i], yc[j], zc[k])``. Averaging over the
cell instead would place every component half a cell off along its transverse
axes (first-order error; a one-cell shift of a coax bead's S11 phase).

The block from ``E_DUAL`` down is a **verbatim copy** of the same block in
``wavesim_solver.subpixel`` (``tools/check_subpixel.py`` compares the two), as is
``reduce_fine_eps`` above it, kept for callers of the old cell-centred reducer.
The code lives here too because the FreeCAD-side voxeliser (which owns the
CAD geometry and therefore the sub-cell sampling) is the only place that can build
the fine permittivity field; the solver Python cannot import FreeCAD/``Part``.
Keep the two reducers in step -- they share the physics, not the code (the same
"shared contract, not shared code" split as :mod:`wavesim_workbench.excitation`).

PEC / metals are **not** smoothed here: a perfect conductor is a hard field
constraint (tangential E == 0), not a material average, so the voxeliser keeps
its binary ``pec_mask`` (see :mod:`wavesim_workbench.voxelize`).
"""

import numpy as np


def as_triplet(oversample):
    """Normalise ``oversample`` to an ``(ox, oy, oz)`` int tuple (>=1)."""
    if np.isscalar(oversample):
        o = int(oversample)
        trip = (o, o, o)
    else:
        trip = tuple(int(v) for v in oversample)
        if len(trip) != 3:
            raise ValueError("oversample must be an int or a length-3 sequence")
    if any(o < 1 for o in trip):
        raise ValueError("oversample factors must be >= 1")
    return trip


def block_mean(a, os):
    """Mean of ``a`` over non-overlapping ``os = (ox, oy, oz)`` sub-blocks.

    ``a`` has shape ``(Nx*ox, Ny*oy, Nz*oz)``; the result is ``(Nx, Ny, Nz)``.
    """
    ox, oy, oz = os
    nx, ny, nz = a.shape[0] // ox, a.shape[1] // oy, a.shape[2] // oz
    return a.reshape(nx, ox, ny, oy, nz, oz).mean(axis=(1, 3, 5))


def _fine_gradient(a):
    """``grad(a)`` on the fine grid, one component per axis, robust to singletons.

    Only direction matters (the normal is normalised later), so the index-space
    gradient is used; axes of length 1 (a 2D-in-3D slice) contribute a zero
    component.
    """
    grads = []
    for ax in range(3):
        if a.shape[ax] > 1:
            grads.append(np.gradient(a, axis=ax))
        else:
            grads.append(np.zeros_like(a))
    return grads


def reduce_fine_eps(eps_fine, oversample):
    """Reduce a finely-sampled scalar permittivity to a smoothed diagonal tensor.

    Parameters
    ----------
    eps_fine : ndarray, shape ``(Nx*ox, Ny*oy, Nz*oz)``
        Relative permittivity sampled on a uniform sub-grid, ``ox``/``oy``/``oz``
        samples per coarse cell along each axis. Must be strictly positive.
    oversample : int or (int, int, int)
        Sub-samples per cell per axis.

    Returns
    -------
    (eps_x, eps_y, eps_z) : tuple of ndarray, each shape ``(Nx, Ny, Nz)``
        The smoothed per-axis relative permittivity. In a homogeneous cell all
        three equal the (common) cell value; only interface cells differ.
    """
    os = as_triplet(oversample)
    eps_fine = np.asarray(eps_fine, dtype=np.float64)
    if np.any(eps_fine <= 0):
        raise ValueError("eps_fine must be strictly positive")

    mean_eps = block_mean(eps_fine, os)             # <eps>   (arithmetic)
    mean_inv = block_mean(1.0 / eps_fine, os)       # <eps^-1> (-> harmonic mean)

    # Interface normal from the sub-grid gradient of eps, averaged over the cell.
    gx, gy, gz = _fine_gradient(eps_fine)
    nx = block_mean(gx, os)
    ny = block_mean(gy, os)
    nz = block_mean(gz, os)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    scale = np.where(norm > 0.0, 1.0 / np.where(norm > 0.0, norm, 1.0), 0.0)
    nx *= scale
    ny *= scale
    nz *= scale

    inv_mean_eps = 1.0 / mean_eps                   # <eps>^-1 (tangential inverse)

    def _component(n2):
        inv_d = mean_inv * n2 + inv_mean_eps * (1.0 - n2)
        return 1.0 / inv_d

    eps_x = _component(nx * nx)
    eps_y = _component(ny * ny)
    eps_z = _component(nz * nz)
    return eps_x, eps_y, eps_z


def fine_axis(nodes, os, i0, i1):
    """Fine sample coordinates (cell-sub-centres) for cells ``[i0, i1)``.

    ``os`` sample points per cell are placed at the centres of ``os`` equal
    sub-intervals of each cell, so cell ``i`` (spanning ``nodes[i]..nodes[i+1]``)
    contributes ``nodes[i] + (m+0.5)/os * width`` for ``m = 0..os-1``. Works for
    non-uniform (graded) cell widths.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    frac = (np.arange(os) + 0.5) / os                       # (os,)
    left = nodes[i0:i1]                                      # (n,)
    width = nodes[i0 + 1:i1 + 1] - left                     # (n,)
    return (left[:, None] + frac[None, :] * width[:, None]).ravel()


# Names the copied block expects (the solver module's private spellings).
_as_triplet = as_triplet


# ---- verbatim copy of wavesim_solver.subpixel (E_DUAL .. yee_fill_fractions_cells) ----
E_DUAL = ((False, True, True), (True, False, True), (True, True, False))
H_DUAL = ((True, False, False), (False, True, False), (False, False, True))


def even_triplet(oversample):
    """``oversample`` as an ``(ox, oy, oz)`` tuple of even counts (>= 2).

    A dual box is the upper half of one cell plus the lower half of the next,
    so each cell's samples must split evenly in two; odd counts round up.
    """
    return tuple(o + (o % 2) for o in _as_triplet(oversample))


def lattice_nodes(nodes, a, b):
    """Node coordinates of cells ``a-1 .. b-1`` (one extra cell below ``a``).

    Below the domain (``a == 0``) the extra cell mirrors the width of cell 0.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    if a > 0:
        return nodes[a - 1:b + 1]
    return np.concatenate([[nodes[0] - (nodes[1] - nodes[0])], nodes[:b + 1]])


def lattice_axis(nodes, os, a, b):
    """Fine sub-centres of cells ``a-1 .. b-1``: ``os`` per cell, equally spaced.

    Samples below the domain are reflected into cell 0, so the domain face acts
    as a mirror: a body that reaches it is treated as continuing past it, and
    the box of node 0 sees no false interface there.
    """
    ext = lattice_nodes(nodes, a, b)
    frac = (np.arange(os) + 0.5) / os
    pts = (ext[:-1, None] + frac[None, :] * np.diff(ext)[:, None]).ravel()
    x0 = float(np.asarray(nodes, dtype=np.float64)[0])
    return np.where(pts < x0, 2.0 * x0 - pts, pts)


def box_mean(fine, os, dual, widths):
    """Mean of ``fine`` over the Yee boxes of one component.

    ``fine`` is sampled on the lattice of :func:`lattice_axis` (cells ``a-1 ..
    b-1`` per axis, ``os[ax]`` samples each) and ``widths[ax]`` holds those
    cells' widths. The result covers cells/nodes ``a .. b-1``. Along a primary
    axis the box is cell ``i``; along a dual axis it is the upper half of cell
    ``i-1`` and the lower half of cell ``i``, each half weighted by its width.
    """
    out = np.asarray(fine, dtype=np.float64)
    for ax in range(3):
        o = os[ax]
        w = np.asarray(widths[ax], dtype=np.float64)
        n = w.size - 1
        a = np.moveaxis(out, ax, 0)
        rest = a.shape[1:]
        if not dual[ax]:
            blk = a[o:].reshape((n, o) + rest)
            m = blk.mean(axis=1)
        else:
            h = o // 2
            blk = a[h:h + n * o].reshape((n, o) + rest)
            wl = w[:-1].reshape((n,) + (1,) * len(rest))
            wr = w[1:].reshape((n,) + (1,) * len(rest))
            m = (wl * blk[:, :h].mean(axis=1) + wr * blk[:, h:].mean(axis=1)) / (wl + wr)
        out = np.moveaxis(m, 0, ax)
    return out


def component_fill(inside, os, widths, dual, axis=None):
    """Filled fraction and squared normal component over one component's boxes.

    ``inside`` is the body's boolean indicator on the fine lattice. Returns
    ``(f, n2)``: the width-weighted covered fraction of each box and, when
    ``axis`` is given, the squared ``axis`` component of the unit interface
    normal (from the box-averaged index-space gradient of ``inside``; 0 where
    the box is homogeneous).
    """
    ind = np.asarray(inside, dtype=np.float64)
    f = box_mean(ind, os, dual, widths)
    if axis is None:
        return f, None
    g = _fine_gradient(ind)
    n = [box_mean(gc, os, dual, widths) for gc in g]
    norm2 = n[0] ** 2 + n[1] ** 2 + n[2] ** 2
    n2 = np.where(norm2 > 0.0, n[axis] ** 2 / np.where(norm2 > 0.0, norm2, 1.0), 0.0)
    return f, n2


def kottke_blend(f, n2, eps_fill, eps_bg):
    """Diagonal Kottke permittivity of a box ``f`` filled with ``eps_fill``.

    The rest of the box holds the component's existing value ``eps_bg``:
    ``1/eps = <1/eps> n2 + (1 - n2)/<eps>``. The same blend serves the
    permeability over the H boxes.
    """
    mean_eps = f * eps_fill + (1.0 - f) * eps_bg
    mean_inv = f / eps_fill + (1.0 - f) / eps_bg
    return 1.0 / (mean_inv * n2 + (1.0 - n2) / mean_eps)


def yee_fill_fractions_cells(mask, widths):
    """Per-component fill fractions of a whole-cell ``mask`` (snapped placement).

    ``E[d]``: width-weighted fraction of the four cells around each ``E_d``
    edge; ``H[d]``: of the two cells either side of each ``H_d`` face. Node 0
    of an axis sees only cell 0.
    """
    def pair(a, w, ax):
        a = np.moveaxis(a, ax, 0)
        w = np.asarray(w, dtype=np.float64)
        out = a.copy()
        shp = (-1,) + (1,) * (a.ndim - 1)
        wl, wr = w[:-1].reshape(shp), w[1:].reshape(shp)
        out[1:] = (wl * a[:-1] + wr * a[1:]) / (wl + wr)
        return np.moveaxis(out, 0, ax)

    m = np.asarray(mask, dtype=np.float64)
    E, H = [], []
    for d in range(3):
        e = m
        for ax in range(3):
            if ax != d:
                e = pair(e, widths[ax], ax)
        E.append(e)
        H.append(pair(m, widths[d], d))
    return tuple(E), tuple(H)
