"""
subpixel.py — Subpixel smoothing of the permittivity at material interfaces.

Motivation
----------
A staircased (piecewise-constant, per-cell) permittivity makes the FDTD spatial
error only *first order* (O(Δx)) whenever a dielectric boundary does not fall on
a cell edge, and it makes derived quantities (resonant frequencies, S-params)
jump discontinuously as the geometry is nudged by less than a cell — fatal for
shape optimisation. Replacing the boundary cells with an *anisotropic effective
permittivity* restores (close to) second-order accuracy and makes results vary
smoothly with geometry. This is the technique used by Meep:

    https://meep.readthedocs.io/en/latest/Subpixel_Smoothing/

The effective inverse-permittivity tensor for a locally planar interface with
unit normal ``n`` (Kottke, Farjadpour et al. 2006) is

    ε_eff⁻¹ = ⟨ε⁻¹⟩ · (n nᵀ)  +  ⟨ε⟩⁻¹ · (I − n nᵀ)

where ``⟨·⟩`` is the volume average over the cell. In words: the field component
*perpendicular* to the interface (along ``n``, where D_⊥ is continuous) sees the
**harmonic** mean 1/⟨ε⁻¹⟩; the components *parallel* to the interface (where E_∥
is continuous) see the **arithmetic** mean ⟨ε⟩. Both limits are recovered exactly
by the formula (n·n=1 → harmonic, n·n=0 → arithmetic).

This solver stores only a **diagonal** (per-axis) permittivity — ``eps_x`` seen by
``Ex``, etc. — so we cannot carry the full off-diagonal tensor. We therefore use
the diagonal of the inverse-tensor, which is the consistent reduction for a
component-wise ``E = ε⁻¹ D`` update:

    1/eps_d = ⟨ε⁻¹⟩ · n_d²  +  ⟨ε⟩⁻¹ · (1 − n_d²)          (d = x, y, z)

The two physically exact limits (field purely tangential / purely normal to the
interface) are reproduced regardless; only obliquely-cut cells — where the exact
answer is a genuinely non-diagonal tensor no diagonal solver can represent — are
approximated.

Each component is averaged over **its own Yee box**, not over the cell.
``eps_x[i,j,k]`` belongs to the edge ``Ex[i,j,k]`` at ``(xc[i], y[j], z[k])``, so
its box spans the cell along x and the dual interval around the node along y
and z (``[yc[j-1], yc[j]]``, ``[zc[k-1], zc[k]]``); ``eps_y``/``eps_z`` likewise.
``mu_x[i,j,k]`` belongs to the face ``Hx[i,j,k]`` at ``(x[i], yc[j], zc[k])``,
so its box is dual along x and primary along y and z. Averaging every
component over the cell instead would place each one half a cell off along
its transverse axes, which moves a dielectric boundary normal to the field by
half a cell and costs first-order accuracy (measured as a one-cell shift of
the S11 phase of a coax with a dielectric bead). Dual intervals at the domain
edge extend half a cell beyond it, like a mirror image of the first cell.

The interface normal is estimated from the gradient of the finely-sampled
permittivity, averaged over the cell (∇ε points across the interface). Where the
cell is homogeneous the gradient is zero, ``n = 0`` and the formula returns the
(equal) arithmetic/harmonic value — i.e. smoothing is a no-op away from
boundaries, as it must be.

Public API
----------
``reduce_fine_eps``     — core reducer: fine scalar ε field → diagonal (εx,εy,εz).
``smooth_from_function``— sample a material function ε(x,y,z) over the whole grid
                          at ``oversample`` sub-samples/cell and reduce (writes
                          the grid in place unless ``write=False``).
``smooth_shape_region`` — smooth one analytic shape into a sub-block of the grid;
                          used by the ``subpixel=True`` path of the
                          :mod:`wavesim_solver.materials` geometry helpers.

PEC / metals
------------
This module smooths **dielectrics** (finite, real ε). Perfect conductors are a
hard field constraint (tangential E ≡ 0), not a material average, so they are not
handled here — see :func:`wavesim_solver.pec.apply_pec_mask` and the notes in the module
docstring of :mod:`wavesim_solver.pec`.
"""

import numpy as np


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _as_triplet(oversample):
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


def _block_mean(a, os):
    """Mean of ``a`` over non-overlapping ``os = (ox,oy,oz)`` sub-blocks.

    ``a`` has shape ``(Nx*ox, Ny*oy, Nz*oz)``; the result is ``(Nx, Ny, Nz)``.
    """
    ox, oy, oz = os
    nx, ny, nz = a.shape[0] // ox, a.shape[1] // oy, a.shape[2] // oz
    return a.reshape(nx, ox, ny, oy, nz, oz).mean(axis=(1, 3, 5))


def _fine_gradient(a):
    """``∇a`` on the fine grid, one component per axis, robust to singleton axes.

    Returns ``(gx, gy, gz)`` each the shape of ``a``. Only direction matters
    (the normal is normalised later), so the index-space gradient is used; axes
    of length 1 (e.g. a 2D-in-3D ``Nz=1`` slice) contribute a zero component.
    """
    grads = []
    for ax in range(3):
        if a.shape[ax] > 1:
            grads.append(np.gradient(a, axis=ax))
        else:
            grads.append(np.zeros_like(a))
    return grads


# --------------------------------------------------------------------------- #
# Core reducer
# --------------------------------------------------------------------------- #
def reduce_fine_eps(eps_fine, oversample):
    """Reduce a finely-sampled scalar permittivity to a smoothed diagonal tensor.

    Parameters
    ----------
    eps_fine : ndarray, shape ``(Nx*ox, Ny*oy, Nz*oz)``
        Relative permittivity sampled on a uniform sub-grid, ``ox``/``oy``/``oz``
        samples per coarse Yee cell along each axis. Must be strictly positive.
    oversample : int or (int, int, int)
        Sub-samples per cell per axis (the ``ox, oy, oz`` above).

    Returns
    -------
    (eps_x, eps_y, eps_z) : tuple of ndarray, each shape ``(Nx, Ny, Nz)``
        The smoothed per-axis relative permittivity. In a homogeneous cell all
        three equal the (common) cell value; only interface cells differ.

    Notes
    -----
    Implements the diagonal of the Kottke effective-inverse-permittivity tensor
    (see the module docstring):

        1/eps_d = ⟨ε⁻¹⟩ n_d² + ⟨ε⟩⁻¹ (1 − n_d²)

    with ``n`` the unit interface normal from the sub-grid gradient of ε.
    """
    os = _as_triplet(oversample)
    eps_fine = np.asarray(eps_fine, dtype=np.float64)
    if np.any(eps_fine <= 0):
        raise ValueError("eps_fine must be strictly positive")

    mean_eps = _block_mean(eps_fine, os)            # ⟨ε⟩   (arithmetic)
    mean_inv = _block_mean(1.0 / eps_fine, os)      # ⟨ε⁻¹⟩ (→ harmonic mean)

    # Interface normal from the sub-grid gradient of ε, averaged over the cell.
    gx, gy, gz = _fine_gradient(eps_fine)
    nx = _block_mean(gx, os)
    ny = _block_mean(gy, os)
    nz = _block_mean(gz, os)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    scale = np.where(norm > 0.0, 1.0 / np.where(norm > 0.0, norm, 1.0), 0.0)
    nx *= scale
    ny *= scale
    nz *= scale

    inv_mean_eps = 1.0 / mean_eps                   # ⟨ε⟩⁻¹  (tangential inverse)

    def _component(n2):
        inv_d = mean_inv * n2 + inv_mean_eps * (1.0 - n2)
        return 1.0 / inv_d

    eps_x = _component(nx * nx)
    eps_y = _component(ny * ny)
    eps_z = _component(nz * nz)
    return eps_x, eps_y, eps_z


# --------------------------------------------------------------------------- #
# Fine-sampling helpers (support the non-uniform / rectilinear grid)
# --------------------------------------------------------------------------- #
def _fine_axis(nodes, widths, os, i0=0, i1=None):
    """Fine sample coordinates (cell-sub-centres) for cells ``[i0, i1)``.

    ``os`` sample points per cell are placed at the centres of ``os`` equal
    sub-intervals of each cell, so cell ``i`` (spanning ``nodes[i]..nodes[i+1]``,
    physical width ``widths[i]``) contributes ``nodes[i] + (m+0.5)/os * widths[i]``
    for ``m = 0..os-1``. Works for non-uniform cell widths.
    """
    if i1 is None:
        i1 = len(widths)
    frac = (np.arange(os) + 0.5) / os                       # (os,)
    left = nodes[i0:i1]                                      # (n,)
    w = widths[i0:i1]                                        # (n,)
    return (left[:, None] + frac[None, :] * w[:, None]).ravel()


def smooth_from_function(grid, eps_func, oversample=4, write=True):
    """Subpixel-smooth an arbitrary material function ε(x, y, z) onto ``grid``.

    This is the general entry point (and the one the future CAD importer can
    call with a nearest-neighbour sampler wrapping a high-resolution voxel
    array). The whole domain is sampled at ``oversample`` points/cell/axis, then
    reduced with :func:`reduce_fine_eps`.

    Parameters
    ----------
    grid : FDTDGrid
    eps_func : callable
        ``eps_func(X, Y, Z) -> eps`` — vectorised over broadcastable coordinate
        arrays in **metres**, returning the relative permittivity (> 0). It is
        called once with three ``(Nx*ox, Ny*oy, Nz*oz)`` meshgrids.
    oversample : int or (int, int, int), optional
        Sub-samples per cell per axis (default 4). Higher is more accurate but
        costs ``O(oversample³)`` memory/time at setup.
    write : bool, optional
        If True (default) assign the result to ``grid.eps_x/eps_y/eps_z`` and
        return the grid; otherwise leave the grid untouched and return the
        ``(eps_x, eps_y, eps_z)`` tuple.

    Returns
    -------
    FDTDGrid or (eps_x, eps_y, eps_z)
        The grid (``write=True``) or the smoothed arrays (``write=False``).
    """
    os = _as_triplet(oversample)
    span = ((0, grid.Nx), (0, grid.Ny), (0, grid.Nz))
    out = []
    for axis in range(3):
        X, Y, Z = _component_mesh(grid, os, span, E_DUAL[axis])
        eps_fine = np.asarray(eps_func(X, Y, Z), dtype=np.float64)
        if eps_fine.shape != X.shape:
            eps_fine = np.broadcast_to(eps_fine, X.shape)
        out.append(reduce_component(eps_fine, os, axis))
    eps_x, eps_y, eps_z = out

    if not write:
        return eps_x, eps_y, eps_z
    grid.eps_x[:] = eps_x
    grid.eps_y[:] = eps_y
    grid.eps_z[:] = eps_z
    return grid


# --------------------------------------------------------------------------- #
# Yee component boxes
#
# Shared with the FreeCAD voxeliser (``wavesim_workbench.subpixel``), which
# carries a verbatim copy of everything from here to "Shape-local smoothing";
# ``tools/check_subpixel.py`` compares the two.
# --------------------------------------------------------------------------- #
# Which axes of each component's averaging box are dual (centred on a node)
# rather than primary (the cell). E components live on edges, H on faces.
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


# The general-function path (``smooth_from_function``) samples each component
# over its own boxes directly; it has no FreeCAD counterpart.
def _dual_bounds(nodes, i0, i1):
    nodes = np.asarray(nodes, dtype=np.float64)
    mid = 0.5 * (nodes[:-1] + nodes[1:])
    lo_mid = np.concatenate([[nodes[0] - 0.5 * (nodes[1] - nodes[0])], mid])
    return lo_mid[i0:i1], mid[i0:i1]


def _fine_axis_box(nodes, widths, os, i0, i1, dual):
    if not dual:
        return _fine_axis(nodes, widths, os, i0, i1)
    lo, hi = _dual_bounds(nodes, i0, i1)
    frac = (np.arange(os) + 0.5) / os
    pts = (lo[:, None] + frac[None, :] * (hi - lo)[:, None]).ravel()
    x0 = float(np.asarray(nodes, dtype=np.float64)[0])
    return np.where(pts < x0, 2.0 * x0 - pts, pts)


def _component_mesh(grid, os, span, dual):
    axes = []
    for ax, (nodes, widths) in enumerate(((grid.x, grid.dxp), (grid.y, grid.dyp),
                                          (grid.z, grid.dzp))):
        a, b = span[ax]
        axes.append(_fine_axis_box(nodes, widths, os[ax], a, b, dual[ax]))
    return np.meshgrid(*axes, indexing='ij')


def reduce_component(eps_fine, oversample, axis):
    """Kottke-reduce a fine ε field sampled over one component's own boxes."""
    os = _as_triplet(oversample)
    eps_fine = np.asarray(eps_fine, dtype=np.float64)
    if np.any(eps_fine <= 0):
        raise ValueError("eps_fine must be strictly positive")
    mean_eps = _block_mean(eps_fine, os)
    mean_inv = _block_mean(1.0 / eps_fine, os)
    g = _fine_gradient(eps_fine)
    n = [_block_mean(gc, os) for gc in g]
    norm2 = n[0] ** 2 + n[1] ** 2 + n[2] ** 2
    n2 = np.where(norm2 > 0.0, n[axis] ** 2 / np.where(norm2 > 0.0, norm2, 1.0), 0.0)
    return 1.0 / (mean_inv * n2 + (1.0 - n2) / mean_eps)


# --------------------------------------------------------------------------- #
# Shape-local smoothing (used by the materials.py geometry helpers)
# --------------------------------------------------------------------------- #
def _cell_span(nodes, lo, hi, ncell, margin=1):
    """Half-open cell index range ``[a, b)`` covering physical ``[lo, hi]``.

    Expanded by ``margin`` cells on each side (so boundary cells keep valid
    fine-gradient neighbours) and clamped to ``[0, ncell]``.
    """
    centres = 0.5 * (nodes[:-1] + nodes[1:])
    inside = np.where((centres >= lo - (nodes[1:] - nodes[:-1])) &
                      (centres <= hi + (nodes[1:] - nodes[:-1])))[0]
    if inside.size == 0:
        # Shape falls between cell centres — still touch the nearest cell.
        a = int(np.clip(np.searchsorted(centres, 0.5 * (lo + hi)), 0, ncell - 1))
        return max(0, a - margin), min(ncell, a + 1 + margin)
    a = max(0, int(inside[0]) - margin)
    b = min(ncell, int(inside[-1]) + 1 + margin)
    return a, b


def smooth_shape_region(grid, inside_fn, eps_r,
                        x_range, y_range, z_range,
                        oversample=4, mu_r=1.0):
    """Smooth one analytic shape (uniform ``eps_r`` fill) into ``grid`` in place.

    The shape is defined by ``inside_fn(X, Y, Z) -> bool`` (vectorised, metres).
    Only the sub-block of cells overlapping the shape's bounding box (plus a
    1-cell margin) is touched: cells fully inside the shape become exactly
    ``eps_r``, cells fully outside keep the existing (background) permittivity,
    and boundary cells receive the Kottke-smoothed anisotropic value. The
    background inside the block is taken from the current ``grid.eps_x`` (assumed
    locally uniform per cell — true for the scaffolding geometry helpers).

    ``mu_r`` is smoothed the same way over each H component's own box: the
    flux crossing the boundary sees the harmonic mean, the flux running along
    it the arithmetic one. The body replaces whatever permeability was there,
    so a ``mu_r = 1`` body clears a magnetic background, as the snapped path
    does.
    """
    os = even_triplet(oversample)
    nodes = (grid.x, grid.y, grid.z)
    span = (_cell_span(grid.x, *x_range, grid.Nx),
            _cell_span(grid.y, *y_range, grid.Ny),
            _cell_span(grid.z, *z_range, grid.Nz))
    block = tuple(slice(a, b) for a, b in span)
    widths = [np.diff(lattice_nodes(nodes[ax], *span[ax])) for ax in range(3)]
    X, Y, Z = np.meshgrid(*(lattice_axis(nodes[ax], os[ax], *span[ax]) for ax in range(3)),
                          indexing='ij')
    inside = np.broadcast_to(np.asarray(inside_fn(X, Y, Z), dtype=bool), X.shape)

    for axis, eps in enumerate((grid.eps_x, grid.eps_y, grid.eps_z)):
        f, n2 = component_fill(inside, os, widths, E_DUAL[axis], axis)
        hit = f > 0
        sub = eps[block]
        sub[hit] = kottke_blend(f[hit], n2[hit], float(eps_r), sub[hit])

    for axis, mu in enumerate((grid.mu_x, grid.mu_y, grid.mu_z)):
        f, n2 = component_fill(inside, os, widths, H_DUAL[axis], axis)
        hit = f > 0
        sub = mu[block]
        sub[hit] = kottke_blend(f[hit], n2[hit], float(mu_r), sub[hit])

    return grid
