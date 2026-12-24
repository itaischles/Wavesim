"""
fields.py — the fields particles feel, and how they are read at a particle.

A *field provider* adds its ``E`` (V/m) and ``B`` (T) at the particle positions
into the caller's ``(3, n)`` arrays::

    provider.add_to(x, y, z, alive, t, E, B)

Providers are additive, so a model's fields are a list of them — an
electrostatic solution, a magnetostatic one, a uniform test field — and
:func:`sample` sums the list.

Reading a Yee array at a particle
---------------------------------
:class:`GridField` interpolates each component trilinearly **on its own
staggered sub-grid**, which on a rectilinear mesh is the only interpolation that
reproduces a linear field exactly, whatever the grading. Along each axis a
component sits either on the nodes (``x``) or on the cell centres (``xc``):

============  =======  =======  =======
component       x        y        z
============  =======  =======  =======
Ex             centre   node     node
Ey             node     centre   node
Ez             node     node     centre
Bx (Hx face)   node     centre   centre
By (Hy face)   centre   node     centre
Bz (Hz face)   centre   centre   node
============  =======  =======  =======

The arrays carry ``N`` slots per axis for ``N`` cells. On a node axis those are
nodes ``0 … N−1`` (the ``N``-th node is not carried). On a centre axis only the
first ``N−1`` are real samples: the last slot is outside the node box and the
solvers leave it zero (:func:`wavesim_solver.electrostatics._gradient`,
:class:`wavesim_solver.magnetostatics.MagnetostaticSolution`). So the region a
grid field is defined on is the box of carried nodes, ``x[0] … x[N−1]``, the
same box the electrostatic solve itself spans. Outside the sample range of a
component the nearest sample is used (constant extrapolation), which only
matters within half a cell of that box. A degenerate axis (``N == 1``, the thin
axis of a 2D slice) has one sample and the field is constant along it.

Samples buried in metal
-----------------------
An edge or face with metal on every side carries no field — the solvers leave it
zero — and it is not a sample of the field outside. Blending it in would make
the field fade over the last half cell before every electrode: measured on a
parallel-plate gap, an electron arrived 1.1% short of ``qΔφ``, exactly the
``¼·E·(half a cell)`` that fade removes. So those samples are left out and the
trilinear weights renormalised over the rest, which extends the nearest
outside sample to the surface. Samples *on* a metal surface (tangential E, normal
B — physically zero there) stay in: they are the field at the wall.

"Buried" is read off ``grid.pec_mask``: an edge is buried when all four cells
around it are metal, a face when both cells beside it are. Cells beyond the
domain count as metal, so an edge on the box wall is buried when its one
interior cell is.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numba import njit, prange

__all__ = ["UniformField", "AnalyticField", "GridField", "sample", "field_box",
           "buried_edges", "buried_faces"]

_NODE, _CENTRE = 0, 1

_E_STAGGER = ((_CENTRE, _NODE, _NODE),
              (_NODE, _CENTRE, _NODE),
              (_NODE, _NODE, _CENTRE))
_B_STAGGER = ((_NODE, _CENTRE, _CENTRE),
              (_CENTRE, _NODE, _CENTRE),
              (_CENTRE, _CENTRE, _NODE))


def _low_shift(P, axis):
    """``P`` shifted so index ``i`` reads cell ``i−1``; outside counts as metal."""
    out = np.ones_like(P)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    src[axis] = slice(0, -1)
    dst[axis] = slice(1, None)
    out[tuple(dst)] = P[tuple(src)]
    return out


def buried_edges(pec_mask):
    """Per E component, the edges with metal in all four cells around them."""
    P = np.asarray(pec_mask, dtype=bool)
    out = []
    for a in range(3):
        b, c = [ax for ax in range(3) if ax != a]
        Pb = _low_shift(P, b)
        out.append(P & Pb & _low_shift(P, c) & _low_shift(Pb, c))
    return tuple(out)


def buried_faces(pec_mask):
    """Per B component, the faces with metal in both cells beside them."""
    P = np.asarray(pec_mask, dtype=bool)
    return tuple(P & _low_shift(P, a) for a in range(3))


@njit(cache=True)
def _locate(c, n, p):
    """Bracket ``p`` in ``c[0:n]``: ``(i0, i1, w)`` with weight ``w`` on ``i1``."""
    if n == 1 or p <= c[0]:
        return 0, 0, 0.0
    if p >= c[n - 1]:
        return n - 1, n - 1, 0.0
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if c[mid] <= p:
            lo = mid
        else:
            hi = mid
    return lo, hi, (p - c[lo]) / (c[hi] - c[lo])


@njit(parallel=True, cache=True)
def _gather(F, buried, cx, nx, cy, ny, cz, nz, px, py, pz, alive, scale, out):
    for p in prange(px.size):
        if not alive[p]:
            continue
        i0, i1, wx = _locate(cx, nx, px[p])
        j0, j1, wy = _locate(cy, ny, py[p])
        k0, k1, wz = _locate(cz, nz, pz[p])
        num = 0.0
        den = 0.0
        for a in range(2):
            i = i1 if a else i0
            fa = wx if a else 1.0 - wx
            for b in range(2):
                j = j1 if b else j0
                fb = fa * (wy if b else 1.0 - wy)
                for c in range(2):
                    k = k1 if c else k0
                    if buried[i, j, k]:
                        continue
                    f = fb * (wz if c else 1.0 - wz)
                    num += f * F[i, j, k]
                    den += f
        if den > 0.0:
            out[p] += scale * num / den


def _axis_samples(grid, axis: int, where: int):
    """Sample coordinates and their count along ``axis`` for a stagger."""
    nodes = (grid.x, grid.y, grid.z)[axis]
    centres = (grid.xc, grid.yc, grid.zc)[axis]
    n_cells = (grid.Nx, grid.Ny, grid.Nz)[axis]
    if where == _NODE:
        return np.ascontiguousarray(nodes[:n_cells]), n_cells
    return np.ascontiguousarray(centres), max(n_cells - 1, 1)


def field_box(grid):
    """``((xlo, xhi), (ylo, yhi), (zlo, zhi))``: the box grid fields cover.

    The carried nodes ``x[0] … x[N−1]`` per axis; a degenerate axis (``N == 1``)
    is unbounded.
    """
    out = []
    for nodes, n in ((grid.x, grid.Nx), (grid.y, grid.Ny), (grid.z, grid.Nz)):
        if n == 1:
            out.append((-np.inf, np.inf))
        else:
            out.append((float(nodes[0]), float(nodes[n - 1])))
    return tuple(out)


class UniformField:
    """A constant ``E`` (V/m) and ``B`` (T) everywhere — for tests and simple models."""

    def __init__(self, E=(0.0, 0.0, 0.0), B=(0.0, 0.0, 0.0)):
        self.E = np.asarray(E, dtype=np.float64).reshape(3)
        self.B = np.asarray(B, dtype=np.float64).reshape(3)

    def add_to(self, x, y, z, alive, t, E, B):
        E += self.E[:, None] * alive
        B += self.B[:, None] * alive


class AnalyticField:
    """Fields given by formulas: ``E(x, y, z, t)`` and/or ``B(x, y, z, t)``.

    Each callable takes position arrays and a time and returns three arrays
    (or anything broadcastable to them). Evaluated in NumPy, so it is for
    tests and quick models, not for millions of particles.
    """

    def __init__(self, E=None, B=None):
        self._E = E
        self._B = B

    def add_to(self, x, y, z, alive, t, E, B):
        for func, out in ((self._E, E), (self._B, B)):
            if func is None:
                continue
            val = func(x, y, z, t)
            for a in range(3):
                out[a] += np.where(alive, np.broadcast_to(val[a], x.shape), 0.0)


class GridField:
    """``E`` and/or ``B`` stored on the Yee grid, interpolated at particles.

    Parameters
    ----------
    grid : FDTDGrid
        Supplies the coordinates; the arrays must have its ``(Nx, Ny, Nz)``.
    E : 3 arrays, optional
        ``(Ex, Ey, Ez)`` in V/m on the E edges (the layout of ``grid.Ex`` …).
    B : 3 arrays, optional
        ``(Bx, By, Bz)`` in T on the H faces (the layout of ``grid.Hx`` …).
    scale : float
        Multiplies both. A static solution is linear in its drive, so this
        rescales a field solved for 1 V or 1 A without re-solving.

    Samples buried in ``grid.pec_mask`` metal are left out of the
    interpolation (module docstring, "Samples buried in metal").
    """

    def __init__(self, grid, E: Sequence[np.ndarray] = None,
                 B: Sequence[np.ndarray] = None, scale: float = 1.0):
        shape = (grid.Nx, grid.Ny, grid.Nz)
        self.grid = grid
        self.scale = float(scale)
        pec = grid.pec_mask
        if pec is None or not np.any(pec):
            none = np.zeros(shape, dtype=np.bool_)
            edges = faces = (none, none, none)
        else:
            edges, faces = buried_edges(pec), buried_faces(pec)
        self._E = self._prepare(E, _E_STAGGER, edges, shape, "E")
        self._B = self._prepare(B, _B_STAGGER, faces, shape, "B")

    def _prepare(self, arrays, stagger, buried, shape, label):
        if arrays is None:
            return None
        if len(arrays) != 3:
            raise ValueError(f"{label} must be three component arrays")
        out = []
        for a, where in enumerate(stagger):
            F = np.ascontiguousarray(arrays[a], dtype=np.float64)
            if F.shape != shape:
                raise ValueError(f"{label}{'xyz'[a]} has shape {F.shape}, "
                                 f"grid is {shape}")
            axes = [_axis_samples(self.grid, ax, where[ax]) for ax in range(3)]
            out.append((F, np.ascontiguousarray(buried[a], dtype=np.bool_), axes))
        return out

    @classmethod
    def from_electrostatic(cls, solution, scale: float = 1.0) -> "GridField":
        """The ``E`` of an :class:`~wavesim_solver.ElectrostaticSolution`."""
        return cls(solution.grid, E=solution.E, scale=scale)

    @classmethod
    def from_magnetostatic(cls, solution, scale: float = 1.0) -> "GridField":
        """The ``B`` of a :class:`~wavesim_solver.MagnetostaticSolution`."""
        return cls(solution.grid, B=solution.B, scale=scale)

    def add_to(self, x, y, z, alive, t, E, B):
        for parts, out in ((self._E, E), (self._B, B)):
            if parts is None:
                continue
            for a, (F, buried, ((cx, nx), (cy, ny), (cz, nz))) in enumerate(parts):
                _gather(F, buried, cx, nx, cy, ny, cz, nz, x, y, z, alive,
                        self.scale, out[a])


def sample(providers, x, y, z, alive, t=0.0):
    """Sum of every provider's ``E``, ``B`` at the given points: two ``(3, n)``."""
    n = np.asarray(x).size
    E = np.zeros((3, n))
    B = np.zeros((3, n))
    for provider in providers:
        provider.add_to(x, y, z, alive, t, E, B)
    return E, B
