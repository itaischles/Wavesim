"""
selffield.py — the fields a steady beam makes itself.

A steady beam is a set of trajectories, each carrying a current ``I``. On a step
of duration ``dt`` from ``x₀`` to ``x₁`` a trajectory holds the charge
``Q = q̂·I·dt`` (``q̂`` the sign of the species' charge), and carries the
current-element ``q̂·I·(x₁ − x₀)``, in A·m: the charge per unit time flowing
along that piece of path. :class:`TrajectoryDeposit` spreads both onto the
nodes (trilinear weights at the step's midpoint), which is what the
self-consistent iteration (:mod:`.spacecharge`) needs:

* the charge, divided by each node's control volume, is the ``rho`` the
  electrostatic solve takes (:meth:`~wavesim_solver.Electrostatics.solve`), so the
  beam's own electric field comes out of the same solve as the electrodes';
* the current elements, divided the same way, are the current density ``J``
  whose magnetic field :func:`self_magnetic_field` computes.

Charge that lands on a conductor's own nodes is not free charge to the solve
(those potentials are given), so it ends up in that conductor's reported charge.
That is the charge within half a cell of the surface, lumped onto it, which
leaves the field beyond that half cell unchanged. It is large next to a
space-charge-limited cathode, whose beam is densest at the surface: there the
cathode's reported charge is mostly beam charge, not surface charge.

The beam's magnetic field
-------------------------
``∇²A = −µ₀J`` is solved for each Cartesian component of ``A`` on the nodes,
with the electrodes **ignored**, and ``B = ∇×A``. Ignoring them is the physics,
not a shortcut: a steady current's field passes through non-magnetic metal
(copper, stainless steel) as if it were not there, so the free-space solution is
the right one. The perfect conductors of the magnetostatic solver would expel
the field, which is the high-frequency limit and wrong for a DC beam. Magnetic
materials (µ_r > 1) are ignored too.

The operator is the electrostatic one with ε_r = 1 and no conductors — the same
face weights, the same control volumes — so a beam's ``A_z`` and ``φ`` obey the
same discrete equation and agree with each other as they do in the continuum.
The box faces hold ``A = 0`` by default (``'dirichlet'``); a face a beam leaves
through is better made ``'neumann'`` (no normal derivative), which does not
pretend the current stops at the wall.

``B`` is taken on the H faces, ``Bz = ∂Ay/∂x − ∂Ax/∂y`` and cyclically, with
each ``A`` first averaged onto the edges the derivative needs — the same
staggering, and so the same interpolation, as every other ``B`` here.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from wavesim_solver.constants import MU0
from wavesim_solver.electrostatics import (_assemble, _linear_solve, _node_dual,
                                           _resolve_boundary, FACES)
from wavesim_solver.particles.fields import _locate

__all__ = ["TrajectoryDeposit", "node_volume", "self_magnetic_field",
           "sample_nodes"]


def _node_coords(geometry):
    return tuple(np.ascontiguousarray(c[:n], dtype=np.float64)
                 for c, n in ((geometry.x, geometry.Nx), (geometry.y, geometry.Ny),
                              (geometry.z, geometry.Nz)))


def node_volume(geometry) -> np.ndarray:
    """Control volume (m³) of every node: the electrostatic solve's own."""
    d = [_node_dual(np.diff(np.asarray(c, dtype=np.float64)))
         for c in (geometry.x, geometry.y, geometry.z)]
    return d[0][:, None, None] * d[1][None, :, None] * d[2][None, None, :]


@njit(cache=True)
def _deposit(cx, nx, cy, ny, cz, nz, px, py, pz, val, mask, out):
    for p in range(px.size):
        if not mask[p]:
            continue
        i0, i1, wx = _locate(cx, nx, px[p])
        j0, j1, wy = _locate(cy, ny, py[p])
        k0, k1, wz = _locate(cz, nz, pz[p])
        v = val[p]
        for a in range(2):
            i = i1 if a else i0
            fa = v * (wx if a else 1.0 - wx)
            for b in range(2):
                j = j1 if b else j0
                fb = fa * (wy if b else 1.0 - wy)
                for c in range(2):
                    k = k1 if c else k0
                    out[i, j, k] += fb * (wz if c else 1.0 - wz)


@njit(cache=True)
def _sample(F, cx, nx, cy, ny, cz, nz, px, py, pz, out):
    for p in range(px.size):
        i0, i1, wx = _locate(cx, nx, px[p])
        j0, j1, wy = _locate(cy, ny, py[p])
        k0, k1, wz = _locate(cz, nz, pz[p])
        v = 0.0
        for a in range(2):
            i = i1 if a else i0
            fa = wx if a else 1.0 - wx
            for b in range(2):
                j = j1 if b else j0
                fb = fa * (wy if b else 1.0 - wy)
                for c in range(2):
                    k = k1 if c else k0
                    v += fb * (wz if c else 1.0 - wz) * F[i, j, k]
        out[p] = v


def sample_nodes(geometry, F, points) -> np.ndarray:
    """Trilinear value of a node array ``F`` (e.g. φ) at ``points`` ``(n, 3)``."""
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 3))
    cx, cy, cz = _node_coords(geometry)
    out = np.zeros(pts.shape[0])
    _sample(np.ascontiguousarray(F, dtype=np.float64), cx, cx.size, cy, cy.size,
            cz, cz.size, pts[:, 0].copy(), pts[:, 1].copy(), pts[:, 2].copy(), out)
    return out


class TrajectoryDeposit:
    """Collects a beam's charge and current on the nodes, step by step.

    Pass it to :class:`~wavesim_solver.particles.tracking.Tracker` as an
    observer. Particle weights must be currents (A).
    """

    def __init__(self, geometry):
        self.geometry = geometry
        shape = (geometry.Nx, geometry.Ny, geometry.Nz)
        self.charge = np.zeros(shape)
        self.current = tuple(np.zeros(shape) for _ in range(3))
        self._coords = _node_coords(geometry)

    def segment(self, particles, start, dt, moved) -> None:
        x0, y0, z0 = start[:3]
        mx = 0.5 * (x0 + particles.x)
        my = 0.5 * (y0 + particles.y)
        mz = 0.5 * (z0 + particles.z)
        I = float(np.sign(particles.species.charge)) * particles.weight
        (cx, cy, cz) = self._coords
        args = (cx, cx.size, cy, cy.size, cz, cz.size, mx, my, mz)
        _deposit(*args, I * dt, moved, self.charge)
        for out, a, b in zip(self.current, (x0, y0, z0),
                             (particles.x, particles.y, particles.z)):
            _deposit(*args, I * (b - a), moved, out)

    def density(self):
        """``(rho, (Jx, Jy, Jz))`` on the nodes, in C/m³ and A/m²."""
        vol = node_volume(self.geometry)
        return self.charge / vol, tuple(c / vol for c in self.current)

    #: Sub-segments an emission layer's charge is spread over.
    LAYER_SAMPLES = 8

    def layer(self, start, end, current, transit, sign) -> None:
        """Deposit emission layers: segments crossed in ``transit`` seconds.

        Each carries the charge ``sign·current·transit`` (``sign`` that of
        the species' charge), spread along the segment as in a Child-Langmuir
        layer, where the charge between the surface and a fraction ``s`` of
        the way across is ``s^(1/3)`` of the whole; and the current element
        ``sign·current·(end − start)``.
        """
        start = np.asarray(start, dtype=np.float64).reshape(-1, 3)
        if start.shape[0] == 0:
            return
        end = np.asarray(end, dtype=np.float64).reshape(-1, 3)
        current = float(sign) * np.asarray(current, dtype=np.float64)
        q = current * np.asarray(transit, dtype=np.float64)
        n = self.LAYER_SAMPLES
        edges = np.linspace(0.0, 1.0, n + 1)
        shares = np.diff(edges ** (1.0 / 3.0))
        mids = 0.5 * (edges[:-1] + edges[1:])
        (cx, cy, cz) = self._coords
        everyone = np.ones(start.shape[0], dtype=np.bool_)
        for share, s in zip(shares, mids):
            p = start + s * (end - start)
            args = (cx, cx.size, cy, cy.size, cz, cz.size,
                    np.ascontiguousarray(p[:, 0]), np.ascontiguousarray(p[:, 1]),
                    np.ascontiguousarray(p[:, 2]))
            _deposit(*args, q * share, everyone, self.charge)
            for a, out in enumerate(self.current):
                _deposit(*args, current * (end[:, a] - start[:, a]) / n,
                         everyone, out)


def _box_pins(shape, spec):
    """Nodes held at zero by the Dirichlet faces of ``spec``."""
    bc = _resolve_boundary(spec)
    fixed = np.zeros(shape, dtype=bool)
    for a, (lo_face, hi_face) in enumerate(zip(FACES[::2], FACES[1::2])):
        if shape[a] == 1:
            continue
        for face, idx in ((lo_face, 0), (hi_face, shape[a] - 1)):
            if bc[face] != "neumann":
                sl = [slice(None)] * 3
                sl[a] = idx
                fixed[tuple(sl)] = True
    return fixed


def _laplacian_coefs(geometry):
    """Face weights ``area/distance`` of the ε_r = 1 node Laplacian."""
    nodes = [np.asarray(c, dtype=np.float64) for c in (geometry.x, geometry.y,
                                                       geometry.z)]
    widths = [np.diff(c) for c in nodes]
    dual = [_node_dual(w) for w in widths]
    shape = (geometry.Nx, geometry.Ny, geometry.Nz)
    out = []
    for a in range(3):
        b, c = [ax for ax in range(3) if ax != a]
        coef_shape = list(shape)
        coef_shape[a] = shape[a] - 1
        if coef_shape[a] <= 0:
            out.append(np.zeros(coef_shape))
            continue
        dist = widths[a][:shape[a] - 1]
        sb, sc, sa = [1, 1, 1], [1, 1, 1], [1, 1, 1]
        sb[b], sc[c], sa[a] = shape[b], shape[c], shape[a] - 1
        coef = (dual[b].reshape(sb) * dual[c].reshape(sc)) / dist.reshape(sa)
        out.append(np.broadcast_to(coef, coef_shape).copy())
    return tuple(out)


def _edge_average(A, axis):
    """``A`` on the nodes averaged onto the edges along ``axis``."""
    n = A.shape[axis]
    if n == 1:
        return A.copy()
    out = np.zeros_like(A)
    lo = [slice(None)] * 3
    hi = [slice(None)] * 3
    lo[axis] = slice(0, n - 1)
    hi[axis] = slice(1, n)
    out[tuple(lo)] = 0.5 * (A[tuple(lo)] + A[tuple(hi)])
    return out


def _difference(F, axis, widths):
    """``∂F/∂axis`` between consecutive samples, landing on the lower index."""
    n = F.shape[axis]
    out = np.zeros_like(F)
    if n == 1:
        return out
    lo = [slice(None)] * 3
    hi = [slice(None)] * 3
    lo[axis] = slice(0, n - 1)
    hi[axis] = slice(1, n)
    shape = [1, 1, 1]
    shape[axis] = n - 1
    out[tuple(lo)] = (F[tuple(hi)] - F[tuple(lo)]) / widths[:n - 1].reshape(shape)
    return out


def self_magnetic_field(geometry, J, boundary="dirichlet", initial=None,
                        rtol: float = 1e-10, maxiter: int = None):
    """``(B, A)``: the magnetic field (T, on the H faces) of a current density.

    ``J`` is ``(Jx, Jy, Jz)`` in A/m² on the nodes (see
    :meth:`TrajectoryDeposit.density`). ``boundary`` sets ``A`` on the box
    faces: ``'dirichlet'`` (``A = 0``), ``'neumann'``, or a dict per face as for
    :meth:`~wavesim_solver.Electrostatics.solve` (``'ground'`` and numbers mean
    Dirichlet zero here). ``initial`` is a previous ``A`` to start from. Returns
    ``A`` too, to pass back as ``initial`` next time.
    """
    shape = (geometry.Nx, geometry.Ny, geometry.Nz)
    spec = {"dirichlet": "ground"}.get(boundary, boundary) \
        if isinstance(boundary, str) else {
            k: ("ground" if v == "dirichlet" else v) for k, v in boundary.items()}
    fixed = _box_pins(shape, spec)
    if not fixed.any():
        raise ValueError("the vector potential needs at least one Dirichlet face")
    A_mat, _, _ = _assemble(_laplacian_coefs(geometry), fixed)
    vol = node_volume(geometry)
    A = []
    for a in range(3):
        comp = np.zeros(shape)
        b = (MU0 * np.asarray(J[a], dtype=np.float64) * vol)[~fixed]
        if np.any(b):
            x0 = None if initial is None else initial[a][~fixed]
            x, _ = _linear_solve(A_mat, b, "cg", rtol, maxiter, x0=x0)
            comp[~fixed] = x
        A.append(comp)

    widths = [np.diff(np.asarray(c, dtype=np.float64))
              for c in (geometry.x, geometry.y, geometry.z)]
    B = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        # B_a = ∂A_c/∂b − ∂A_b/∂c on the face normal to a: each A averaged
        # along its own axis onto the edges, then differenced across the face.
        Ac = _edge_average(A[c], c)
        Ab = _edge_average(A[b], b)
        B.append(_difference(Ac, b, widths[b]) - _difference(Ab, c, widths[c]))
    return tuple(B), tuple(A)
