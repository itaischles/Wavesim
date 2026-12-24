"""
walls.py — where particles stop, and the record of what they hit.

A particle stops when its last step either leaves the field box (the carried
nodes ``x[0] … x[N−1]``, see :func:`~wavesim_solver.particles.fields.field_box`)
or ends inside a metal cell (``grid.pec_mask``). The stopping point is put on the
wall, not at the step's end:

* leaving the box, the segment is cut where it crosses the face — exact, since
  the face is a plane;
* entering metal, the segment is bisected between its last point outside and
  its first point inside, to a tiny fraction of the step. The wall found is the
  **staircase** surface of the voxelised metal, not the CAD surface (conformal
  cut cells are not used here).

Only the step's end is tested for metal, so a step must not be able to jump a
whole conductor. :class:`~wavesim_solver.particles.tracking.Tracker` keeps
steps to a fraction of the local cell, which covers any metal at least one cell
thick.

Hits are recorded with the part they landed on (``grid.pec_id``; ``0`` for
unnamed metal), or the face they left through, so currents and powers can be
reported per electrode.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from wavesim_solver.constants import Q_E
from wavesim_solver.particles.fields import field_box
from wavesim_solver.particles.species import kinetic_energy_from_u

__all__ = ["Walls", "HitLog", "FACE_CODES"]

FACE_CODES = {-1: "xmin", -2: "xmax", -3: "ymin", -4: "ymax",
              -5: "zmin", -6: "zmax"}
_METAL = 7
_BISECTIONS = 40


@njit(cache=True)
def _cell(c, n, p):
    """Cell index of ``p`` among the ``n`` cells bounded by nodes ``c[0..n]``."""
    if p <= c[0]:
        return 0
    if p >= c[n]:
        return n - 1
    lo = 0
    hi = n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if c[mid] <= p:
            lo = mid
        else:
            hi = mid
    return lo


@njit(parallel=True, cache=True)
def _in_metal(x, y, z, xn, yn, zn, metal, out):
    for p in prange(x.size):
        out[p] = metal[_cell(xn, xn.size - 1, x[p]),
                       _cell(yn, yn.size - 1, y[p]),
                       _cell(zn, zn.size - 1, z[p])]


@njit(parallel=True, cache=True)
def _stop(x0, y0, z0, x, y, z, alive, lo, hi, xn, yn, zn, metal, has_metal,
          pec_id, code, part, frac):
    nx = xn.size - 1
    ny = yn.size - 1
    nz = zn.size - 1
    for p in prange(x.size):
        code[p] = 0
        if not alive[p]:
            continue
        old = (x0[p], y0[p], z0[p])
        new = (x[p], y[p], z[p])
        s_box = 2.0
        face = 0
        for a in range(3):
            d = new[a] - old[a]
            if new[a] < lo[a]:
                s = (lo[a] - old[a]) / d if d != 0.0 else 0.0
                if s < s_box:
                    s_box = s
                    face = 2 * a + 1
            elif new[a] > hi[a]:
                s = (hi[a] - old[a]) / d if d != 0.0 else 0.0
                if s < s_box:
                    s_box = s
                    face = 2 * a + 2
        if face > 0:
            s_box = min(max(s_box, 0.0), 1.0)
            code[p] = face
            frac[p] = s_box
            x[p] = old[0] + s_box * (new[0] - old[0])
            y[p] = old[1] + s_box * (new[1] - old[1])
            z[p] = old[2] + s_box * (new[2] - old[2])
            continue
        if not has_metal:
            continue
        i = _cell(xn, nx, new[0])
        j = _cell(yn, ny, new[1])
        k = _cell(zn, nz, new[2])
        if not metal[i, j, k]:
            continue
        s_out = 0.0
        s_in = 1.0
        ci, cj, ck = i, j, k
        for _ in range(_BISECTIONS):
            s = 0.5 * (s_out + s_in)
            a0 = _cell(xn, nx, old[0] + s * (new[0] - old[0]))
            a1 = _cell(yn, ny, old[1] + s * (new[1] - old[1]))
            a2 = _cell(zn, nz, old[2] + s * (new[2] - old[2]))
            if metal[a0, a1, a2]:
                s_in = s
                ci, cj, ck = a0, a1, a2
            else:
                s_out = s
        code[p] = _METAL
        part[p] = pec_id[ci, cj, ck]
        frac[p] = s_in
        x[p] = old[0] + s_in * (new[0] - old[0])
        y[p] = old[1] + s_in * (new[1] - old[1])
        z[p] = old[2] + s_in * (new[2] - old[2])


class HitLog:
    """Every stopped particle: where, when, with what momentum and weight.

    ``part`` is the ``grid.pec_id`` of the metal hit (``0`` for unnamed metal),
    or a negative :data:`FACE_CODES` entry for a particle that left the box.
    The kinetic energy and the charge magnitude ``abs_q`` are taken when the
    hit is logged, so one log holds hits of several species.
    """

    _FIELDS = ("id", "part", "x", "y", "z", "ux", "uy", "uz", "weight", "t",
               "ekin_eV", "abs_q")

    def __init__(self, part_names):
        self.part_names = dict(part_names)
        self._chunks = []

    def _append(self, **arrays):
        self._chunks.append(arrays)

    def __len__(self):
        return sum(c["id"].size for c in self._chunks)

    def arrays(self) -> dict:
        """All hits as one dict of equal-length arrays."""
        out = {}
        for name in self._FIELDS:
            parts = [c[name] for c in self._chunks]
            out[name] = (np.concatenate(parts) if parts
                         else np.zeros(0, dtype=np.int64 if name in ("id", "part")
                                       else np.float64))
        return out

    def name_of(self, part: int) -> str:
        if part < 0:
            return FACE_CODES[part]
        return self.part_names.get(part, "(unnamed metal)")

    def total_weight_by_target(self) -> dict:
        """Sum of ``weight`` per wall hit, keyed by part or face name."""
        a = self.arrays()
        out = {}
        for part in np.unique(a["part"]):
            out[self.name_of(int(part))] = float(a["weight"][a["part"] == part].sum())
        return out

    def power_by_target(self) -> dict:
        """Beam power in watts per target, for weights that are currents (A).

        A trajectory carrying current ``I`` delivers ``I/|q|`` particles per
        second, each with its kinetic energy: ``P = I·E_kin[eV]·e/|q|``.
        """
        a = self.arrays()
        per_hit = a["weight"] * a["ekin_eV"] * Q_E / a["abs_q"]
        return {self.name_of(int(part)): float(per_hit[a["part"] == part].sum())
                for part in np.unique(a["part"])}


class Walls:
    """Stops particles at the field box and in metal, and logs the hits."""

    def __init__(self, grid, metal: bool = True):
        self.grid = grid
        box = field_box(grid)
        self._lo = np.array([b[0] for b in box])
        self._hi = np.array([b[1] for b in box])
        self._nodes = tuple(np.ascontiguousarray(c, dtype=np.float64)
                            for c in (grid.x, grid.y, grid.z))
        shape = (grid.Nx, grid.Ny, grid.Nz)
        mask = grid.pec_mask if metal else None
        self._has_metal = mask is not None and bool(np.any(mask))
        self._metal = (np.ascontiguousarray(mask, dtype=np.bool_)
                       if self._has_metal else np.zeros((1, 1, 1), np.bool_))
        pec_id = grid.pec_id if self._has_metal else None
        self._pec_id = (np.ascontiguousarray(pec_id, dtype=np.int32)
                        if pec_id is not None else np.zeros(shape if self._has_metal
                                                            else (1, 1, 1), np.int32))
        names = {pid: name for name, pid in (grid.pec_names or {}).items()}
        self.hits = HitLog(names)

    def in_metal(self, x, y, z) -> np.ndarray:
        """Whether each point lies in a metal cell."""
        x, y, z = (np.atleast_1d(np.asarray(c, dtype=np.float64)) for c in (x, y, z))
        out = np.zeros(x.size, dtype=np.bool_)
        if self._has_metal:
            _in_metal(x, y, z, *self._nodes, self._metal, out)
        return out

    def local_width(self, x, y, z) -> np.ndarray:
        """Smallest width of the cell each point is in (non-degenerate axes)."""
        h = np.full(np.size(x), np.inf)
        for nodes, p in zip(self._nodes, (x, y, z)):
            if nodes.size > 2:
                i = np.clip(np.searchsorted(nodes, p, side="right") - 1, 0,
                            nodes.size - 2)
                h = np.minimum(h, np.diff(nodes)[i])
        return h

    def walk_out(self, positions, normals, max_cells: float = 3.0):
        """Move points that lie in metal along their normals until they are out.

        Steps of a twentieth of the local cell, up to ``max_cells`` cells.
        Returns ``(positions, outside, n_moved)``: the new points, which of them
        ended outside, and how many had to move.
        """
        pos = np.array(positions, dtype=np.float64, copy=True).reshape(-1, 3)
        normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        inside = self.in_metal(*pos.T)
        n_moved = int(np.count_nonzero(inside))
        for _ in range(int(20 * max_cells)):
            if not inside.any():
                break
            h = self.local_width(*pos[inside].T)
            h = np.where(np.isfinite(h), h, 0.0)
            pos[inside] += (0.05 * h)[:, None] * normals[inside]
            inside[inside] = self.in_metal(*pos[inside].T)
        return pos, ~inside, n_moved

    def find(self, particles, x0, y0, z0):
        """Stop particles whose step ``(x0,y0,z0) → (x,y,z)`` met a wall.

        Stopped particles are marked dead and moved to the hit point. Returns
        ``(idx, target, frac)``: their indices, what they hit (a part id, or a
        negative face code) and how far along the step they got. Nothing is
        logged; see :meth:`log`.
        """
        n = particles.n
        code = np.zeros(n, dtype=np.int32)
        part = np.zeros(n, dtype=np.int32)
        frac = np.zeros(n)
        _stop(x0, y0, z0, particles.x, particles.y, particles.z,
              particles.alive, self._lo, self._hi, *self._nodes,
              self._metal, self._has_metal, self._pec_id, code, part, frac)
        idx = np.flatnonzero(code)
        particles.alive[idx] = False
        target = np.where(code[idx] == _METAL, part[idx], -code[idx])
        return idx, target.astype(np.int64), frac[idx]

    def log(self, particles, idx, target, t_hit) -> None:
        """Record the stopped particles ``idx`` in :attr:`hits`, as they are now."""
        if len(idx) == 0:
            return
        ux, uy, uz = (particles.ux[idx].copy(), particles.uy[idx].copy(),
                      particles.uz[idx].copy())
        self.hits._append(
            id=particles.id[idx], part=np.asarray(target, dtype=np.int64),
            x=particles.x[idx].copy(), y=particles.y[idx].copy(),
            z=particles.z[idx].copy(), ux=ux, uy=uy, uz=uz,
            weight=particles.weight[idx].copy(),
            t=np.asarray(t_hit, dtype=np.float64).copy(),
            ekin_eV=kinetic_energy_from_u(particles.species, ux, uy, uz),
            abs_q=np.full(ux.size, abs(particles.species.charge)))

    def stop(self, particles, x0, y0, z0, t, dt) -> np.ndarray:
        """:meth:`find` then :meth:`log`, the hit time interpolated along the step.

        Returns the indices of the particles stopped.
        """
        idx, target, frac = self.find(particles, x0, y0, z0)
        if idx.size:
            n = particles.n
            dt_i = np.broadcast_to(np.asarray(dt, dtype=np.float64), (n,))[idx]
            t_i = np.broadcast_to(np.asarray(t, dtype=np.float64), (n,))[idx]
            self.log(particles, idx, target, t_i + frac * dt_i)
        return idx
