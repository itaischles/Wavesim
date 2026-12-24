"""
diagnostics.py — what is recorded about particles while they move.

:class:`TrajectoryRecorder` keeps the path of selected particles. Trajectories
have different lengths, so the result is stored *ragged*: every point of every
track concatenated into flat arrays, plus ``offsets`` such that track ``k`` is
``[offsets[k], offsets[k+1])``. That is the layout ``results.npz`` can hold
without padding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wavesim_solver.particles.species import kinetic_energy_from_u

__all__ = ["TrajectoryRecorder", "Trajectories", "PlaneMonitor"]


@dataclass
class Trajectories:
    """Recorded paths, ragged: track ``k`` is ``[offsets[k], offsets[k+1])``.

    ``ids`` are the particle ids, one per track. Point arrays ``x, y, z`` (m),
    ``t`` (s) and ``ekin_eV`` all have ``offsets[-1]`` entries.
    """
    ids: np.ndarray
    offsets: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    t: np.ndarray
    ekin_eV: np.ndarray

    def __len__(self):
        return self.ids.size

    def track(self, k: int) -> dict:
        sl = slice(self.offsets[k], self.offsets[k + 1])
        return {name: getattr(self, name)[sl]
                for name in ("x", "y", "z", "t", "ekin_eV")}

    @staticmethod
    def concatenate(parts) -> "Trajectories":
        """One set of the tracks of several (ids must not collide)."""
        parts = [p for p in parts if len(p)]
        if not parts:
            return TrajectoryRecorder().result()
        if len(parts) == 1:
            return parts[0]
        offsets, base = [np.zeros(1, np.int64)], 0
        for p in parts:
            offsets.append(p.offsets[1:] + base)
            base += int(p.offsets[-1])
        return Trajectories(
            np.concatenate([p.ids for p in parts]), np.concatenate(offsets),
            *(np.concatenate([getattr(p, name) for p in parts])
              for name in ("x", "y", "z", "t", "ekin_eV")))


class TrajectoryRecorder:
    """Record positions of (a subset of) particles every few steps.

    Parameters
    ----------
    every : int
        Record on every ``every``-th call of :meth:`record`. Points where a
        particle stopped are always recorded, so each track ends on its wall.
    max_tracks : int, optional
        Record at most ``max_tracks`` particles. When the particles first seen
        number more, an evenly spaced sample of them is taken, so the recorded
        tracks cover the whole beam rather than whichever emitter elements came
        first. Particles appearing later fill whatever room is left. ``None``
        records all.
    """

    def __init__(self, every: int = 1, max_tracks: int = None):
        if every < 1:
            raise ValueError("every must be >= 1")
        self.every = int(every)
        self.max_tracks = max_tracks
        self._calls = 0
        self._chunks = []
        self._selected = None

    def _select(self, particles, idx):
        if self.max_tracks is None:
            return idx
        if self._selected is None:
            self._selected = np.zeros(0, dtype=np.int64)
        room = self.max_tracks - self._selected.size
        if room > 0:
            fresh = np.setdiff1d(particles.id[idx], self._selected)
            if fresh.size > room:
                pick = np.round(np.linspace(0, fresh.size - 1, room)).astype(int)
                fresh = fresh[np.unique(pick)]
            self._selected = np.union1d(self._selected, fresh)
        return idx[np.isin(particles.id[idx], self._selected)]

    def record(self, particles, t, stopped=None) -> None:
        """Record live particles (on the sampling cadence) and ``stopped`` ones.

        ``t`` is a scalar or one time per particle (steady-state tracking).
        """
        take = particles.alive.copy() if self._calls % self.every == 0 \
            else np.zeros(particles.n, dtype=np.bool_)
        if stopped is not None and len(stopped):
            take[stopped] = True
        self._calls += 1
        idx = self._select(particles, np.flatnonzero(take))
        if idx.size == 0:
            return
        tt = np.broadcast_to(np.asarray(t, dtype=np.float64), (particles.n,))
        self._chunks.append((particles.id[idx], particles.x[idx].copy(),
                             particles.y[idx].copy(), particles.z[idx].copy(),
                             tt[idx].copy(),
                             kinetic_energy_from_u(particles.species,
                                                   particles.ux[idx],
                                                   particles.uy[idx],
                                                   particles.uz[idx])))

    def result(self) -> Trajectories:
        if not self._chunks:
            empty = np.zeros(0)
            return Trajectories(np.zeros(0, np.int64), np.zeros(1, np.int64),
                                empty, empty, empty, empty, empty)
        cols = [np.concatenate(c) for c in zip(*self._chunks)]
        ids = cols[0]
        # Stable sort by id keeps each track in recording (time) order.
        order = np.argsort(ids, kind="stable")
        ids = ids[order]
        cols = [c[order] for c in cols[1:]]
        track_ids, starts = np.unique(ids, return_index=True)
        offsets = np.append(starts, ids.size).astype(np.int64)
        return Trajectories(track_ids, offsets, *cols)

class PlaneMonitor:
    """Records every particle that crosses a plane: where, when, how fast.

    The plane passes through ``origin`` with unit ``normal``. A crossing is a
    step whose start lies on the back side (``n·(p−o) < 0``) and whose end lies
    on or in front of it; with ``both_ways=True`` backward crossings count too,
    and their weight is recorded negated, so :meth:`net_weight` is the net
    (current) flux through the plane. ``radius`` limits the plane to a disc
    around ``origin``.

    The crossing point, and the momentum there, are interpolated linearly
    along the step.
    """

    _FIELDS = ("id", "x", "y", "z", "ux", "uy", "uz", "weight", "t",
               "ekin_eV")

    def __init__(self, name: str, origin, normal, radius: float = None,
                 both_ways: bool = False):
        self.name = name
        self.origin = np.asarray(origin, dtype=np.float64).reshape(3)
        n = np.asarray(normal, dtype=np.float64).reshape(3)
        self.normal = n / np.linalg.norm(n)
        self.radius = radius
        self.both_ways = bool(both_ways)
        self._chunks = []

    def reset(self) -> None:
        """Forget every crossing recorded so far."""
        self._chunks = []

    def observe(self, particles, start, t0, dt, moved) -> None:
        """Check the steps of particles ``moved`` for a crossing.

        ``start`` is ``(x0, y0, z0, ux0, uy0, uz0)``, the state at the start of
        the step; the particle arrays hold its end.
        """
        x0, y0, z0, ux0, uy0, uz0 = start
        o, nv = self.origin, self.normal
        d0 = (x0 - o[0]) * nv[0] + (y0 - o[1]) * nv[1] + (z0 - o[2]) * nv[2]
        d1 = ((particles.x - o[0]) * nv[0] + (particles.y - o[1]) * nv[1]
              + (particles.z - o[2]) * nv[2])
        fwd = moved & (d0 < 0.0) & (d1 >= 0.0)
        back = (moved & (d0 >= 0.0) & (d1 < 0.0)) if self.both_ways \
            else np.zeros_like(fwd)
        idx = np.flatnonzero(fwd | back)
        if idx.size == 0:
            return
        s = d0[idx] / (d0[idx] - d1[idx])
        px = x0[idx] + s * (particles.x[idx] - x0[idx])
        py = y0[idx] + s * (particles.y[idx] - y0[idx])
        pz = z0[idx] + s * (particles.z[idx] - z0[idx])
        keep = np.ones(idx.size, dtype=bool)
        if self.radius is not None:
            r = np.array([px, py, pz]).T - o
            r -= np.outer(r @ nv, nv)
            keep = np.linalg.norm(r, axis=1) <= self.radius
        idx, s, px, py, pz = idx[keep], s[keep], px[keep], py[keep], pz[keep]
        if idx.size == 0:
            return
        sign = np.where(fwd[idx], 1.0, -1.0)
        tt = np.broadcast_to(np.asarray(t0, dtype=np.float64), (particles.n,))[idx]
        dd = np.broadcast_to(np.asarray(dt, dtype=np.float64), (particles.n,))[idx]

        def at_plane(a0, a1):
            return a0[idx] + s * (a1[idx] - a0[idx])

        ux = at_plane(ux0, particles.ux)
        uy = at_plane(uy0, particles.uy)
        uz = at_plane(uz0, particles.uz)
        self._chunks.append(dict(
            id=particles.id[idx], x=px, y=py, z=pz, ux=ux, uy=uy, uz=uz,
            weight=sign * particles.weight[idx], t=tt + s * dd,
            ekin_eV=kinetic_energy_from_u(particles.species, ux, uy, uz)))

    def arrays(self) -> dict:
        """All crossings as equal-length arrays."""
        out = {}
        for name in self._FIELDS:
            parts = [c[name] for c in self._chunks]
            out[name] = (np.concatenate(parts) if parts else
                         np.zeros(0, dtype=np.int64 if name == "id" else np.float64))
        return out

    def net_weight(self) -> float:
        """Sum of crossing weights: the net current through the plane."""
        return float(sum(c["weight"].sum() for c in self._chunks))
