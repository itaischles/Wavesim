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

__all__ = ["TrajectoryRecorder", "Trajectories"]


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


class TrajectoryRecorder:
    """Record positions of (a subset of) particles every few steps.

    Parameters
    ----------
    every : int
        Record on every ``every``-th call of :meth:`record`. Points where a
        particle stopped are always recorded, so each track ends on its wall.
    max_tracks : int, optional
        Record only the first ``max_tracks`` particle ids seen. ``None`` records
        all.
    """

    def __init__(self, every: int = 1, max_tracks: int = None):
        if every < 1:
            raise ValueError("every must be >= 1")
        self.every = int(every)
        self.max_tracks = max_tracks
        self._calls = 0
        self._chunks = []
        self._species = None
        self._selected = None

    def _select(self, particles, idx):
        if self.max_tracks is None:
            return idx
        if self._selected is None:
            self._selected = np.zeros(0, dtype=np.int64)
        room = self.max_tracks - self._selected.size
        if room > 0:
            fresh = np.setdiff1d(particles.id[idx], self._selected)[:room]
            self._selected = np.union1d(self._selected, fresh)
        return idx[np.isin(particles.id[idx], self._selected)]

    def record(self, particles, t, stopped=None) -> None:
        """Record live particles (on the sampling cadence) and ``stopped`` ones.

        ``t`` is a scalar or one time per particle (steady-state tracking).
        """
        self._species = particles.species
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
