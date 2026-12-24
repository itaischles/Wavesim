"""
tracking.py — steady-state particle tracking.

There is no shared clock. Each emitted beamlet becomes one trajectory carrying
a fixed current, and every trajectory is pushed through the static fields, with
its own step size, until it hits a wall, leaves the box or runs out of steps.
What comes out is a steady beam: the paths, the current and power each electrode
collects, and what crosses each monitor plane.

Integrator
----------
Kick–drift–kick (velocity Verlet with the Boris kick), so position and momentum
are known at the same instant at the end of every step:

1. half Boris kick ``dt/2`` with the field at ``x_n`` (left over from the last step);
2. drift ``dt``;
3. stop what hit a wall, at the wall;
4. sample the field at ``x_{n+1}``; half kick ``dt/2`` — or, for a particle
   stopped a fraction ``s`` of the way, a kick of ``(s − ½)·dt``, so the
   momentum logged at the wall belongs to the wall.

One field sample per step, as for leapfrog: step 4's sample is step 1's of the
next step. Unlike leapfrog it stays second order when the step changes from one
step to the next, which an adaptive step does all the time.

Step size
---------
Each trajectory takes the smallest of

* ``cell_fraction · h / v`` — a fraction of the local cell ``h`` (the smallest
  width of the cell it is in), so it cannot jump a conductor and samples the
  field finely enough;
* ``sqrt(2 · cell_fraction · h / a)`` — the same distance under the local
  acceleration ``a = |q|E/(γm)``, which governs a particle starting at rest;
* ``1/steps_per_turn`` of its gyration period in the local ``B``;
* ``max_dt``, if given.

A particle with nothing to set a step (at rest, no field) is stalled: it can
never move, and is reported as unfinished.

Species
-------
Every emitter has its own ``species``. The emitters of one species are tracked
together, one species after the other, into the same walls, monitors and
observers, so a run can mix electrons and ions.

Emission points inside metal
----------------------------
An emitter drawn on a CAD face can land inside the voxelised metal, which is a
staircase. Such start points are walked out along the surface normal, in
steps of a twentieth of the local cell, to the first point outside; the result
counts them (:attr:`TrackingResult.n_moved_out`). A point still inside after
three cells is dropped and counted (:attr:`TrackingResult.n_blocked`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from wavesim_solver.constants import C0
from wavesim_solver.particles.diagnostics import TrajectoryRecorder, Trajectories
from wavesim_solver.particles.emission import Beamlets
from wavesim_solver.particles.fields import sample
from wavesim_solver.particles.push import _boris, drift
from wavesim_solver.particles.species import ELECTRON, ParticleSet
from wavesim_solver.particles.walls import HitLog, Walls, _cell

__all__ = ["Tracker", "TrackingResult"]

_C0 = C0


@njit(parallel=True, cache=True)
def _choose_dt(x, y, z, ux, uy, uz, E, B, alive, qm_abs, xn, yn, zn,
               wx, wy, wz, f_cell, f_turn, max_dt, out):
    nx = xn.size - 1
    ny = yn.size - 1
    nz = zn.size - 1
    for p in prange(x.size):
        if not alive[p]:
            out[p] = 0.0
            continue
        h = np.inf
        if nx > 1:
            h = min(h, wx[_cell(xn, nx, x[p])])
        if ny > 1:
            h = min(h, wy[_cell(yn, ny, y[p])])
        if nz > 1:
            h = min(h, wz[_cell(zn, nz, z[p])])
        u2 = ux[p] * ux[p] + uy[p] * uy[p] + uz[p] * uz[p]
        g = np.sqrt(1.0 + u2)
        dt = max_dt
        v = _C0 * np.sqrt(u2) / g
        if v > 0.0:
            dt = min(dt, f_cell * h / v)
        e = np.sqrt(E[0, p] ** 2 + E[1, p] ** 2 + E[2, p] ** 2)
        if e > 0.0:
            dt = min(dt, np.sqrt(2.0 * f_cell * h * g / (qm_abs * e)))
        b = np.sqrt(B[0, p] ** 2 + B[1, p] ** 2 + B[2, p] ** 2)
        if b > 0.0:
            dt = min(dt, f_turn * 2.0 * np.pi * g / (qm_abs * b))
        out[p] = dt


@dataclass
class TrackingResult:
    """What one tracking pass produced.

    ``weight`` on every particle is the current (A) its trajectory carries, so
    the hit log's weights are currents and :meth:`current_by_target` and
    :meth:`power_by_target` are what each electrode (or box face) collects.
    """
    trajectories: Trajectories
    hits: HitLog
    monitors: dict
    emitted_current: float
    n_trajectories: int
    n_unfinished: int
    unfinished_current: float
    n_moved_out: int
    n_blocked: int
    steps: int
    beamlets: Beamlets = field(repr=False, default=None)

    def current_by_target(self) -> dict:
        return self.hits.total_weight_by_target()

    def power_by_target(self) -> dict:
        return self.hits.power_by_target()


class Tracker:
    """Track a steady beam through static fields.

    Parameters
    ----------
    geometry : FDTDGrid or GridGeometry
        Coordinates, metal and part names (walls and the step size).
    fields : list of field providers
        The external fields (see :mod:`wavesim_solver.particles.fields`).
    emitters : list
        Objects with a ``beamlets()`` method and a ``species``
        (:mod:`wavesim_solver.particles.emission`).
    monitors : list of PlaneMonitor, optional
    cell_fraction : float
        Largest step, as a fraction of the local cell.
    steps_per_turn : int
        Smallest number of steps per gyration in a magnetic field.
    max_dt : float, optional
        Upper bound on every step, in seconds.
    max_steps : int
        Steps after which the trajectories still going are given up on and
        reported as unfinished (trapped particles never end on their own).
    record_every, max_tracks : int
        Trajectory sampling (see
        :class:`~wavesim_solver.particles.diagnostics.TrajectoryRecorder`).
    metal : bool
        Stop particles in ``pec_mask`` metal. ``False`` lets them through.
    observers : list, optional
        Objects with ``segment(particles, start, dt, moved)``, told of every
        step: ``start`` is ``(x0, y0, z0, ux0, uy0, uz0)`` at the start of the
        step, the particle arrays hold its end, ``dt`` is the time each particle
        actually moved and ``moved`` which ones did.
    """

    def __init__(self, geometry, fields, emitters, monitors=(), *,
                 cell_fraction: float = 0.25, steps_per_turn: int = 40,
                 max_dt: float = None, max_steps: int = 100_000,
                 record_every: int = 1, max_tracks: int = None,
                 metal: bool = True, observers=()):
        if not 0.0 < cell_fraction <= 1.0:
            raise ValueError("cell_fraction must be in (0, 1]")
        if steps_per_turn < 4:
            raise ValueError("steps_per_turn must be >= 4")
        self.geometry = geometry
        self.fields = list(fields)
        self.emitters = list(emitters)
        self.monitors = list(monitors)
        self.cell_fraction = float(cell_fraction)
        self.steps_per_turn = int(steps_per_turn)
        self.max_dt = np.inf if max_dt is None else float(max_dt)
        self.max_steps = int(max_steps)
        self.record_every = int(record_every)
        self.max_tracks = max_tracks
        self.metal = bool(metal)
        self.observers = list(observers)
        g = geometry
        self._nodes = tuple(np.ascontiguousarray(c, dtype=np.float64)
                            for c in (g.x, g.y, g.z))
        self._widths = tuple(np.diff(c) for c in self._nodes)

    # -- set-up ------------------------------------------------------------ #

    def beamlets(self) -> Beamlets:
        return Beamlets.concatenate(e.beamlets() for e in self.emitters)

    def _beams(self):
        """``[(species, beamlets)]``: the emitters grouped by species."""
        groups = {}
        for e in self.emitters:
            groups.setdefault(getattr(e, "species", ELECTRON), []).append(e)
        return [(sp, Beamlets.concatenate(e.beamlets() for e in ems))
                for sp, ems in groups.items()]

    # -- run ----------------------------------------------------------------- #

    def run(self, extra_fields=()) -> TrackingResult:
        """One pass: emit, push every trajectory to its end, report.

        ``extra_fields`` are added to :attr:`fields` for this pass only. Monitor
        planes are reset first, so they report this pass alone.
        """
        fields = self.fields + list(extra_fields)
        walls = Walls(self.geometry, metal=self.metal)
        for m in self.monitors:
            m.reset()
        beams = self._beams()
        total = sum(len(b) for _sp, b in beams)
        tracks = []
        n = n_unfinished = n_moved = n_blocked = steps = 0
        unfinished_current = 0.0
        for species, beam in beams:
            share = self.max_tracks
            if share is not None and total:
                # Each species keeps its share of the recorded tracks.
                share = max(int(round(self.max_tracks * len(beam) / total)),
                            min(1, self.max_tracks))
            out = self._track(species, beam, fields, walls, n, share)
            tracks.append(out["trajectories"])
            n += out["n"]
            n_unfinished += out["n_unfinished"]
            unfinished_current += out["unfinished_current"]
            n_moved += out["n_moved"]
            n_blocked += out["n_blocked"]
            steps = max(steps, out["steps"])
        beam = Beamlets.concatenate(b for _sp, b in beams)
        return TrackingResult(
            trajectories=Trajectories.concatenate(tracks), hits=walls.hits,
            monitors={m.name: m for m in self.monitors},
            emitted_current=float(beam.current.sum()),
            n_trajectories=n, n_unfinished=n_unfinished,
            unfinished_current=unfinished_current,
            n_moved_out=n_moved, n_blocked=n_blocked, steps=steps,
            beamlets=beam)

    def _track(self, species, beam, fields, walls, first_id, max_tracks):
        """Push the beamlets of one species to their ends."""
        pos, ok, n_moved = walls.walk_out(beam.positions, beam.normals)
        n_blocked = int(np.count_nonzero(~ok))

        ps = ParticleSet(species, first_id)
        if len(beam):
            ps.add(pos[ok], beam.u(species)[ok], beam.current[ok])
        t = np.zeros(ps.n)
        recorder = TrajectoryRecorder(self.record_every, max_tracks)
        recorder.record(ps, t)
        qm = species.q_over_m
        qm_abs = abs(qm)
        f_turn = 1.0 / self.steps_per_turn

        E, B = sample(fields, ps.x, ps.y, ps.z, ps.alive)
        dt = np.zeros(ps.n)
        stalled_all = np.zeros(ps.n, dtype=np.bool_)
        steps = 0
        while ps.n_alive and steps < self.max_steps:
            _choose_dt(ps.x, ps.y, ps.z, ps.ux, ps.uy, ps.uz, E, B, ps.alive,
                       qm_abs, *self._nodes, *self._widths, self.cell_fraction,
                       f_turn, self.max_dt, dt)
            stalled = ps.alive & ~np.isfinite(dt)
            if stalled.any():
                ps.alive[stalled] = False
                stalled_all |= stalled
                dt[stalled] = 0.0
            moved = ps.alive.copy()
            start = (ps.x.copy(), ps.y.copy(), ps.z.copy(),
                     ps.ux.copy(), ps.uy.copy(), ps.uz.copy())
            x0, y0, z0 = start[:3]
            _boris(ps.ux, ps.uy, ps.uz, E, B, moved, qm, 0.5 * dt)
            t0 = t.copy()
            drift(ps, dt)
            idx, target, frac = walls.find(ps, x0, y0, z0)

            dt_eff = dt.copy()
            dt_eff[idx] *= frac
            closing = ps.alive.copy()
            closing[idx] = True
            E, B = sample(fields, ps.x, ps.y, ps.z, closing)
            kick = 0.5 * dt
            kick[idx] = (frac - 0.5) * dt[idx]
            _boris(ps.ux, ps.uy, ps.uz, E, B, closing, qm, kick)
            t[moved] += dt_eff[moved]

            walls.log(ps, idx, target, t[idx])
            for m in self.monitors:
                m.observe(ps, start, t0, dt_eff, moved)
            for o in self.observers:
                o.segment(ps, start, dt_eff, moved)
            recorder.record(ps, t, idx)
            steps += 1

        unfinished = ps.alive | stalled_all
        return {"trajectories": recorder.result(), "n": ps.n,
                "n_unfinished": int(np.count_nonzero(unfinished)),
                "unfinished_current": float(ps.weight[unfinished].sum()),
                "n_moved": n_moved, "n_blocked": n_blocked, "steps": steps}
