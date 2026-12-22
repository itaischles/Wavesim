"""
push.py — the relativistic Boris push.

The momentum ``u = γβ`` lives at half steps and the position at whole steps
(leapfrog). One :func:`step` advances a set from ``x(t), u(t−dt/2)`` to
``x(t+dt), u(t+dt/2)``:

1. sample ``E``, ``B`` at ``x(t)`` from the providers;
2. Boris: half an electric kick, the magnetic rotation, the other half kick;
3. drift ``x += c·u/γ·dt``;
4. let the walls stop whatever crossed a conductor or left the field box.

In ``u = γβ`` the equation of motion is
``du/dt = (q/mc)·E + (q/m)·(u/γ)×B``, so the half kick is ``(q·dt/2mc)·E`` and
the rotation vector ``t = (q·dt/2m)·B/γ⁻`` uses the γ after the first half kick.
The rotation is exact in |u|: a pure magnetic field never changes the energy, at
any step size, which is why Boris rather than RK4 is the standard here.

``dt`` may be a scalar or one value per particle. Steady-state tracking has no
shared clock, so each trajectory takes the step its own neighbourhood needs; PIC
passes one ``dt`` for everyone.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from wavesim_solver.constants import C0
from wavesim_solver.particles.fields import sample

__all__ = ["boris_kick", "drift", "step", "half_step_back"]

_C0 = C0


@njit(parallel=True, cache=True)
def _boris(ux, uy, uz, E, B, alive, qm, dt):
    for p in prange(ux.size):
        if not alive[p]:
            continue
        h = 0.5 * qm * dt[p]
        e = h / _C0
        umx = ux[p] + e * E[0, p]
        umy = uy[p] + e * E[1, p]
        umz = uz[p] + e * E[2, p]
        g = np.sqrt(1.0 + umx * umx + umy * umy + umz * umz)
        tx = h * B[0, p] / g
        ty = h * B[1, p] / g
        tz = h * B[2, p] / g
        s = 2.0 / (1.0 + tx * tx + ty * ty + tz * tz)
        upx = umx + (umy * tz - umz * ty)
        upy = umy + (umz * tx - umx * tz)
        upz = umz + (umx * ty - umy * tx)
        ux[p] = umx + s * (upy * tz - upz * ty) + e * E[0, p]
        uy[p] = umy + s * (upz * tx - upx * tz) + e * E[1, p]
        uz[p] = umz + s * (upx * ty - upy * tx) + e * E[2, p]


@njit(parallel=True, cache=True)
def _drift(x, y, z, ux, uy, uz, alive, dt):
    for p in prange(x.size):
        if not alive[p]:
            continue
        f = _C0 * dt[p] / np.sqrt(1.0 + ux[p] * ux[p] + uy[p] * uy[p]
                                  + uz[p] * uz[p])
        x[p] += f * ux[p]
        y[p] += f * uy[p]
        z[p] += f * uz[p]


def _per_particle(dt, n):
    return np.ascontiguousarray(np.broadcast_to(
        np.asarray(dt, dtype=np.float64), (n,)))


def boris_kick(particles, E, B, dt) -> None:
    """Advance ``u`` by ``dt`` in the fields ``E``, ``B`` (each ``(3, n)``)."""
    _boris(particles.ux, particles.uy, particles.uz,
           np.ascontiguousarray(E), np.ascontiguousarray(B), particles.alive,
           particles.species.q_over_m, _per_particle(dt, particles.n))


def drift(particles, dt) -> None:
    """Move every live particle by ``c·u/γ·dt``."""
    _drift(particles.x, particles.y, particles.z,
           particles.ux, particles.uy, particles.uz, particles.alive,
           _per_particle(dt, particles.n))


def half_step_back(particles, providers, dt, t: float = 0.0) -> None:
    """Turn ``u(t)`` into ``u(t − dt/2)``, the leapfrog starting state.

    Initial conditions give ``x`` and ``u`` at the same instant; the push wants
    ``u`` half a step earlier. One Boris kick of ``−dt/2`` supplies it to the
    scheme's own (second) order.
    """
    E, B = sample(providers, particles.x, particles.y, particles.z,
                  particles.alive, t)
    boris_kick(particles, E, B, -0.5 * np.asarray(dt, dtype=np.float64))


def step(particles, providers, dt, t: float = 0.0, walls=None) -> np.ndarray:
    """One leapfrog step; returns the indices of particles stopped this step.

    Stopped particles are left at the point where they met the wall (see
    :class:`~wavesim_solver.particles.walls.Walls`).
    """
    E, B = sample(providers, particles.x, particles.y, particles.z,
                  particles.alive, t)
    boris_kick(particles, E, B, dt)
    if walls is None:
        drift(particles, dt)
        return np.zeros(0, dtype=np.int64)
    x0, y0, z0 = particles.x.copy(), particles.y.copy(), particles.z.copy()
    drift(particles, dt)
    return walls.stop(particles, x0, y0, z0, t, dt)
