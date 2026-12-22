"""
wavesim_solver.particles — charged-particle tracking.

The core shared by steady-state tracking and PIC: species and the particle store
(:mod:`.species`), the fields particles feel and their interpolation from the
Yee grid (:mod:`.fields`), the relativistic Boris push (:mod:`.push`), walls
(:mod:`.walls`) and trajectory recording (:mod:`.diagnostics`).

Requires numba. It is imported on demand (``import wavesim_solver.particles``
or ``ws.particles``), so ``import wavesim_solver`` stays numpy-only.

Example: an electron gyrating in a uniform field::

    from wavesim_solver import particles as wp

    ps = wp.ParticleSet(wp.ELECTRON)
    ps.add([0, 0, 0], wp.u_from_kinetic_energy(wp.ELECTRON, 1e3, (1, 0, 0)))
    fields = [wp.UniformField(B=(0, 0, 0.01))]
    wp.half_step_back(ps, fields, dt)
    for n in range(steps):
        wp.step(ps, fields, dt, t=n * dt)
"""

from wavesim_solver.particles.species import (
    Species, ELECTRON, PROTON, ion, ParticleSet,
    u_from_kinetic_energy, kinetic_energy_from_u,
)
from wavesim_solver.particles.fields import (
    UniformField, GridField, sample, field_box,
)
from wavesim_solver.particles.push import (
    boris_kick, drift, step, half_step_back,
)
from wavesim_solver.particles.walls import Walls, HitLog, FACE_CODES
from wavesim_solver.particles.diagnostics import TrajectoryRecorder, Trajectories

__all__ = [
    "Species", "ELECTRON", "PROTON", "ion", "ParticleSet",
    "u_from_kinetic_energy", "kinetic_energy_from_u",
    "UniformField", "GridField", "sample", "field_box",
    "boris_kick", "drift", "step", "half_step_back",
    "Walls", "HitLog", "FACE_CODES",
    "TrajectoryRecorder", "Trajectories",
]
