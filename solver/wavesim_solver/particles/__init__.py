"""
wavesim_solver.particles — charged-particle tracking.

The building blocks: species and the particle store (:mod:`.species`), the
fields particles feel and their interpolation from the Yee grid
(:mod:`.fields`), the relativistic Boris push (:mod:`.push`), walls
(:mod:`.walls`) and trajectory recording (:mod:`.diagnostics`).

Steady-state tracking (:mod:`.tracking`) builds on it with emitters
(:mod:`.emission`) and fields saved by earlier runs (:mod:`.field_map`).
:mod:`.spacecharge` makes the beam self-consistent with its own electric and
magnetic fields (:mod:`.selffield`) and adds emission set by the field at the
cathode.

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
    UniformField, AnalyticField, GridField, sample, field_box,
)
from wavesim_solver.particles.push import (
    boris_kick, drift, step, half_step_back,
)
from wavesim_solver.particles.walls import Walls, HitLog, FACE_CODES
from wavesim_solver.particles.diagnostics import (
    TrajectoryRecorder, Trajectories, PlaneMonitor,
)
from wavesim_solver.particles.emission import (
    Beamlets, PointEmitter, DiscEmitter, SurfaceEmitter, SampledEmitter,
    cone_directions,
)
from wavesim_solver.particles.field_map import (
    GridGeometry, FieldMap, save_field_map, load_field_map,
)
from wavesim_solver.particles.tracking import Tracker, TrackingResult
from wavesim_solver.particles.selffield import (
    TrajectoryDeposit, node_volume, self_magnetic_field, sample_nodes,
)
from wavesim_solver.particles.spacecharge import (
    SpaceChargeLimited, Thermionic, FowlerNordheim,
    child_langmuir, richardson_dushman, fowler_nordheim,
    SpaceChargeTracker, SpaceChargeResult,
)

__all__ = [
    "Species", "ELECTRON", "PROTON", "ion", "ParticleSet",
    "u_from_kinetic_energy", "kinetic_energy_from_u",
    "UniformField", "AnalyticField", "GridField", "sample", "field_box",
    "boris_kick", "drift", "step", "half_step_back",
    "Walls", "HitLog", "FACE_CODES",
    "TrajectoryRecorder", "Trajectories", "PlaneMonitor",
    "Beamlets", "PointEmitter", "DiscEmitter", "SurfaceEmitter",
    "SampledEmitter", "cone_directions",
    "GridGeometry", "FieldMap", "save_field_map", "load_field_map",
    "Tracker", "TrackingResult",
    "TrajectoryDeposit", "node_volume", "self_magnetic_field", "sample_nodes",
    "SpaceChargeLimited", "Thermionic", "FowlerNordheim",
    "child_langmuir", "richardson_dushman", "fowler_nordheim",
    "SpaceChargeTracker", "SpaceChargeResult",
]
