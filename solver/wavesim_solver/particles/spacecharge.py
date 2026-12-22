"""
spacecharge.py — steady beams that shape their own fields (Gun iteration).

A beam's charge changes the field that steers it, and the field at the cathode
can set how much current it emits. The steady state is found by iterating, the
method electron-gun codes call *Gun iteration*:

1. solve the electrostatic field with the electrodes and the beam's charge so
   far (none, at first);
2. set the current of every field-dependent emitter from that field;
3. track every trajectory through it, depositing the charge and current it
   carries (:class:`~wavesim_solver.particles.selffield.TrajectoryDeposit`);
4. move the space charge part way towards the new deposit (``relaxation``),
   compute the beam's magnetic field from its current, and repeat until neither
   the charge nor the emitted current changes by more than ``tolerance``.

Relaxation is what makes it converge. A space-charge-limited cathode emits far
too much on the first pass (there is no space charge yet to limit it); taking
that charge whole would depress the potential so far that the next pass emits
nothing. Taking a fraction ``relaxation`` of each update damps that swing.

Emission set by the field
-------------------------
Each model takes a surface (:class:`~wavesim_solver.particles.emission.DiscEmitter`
or :class:`~wavesim_solver.particles.emission.SurfaceEmitter`; only its elements
are used) and computes a current density per element from the solved field:

* :class:`SpaceChargeLimited` — Child–Langmuir across a thin layer in front of
  the cathode: with ``V`` the potential gained a distance ``d`` along the normal,
  ``J = (4ε₀/9)·sqrt(2|q|/m)·V^{3/2}/d²``. In a planar diode that law holds
  across *any* layer at the cathode, so with the correct ``V(d)`` it is exact;
  its error is how well the mesh resolves ``V(d)``. ``d`` defaults to two local
  cells. Non-relativistic: ``V`` across the layer is small.
* :class:`Thermionic` — Richardson–Dushman, ``J = A_R·T²·exp(−(W − ΔW)/kT)``,
  with the Schottky lowering ``ΔW = sqrt(e·E/(4πε₀))`` (eV, ``E`` the
  accelerating surface field) and, by default, capped at the space-charge
  limit, so one model covers both the temperature- and space-charge-limited
  regimes.
* :class:`FowlerNordheim` — field emission,
  ``J = a·F²/(W·t(f)²)·exp(−b·v(f)·W^{3/2}/F)`` with ``F = β·E``, the Murphy–Good
  image-charge factors in Forbes' approximation (``f = c·F/W²``,
  ``v = 1 − f + (f/6)·ln f``, ``t = 1 + f/9 − (f/18)·ln f``), or the elementary
  form ``v = t = 1`` with ``image_charge=False``.

These are electron emission laws (``W`` the work function); the
Child-Langmuir limit holds for any ``species``, which each emitter is given
(default: electrons). The field is read at the start point, which is placed
just outside the voxelised metal.

The emission layer
------------------
The first cells in front of a space-charge-limited cathode hold its densest
charge (``ρ ∝ x^(−2/3)``), more than a mesh can resolve, and tracking particles
from rest through them is fragile: a slight discretisation dip in the potential
there reflects them straight back, the next pass then carries less charge, and
the iteration swings from pass to pass. So the layer of thickness ``d`` is
treated analytically, as electron-gun codes do. Particles start at its far
edge, ``d`` along the normal, with the energy ``qV(d)`` gained across it, and
the layer's charge ``I·τ`` -- ``τ = 3d/v(d)``, the Child–Langmuir transit time
(``2d/v`` where temperature rather than space charge limits a thermionic
cathode) -- is deposited along it with the Child–Langmuir profile, so Gauss's
law in front of the cathode is unchanged. Field emission starts on the surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from wavesim_solver.constants import C0, EPS0, Q_E
from wavesim_solver.particles.emission import _spread
from wavesim_solver.particles.fields import GridField, sample
from wavesim_solver.particles.species import ELECTRON
from wavesim_solver.particles.selffield import (TrajectoryDeposit,
                                                sample_nodes,
                                                self_magnetic_field)
from wavesim_solver.particles.tracking import Tracker, TrackingResult
from wavesim_solver.particles.walls import Walls

__all__ = ["SpaceChargeLimited", "Thermionic", "FowlerNordheim",
           "child_langmuir", "richardson_dushman", "fowler_nordheim",
           "SpaceChargeTracker", "SpaceChargeResult"]

K_BOLTZMANN_EV = 8.617333262e-5          # eV/K
RICHARDSON = 1.20173e6                   # A/(m²K²)
_FN_A = 1.541434e-6                      # A·eV/V²
_FN_B = 6.830890e9                       # eV^(-3/2)·V/m
_FN_C = 1.439964e-9                      # eV²·m/V


def child_langmuir(species, voltage, distance):
    """Space-charge-limited current density (A/m²) across a planar gap.

    ``J = (4ε₀/9)·sqrt(2|q|/m)·V^{3/2}/d²``, zero where ``V <= 0``.
    """
    V = np.maximum(np.asarray(voltage, dtype=np.float64), 0.0)
    return (4.0 * EPS0 / 9.0) * np.sqrt(2.0 * abs(species.charge) / species.mass) \
        * V ** 1.5 / np.asarray(distance, dtype=np.float64) ** 2


def richardson_dushman(temperature, work_function, field=0.0,
                       richardson=RICHARDSON, schottky=True):
    """Thermionic current density (A/m²) at a surface field ``field`` (V/m)."""
    E = np.maximum(np.asarray(field, dtype=np.float64), 0.0)
    lowering = np.sqrt(Q_E * E / (4.0 * np.pi * EPS0)) if schottky else 0.0
    return richardson * temperature ** 2 * np.exp(
        -(work_function - lowering) / (K_BOLTZMANN_EV * temperature))


def fowler_nordheim(field, work_function, beta=1.0, image_charge=True):
    """Field-emission current density (A/m²) at a surface field ``field`` (V/m)."""
    F = beta * np.maximum(np.asarray(field, dtype=np.float64), 0.0)
    W = float(work_function)
    out = np.zeros_like(F)
    on = F > 0.0
    if image_charge:
        f = np.minimum(_FN_C * F[on] / W ** 2, 1.0)
        lnf = np.log(f)
        v = 1.0 - f + f / 6.0 * lnf
        t = 1.0 + f / 9.0 - f / 18.0 * lnf
    else:
        v = t = 1.0
    out[on] = (_FN_A * F[on] ** 2 / (W * t ** 2)
               * np.exp(-_FN_B * v * W ** 1.5 / F[on]))
    return out


class _FieldEmitter:
    """Common part: a surface whose current density the field decides."""

    def __init__(self, surface, energy_eV=0.0, half_angle=0.0, n_cone=0,
                 distance=None, *, species=ELECTRON):
        self.species = species
        pts, nrm, areas = surface.elements()
        self.points = np.asarray(pts, dtype=np.float64)
        self.normals = np.asarray(nrm, dtype=np.float64)
        self.areas = np.asarray(areas, dtype=np.float64)
        self.energy_eV = float(energy_eV)
        self.half_angle = float(half_angle)
        self.n_cone = int(n_cone)
        self.distance = distance
        self.current_density = None
        self._start = self.points

    @property
    def current(self) -> float:
        """Total current (A) at the last :meth:`update`."""
        if self.current_density is None:
            return 0.0
        return float((self.current_density * self.areas).sum())

    #: Start beyond the emission layer, with the energy gained across it, and
    #: account for the layer's charge analytically (module docstring).
    starts_beyond_layer = False

    def _layer_voltage(self, solution, species, walls):
        """Layer thickness ``d`` and the accelerating voltage across it."""
        h = walls.local_width(*self._start.T)
        h = np.where(np.isfinite(h), h, 0.0)
        d = 2.0 * h if self.distance is None else np.full(h.size, self.distance)
        far = self._start + d[:, None] * self.normals
        geo = solution.grid
        dphi = (sample_nodes(geo, solution.phi, far)
                - sample_nodes(geo, solution.phi, self._start))
        self._d = d
        self._V = np.maximum(-np.sign(species.charge) * dphi, 0.0)
        return d, self._V

    def _scl(self, solution, species, walls):
        d, V = self._layer_voltage(solution, species, walls)
        return child_langmuir(species, V, d)

    def _surface_field(self, solution, species):
        """The accelerating normal field at each start point (V/m)."""
        n = self._start.shape[0]
        E, _ = sample([GridField.from_electrostatic(solution)], *self._start.T,
                      np.ones(n, dtype=np.bool_))
        return np.sign(species.charge) * np.einsum("an,na->n", E, self.normals)

    def _density(self, solution, species, walls):
        raise NotImplementedError

    def update(self, solution, relaxation: float = 1.0) -> None:
        """Set the current density from an electrostatic solution.

        The first call takes the model's value; later calls move a fraction
        ``relaxation`` of the way to it.
        """
        species = self.species
        walls = Walls(solution.grid)
        self._start, _, _ = walls.walk_out(self.points, self.normals)
        self._species = species
        self._d = np.zeros(len(self.areas))
        self._V = np.zeros(len(self.areas))
        self._transit = 2.0
        J = np.maximum(self._density(solution, species, walls), 0.0)
        if self.starts_beyond_layer and not np.any(self._d):
            self._layer_voltage(solution, species, walls)
        if self.current_density is None:
            self.current_density = J
        else:
            self.current_density = self.current_density + relaxation * (
                J - self.current_density)

    def _layer_energy_eV(self):
        """Kinetic energy gained across the layer, per element (eV)."""
        return self._V * abs(self._species.charge) / Q_E

    def beamlets(self):
        if self.current_density is None:
            raise RuntimeError(
                f"{type(self).__name__} emits what the field at the surface "
                f"allows: call update() with an electrostatic solution first "
                f"(SpaceChargeTracker does this on every iteration)")
        on = self.current_density > 0.0
        start, energy = self._start, self.energy_eV
        if self.starts_beyond_layer:
            start = self._start + self._d[:, None] * self.normals
            energy = self.energy_eV + self._layer_energy_eV()
            on &= self._V > 0.0
        energy = np.broadcast_to(energy, on.shape)
        return _spread(start[on], self.normals[on],
                       (self.current_density * self.areas)[on], energy[on],
                       self.half_angle, self.n_cone)

    def layers(self):
        """The emission layers' charge: ``(start, end, current, transit)``.

        One entry per emitting element: the segment across its layer, the
        current crossing it and the time a particle takes to cross, so the
        layer holds the charge ``current * transit``. Empty unless the model
        starts its particles beyond the layer.
        """
        z3 = np.zeros((0, 3))
        if not self.starts_beyond_layer or self.current_density is None:
            return z3, z3, np.zeros(0), np.zeros(0)
        on = (self.current_density > 0.0) & (self._V > 0.0)
        k = ((self.energy_eV + self._layer_energy_eV()[on])
             / self._species.rest_energy_eV)
        speed = C0 * np.sqrt(k * (k + 2.0)) / (1.0 + k)
        transit = np.asarray(self._transit, dtype=np.float64)
        transit = np.broadcast_to(transit, on.shape)[on]
        p0 = self._start[on]
        return (p0, p0 + self._d[on][:, None] * self.normals[on],
                (self.current_density * self.areas)[on],
                transit * self._d[on] / speed)


class SpaceChargeLimited(_FieldEmitter):
    """Emits the Child–Langmuir current the field in front of it allows.

    ``distance`` is the layer thickness ``d`` in metres (default: two local
    cells).
    """

    starts_beyond_layer = True

    def _density(self, solution, species, walls):
        self._transit = 3.0            # Child–Langmuir: crossing takes 3d/v
        return self._scl(solution, species, walls)


class Thermionic(_FieldEmitter):
    """Richardson–Dushman emission from a hot cathode.

    ``temperature`` in K, ``work_function`` in eV, ``richardson`` the constant
    ``A_R`` in A/(m²K²). With ``space_charge_limited=True`` (the default) the
    current is the smaller of the thermionic and the Child–Langmuir values.
    """

    def __init__(self, surface, temperature, work_function, *,
                 richardson=RICHARDSON, schottky=True, space_charge_limited=True,
                 **kwargs):
        super().__init__(surface, **kwargs)
        self.temperature = float(temperature)
        self.work_function = float(work_function)
        self.richardson = float(richardson)
        self.schottky = bool(schottky)
        self.space_charge_limited = bool(space_charge_limited)

    starts_beyond_layer = True

    def _density(self, solution, species, walls):
        E = self._surface_field(solution, species)
        J = richardson_dushman(self.temperature, self.work_function, E,
                               self.richardson, self.schottky)
        if self.space_charge_limited:
            j_scl = self._scl(solution, species, walls)
            # Crossing the layer takes 3d/v where space charge limits the
            # current (Child-Langmuir), 2d/v where temperature does (a uniform
            # field accelerating from rest).
            self._transit = np.where(J < j_scl, 2.0, 3.0)
            J = np.minimum(J, j_scl)
        return J


class FowlerNordheim(_FieldEmitter):
    """Field emission: ``work_function`` in eV, field enhancement ``beta``."""

    def __init__(self, surface, work_function, *, beta=1.0, image_charge=True,
                 **kwargs):
        super().__init__(surface, **kwargs)
        self.work_function = float(work_function)
        self.beta = float(beta)
        self.image_charge = bool(image_charge)

    def _density(self, solution, species, walls):
        return fowler_nordheim(self._surface_field(solution, species),
                               self.work_function, self.beta, self.image_charge)


@dataclass
class SpaceChargeResult:
    """The converged (or last) state of a :class:`SpaceChargeTracker` run.

    ``tracking`` is the last pass; ``solution`` the electrostatic field with the
    beam's charge; ``rho`` (C/m³) and ``J`` (A/m², three arrays) that charge and
    current on the nodes; ``B_self`` the beam's magnetic field (H faces), or
    ``None``. ``history`` has one entry per iteration: the emitted current and
    the relative change of the deposited charge and of the current.
    """
    tracking: TrackingResult
    solution: object
    rho: np.ndarray
    J: tuple
    B_self: tuple
    iterations: int
    converged: bool
    history: list = field(default_factory=list)


class SpaceChargeTracker:
    """Track a steady beam self-consistently with its own fields.

    Parameters
    ----------
    electrostatics : Electrostatics
        The electrode potentials, set up as for an ordinary solve. The beam's
        charge is added to it on every iteration.
    emitters : list
        Fixed-current emitters and field-dependent ones (:class:`SpaceChargeLimited`,
        :class:`Thermionic`, :class:`FowlerNordheim`), each of its own
        ``species``; the charges of all of them add up.
    fields : list, optional
        Other field providers — typically an external magnetic field.
    monitors : list of PlaneMonitor, optional
    boundary : str or dict
        The box condition for the electrostatic solve.
    self_magnetic : bool
        Include the beam's magnetic field (see :mod:`.selffield`). It matters
        when the beam is fast: its force is ``β²`` times the electric one.
    magnetic_boundary : str or dict
        The box condition for the beam's vector potential.
    relaxation : float
        Fraction of each update taken, in ``(0, 1]``.
    tolerance : float
        Convergence: the relative change of the deposited charge and of the
        emitted current from one pass to the next.
    max_iterations : int
    es_rtol : float
        Conjugate-gradient tolerance of each electrostatic solve.
    **tracker_options
        Passed to :class:`~wavesim_solver.particles.tracking.Tracker`.
    """

    def __init__(self, electrostatics, emitters, fields=(),
                 monitors=(), *, boundary="ground", self_magnetic=True,
                 magnetic_boundary="dirichlet", relaxation=0.3,
                 tolerance=1e-3, max_iterations=50, es_rtol=1e-10,
                 **tracker_options):
        if not 0.0 < relaxation <= 1.0:
            raise ValueError("relaxation must be in (0, 1]")
        self.es = electrostatics
        self.grid = electrostatics.grid
        self.emitters = list(emitters)
        self.fields = list(fields)
        self.monitors = list(monitors)
        self.boundary = boundary
        self.self_magnetic = bool(self_magnetic)
        self.magnetic_boundary = magnetic_boundary
        self.relaxation = float(relaxation)
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        self.es_rtol = float(es_rtol)
        self.tracker_options = tracker_options

    def _solve(self, rho=None, initial=None):
        return self.es.solve(boundary=self.boundary, rho=rho, initial=initial,
                             rtol=self.es_rtol)

    def run(self, progress=None) -> SpaceChargeResult:
        """Iterate to the steady state. ``progress(iteration, entry)`` if given."""
        alpha = self.relaxation
        sol = self._solve()
        rho = None
        J = None
        A = None
        B_self = None
        last_charge = None
        last_current = None
        history = []
        converged = False
        result = None
        for it in range(1, self.max_iterations + 1):
            for e in self.emitters:
                if hasattr(e, "update"):
                    e.update(sol, alpha)
            deposit = TrajectoryDeposit(self.grid)
            providers = [GridField.from_electrostatic(sol)] + self.fields
            if B_self is not None:
                providers.append(GridField(self.grid, B=B_self))
            tracker = Tracker(self.grid, providers, self.emitters,
                              self.monitors, observers=[deposit],
                              **self.tracker_options)
            result = tracker.run()
            for e in self.emitters:
                if hasattr(e, "layers"):
                    deposit.layer(*e.layers(), np.sign(e.species.charge))
            rho_new, J_new = deposit.density()

            current = result.emitted_current
            dq = _relative_change(deposit.charge, last_charge)
            di = _relative_change(current, last_current)
            last_charge, last_current = deposit.charge, current
            entry = {"iteration": it, "emitted_current": current,
                     "charge_change": dq, "current_change": di}
            history.append(entry)
            if progress is not None:
                progress(it, entry)
            if dq < self.tolerance and di < self.tolerance:
                converged = True
                break
            if it == self.max_iterations:
                # The result reports this pass, so the field stays the one it
                # was tracked through.
                break

            if rho is None:
                rho = alpha * rho_new
                J = tuple(alpha * j for j in J_new)
            else:
                rho = rho + alpha * (rho_new - rho)
                J = tuple(j + alpha * (jn - j) for j, jn in zip(J, J_new))
            sol = self._solve(rho, initial=sol.phi)
            if self.self_magnetic and any(np.any(j) for j in J):
                B_self, A = self_magnetic_field(self.grid, J,
                                                self.magnetic_boundary, A)

        return SpaceChargeResult(
            tracking=result, solution=sol,
            rho=rho if rho is not None else np.zeros_like(sol.phi),
            J=J if J is not None else tuple(np.zeros_like(sol.phi)
                                            for _ in range(3)),
            B_self=B_self, iterations=len(history), converged=converged,
            history=history)


def _relative_change(new, old) -> float:
    if old is None:
        return np.inf
    new = np.asarray(new, dtype=np.float64)
    scale = float(np.linalg.norm(new))
    if scale == 0.0:
        return 0.0 if not np.any(old) else np.inf
    return float(np.linalg.norm(new - np.asarray(old)) / scale)
