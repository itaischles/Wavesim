"""
species.py — particle species and the particle store.

A :class:`ParticleSet` holds every particle of one species as one flat array
per quantity (position, momentum, weight, alive flag, id) rather than one object
per particle, so the Numba kernels in this package loop over plain arrays.

Momentum is carried as ``u = γβ`` (dimensionless), the variable the relativistic
Boris push advances: ``γ = sqrt(1 + |u|²)`` and the velocity is ``c·u/γ``. It is
the same variable at every energy, so a 10 eV electron and a 10 MeV one go
through the same code without a switch.

``weight`` means what the caller using the set needs it to mean: the current in
amperes a trajectory carries in steady-state tracking, the number of real
particles a macro-particle stands for in PIC. Nothing in this module reads it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wavesim_solver.constants import AMU, C0, M_E, M_P, Q_E

__all__ = [
    "Species", "ELECTRON", "PROTON", "ion", "ParticleSet",
    "u_from_kinetic_energy", "kinetic_energy_from_u",
]


@dataclass(frozen=True)
class Species:
    """A particle kind: ``charge`` in coulombs (signed), ``mass`` in kilograms."""
    name: str
    charge: float
    mass: float

    @property
    def rest_energy_eV(self) -> float:
        """``m c² / e`` — the rest energy in electronvolts."""
        return self.mass * C0 ** 2 / Q_E

    @property
    def q_over_m(self) -> float:
        return self.charge / self.mass


ELECTRON = Species("electron", -Q_E, M_E)
PROTON = Species("proton", Q_E, M_P)


def ion(name: str, charge_state: int, mass_amu: float) -> Species:
    """An ion of ``charge_state`` elementary charges and ``mass_amu`` mass units.

    The electrons' mass is not subtracted; pass the ion mass, not the atomic
    mass, when that matters.
    """
    return Species(name, charge_state * Q_E, mass_amu * AMU)


def u_from_kinetic_energy(species: Species, ekin_eV, direction=(0.0, 0.0, 1.0)):
    """``u = γβ`` vectors for kinetic energies in eV along unit ``direction``.

    ``ekin_eV`` may be a scalar or an array of ``n``; ``direction`` a 3-vector
    or an ``(n, 3)`` array. Directions are normalised here. Returns ``(n, 3)``.
    """
    ekin = np.atleast_1d(np.asarray(ekin_eV, dtype=np.float64))
    if np.any(ekin < 0.0):
        raise ValueError("kinetic energy must be >= 0")
    d = np.atleast_2d(np.asarray(direction, dtype=np.float64))
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    if np.any(norm == 0.0):
        raise ValueError("direction must be non-zero")
    d = d / norm
    # u² = γ² − 1 = k(k + 2) with k = Ekin/mc²; the factored form keeps its
    # digits at eV energies, where γ² − 1 would cancel.
    k = ekin / species.rest_energy_eV
    u = np.sqrt(k * (k + 2.0))
    return u[:, None] * d


def kinetic_energy_from_u(species: Species, ux, uy, uz):
    """Kinetic energy in eV from ``u = γβ`` components.

    Written as ``|u|²/(γ+1)`` rather than ``γ−1``, which cancels catastrophically
    at the low energies (eV on a 511 keV rest energy) that guns emit at.
    """
    u2 = ux * ux + uy * uy + uz * uz
    return species.rest_energy_eV * u2 / (np.sqrt(1.0 + u2) + 1.0)


class ParticleSet:
    """Particles of one species, stored one array per quantity.

    Attributes ``x, y, z`` (m), ``ux, uy, uz`` (γβ), ``weight``, ``alive``
    (bool) and ``id`` (int64, unique within the set, never reused) all have the
    length :attr:`n`. Dead particles stay in the arrays until :meth:`compact`.
    """

    _ARRAYS = ("x", "y", "z", "ux", "uy", "uz", "weight", "alive", "id")

    def __init__(self, species: Species):
        self.species = species
        for name in self._ARRAYS[:7]:
            setattr(self, name, np.zeros(0))
        self.alive = np.zeros(0, dtype=np.bool_)
        self.id = np.zeros(0, dtype=np.int64)
        self._next_id = 0

    @property
    def n(self) -> int:
        return self.x.size

    @property
    def n_alive(self) -> int:
        return int(np.count_nonzero(self.alive))

    def add(self, positions, u, weight=1.0) -> np.ndarray:
        """Append particles; returns their ids.

        ``positions`` and ``u`` are ``(n, 3)``; a single 3-vector of either is
        broadcast over the other. ``weight`` is a scalar or length ``n``.
        """
        pos = np.atleast_2d(np.asarray(positions, dtype=np.float64))
        mom = np.atleast_2d(np.asarray(u, dtype=np.float64))
        if pos.shape[1] != 3 or mom.shape[1] != 3:
            raise ValueError("positions and u must be (n, 3)")
        n = max(pos.shape[0], mom.shape[0])
        try:
            pos = np.broadcast_to(pos, (n, 3))
            mom = np.broadcast_to(mom, (n, 3))
        except ValueError:
            raise ValueError("positions and u have different counts") from None
        w = np.broadcast_to(np.asarray(weight, dtype=np.float64), (n,))
        ids = np.arange(self._next_id, self._next_id + n, dtype=np.int64)
        self._next_id += n
        new = (pos[:, 0], pos[:, 1], pos[:, 2], mom[:, 0], mom[:, 1], mom[:, 2],
               w, np.ones(n, dtype=np.bool_), ids)
        for name, values in zip(self._ARRAYS, new):
            setattr(self, name, np.concatenate([getattr(self, name), values]))
        return ids

    def compact(self) -> None:
        """Drop dead particles from the arrays. Ids are kept."""
        keep = self.alive.copy()
        for name in self._ARRAYS:
            setattr(self, name, getattr(self, name)[keep])

    def gamma(self) -> np.ndarray:
        return np.sqrt(1.0 + self.ux ** 2 + self.uy ** 2 + self.uz ** 2)

    def velocity(self):
        """``(vx, vy, vz)`` in m/s."""
        g = self.gamma()
        return C0 * self.ux / g, C0 * self.uy / g, C0 * self.uz / g

    def kinetic_energy_eV(self) -> np.ndarray:
        return kinetic_energy_from_u(self.species, self.ux, self.uy, self.uz)
