"""
emission.py — where tracked particles start.

An emitter turns a geometry and a fixed current into **beamlets**: start points,
directions, kinetic energies and the current each one carries. The layouts are
deterministic (rings of equal area, cones of equal solid angle), never random,
so two runs of the same model give the same trajectories.

Geometries:

* :class:`PointEmitter` — one point, a direction, optionally a cone.
* :class:`DiscEmitter` — a flat disc of uniform current density.
* :class:`SurfaceEmitter` — a triangle mesh (a CAD face, tessellated), each
  triangle split into ``n²`` sub-triangles that emit from their centroids along
  the triangle normal.
* :class:`SampledEmitter` — start points given with their normals and the
  area each owns (a CAD face sampled by the workbench).

Every emitter emits one ``species`` (default: electrons); a run may mix
emitters of different species.

Each takes ``half_angle`` (radians) and ``n_cone`` to spread every start point
over a cone of directions with equal solid angle per direction; ``n_cone = 0``
(the default) emits along the axis only.

Every emitter here emits a fixed current. Currents set by the field at the
surface (space-charge-limited, thermionic, Fowler–Nordheim) are in
:mod:`wavesim_solver.particles.spacecharge`, built on these geometries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wavesim_solver.particles.species import ELECTRON, u_from_kinetic_energy

__all__ = ["Beamlets", "PointEmitter", "DiscEmitter", "SurfaceEmitter",
           "SampledEmitter", "cone_directions", "orthonormal_frame"]


@dataclass
class Beamlets:
    """Start states: ``positions``, unit ``directions`` (both ``(n, 3)``),
    kinetic ``energy_eV`` and ``current`` (A), both ``(n,)``. ``normals`` is the
    surface normal at each start point (equal to the axis for point emitters).
    """
    positions: np.ndarray
    directions: np.ndarray
    energy_eV: np.ndarray
    current: np.ndarray
    normals: np.ndarray

    def __len__(self):
        return self.current.size

    def u(self, species) -> np.ndarray:
        return u_from_kinetic_energy(species, self.energy_eV, self.directions)

    @staticmethod
    def concatenate(parts):
        parts = list(parts)
        if not parts:
            z3 = np.zeros((0, 3))
            return Beamlets(z3, z3, np.zeros(0), np.zeros(0), z3)
        return Beamlets(*(np.concatenate([getattr(p, f) for p in parts])
                          for f in ("positions", "directions", "energy_eV",
                                    "current", "normals")))


def orthonormal_frame(axis):
    """Two unit vectors completing ``axis`` (normalised) to a right-handed frame."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(a, helper)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


def _ring_counts(n_rings: int, per_ring: int):
    """Points per ring: 1 at the centre, then ``per_ring·k`` on ring ``k``."""
    return np.array([1] + [per_ring * k for k in range(1, n_rings)], dtype=int)


def cone_directions(axis, half_angle: float, n_cone: int, per_ring: int = 6):
    """Unit directions filling a cone, one per equal share of its solid angle.

    ``n_cone`` rings: the axis itself, then rings of ``per_ring·k`` directions.
    Ring boundaries are placed so each direction owns the same solid angle, and
    each direction sits at its ring's solid-angle midpoint.
    """
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    if n_cone <= 0 or half_angle <= 0.0:
        return a[None, :]
    counts = _ring_counts(n_cone, per_ring)
    total = counts.sum()
    one_minus_cos = (1.0 - np.cos(half_angle)) * np.cumsum(counts) / total
    lower = np.concatenate([[0.0], one_minus_cos[:-1]])
    e1, e2 = orthonormal_frame(a)
    out = [a]
    for k in range(1, n_cone):
        theta = np.arccos(1.0 - 0.5 * (lower[k] + one_minus_cos[k]))
        phi = 2.0 * np.pi * (np.arange(counts[k]) + 0.5 * (k % 2)) / counts[k]
        out.append(np.cos(theta) * a
                   + np.sin(theta) * (np.cos(phi)[:, None] * e1
                                      + np.sin(phi)[:, None] * e2))
    return np.vstack([np.atleast_2d(d) for d in out])


def _spread(points, normals, current, energy_eV, half_angle, n_cone):
    """Every start point emits over the same cone around its own normal.

    ``energy_eV`` is one start energy for all points, or one per point.
    """
    energies = np.broadcast_to(np.asarray(energy_eV, dtype=np.float64),
                               (len(current),))
    pos, dirs, cur, nrm, ene = [], [], [], [], []
    for p, nvec, i, e in zip(points, normals, current, energies):
        d = cone_directions(nvec, half_angle, n_cone)
        pos.append(np.broadcast_to(p, d.shape))
        dirs.append(d)
        nrm.append(np.broadcast_to(nvec, d.shape))
        cur.append(np.full(d.shape[0], i / d.shape[0]))
        ene.append(np.full(d.shape[0], e))
    if not cur:
        z3 = np.zeros((0, 3))
        return Beamlets(z3, z3, np.zeros(0), np.zeros(0), z3)
    return Beamlets(np.vstack(pos), np.vstack(dirs), np.concatenate(ene),
                    np.concatenate(cur), np.vstack(nrm))


class PointEmitter:
    """``current`` (A) from one point along ``direction`` at ``energy_eV``."""

    def __init__(self, position, direction, energy_eV: float, current: float,
                 half_angle: float = 0.0, n_cone: int = 0, *,
                 species=ELECTRON):
        self.species = species
        self.position = np.asarray(position, dtype=np.float64).reshape(3)
        d = np.asarray(direction, dtype=np.float64).reshape(3)
        self.direction = d / np.linalg.norm(d)
        self.energy_eV = float(energy_eV)
        self.current = float(current)
        self.half_angle = float(half_angle)
        self.n_cone = int(n_cone)

    def beamlets(self) -> Beamlets:
        return _spread(self.position[None, :], self.direction[None, :],
                       [self.current], self.energy_eV, self.half_angle,
                       self.n_cone)


class DiscEmitter:
    """A disc of uniform current density, emitting along its ``normal``.

    ``n_rings`` rings of start points (the centre, then ``6k`` points on ring
    ``k``), each owning an equal share of the area and so of the current.
    """

    def __init__(self, centre, normal, radius: float, energy_eV: float,
                 current: float, n_rings: int = 4, half_angle: float = 0.0,
                 n_cone: int = 0, *, species=ELECTRON):
        self.species = species
        self.centre = np.asarray(centre, dtype=np.float64).reshape(3)
        nvec = np.asarray(normal, dtype=np.float64).reshape(3)
        self.normal = nvec / np.linalg.norm(nvec)
        self.radius = float(radius)
        self.energy_eV = float(energy_eV)
        self.current = float(current)
        self.n_rings = max(int(n_rings), 1)
        self.half_angle = float(half_angle)
        self.n_cone = int(n_cone)

    def points(self) -> np.ndarray:
        """Start points: area-midpoints of equal-area rings."""
        counts = _ring_counts(self.n_rings, 6)
        frac = np.cumsum(counts) / counts.sum()        # (r_outer / R)²
        lower = np.concatenate([[0.0], frac[:-1]])
        e1, e2 = orthonormal_frame(self.normal)
        pts = [self.centre[None, :]]
        for k in range(1, self.n_rings):
            r = self.radius * np.sqrt(0.5 * (lower[k] + frac[k]))
            phi = 2.0 * np.pi * (np.arange(counts[k]) + 0.5 * (k % 2)) / counts[k]
            pts.append(self.centre + r * (np.cos(phi)[:, None] * e1
                                          + np.sin(phi)[:, None] * e2))
        return np.vstack(pts)

    def elements(self):
        """``(points, normals, areas)``: the start points, each owning an equal area."""
        pts = self.points()
        n = pts.shape[0]
        return (pts, np.broadcast_to(self.normal, pts.shape).copy(),
                np.full(n, np.pi * self.radius ** 2 / n))

    def beamlets(self) -> Beamlets:
        pts = self.points()
        n = pts.shape[0]
        return _spread(pts, np.broadcast_to(self.normal, pts.shape),
                       np.full(n, self.current / n), self.energy_eV,
                       self.half_angle, self.n_cone)


class SurfaceEmitter:
    """A triangle mesh emitting along its normals.

    Parameters
    ----------
    vertices : (m, 3) array
        Vertex coordinates in metres.
    triangles : (k, 3) int array
        Vertex indices. The emitting side is the right-hand normal of
        ``(v0, v1, v2)``, flipped by ``flip=True``.
    energy_eV : float
        Kinetic energy at the start.
    current, current_density : float
        Give exactly one: the total current (A, shared by area) or a uniform
        density (A/m²).
    subdivisions : int
        Each triangle is split into ``subdivisions²`` similar sub-triangles,
        which emit from their centroids.
    """

    def __init__(self, vertices, triangles, energy_eV: float,
                 current: float = None, current_density: float = None,
                 subdivisions: int = 1, flip: bool = False,
                 half_angle: float = 0.0, n_cone: int = 0, *,
                 species=ELECTRON):
        if (current is None) == (current_density is None):
            raise ValueError("give exactly one of current and current_density")
        self.species = species
        self.vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        self.energy_eV = float(energy_eV)
        self.current = current
        self.current_density = current_density
        self.subdivisions = max(int(subdivisions), 1)
        self.flip = bool(flip)
        self.half_angle = float(half_angle)
        self.n_cone = int(n_cone)

    def elements(self):
        """``(centroids, normals, areas)`` of every sub-triangle."""
        n = self.subdivisions
        v = self.vertices[self.triangles]                # (k, 3, 3)
        a, b, c = v[:, 0], v[:, 1], v[:, 2]
        cross = np.cross(b - a, c - a)
        area2 = np.linalg.norm(cross, axis=1)
        if np.any(area2 == 0.0):
            raise ValueError("degenerate triangle in the emitter mesh")
        normals = cross / area2[:, None] * (-1.0 if self.flip else 1.0)
        # Barycentric centroids of the n² sub-triangles (n(n+1)/2 upright,
        # n(n−1)/2 inverted), all of area A/n².
        bary = []
        for i in range(n):
            for j in range(n - i):
                bary.append(((i + 1 / 3) / n, (j + 1 / 3) / n))
                if i + j < n - 1:
                    bary.append(((i + 2 / 3) / n, (j + 2 / 3) / n))
        bary = np.array(bary)                            # (n², 2) weights on b, c
        s, t = bary[:, 0], bary[:, 1]
        cents = (a[:, None, :] * (1.0 - s - t)[None, :, None]
                 + b[:, None, :] * s[None, :, None]
                 + c[:, None, :] * t[None, :, None]).reshape(-1, 3)
        nrm = np.repeat(normals, bary.shape[0], axis=0)
        areas = np.repeat(0.5 * area2 / n ** 2, bary.shape[0])
        return cents, nrm, areas

    @property
    def area(self) -> float:
        return float(self.elements()[2].sum())

    def beamlets(self) -> Beamlets:
        cents, nrm, areas = self.elements()
        if self.current_density is not None:
            cur = self.current_density * areas
        else:
            cur = self.current * areas / areas.sum()
        return _spread(cents, nrm, cur, self.energy_eV, self.half_angle,
                       self.n_cone)


class SampledEmitter:
    """Start points given directly: ``points`` and unit ``normals`` ``(n, 3)``
    and the area (m²) each owns, ``(n,)``.

    Give exactly one of the total ``current`` (A, shared by area) and a
    uniform ``current_density`` (A/m²).
    """

    def __init__(self, points, normals, areas, energy_eV: float,
                 current: float = None, current_density: float = None,
                 half_angle: float = 0.0, n_cone: int = 0, *,
                 species=ELECTRON):
        if (current is None) == (current_density is None):
            raise ValueError("give exactly one of current and current_density")
        self.species = species
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        nrm = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        self.normals = nrm / np.linalg.norm(nrm, axis=1)[:, None]
        self.areas = np.asarray(areas, dtype=np.float64).reshape(-1)
        if not (self.points.shape[0] == self.normals.shape[0]
                == self.areas.size):
            raise ValueError("points, normals and areas differ in length")
        self.energy_eV = float(energy_eV)
        self.current = current
        self.current_density = current_density
        self.half_angle = float(half_angle)
        self.n_cone = int(n_cone)

    def elements(self):
        """``(points, normals, areas)``."""
        return self.points, self.normals, self.areas

    @property
    def area(self) -> float:
        return float(self.areas.sum())

    def beamlets(self) -> Beamlets:
        if self.current_density is not None:
            cur = self.current_density * self.areas
        else:
            cur = self.current * self.areas / self.areas.sum()
        return _spread(self.points, self.normals, cur, self.energy_eV,
                       self.half_angle, self.n_cone)
