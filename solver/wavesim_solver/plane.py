"""
plane.py — Sampling lattices on arbitrarily oriented planes.

An axis-aligned slice can be read straight off the Yee grid (see
:class:`wavesim_solver.monitors.SnapshotMonitor`). A plane that is tilted with
respect to the grid crosses cells at arbitrary points, so it is sampled instead:
a uniform 2-D lattice is laid out on the plane, and every field component is
trilinearly interpolated at the lattice points **from its own staggered Yee
location**, not from a cell-centre copy. That keeps a field that is linear in
space exact, and it avoids a second averaging pass that would blur interfaces.

The plane is given by a centre point and a normal; its in-plane frame ``(u, v)``
is fixed by an optional *up* direction (see :func:`plane_frame`). The lattice
covers the bounding rectangle, in ``(u, v)``, of the plane's intersection with
the domain box (:func:`plane_lattice`); samples of that rectangle that fall
outside the box are reported in an ``inside`` mask and recorded as NaN by the
monitors.

Interpolation weights depend only on the points and the lattice, so they are
worked out once (:class:`Trilinear`) and each recording step is a gather.
"""

from dataclasses import dataclass

import numpy as np


# Relative tolerance for "is this point inside the domain box", in units of the
# smallest cell, so points on a face are not lost to rounding.
_INSIDE_TOL = 1.0e-9

# Hard cap on the number of samples on one plane. At 8 bytes a sample a frame
# is then at most 8 MB per component — the same order as an axis-aligned slice
# of a 1000 x 1000-cell face.
DEFAULT_MAX_SAMPLES = 1_000_000

# The default cap, as a multiple of the grid's largest axis-aligned slice. The
# default spacing is the grid's *smallest* cell, and on a graded grid that
# spacing across a whole plane would far outgrow any slice the grid itself has.
# This keeps a tilted slice comparable in size to an axis-aligned one, while a
# diagonal cut through a uniform grid (about 1.4x its face) still gets the
# full cell resolution.
_FACE_FACTOR = 2.0


def default_max_samples(node_coords):
    """The default sample cap for a plane through a grid with *node_coords*:
    about twice its largest axis-aligned slice, never above the hard cap."""
    n = [max(1, len(c) - 1) for c in node_coords]
    face = max(n[0] * n[1], n[1] * n[2], n[0] * n[2])
    return int(min(DEFAULT_MAX_SAMPLES, _FACE_FACTOR * face))

_AXES = ('x', 'y', 'z')


def default_up(normal):
    """The *up* direction used when none is given: world z, or world y for a
    plane closer to horizontal than to vertical (``|n_z|`` the largest)."""
    n = np.abs(np.asarray(normal, dtype=np.float64).reshape(3))
    return np.array([0.0, 1.0, 0.0]) if n[2] > max(n[0], n[1]) \
        else np.array([0.0, 0.0, 1.0])


def plane_frame(normal, up=None):
    """Return the orthonormal in-plane frame ``(u, v, n)`` of a plane.

    ``n`` is *normal* normalised. ``v`` (the plot's vertical axis) is *up*
    projected into the plane, and ``u`` (the horizontal axis) is perpendicular
    to both. With no *up*, or a zero one, :func:`default_up` is used. ``u`` is
    signed so that its largest world component is positive, so the horizontal
    axis reads left to right along a world axis wherever it can. The frame is
    therefore ``u × v = ±n``. For a plane whose normal is a world axis this
    reproduces the axis-aligned slices: normal z gives ``(u, v) = (x, y)``,
    normal y gives ``(x, z)`` and normal x gives ``(y, z)``.

    Raises ``ValueError`` for a zero normal or an *up* parallel to it.
    """
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    ln = float(np.linalg.norm(n))
    if not np.isfinite(ln) or ln == 0.0:
        raise ValueError("plane normal must be a non-zero vector, got {!r}"
                         .format(tuple(np.asarray(normal).ravel())))
    n = n / ln

    up_vec = None if up is None else np.asarray(up, dtype=np.float64).reshape(3)
    if up_vec is None or float(np.linalg.norm(up_vec)) == 0.0:
        up_vec = default_up(n)
    v = up_vec - np.dot(up_vec, n) * n
    lv = float(np.linalg.norm(v))
    if lv < 1.0e-9 * float(np.linalg.norm(up_vec)):
        raise ValueError("plane 'up' direction {!r} is parallel to the normal"
                         .format(tuple(up_vec)))
    v = v / lv
    u = np.cross(v, n)
    if u[int(np.argmax(np.abs(u)))] < 0.0:
        u = -u
    return u, v, n


def _box_section(lo, hi, center, n):
    """Vertices of the polygon where the plane (centre, n) cuts the box."""
    corners = np.array([[lo[0] if (c >> 0) & 1 == 0 else hi[0],
                         lo[1] if (c >> 1) & 1 == 0 else hi[1],
                         lo[2] if (c >> 2) & 1 == 0 else hi[2]]
                        for c in range(8)], dtype=np.float64)
    d = (corners - center) @ n
    pts = []
    for a in range(8):
        for b in range(a + 1, 8):
            if bin(a ^ b).count("1") != 1:
                continue                    # not a box edge
            da, db = d[a], d[b]
            if da == 0.0:
                pts.append(corners[a])
            if db == 0.0:
                pts.append(corners[b])
            if da * db < 0.0:
                t = da / (da - db)
                pts.append(corners[a] + t * (corners[b] - corners[a]))
    return np.asarray(pts, dtype=np.float64).reshape(-1, 3)


@dataclass
class PlaneLattice:
    """A uniform sampling lattice on a plane, in the solver frame (metres).

    ``points`` has shape ``(Nu, Nv, 3)``: the centres of the lattice cells, so
    ``u_edges``/``v_edges`` (lengths ``Nu+1``/``Nv+1``, metres along ``u``/``v``
    from ``center``) are their pcolormesh edges. ``inside`` is ``(Nu, Nv)``
    bool, True where the point lies in the domain box.
    """
    center: np.ndarray
    u: np.ndarray
    v: np.ndarray
    n: np.ndarray
    u_edges: np.ndarray
    v_edges: np.ndarray
    points: np.ndarray
    inside: np.ndarray

    @property
    def shape(self):
        return self.inside.shape


def plane_lattice(node_coords, center, normal, up=None, spacing=None,
                  max_samples=None):
    """Lay a uniform sample lattice on a plane through a rectilinear domain.

    *node_coords* is the three node-coordinate arrays of the grid (``grid.x``,
    ``grid.y``, ``grid.z``); the domain box is their span. The lattice covers
    the ``(u, v)`` bounding rectangle of the plane ∩ box polygon with square
    cells of side *spacing* (default: the smallest cell width over the axes that
    have more than one cell), coarsened if needed so it holds no more than
    *max_samples* points (default: :func:`default_max_samples`, about twice the
    grid's largest axis-aligned slice). The rectangle is divided exactly, so the
    side is rounded down to fit a whole number of cells.

    Raises ``ValueError`` if the plane misses the domain.
    """
    coords = [np.asarray(c, dtype=np.float64) for c in node_coords]
    if max_samples is None:
        max_samples = default_max_samples(coords)
    lo = np.array([c[0] for c in coords])
    hi = np.array([c[-1] for c in coords])
    center = np.asarray(center, dtype=np.float64).reshape(3)
    u, v, n = plane_frame(normal, up)

    poly = _box_section(lo, hi, center, n)
    if len(poly) < 3:
        raise ValueError(
            "the plane through {} with normal {} does not cut the domain "
            "[{} .. {}]".format(tuple(center), tuple(n), tuple(lo), tuple(hi)))
    pu = (poly - center) @ u
    pv = (poly - center) @ v
    u0, u1 = float(pu.min()), float(pu.max())
    v0, v1 = float(pv.min()), float(pv.max())

    widths = [np.diff(c) for c in coords if len(c) > 2]
    if not widths:
        widths = [np.diff(c) for c in coords]
    min_cell = float(min(w.min() for w in widths))
    ds = float(spacing) if spacing else min_cell
    if not np.isfinite(ds) or ds <= 0.0:
        raise ValueError("plane sample spacing must be positive, got {!r}"
                         .format(spacing))

    def counts(step):
        return (max(1, int(np.ceil((u1 - u0) / step - 1.0e-9))),
                max(1, int(np.ceil((v1 - v0) / step - 1.0e-9))))

    nu, nv = counts(ds)
    if nu * nv > max_samples:
        ds *= np.sqrt(nu * nv / float(max_samples))
        nu, nv = counts(ds)
        while nu * nv > max_samples:
            ds *= 1.01
            nu, nv = counts(ds)

    u_edges = np.linspace(u0, u1, nu + 1)
    v_edges = np.linspace(v0, v1, nv + 1)
    uc = 0.5 * (u_edges[:-1] + u_edges[1:])
    vc = 0.5 * (v_edges[:-1] + v_edges[1:])
    points = (center[None, None, :]
              + uc[:, None, None] * u[None, None, :]
              + vc[None, :, None] * v[None, None, :])

    tol = _INSIDE_TOL * max(min_cell, 1.0e-300) + 1.0e-12 * np.abs(hi - lo)
    inside = np.all((points >= lo - tol) & (points <= hi + tol), axis=-1)
    return PlaneLattice(center=center, u=u, v=v, n=n, u_edges=u_edges,
                        v_edges=v_edges, points=points, inside=inside)


class Trilinear:
    """Precomputed trilinear interpolation on a rectilinear lattice.

    *coords* is the three per-axis sample coordinates of the arrays to be read
    (graded spacing is fine: each axis is searched in its own coordinates).
    Points outside the lattice are clamped to its faces, and an axis with a
    single sample — a 2-D run's thin axis — contributes no interpolation, since
    the field is invariant along it. Call the instance on an array of the
    lattice's shape to get one value per point.
    """

    def __init__(self, coords, points):
        pts = np.asarray(points, dtype=np.float64)
        self._shape = pts.shape[:-1]
        pts = pts.reshape(-1, 3)
        self._lo, self._frac = [], []
        for axis in range(3):
            c = np.asarray(coords[axis], dtype=np.float64)
            p = pts[:, axis]
            if len(c) < 2:
                self._lo.append(np.zeros(len(p), dtype=np.intp))
                self._frac.append(None)
                continue
            i = np.clip(np.searchsorted(c, p, side="right") - 1, 0, len(c) - 2)
            w = np.clip((p - c[i]) / (c[i + 1] - c[i]), 0.0, 1.0)
            self._lo.append(i.astype(np.intp))
            self._frac.append(w)

    def __call__(self, arr):
        out = None
        for cx in (0, 1):
            if cx and self._frac[0] is None:
                continue
            ix = self._lo[0] + cx
            wx = 1.0 if self._frac[0] is None else (
                self._frac[0] if cx else 1.0 - self._frac[0])
            for cy in (0, 1):
                if cy and self._frac[1] is None:
                    continue
                iy = self._lo[1] + cy
                wy = 1.0 if self._frac[1] is None else (
                    self._frac[1] if cy else 1.0 - self._frac[1])
                for cz in (0, 1):
                    if cz and self._frac[2] is None:
                        continue
                    iz = self._lo[2] + cz
                    wz = 1.0 if self._frac[2] is None else (
                        self._frac[2] if cz else 1.0 - self._frac[2])
                    term = (wx * wy * wz) * arr[ix, iy, iz]
                    out = term if out is None else out + term
        return np.asarray(out, dtype=np.float64).reshape(self._shape)


def yee_coords(grid, offsets):
    """Per-axis sample coordinates of a Yee component with *offsets*.

    *offsets* is the component's half-cell offset per axis (0.0 or 0.5), as in
    :data:`wavesim_solver.monitors._CENTRE_OFFSETS`: an axis carrying 0.5 is
    sampled at the cell centres, one carrying 0.0 at the low nodes (the first
    ``N`` of the ``N+1``).
    """
    out = []
    for a, off in zip(_AXES, offsets):
        nodes = getattr(grid, a)
        n = len(nodes) - 1
        out.append(np.asarray(getattr(grid, a + 'c') if off else nodes[:n],
                              dtype=np.float64))
    return out
