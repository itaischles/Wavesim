"""Snapshots on arbitrarily oriented planes (:mod:`wavesim_solver.plane`,
:class:`~wavesim_solver.monitors.ObliqueSnapshotMonitor`,
:class:`~wavesim_solver.monitors.ObliquePoyntingMonitor`).

Each component is interpolated from its own staggered Yee samples, so a field
that is linear in space must come back exactly on any plane. That is the main
check; the rest pins the frame convention, the lattice's extent and NaN mask,
the shared E timebase, and the agreement with an axis-aligned slice.
"""
import numpy as np
import pytest

import wavesim_solver as ws
from wavesim_solver.monitors import (
    _CENTRE_OFFSETS, ObliquePoyntingMonitor, ObliqueSnapshotMonitor,
    SnapshotMonitor, prepare_oblique, record_oblique_poynting,
    record_oblique_snapshot, record_snapshot,
)
from wavesim_solver.plane import plane_frame, plane_lattice, yee_coords

_COEF = {'Ex': (1.0, 2.0, -3.0), 'Ey': (-0.5, 1.5, 2.5), 'Ez': (3.0, -1.0, 0.5),
         'Hx': (0.7, -2.2, 1.1), 'Hy': (-1.3, 0.4, 2.0), 'Hz': (2.1, 1.7, -0.9)}


def _linear(comp, xyz):
    a, b, c = _COEF[comp]
    return 1.0 + a * xyz[..., 0] + b * xyz[..., 1] + c * xyz[..., 2]


def _fill_linear(g):
    """Set every component to a linear function of its own Yee position."""
    for comp in _COEF:
        cx, cy, cz = yee_coords(g, _CENTRE_OFFSETS[comp])
        X, Y, Z = np.meshgrid(cx, cy, cz, indexing='ij')
        getattr(g, comp)[...] = _linear(comp, np.stack([X, Y, Z], axis=-1))


def _within_samples(g, comp, pts):
    """Points inside the component's own sample span (no clamping there)."""
    ok = np.ones(pts.shape[:-1], dtype=bool)
    for a, c in enumerate(yee_coords(g, _CENTRE_OFFSETS[comp])):
        ok &= (pts[..., a] >= c[0]) & (pts[..., a] <= c[-1])
    return ok


def _graded_grid():
    x = np.cumsum(np.r_[0.0, np.linspace(1.0, 2.0, 14)]) * 1e-3
    y = np.cumsum(np.r_[0.0, np.linspace(2.0, 1.0, 12)]) * 1e-3
    z = np.cumsum(np.r_[0.0, np.full(10, 1.5)]) * 1e-3
    g = ws.create_grid_rectilinear(x, y, z)
    ws.set_vacuum(g)
    return g


# ---------------------------------------------------------------------- #
# Frame convention
# ---------------------------------------------------------------------- #

@pytest.mark.parametrize("normal, u, v", [
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
])
def test_world_axis_normal_reproduces_axis_aligned_axes(normal, u, v):
    fu, fv, fn = plane_frame(normal)
    assert np.allclose(fu, u) and np.allclose(fv, v) and np.allclose(fn, normal)


def test_frame_is_orthonormal_and_honours_up():
    n = np.array([1.0, -2.0, 0.5])
    u, v, nn = plane_frame(n, up=(0, 1, 0))
    assert np.allclose(nn, n / np.linalg.norm(n))
    for a, b in ((u, v), (u, nn), (v, nn)):
        assert abs(np.dot(a, b)) < 1e-12
    assert np.allclose([np.linalg.norm(u), np.linalg.norm(v)], 1.0)
    # v is 'up' projected into the plane, so it leans towards +y.
    assert v[1] > 0


def test_degenerate_frames_raise():
    with pytest.raises(ValueError):
        plane_frame((0, 0, 0))
    with pytest.raises(ValueError):
        plane_frame((0, 0, 1), up=(0, 0, 2))


# ---------------------------------------------------------------------- #
# Lattice extent and mask
# ---------------------------------------------------------------------- #

def test_lattice_covers_the_section_and_masks_the_rest():
    g = _graded_grid()
    centre = (0.5 * g.x[-1], 0.5 * g.y[-1], 0.5 * g.z[-1])
    lat = plane_lattice((g.x, g.y, g.z), centre, (1, 1, 1),
                        max_samples=10**6)
    lo = np.array([g.x[0], g.y[0], g.z[0]])
    hi = np.array([g.x[-1], g.y[-1], g.z[-1]])
    pts = lat.points
    assert pts.shape[:2] == lat.inside.shape
    assert np.allclose((pts - np.asarray(centre)) @ lat.n, 0.0, atol=1e-15)
    inbox = np.all((pts >= lo) & (pts <= hi), axis=-1)
    assert np.array_equal(inbox, lat.inside)
    # A tilted plane's bounding rectangle overhangs the box at the corners.
    assert lat.inside.any() and not lat.inside.all()
    # Spacing defaults to the smallest cell.
    du = np.diff(lat.u_edges)
    assert np.allclose(du, du[0]) and du[0] <= min(np.diff(g.x).min(),
                                                   np.diff(g.y).min()) + 1e-15


def test_sample_cap_coarsens_the_lattice():
    g = _graded_grid()
    lat = plane_lattice((g.x, g.y, g.z), (0.01, 0.01, 0.007), (0, 1, 1),
                        max_samples=50)
    assert lat.inside.size <= 50


def test_refined_band_does_not_inflate_a_tilted_slice():
    """The default spacing is the finest cell, but a thin refined band must not
    make a tilted slice far larger than the grid's own axis-aligned slices."""
    coarse = np.arange(0.0, 50.0001, 0.5)
    band = np.arange(25.0, 25.25001, 0.025)
    x = np.unique(np.r_[coarse, band]) * 1e-3
    lat = plane_lattice((x, x, x), (0.025, 0.025, 0.025), (1, 0, 1))
    face = (len(x) - 1) ** 2
    assert lat.inside.size <= 2 * face
    # A uniform grid keeps the full cell resolution on a diagonal cut.
    u = np.arange(0.0, 50.0001, 0.5) * 1e-3
    lat = plane_lattice((u, u, u), (0.025, 0.025, 0.025), (1, 0, 1))
    assert np.isclose(np.diff(lat.u_edges).max(), 0.5e-3, rtol=1e-6)


def test_plane_missing_the_domain_raises():
    g = _graded_grid()
    with pytest.raises(ValueError):
        plane_lattice((g.x, g.y, g.z), (0.0, 0.0, 1.0), (0, 0, 1))


# ---------------------------------------------------------------------- #
# Interpolation
# ---------------------------------------------------------------------- #

@pytest.mark.parametrize("comp", sorted(_COEF))
def test_linear_field_is_exact_on_a_tilted_plane(comp):
    g = _graded_grid()
    _fill_linear(g)
    centre = (0.45 * g.x[-1], 0.55 * g.y[-1], 0.5 * g.z[-1])
    mon = ObliqueSnapshotMonitor(comp, centre, (0.3, -0.6, 1.0),
                                 every_N_steps=1, up=(1, 1, 0))
    g.time_step = 0
    record_oblique_snapshot(mon, g)
    g.time_step = 1
    record_oblique_snapshot(mon, g)
    frame = mon.snapshots[0]
    pts = mon.lattice.points
    ok = _within_samples(g, comp, pts) & mon.lattice.inside
    assert ok.sum() > 20
    assert np.allclose(frame[ok], _linear(comp, pts)[ok], rtol=1e-12,
                       atol=1e-12)
    assert np.isnan(frame[~mon.lattice.inside]).all()
    assert not np.isnan(frame[mon.lattice.inside]).any()


def test_z_normal_plane_matches_axis_aligned_snapshot():
    """At the cell-centre height of slice k, a z-normal oblique plane samples the
    same points the collocated z-slice does (one extra row/column at the top)."""
    g = ws.create_grid(Nx=9, Ny=7, Nz=6, dx=1e-3)
    ws.set_vacuum(g)
    _fill_linear(g)
    k = 2
    ref = SnapshotMonitor('Ez', position=float(g.z[k]), every_N_steps=1,
                          normal='z')
    obl = ObliqueSnapshotMonitor('Ez', (0.004, 0.003, float(g.zc[k])),
                                 (0, 0, 1), every_N_steps=1)
    g.time_step = 0
    record_snapshot(ref, g)
    record_oblique_snapshot(obl, g)
    assert np.allclose(obl.lattice.u_edges + 0.004, g.x)
    assert np.allclose(obl.snapshots[0][:-1, :-1], ref.snapshots[0])


def test_magnitude_is_root_sum_square_of_components():
    g = _graded_grid()
    _fill_linear(g)
    args = ((0.01, 0.01, 0.007), (1, 0, 1), 1)
    mag = ObliqueSnapshotMonitor('|E|', *args)
    comps = [ObliqueSnapshotMonitor(c, *args) for c in ('Ex', 'Ey', 'Ez')]
    g.time_step = 0
    for m in [mag] + comps:
        record_oblique_snapshot(m, g)
    expect = np.sqrt(sum(m.snapshots[0] ** 2 for m in comps))
    assert np.allclose(mag.snapshots[0], expect, equal_nan=True)


# ---------------------------------------------------------------------- #
# Time base and Poynting
# ---------------------------------------------------------------------- #

def test_h_frame_lands_on_the_e_timebase():
    g = _graded_grid()
    mon = ObliqueSnapshotMonitor('Hx', (0.01, 0.01, 0.007), (1, 1, 0),
                                 every_N_steps=2)
    g.Hx[...] = 1.0
    g.time_step = 0
    record_oblique_snapshot(mon, g)
    assert mon.snapshots == []              # carried to the next step
    g.Hx[...] = 3.0
    g.time_step = 1
    record_oblique_snapshot(mon, g)
    inside = mon.lattice.inside
    assert np.allclose(mon.snapshots[0][inside], 2.0)
    assert mon.snap_times == [pytest.approx(g.dt)]


def test_poynting_is_cross_product_on_a_tilted_plane():
    g = _graded_grid()
    g.Ex[...] = 2.0
    g.Hy[...] = 3.0
    mon = ObliquePoyntingMonitor((0.01, 0.01, 0.007), (1, -1, 2),
                                 every_N_steps=1)
    g.time_step = 0
    record_oblique_poynting(mon, g)
    g.time_step = 1
    record_oblique_poynting(mon, g)
    frame = mon.snapshots[0]
    inside = mon.lattice.inside
    assert frame.shape == inside.shape + (3,)
    assert np.allclose(frame[inside], (0.0, 0.0, 6.0))
    assert np.isnan(frame[~inside]).all()


def test_simulation_dispatches_oblique_monitors():
    g = ws.create_grid(Nx=20, Ny=20, Nz=1, dx=1e-3)
    ws.set_vacuum(g)
    src = ws.PointSource('Ez', 0.01, 0.01, 0.0,
                         ws.GaussianPulse.for_fmax(30e9))
    snap = ObliqueSnapshotMonitor('Ez', (0.01, 0.01, 0.0005), (1, 1, 0),
                                  every_N_steps=5)
    poy = ObliquePoyntingMonitor((0.01, 0.01, 0.0005), (1, 1, 0),
                                 every_N_steps=5)
    prepare_oblique(snap, g)
    sim = ws.Simulation(g, sources=[src], monitors=[snap, poy])
    sim.run(30)
    assert len(snap.snapshots) == len(snap.snap_times) >= 5
    assert len(poy.snapshots) == len(poy.snap_times) >= 5
    assert np.nanmax(np.abs(np.asarray(snap.snapshots))) > 0.0
