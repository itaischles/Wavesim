"""
test_particles_tracking.py — steady-state tracking (wavesim_solver.particles.tracking).

Cases with closed-form answers: a solved diode collects exactly the emitted
current at exactly ``I·V`` of power, and a monitor plane half way sees half the
energy; the adiabatic mirror point of a magnetic bottle is ``L·cot θ`` and a
particle inside the loss cone escapes; plus the bookkeeping that has to be exact
(emitter geometry, start points walked out of metal, field maps round-tripped,
unfinished trajectories accounted for).
"""

import warnings

import numpy as np
import pytest

import wavesim_solver as ws
from wavesim_solver.electrostatics import Electrostatics
from wavesim_solver import particles as wp


@pytest.fixture(scope="module")
def diode():
    """Plates normal to z, 'bot' (0 V, metal 2–3 mm) and 'top' (1 kV, 15–16 mm)."""
    g = ws.set_vacuum(ws.create_grid(12, 12, 20, 1e-3))
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 2e-3, 3e-3, 1.0, pec=True, name="bot")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 15e-3, 16e-3, 1.0, pec=True, name="top")
    es = Electrostatics(g)
    es.set_potential("bot", 0.0)
    es.set_potential("top", 1000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = es.solve(boundary="neumann", method="direct")
    return g, sol


def test_diode_collects_the_emitted_current_at_i_times_v(diode):
    g, sol = diode
    em = wp.DiscEmitter((6e-3, 6e-3, 3e-3), (0, 0, 1), 2e-3, 0.0, 1e-3,
                        n_rings=3)
    mid = wp.PlaneMonitor("mid", (0, 0, 9e-3), (0, 0, 1))
    r = wp.Tracker(g, [wp.GridField.from_electrostatic(sol)],
                   [em], [mid]).run()

    assert r.n_trajectories == 1 + 6 + 12
    assert r.n_unfinished == 0
    assert r.emitted_current == pytest.approx(1e-3, rel=1e-12)
    assert r.current_by_target() == {"top": pytest.approx(1e-3, rel=1e-12)}
    assert r.power_by_target()["top"] == pytest.approx(1.0, rel=1e-4)

    a = mid.arrays()
    assert mid.net_weight() == pytest.approx(1e-3, rel=1e-12)
    assert a["ekin_eV"] == pytest.approx(np.full(19, 500.0), rel=1e-3)

    tr = r.trajectories
    ends = tr.offsets[1:] - 1
    assert tr.z[ends] == pytest.approx(np.full(19, 15e-3), rel=1e-9)


def test_electrons_and_protons_in_one_run_go_their_own_ways(diode):
    # Electrons leave the 0 V plate for the 1 kV one; protons the other way.
    g, sol = diode
    electrons = wp.DiscEmitter((6e-3, 6e-3, 3e-3), (0, 0, 1), 2e-3, 0.0,
                               1e-3, n_rings=2)
    protons = wp.DiscEmitter((6e-3, 6e-3, 15e-3), (0, 0, -1), 2e-3, 0.0,
                             2e-3, n_rings=2, species=wp.PROTON)
    mid = wp.PlaneMonitor("mid", (0, 0, 9e-3), (0, 0, 1), both_ways=True)
    r = wp.Tracker(g, [wp.GridField.from_electrostatic(sol)],
                   [electrons, protons], [mid], max_tracks=10).run()

    assert r.n_trajectories == 14 and r.n_unfinished == 0
    assert len(set(r.trajectories.ids)) == len(r.trajectories) == 10
    assert r.current_by_target() == {"top": pytest.approx(1e-3),
                                     "bot": pytest.approx(2e-3)}
    assert r.power_by_target()["top"] == pytest.approx(1.0, rel=1e-4)
    # The protons start on the plate's face and are walked out of its metal
    # by a twentieth of a cell, ~4 V below 1 kV.
    assert r.power_by_target()["bot"] == pytest.approx(2.0, rel=1e-2)
    a = mid.arrays()
    assert mid.net_weight() == pytest.approx(1e-3 - 2e-3)
    assert a["ekin_eV"] == pytest.approx(np.full(14, 500.0), rel=1e-2)


def test_start_points_inside_metal_are_walked_out_along_the_normal(diode):
    g, sol = diode
    em = wp.DiscEmitter((6e-3, 6e-3, 2.5e-3), (0, 0, 1), 1e-3, 0.0, 1e-3,
                        n_rings=2)
    r = wp.Tracker(g, [wp.GridField.from_electrostatic(sol)],
                   [em]).run()
    assert r.n_moved_out == 7 and r.n_blocked == 0
    starts = r.trajectories.z[r.trajectories.offsets[:-1]]
    assert np.all((starts >= 3e-3) & (starts < 3.1e-3))
    assert r.current_by_target() == {"top": pytest.approx(1e-3)}


B0, L, ZC, OFF = 0.1, 0.05, 0.1, 10e-3


def _bottle(x, y, z, t):
    """B = B0(1 + s²/L²) on axis, divergence-free to first order in r."""
    s = z - ZC
    return (-B0 * (x - OFF) * s / L ** 2, -B0 * (y - OFF) * s / L ** 2,
            B0 * (1.0 + s ** 2 / L ** 2))


def _bottle_run(pitch_deg, max_steps):
    th = np.radians(pitch_deg)
    em = wp.PointEmitter((OFF, OFF, ZC), (np.sin(th), 0.0, np.cos(th)), 1e3, 1.0)
    box = ws.create_grid(4, 4, 40, 5e-3)
    return wp.Tracker(box, [wp.AnalyticField(B=_bottle)], [em],
                      max_steps=max_steps).run()


def test_magnetic_bottle_reflects_at_the_adiabatic_mirror_point():
    r = _bottle_run(60.0, 3000)
    z_mirror = L / np.tan(np.radians(60.0))
    assert r.trajectories.z.max() - ZC == pytest.approx(z_mirror, rel=2e-3)
    # Trapped: it never ends, and is reported rather than silently dropped.
    assert r.n_unfinished == 1 and r.unfinished_current == 1.0
    assert len(r.hits) == 0


def test_magnetic_bottle_loses_a_particle_inside_the_loss_cone():
    # Mirror ratio 5 at the box end: sin²(20°) = 0.12 < 1/5, so it escapes.
    r = _bottle_run(20.0, 3000)
    assert r.current_by_target() == {"zmax": 1.0}


def test_a_particle_with_nothing_to_move_it_is_unfinished():
    em = wp.PointEmitter((1e-3, 1e-3, 1e-3), (0, 0, 1), 0.0, 2.0)
    r = wp.Tracker(ws.create_grid(4, 4, 4, 1e-3), [], [em]).run()
    assert r.n_unfinished == 1 and r.unfinished_current == 2.0


def test_field_map_round_trip_tracks_the_same(diode, tmp_path):
    g, sol = diode
    path = tmp_path / "es_map.npz"
    wp.save_field_map(path, g, E=sol.E)
    fmap = wp.load_field_map(path)
    assert fmap.B is None
    assert fmap.geometry.pec_names == g.pec_names

    em = wp.DiscEmitter((6e-3, 6e-3, 3e-3), (0, 0, 1), 2e-3, 0.0, 1e-3)
    direct = wp.Tracker(g, [wp.GridField.from_electrostatic(sol)],
                        [em]).run()
    loaded = wp.Tracker(fmap.geometry, [fmap.provider()],
                        [em]).run()
    # The loaded geometry recomputes cell centres from the node coordinates,
    # which can differ from the grid's own in the last bit.
    for key in ("x", "y", "z", "ekin_eV", "t"):
        assert loaded.hits.arrays()[key] == pytest.approx(
            direct.hits.arrays()[key], rel=1e-12)
    assert loaded.current_by_target() == direct.current_by_target()


def test_field_map_needs_a_field(diode, tmp_path):
    with pytest.raises(ValueError, match="E, B or both"):
        wp.save_field_map(tmp_path / "x.npz", diode[0])


def test_surface_emitter_shares_current_by_area():
    # A 2 mm × 1 mm rectangle in z = 0, as two triangles, normal +z.
    v = np.array([[0, 0, 0], [2e-3, 0, 0], [2e-3, 1e-3, 0], [0, 1e-3, 0]])
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    em = wp.SurfaceEmitter(v, tri, 5.0, current_density=1e4, subdivisions=3)
    b = em.beamlets()
    assert len(b) == 2 * 9
    assert em.area == pytest.approx(2e-6, rel=1e-12)
    assert b.current.sum() == pytest.approx(1e4 * 2e-6, rel=1e-12)
    assert np.allclose(b.directions, [0, 0, 1])
    assert np.all((b.positions[:, 0] > 0) & (b.positions[:, 0] < 2e-3))
    # The sub-triangle centroids average to each triangle's centroid.
    per_tri = b.positions.reshape(2, 9, 3).mean(axis=1)
    assert per_tri == pytest.approx(v[tri].mean(axis=1), abs=1e-15)
    flipped = wp.SurfaceEmitter(v, tri, 5.0, current=1.0, flip=True).beamlets()
    assert np.allclose(flipped.directions, [0, 0, -1])
    assert flipped.current.sum() == pytest.approx(1.0)


def test_cone_directions_share_the_solid_angle_equally():
    half = np.radians(30.0)
    d = wp.cone_directions((0, 0, 1), half, 4)
    assert d.shape == (1 + 6 + 12 + 18, 3)
    assert np.linalg.norm(d, axis=1) == pytest.approx(np.ones(37))
    assert np.all(d[:, 2] >= np.cos(half))
    # Equal solid angle per direction: cosθ is uniform on [cos θmax, 1], so its
    # mean is the midpoint.
    assert d[:, 2].mean() == pytest.approx(0.5 * (1 + np.cos(half)), rel=1e-3)
    assert np.abs(d[:, :2].mean(axis=0)).max() < 1e-12
