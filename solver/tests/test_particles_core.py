"""
test_particles_core.py — the particle core (wavesim_solver.particles).

Each test is a case with a closed-form answer: the relativistic cyclotron orbit,
the E×B drift, hyperbolic motion in a uniform E, trilinear interpolation of a
linear field on a graded mesh (exact, not close), the energy an electron gains
crossing a solved parallel-plate gap, and where walls put a stopped particle.
"""

import warnings

import numpy as np
import pytest

import wavesim_solver as ws
from wavesim_solver.constants import C0, M_E, Q_E
from wavesim_solver.electrostatics import Electrostatics
from wavesim_solver import particles as wp


def _electron(pos, ekin_eV=0.0, direction=(1.0, 0.0, 0.0), weight=1.0):
    ps = wp.ParticleSet(wp.ELECTRON)
    ps.add(pos, wp.u_from_kinetic_energy(wp.ELECTRON, ekin_eV, direction),
           weight)
    return ps


# ====================================================================== #
# Push
# ====================================================================== #

def test_relativistic_cyclotron_orbit_closes_on_its_radius_and_period():
    B = 0.1
    ekin = 1e6                                   # γ ≈ 2.96
    ps = _electron([0.0, 0.0, 0.0], ekin)
    u = float(ps.ux[0])
    gamma = np.sqrt(1.0 + u * u)
    period = 2.0 * np.pi * gamma * M_E / (Q_E * B)
    radius = u * M_E * C0 / (Q_E * B)
    n = 2000
    dt = period / n
    fields = [wp.UniformField(B=(0.0, 0.0, B))]

    wp.half_step_back(ps, fields, dt)
    rec = wp.TrajectoryRecorder()
    for k in range(n):
        wp.step(ps, fields, dt, t=k * dt)
        rec.record(ps, (k + 1) * dt)

    tr = rec.result()
    # An electron in +z B turns toward +y: centre at (0, +r).
    dist = np.hypot(tr.x, tr.y - radius)
    assert dist == pytest.approx(radius, rel=1e-5)
    assert np.hypot(ps.x[0], ps.y[0]) < 1e-4 * radius
    # The rotation is exact in |u|: no energy change at any step size.
    assert ps.kinetic_energy_eV()[0] == pytest.approx(ekin, rel=1e-12)


def test_exb_drift_velocity_is_e_over_b():
    E, B = 1e4, 0.01                             # v_d = 1e6 m/s
    ps = _electron([0.0, 0.0, 0.0])
    fields = [wp.UniformField(E=(0.0, E, 0.0), B=(0.0, 0.0, B))]
    period = 2.0 * np.pi * M_E / (Q_E * B)
    n_per, turns = 400, 5
    dt = period / n_per
    wp.half_step_back(ps, fields, dt)
    for k in range(n_per * turns):
        wp.step(ps, fields, dt, t=k * dt)
    assert ps.x[0] / (turns * period) == pytest.approx(E / B, rel=1e-3)
    assert abs(ps.y[0]) < 1e-3 * abs(ps.x[0])


def test_uniform_e_gives_hyperbolic_motion():
    E = 1e6
    ps = _electron([0.0, 0.0, 0.0])
    fields = [wp.UniformField(E=(0.0, 0.0, -E))]     # pushes electrons to +z
    a = Q_E * E / (M_E * C0)                         # d(γβ)/dt
    t_end = 10.0 / a                                 # to γβ = 10 (≈ 4.6 MeV)
    n = 2000
    dt = t_end / n
    wp.half_step_back(ps, fields, dt)
    for k in range(n):
        wp.step(ps, fields, dt, t=k * dt)
    z_exact = (C0 / a) * (np.sqrt(1.0 + (a * t_end) ** 2) - 1.0)
    assert ps.z[0] == pytest.approx(z_exact, rel=1e-5)
    # u leads x by half a step: after n steps it is u(t_end − dt/2).
    assert ps.uz[0] == pytest.approx(a * (t_end - 0.5 * dt), rel=1e-12)


# ====================================================================== #
# Fields
# ====================================================================== #

def _graded_grid():
    rng = np.random.default_rng(3)
    axes = [np.concatenate([[0.0], np.cumsum(rng.uniform(0.5e-3, 1.5e-3, n))])
            for n in (7, 6, 5)]
    return ws.create_grid_rectilinear(*axes)


def _f(x, y, z):
    return 1.5 + 2e3 * x - 3e3 * y + 4e3 * z + 5e6 * x * y - 2e6 * y * z


def _stagger_fill(g, stagger):
    """Fill a component with _f at its own staggered samples (valid slots only)."""
    nodes = (g.x, g.y, g.z)
    centres = (g.xc, g.yc, g.zc)
    shape = (g.Nx, g.Ny, g.Nz)
    coords, counts = [], []
    for a in range(3):
        if stagger[a] == "n":
            coords.append(nodes[a][:shape[a]])
            counts.append(shape[a])
        else:
            coords.append(centres[a][:shape[a] - 1])
            counts.append(shape[a] - 1)
    F = np.zeros(shape)
    X, Y, Z = np.meshgrid(*coords, indexing="ij")
    F[:counts[0], :counts[1], :counts[2]] = _f(X, Y, Z)
    return F


def test_gather_is_exact_for_bilinear_fields_on_a_graded_mesh():
    g = _graded_grid()
    E = [_stagger_fill(g, s) for s in ("cnn", "ncn", "nnc")]
    B = [_stagger_fill(g, s) for s in ("ncc", "cnc", "ccn")]
    field = wp.GridField(g, E=E, B=B)

    # Inside the region every component brackets: centres 0 … N−2.
    rng = np.random.default_rng(7)
    lo = [g.xc[0], g.yc[0], g.zc[0]]
    hi = [g.xc[g.Nx - 2], g.yc[g.Ny - 2], g.zc[g.Nz - 2]]
    pts = [rng.uniform(lo[a], hi[a], 200) for a in range(3)]
    alive = np.ones(200, dtype=bool)
    Eo, Bo = wp.sample([field], *pts, alive)
    expect = _f(*pts)
    for comp in (*Eo, *Bo):
        assert comp == pytest.approx(expect, rel=1e-12, abs=1e-12)


def test_gather_skips_dead_particles_and_scales():
    g = _graded_grid()
    F = _stagger_fill(g, "cnn")
    zero = np.zeros_like(F)
    field = wp.GridField(g, E=(F, zero, zero), scale=2.0)
    x = np.array([g.xc[1], g.xc[1]])
    y = np.array([g.y[1], g.y[1]])
    z = np.array([g.z[1], g.z[1]])
    E, _ = wp.sample([field], x, y, z, np.array([True, False]))
    assert E[0, 0] == pytest.approx(2.0 * _f(x[0], y[0], z[0]), rel=1e-12)
    assert E[0, 1] == 0.0


def test_grid_field_refuses_the_wrong_shape():
    g = _graded_grid()
    with pytest.raises(ValueError, match="shape"):
        wp.GridField(g, E=[np.zeros((2, 2, 2))] * 3)


def _plates():
    """Plates normal to z: metal cells k=2 ('bot') and k=15 ('top'), 1 mm cells."""
    g = ws.set_vacuum(ws.create_grid(12, 12, 20, 1e-3))
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 2e-3, 3e-3, 1.0, pec=True, name="bot")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 15e-3, 16e-3, 1.0, pec=True, name="top")
    return g


def test_electron_crossing_a_solved_gap_gains_q_delta_phi():
    g = _plates()
    es = Electrostatics(g)
    es.set_potential("bot", 0.0)
    es.set_potential("top", 1000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = es.solve(boundary="neumann", method="direct")
    fields = [wp.GridField.from_electrostatic(sol)]
    walls = wp.Walls(g, wp.ELECTRON)

    # The gap field holds its value up to the metal: no fade from buried edges.
    zs = np.array([3.05e-3, 9e-3, 14.95e-3])
    E, _ = wp.sample(fields, np.full(3, 6e-3), np.full(3, 6e-3), zs,
                     np.ones(3, dtype=bool))
    assert E[2] == pytest.approx(np.full(3, -1000.0 / 12e-3), rel=1e-9)

    z0 = 3.5e-3
    ps = _electron([6e-3, 6e-3, z0])
    dt = 0.5e-12
    wp.half_step_back(ps, fields, dt)
    for k in range(20000):
        wp.step(ps, fields, dt, t=k * dt, walls=walls)
        if not ps.alive[0]:
            break
    assert not ps.alive[0]

    hits = walls.hits.arrays()
    assert walls.hits.name_of(int(hits["part"][0])) == "top"
    assert hits["z"][0] == pytest.approx(15e-3, rel=1e-9)
    gained = 1000.0 * (15e-3 - z0) / 12e-3
    # Leapfrog: u is half a step ahead of x, worth at most qE·v·dt/2 (~8e-4).
    assert hits["ekin_eV"][0] == pytest.approx(gained, rel=1e-3)


# ====================================================================== #
# Walls and recording
# ====================================================================== #

def test_leaving_the_box_stops_on_the_face_at_the_right_time():
    g = ws.create_grid(10, 4, 4, 1e-3)
    walls = wp.Walls(g, wp.ELECTRON)
    ps = _electron([2.2e-3, 1.5e-3, 1.5e-3], 100.0, weight=3.0)
    v = ps.velocity()[0][0]
    dt = 0.3e-3 / v
    rec = wp.TrajectoryRecorder()
    t = 0.0
    while ps.alive[0]:
        stopped = wp.step(ps, [], dt, t=t, walls=walls)
        t += dt
        rec.record(ps, t, stopped)

    hits = walls.hits.arrays()
    xmax = g.x[g.Nx - 1]                       # the last carried node
    assert hits["part"][0] == -2
    assert hits["x"][0] == pytest.approx(xmax, rel=1e-12)
    assert hits["t"][0] == pytest.approx((xmax - 2.2e-3) / v, rel=1e-9)
    assert walls.hits.total_weight_by_target() == {"xmax": 3.0}

    tr = rec.result()
    assert len(tr) == 1
    assert tr.x[-1] == pytest.approx(xmax, rel=1e-12)
    assert np.all(np.diff(tr.x) > 0)


def test_a_metal_hit_lands_on_the_staircase_surface():
    g = ws.set_vacuum(ws.create_grid(10, 4, 4, 1e-3))
    ws.set_box(g, 6e-3, 8e-3, 0, 4e-3, 0, 4e-3, 1.0, pec=True, name="block")
    walls = wp.Walls(g, wp.ELECTRON)
    ps = _electron([[1.2e-3, 1.5e-3, 1.5e-3], [1.2e-3, 2.5e-3, 1.5e-3]], 50.0)
    dt = 0.25e-3 / ps.velocity()[0][0]
    for k in range(100):
        wp.step(ps, [], dt, t=k * dt, walls=walls)
    hits = walls.hits.arrays()
    assert len(walls.hits) == 2 and not ps.alive.any()
    assert hits["x"] == pytest.approx([6e-3, 6e-3], rel=1e-9)
    assert {walls.hits.name_of(int(p)) for p in hits["part"]} == {"block"}


def test_trajectory_recorder_keeps_tracks_separate_and_spread():
    ps = _electron([[0, 0, 0], [0, 1e-3, 0], [0, 2e-3, 0]], 10.0)
    rec = wp.TrajectoryRecorder(every=2, max_tracks=2)
    for k in range(6):
        wp.drift(ps, 1e-12)
        rec.record(ps, (k + 1) * 1e-12)
    tr = rec.result()
    # An even sample of the beam, not its first ids: both edges.
    assert list(tr.ids) == [0, 2]
    assert list(np.diff(tr.offsets)) == [3, 3]
    assert np.all(tr.track(1)["y"] == 2e-3)
    assert list(tr.track(0)["t"]) == pytest.approx([1e-12, 3e-12, 5e-12])


def test_kinetic_energy_is_accurate_at_ev_on_a_mev_rest_mass():
    u = wp.u_from_kinetic_energy(wp.ELECTRON, 1e-3, (0, 0, 1))
    assert wp.kinetic_energy_from_u(wp.ELECTRON, *u[0]) == pytest.approx(
        1e-3, rel=1e-12)
