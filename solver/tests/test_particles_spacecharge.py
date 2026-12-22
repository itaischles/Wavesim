"""
test_particles_spacecharge.py — self-consistent beams (wavesim_solver.particles.spacecharge).

Closed-form checks: a planar space-charge-limited diode draws the Child–Langmuir
current; inside a uniform round beam the electric and magnetic self-fields are
the Gauss and Ampère values, and their ratio is exactly the β² by which the
magnetic force cancels the electric one; a cold thermionic cathode emits the
Richardson–Dushman current (with Schottky lowering) and a hot one is capped at
Child–Langmuir; field emission matches the Fowler–Nordheim law at the field the
cathode actually sees.
"""

import warnings

import numpy as np
import pytest

import wavesim_solver as ws
from wavesim_solver.constants import C0, EPS0, MU0
from wavesim_solver.electrostatics import Electrostatics
from wavesim_solver import particles as wp

GAP = 12e-3
AREA = 9e-6


def _diode(volts=1000.0, dz=0.5e-3):
    """Cathode (0 V, top at z = 1 mm) and anode (``volts``, bottom at 13 mm).

    The transverse box is 3 mm × 3 mm of node box with Neumann walls, so the
    diode is one-dimensional.
    """
    nz = int(round((GAP + 2e-3) / dz))
    axis = np.arange(5) * 1e-3
    g = ws.set_vacuum(ws.create_grid_rectilinear(axis, axis, np.arange(nz + 1) * dz))
    ws.set_box(g, 0, 4e-3, 0, 4e-3, 0, 1e-3, 1.0, pec=True, name="cathode")
    ws.set_box(g, 0, 4e-3, 0, 4e-3, 1e-3 + GAP, 2e-3 + GAP, 1.0, pec=True,
               name="anode")
    es = Electrostatics(g).set_potential("cathode", 0.0).set_potential("anode", volts)
    return g, es


def _cathode_face(subdivisions=6):
    v = np.array([[0, 0, 1e-3], [3e-3, 0, 1e-3], [3e-3, 3e-3, 1e-3], [0, 3e-3, 1e-3]])
    return wp.SurfaceEmitter(v, [[0, 1, 2], [0, 2, 3]], 0.0, current=1.0,
                             subdivisions=subdivisions)


def _run(es, emitter, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wp.SpaceChargeTracker(es, wp.ELECTRON, [emitter],
                                     boundary="neumann", **kw).run()


def test_planar_space_charge_limited_diode_draws_child_langmuir():
    _, es = _diode()
    r = _run(es, wp.SpaceChargeLimited(_cathode_face()), self_magnetic=False)
    assert r.converged
    # -1.0 % on this 0.5 mm mesh, converging with refinement (-1.5 / -1.0 /
    # -0.65 % at 1 / 0.5 / 0.25 mm): the emission layer's charge is
    # interpolated onto a mesh coarser than its x^(-2/3) profile.
    expect = wp.child_langmuir(wp.ELECTRON, 1000.0, GAP) * AREA
    assert r.tracking.emitted_current == pytest.approx(expect, rel=2e-2)
    # Everything emitted is collected: nothing is reflected or lost.
    assert r.tracking.current_by_target() == {
        "anode": pytest.approx(r.tracking.emitted_current, rel=1e-12)}


def test_cold_thermionic_cathode_emits_richardson_with_schottky_lowering():
    _, es = _diode()
    T, W = 1500.0, 4.5
    r = _run(es, wp.Thermionic(_cathode_face(2), T, W))
    expect = wp.richardson_dushman(T, W, field=1000.0 / GAP) * AREA
    assert expect < 1e-3 * wp.child_langmuir(wp.ELECTRON, 1000.0, GAP) * AREA
    assert r.tracking.emitted_current == pytest.approx(expect, rel=1e-3)
    without = wp.richardson_dushman(T, W) * AREA
    assert r.tracking.emitted_current > 1.05 * without


def test_hot_thermionic_cathode_is_capped_at_child_langmuir():
    _, es = _diode()
    r = _run(es, wp.Thermionic(_cathode_face(), 2500.0, 2.0),
             self_magnetic=False)
    expect = wp.child_langmuir(wp.ELECTRON, 1000.0, GAP) * AREA
    assert r.tracking.emitted_current == pytest.approx(expect, rel=1e-2)


def test_field_emission_follows_fowler_nordheim_at_the_surface_field():
    _, es = _diode(volts=1000.0)
    beta, W = 1.8e4, 4.5               # 83 kV/m enhanced to 1.5 GV/m
    r = _run(es, wp.FowlerNordheim(_cathode_face(2), W, beta=beta))
    expect = wp.fowler_nordheim(1000.0 / GAP, W, beta) * AREA
    # Far below Child–Langmuir, so space charge does not screen the cathode.
    assert 0.0 < expect < 1e-3 * wp.child_langmuir(wp.ELECTRON, 1000.0, GAP) * AREA
    assert r.tracking.emitted_current == pytest.approx(expect, rel=1e-3)
    # The image-charge correction raises the current.
    assert wp.fowler_nordheim(1e9, W) > wp.fowler_nordheim(1e9, W,
                                                           image_charge=False)


def test_field_dependent_emitters_need_a_field_first():
    em = wp.SpaceChargeLimited(_cathode_face(1))
    with pytest.raises(RuntimeError, match="update"):
        em.beamlets()


def test_round_beam_self_fields_are_gauss_and_ampere():
    """A 1 A, 100 keV beam of radius 2 mm, straight along z in a grounded box."""
    n, h, nz, hz = 24, 0.5e-3, 40, 1e-3
    g = ws.set_vacuum(ws.create_grid_rectilinear(
        np.arange(n + 1) * h, np.arange(n + 1) * h, np.arange(nz + 1) * hz))
    c, a, current, ekin = 11.5 * h, 2e-3, 1.0, 1e5
    dep = wp.TrajectoryDeposit(g, wp.ELECTRON)
    wp.Tracker(g, wp.ELECTRON, [],
               [wp.DiscEmitter((c, c, 0.0), (0, 0, 1), a, ekin, current,
                               n_rings=12)], observers=[dep]).run()
    rho, J = dep.density()
    beta = np.sqrt(1.0 - (1.0 + ekin / wp.ELECTRON.rest_energy_eV) ** -2)
    v = beta * C0
    # The charge held in the box is I times the transit time.
    assert dep.charge.sum() == pytest.approx(-current * (nz - 1) * hz / v,
                                             rel=1e-9)

    sol = Electrostatics(g).solve(boundary="ground", rho=rho)
    B, _ = wp.self_magnetic_field(g, J)
    th = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    for r in (1e-3, 1.5e-3):
        pts = np.stack([c + r * np.cos(th), c + r * np.sin(th),
                        np.full(16, 20e-3)])
        E, Bs = wp.sample([wp.GridField.from_electrostatic(sol),
                           wp.GridField(g, B=B)], *pts, np.ones(16, bool))
        e_r = np.mean(E[0] * np.cos(th) + E[1] * np.sin(th))
        b_t = np.mean(-Bs[0] * np.sin(th) + Bs[1] * np.cos(th))
        # Electrons: inward E, and B circling against +z.
        e_gauss = -current / (np.pi * a ** 2 * v) * r / (2 * EPS0)
        b_ampere = -MU0 * current * r / (2 * np.pi * a ** 2)
        assert e_r == pytest.approx(e_gauss, rel=2e-2)
        assert b_t == pytest.approx(b_ampere, rel=2e-2)
        # Same operator for φ and A: the force ratio vB/E is β² to the digit.
        assert v * b_t / e_r == pytest.approx(beta ** 2, rel=1e-4)


def test_self_magnetic_field_needs_a_dirichlet_face():
    g = ws.create_grid(4, 4, 4, 1e-3)
    zero = tuple(np.zeros((4, 4, 4)) for _ in range(3))
    with pytest.raises(ValueError, match="Dirichlet"):
        wp.self_magnetic_field(g, zero, boundary="neumann")
