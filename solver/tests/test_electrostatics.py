"""
test_electrostatics.py — the 3D Poisson solve (wavesim_solver.electrostatics).

The tests are ordered by how much they would tell us if they broke. First the
cases with a closed-form answer the discretisation should reproduce *exactly* —
a parallel plate is a linear ramp and a two-layer plate is a known kink, both
representable on the mesh, so anything but round-off agreement is a real defect
rather than discretisation error. Then the invariants, which need no analytic
solution and catch the subtler class of bug: a uniform permittivity must scale
out of the answer completely, and a symmetry plane must reproduce the mirrored
full solve. Only then the guard rails.

Capacitance, energy and the E/D fields arrive in the next commit; everything
here is about phi.
"""

import warnings

import numpy as np
import pytest

import wavesim_solver as ws
from wavesim_solver.constants import EPS0
from wavesim_solver.electrostatics import (Electrostatics, capacitance_matrix,
                                    _resolve_boundary)


DS = 1e-3


def _grid(Nx=12, Ny=12, Nz=20, ds=DS):
    return ws.set_vacuum(ws.create_grid(Nx, Ny, Nz, ds, ds, ds))


def _plates(g, eps_r=1.0):
    """Two full-width plates normal to z: metal in cells k=2 and k=15.

    Node sets are therefore 2..3 and 15..16, leaving nodes 3..15 — twelve
    intervals — spanning the gap.
    """
    if eps_r != 1.0:
        ws.set_dielectric(g, eps_r)
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 2e-3, 3e-3, 1.0, pec=True, name="bot")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 15e-3, 16e-3, 1.0, pec=True, name="top")
    return g


def _solve(g, potentials, boundary='neumann', method='direct', **kw):
    """Solve, defaulting to the *exact* linear solver.

    The assertions below are about the discretisation, not about the linear
    algebra, so they run on the factorisation — it has no tolerance, which lets
    them demand round-off agreement and mean it. Every test problem here is a
    few thousand unknowns, where that costs milliseconds. The production default
    (conjugate gradients) is covered by the two tests that compare the solvers
    against each other.
    """
    es = Electrostatics(g)
    for name, volts in potentials.items():
        es.set_potential(name, volts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return es.solve(boundary=boundary, method=method, **kw)


# ====================================================================== #
# Exactly representable solutions
# ====================================================================== #

def test_parallel_plate_potential_is_an_exact_linear_ramp():
    """φ is linear in the gap, so the FV stencil should be exact, not close."""
    g = _plates(_grid())
    phi = _solve(g, {"bot": 0.0, "top": 1.0}).phi

    expected = np.clip((np.arange(20) - 3) / 12.0, 0.0, 1.0)
    assert phi[6, 6, :] == pytest.approx(expected, abs=1e-12)


def test_parallel_plate_is_uniform_across_the_transverse_plane():
    """Nothing varies in x or y, so nothing in the answer may either."""
    g = _plates(_grid())
    phi = _solve(g, {"bot": 0.0, "top": 1.0}).phi
    for k in range(20):
        assert np.ptp(phi[:, :, k]) == pytest.approx(0.0, abs=1e-12)


def test_two_layer_dielectric_reproduces_the_series_capacitor():
    """D is continuous across the interface, so φ kinks by a known amount.

    This is the test that pins :func:`_face_eps` down: the interface sits
    exactly on a face, and averaging the permittivity across it instead of using
    the stored edge value would smear the kink and miss φ at the interface.
    """
    eps1, eps2 = 2.0, 8.0
    g = _grid()
    # Layer 1 on cells 3..8 -> nodes 3..9; layer 2 on cells 9..14 -> nodes 9..15.
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 3e-3, 9e-3, eps1)
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 9e-3, 15e-3, eps2)
    _plates(g)

    phi = _solve(g, {"bot": 0.0, "top": 1.0}).phi

    d1 = d2 = 6 * DS
    E1 = 1.0 / (d1 + eps1 * d2 / eps2)
    assert phi[6, 6, 9] == pytest.approx(E1 * d1, rel=1e-12)
    # Linear within each layer, with the two slopes in the ratio eps2:eps1.
    lo = np.diff(phi[6, 6, 3:10])
    hi = np.diff(phi[6, 6, 9:16])
    assert lo == pytest.approx(np.full(6, E1 * DS), rel=1e-12)
    assert hi == pytest.approx(np.full(6, E1 * DS * eps1 / eps2), rel=1e-12)


def test_conductors_come_out_exactly_equipotential():
    g = _grid()
    ws.set_box(g, 3e-3, 9e-3, 3e-3, 9e-3, 8e-3, 12e-3, 1.0, pec=True, name="blob")
    sol = _solve(g, {"blob": 7.0}, boundary='ground')
    assert np.all(sol.phi[sol.node_pec] == 7.0)


# ====================================================================== #
# Invariants — no analytic solution needed
# ====================================================================== #

def test_uniform_permittivity_scales_out_of_the_potential():
    """A constant ε multiplies the whole operator, so φ cannot depend on it.

    The 3D form of the homogeneous-fill probe that has caught two solver bugs
    already. Zero tolerance is the point: any dependence at all is a bug.
    """
    def phi_for(eps_r):
        g = _grid()
        if eps_r != 1.0:
            ws.set_dielectric(g, eps_r)
        ws.set_box(g, 3e-3, 9e-3, 3e-3, 9e-3, 8e-3, 12e-3, 1.0,
                   pec=True, name="c")
        return _solve(g, {"c": 3.0}, boundary='ground').phi

    assert phi_for(9.0) == pytest.approx(phi_for(1.0), abs=1e-12)


def test_permittivity_left_inside_the_metal_does_not_leak_out():
    """The one-sided ε rule, stated as an invariant rather than a formula.

    ε inside a conductor is not a material property — it is whatever the
    voxeliser left there. A filled model whose metal cells were stamped back to
    ε=1 must give the same φ as one where they were not, because no field lives
    in there to care.
    """
    def phi_for(stamp_metal):
        g = _grid()
        ws.set_dielectric(g, 6.0)
        ws.set_box(g, 3e-3, 9e-3, 3e-3, 9e-3, 8e-3, 12e-3, 1.0,
                   pec=True, name="c")
        if stamp_metal:
            for arr in (g.eps_x, g.eps_y, g.eps_z):
                arr[g.pec_mask] = 1.0
        return _solve(g, {"c": 3.0}, boundary='ground').phi

    assert phi_for(True) == pytest.approx(phi_for(False), abs=1e-12)


def test_a_neumann_face_reproduces_the_mirrored_full_solve():
    """A symmetry plane is a Neumann wall — so half the problem must agree.

    Independent of any closed form: it only asserts that the discrete operator
    respects the symmetry of the geometry it was built from.
    """
    # Symmetry is about *nodes*, not cells: 17 cells carry nodes 0..16, whose
    # mid-plane is node 8, and the conductor spans cells 6..9 = nodes 6..10,
    # centred on it. Both walls are then eight node-steps from the centre.
    full = _grid(Nx=17, Ny=8, Nz=8)
    ws.set_box(full, 6e-3, 10e-3, 2e-3, 6e-3, 2e-3, 6e-3, 1.0,
               pec=True, name="c")
    phi_full = _solve(full, {"c": 1.0},
                      boundary={'xmin': 'ground', 'xmax': 'ground',
                                '*': 'neumann'}).phi
    assert phi_full == pytest.approx(phi_full[::-1], abs=1e-12)

    # The half domain stops on the mid-plane: 9 cells carry nodes 0..8, and half
    # the conductor is cells 6..7 = nodes 6..8.
    half = _grid(Nx=9, Ny=8, Nz=8)
    ws.set_box(half, 6e-3, 8e-3, 2e-3, 6e-3, 2e-3, 6e-3, 1.0,
               pec=True, name="c")
    phi_half = _solve(half, {"c": 1.0},
                      boundary={'xmin': 'ground', '*': 'neumann'}).phi

    assert phi_half == pytest.approx(phi_full[:9], abs=1e-10)


def test_swapping_the_two_electrode_potentials_flips_the_field():
    """Linearity: φ(V1, V2) is affine, so 1−φ solves the swapped problem."""
    g = _plates(_grid())
    a = _solve(g, {"bot": 0.0, "top": 1.0}).phi
    b = _solve(g, {"bot": 1.0, "top": 0.0}).phi
    assert a + b == pytest.approx(np.ones_like(a), abs=1e-12)


# ====================================================================== #
# The two linear solvers must agree
# ====================================================================== #

def test_cg_matches_the_direct_factorisation():
    """Same operator, two solvers — the choice must not be visible in φ."""
    g = _grid()
    ws.set_box(g, 3e-3, 9e-3, 3e-3, 9e-3, 8e-3, 12e-3, 1.0, pec=True, name="c")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 18e-3, 19e-3, 1.0, pec=True, name="lid")

    direct = _solve(g, {"c": 1.0, "lid": 0.0}, method='direct')
    iterative = _solve(g, {"c": 1.0, "lid": 0.0}, method='cg', rtol=1e-12)

    assert direct.method == 'direct' and iterative.method == 'cg'
    assert iterative.iterations > 0
    assert iterative.phi == pytest.approx(direct.phi, abs=1e-9)


def test_auto_means_cg_at_every_size():
    """Measured: CG beats the factorisation 10x-400x in 3D, with no crossover.

    Size-dependent selection was rejected as well as unnecessary — it would mean
    refining a mesh silently changes the solver, and with it the last digits.
    """
    small = _plates(_grid())
    assert _solve(small, {"bot": 0.0, "top": 1.0}, method='auto').method == 'cg'

    tiny = _grid(6, 6, 6)
    ws.set_box(tiny, 2e-3, 4e-3, 2e-3, 4e-3, 2e-3, 4e-3, 1.0, pec=True, name="c")
    assert _solve(tiny, {"c": 1.0}, boundary='ground', method='auto').method == 'cg'


# ====================================================================== #
# Boundary conditions
# ====================================================================== #

def test_dirichlet_faces_hold_their_potential():
    g = _grid(8, 8, 8)
    ws.set_box(g, 3e-3, 5e-3, 3e-3, 5e-3, 3e-3, 5e-3, 1.0, pec=True, name="c")
    sol = _solve(g, {"c": 0.0}, boundary={'zmin': 2.0, '*': 'neumann'})
    assert np.all(sol.phi[:, :, 0] == 2.0)


def test_a_neumann_box_with_one_conductor_is_constant_everywhere():
    """No flux out, one potential in: there is nothing to make a gradient."""
    g = _grid(8, 8, 8)
    ws.set_box(g, 3e-3, 5e-3, 3e-3, 5e-3, 3e-3, 5e-3, 1.0, pec=True, name="c")
    sol = _solve(g, {"c": 2.5}, boundary='neumann')
    assert sol.phi == pytest.approx(np.full(sol.phi.shape, 2.5), abs=1e-12)


@pytest.mark.parametrize("spec,expect", [
    ('neumann', {f: 'neumann' for f in
                 ('xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax')}),
    ('ground', {f: 0.0 for f in
                ('xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax')}),
])
def test_scalar_boundary_specs_apply_to_all_six_faces(spec, expect):
    assert _resolve_boundary(spec) == expect


def test_star_supplies_the_default_face():
    bc = _resolve_boundary({'zmin': 'ground', 'zmax': 5.0, '*': 'neumann'})
    assert bc['zmin'] == 0.0 and bc['zmax'] == 5.0
    assert bc['xmin'] == bc['ymax'] == 'neumann'


def test_unspecified_faces_default_to_neumann():
    assert _resolve_boundary({'zmin': 'ground'})['xmax'] == 'neumann'


@pytest.mark.parametrize("bad,match", [
    ({'zup': 'ground'}, "unknown boundary face"),
    ({'zmin': 'dirichlet'}, "expected 'neumann'"),
    ({'zmin': None}, "expected 'neumann'"),
])
def test_bad_boundary_specs_are_refused(bad, match):
    with pytest.raises(ValueError, match=match):
        _resolve_boundary(bad)


def test_boundary_must_be_a_recognised_type():
    with pytest.raises(TypeError, match="boundary must be"):
        _resolve_boundary(['ground'])


# ====================================================================== #
# Guard rails
# ====================================================================== #

def test_an_all_neumann_box_with_no_conductor_is_refused_as_singular():
    """φ is determined only up to a constant — better to say so than to guess."""
    g = _grid(8, 8, 8)
    with pytest.raises(ValueError, match="singular"):
        _solve(g, {}, boundary='neumann')


def test_shorted_parts_at_different_potentials_have_no_solution():
    g = _grid()
    ws.set_box(g, 2e-3, 6e-3, 2e-3, 6e-3, 2e-3, 6e-3, 1.0, pec=True, name="a")
    ws.set_box(g, 6e-3, 10e-3, 2e-3, 6e-3, 2e-3, 6e-3, 1.0, pec=True, name="b")
    with pytest.raises(ValueError, match="same conductor"):
        _solve(g, {"a": 1.0, "b": 0.0})


def test_shorted_parts_at_the_same_potential_are_fine():
    """Naming each sub-piece of one electrode is legitimate, not an error."""
    g = _grid()
    ws.set_box(g, 2e-3, 6e-3, 2e-3, 6e-3, 2e-3, 6e-3, 1.0, pec=True, name="a")
    ws.set_box(g, 6e-3, 10e-3, 2e-3, 6e-3, 2e-3, 6e-3, 1.0, pec=True, name="b")
    sol = _solve(g, {"a": 1.0, "b": 1.0}, boundary='ground')
    assert np.all(sol.phi[sol.node_pec] == 1.0)


def test_a_conductor_shorted_to_a_dirichlet_face_is_refused():
    g = _grid()
    ws.set_box(g, 0, 4e-3, 2e-3, 6e-3, 2e-3, 6e-3, 1.0, pec=True, name="a")
    with pytest.raises(ValueError, match="short"):
        _solve(g, {"a": 5.0}, boundary={'xmin': 'ground', '*': 'neumann'})


def test_a_conductor_on_a_face_at_its_own_potential_is_fine():
    g = _grid()
    ws.set_box(g, 0, 4e-3, 2e-3, 6e-3, 2e-3, 6e-3, 1.0, pec=True, name="a")
    sol = _solve(g, {"a": 0.0}, boundary={'xmin': 'ground', '*': 'neumann'})
    assert np.all(sol.phi == 0.0)


def test_unassigned_conductors_are_grounded_with_a_warning():
    g = _grid()
    ws.set_box(g, 3e-3, 6e-3, 3e-3, 6e-3, 3e-3, 6e-3, 1.0, pec=True, name="live")
    ws.set_box(g, 8e-3, 11e-3, 3e-3, 6e-3, 3e-3, 6e-3, 1.0, pec=True)  # unnamed

    es = Electrostatics(g).set_potential("live", 1.0)
    with pytest.warns(UserWarning, match="grounded at 0 V"):
        sol = es.solve(boundary='ground')
    assert sol.grounded_bodies == 1


def test_unnamed_metal_fused_to_a_part_takes_the_part_potential():
    """It is the same conductor, so grounding it would invent a short."""
    g = _grid()
    ws.set_box(g, 3e-3, 6e-3, 3e-3, 6e-3, 3e-3, 6e-3, 1.0, pec=True, name="live")
    ws.set_box(g, 6e-3, 9e-3, 3e-3, 6e-3, 3e-3, 6e-3, 1.0, pec=True)  # fused

    es = Electrostatics(g).set_potential("live", 4.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")     # no "grounded" warning may fire
        sol = es.solve(boundary='ground')
    assert sol.grounded_bodies == 0
    assert np.all(sol.phi[sol.node_pec] == 4.0)


def test_setting_a_potential_on_an_unknown_part_fails_immediately():
    g = _plates(_grid())
    with pytest.raises(KeyError, match="bot"):
        Electrostatics(g).set_potential("bott", 1.0)


def test_uniform_space_charge_between_grounded_plates_is_an_exact_parabola():
    """φ = ρ/(2ε₀)·s·(d − s) in the gap; the stencil is exact on a quadratic."""
    g = _plates(_grid())
    rho = 1e-6
    density = np.zeros((12, 12, 20))
    density[:, :, 3:16] = rho                  # the gap, plate nodes included
    phi = _solve(g, {"bot": 0.0, "top": 0.0}, rho=density).phi
    s = np.clip((np.arange(20) - 3) * DS, 0.0, 12 * DS)
    expected = rho / (2 * EPS0) * s * (12 * DS - s)
    assert phi[6, 6, :] == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_space_charge_is_the_charge_free_nodes_report():
    g = _plates(_grid())
    rho = np.zeros((12, 12, 20))
    rho[6, 6, 9] = 2e-3
    sol = _solve(g, {"bot": 0.0, "top": 0.0}, rho=rho)
    vol = ws.electrostatics.node_dual_volume(g)
    assert sol.node_charge[6, 6, 9] == pytest.approx(2e-3 * vol[6, 6, 9],
                                                     rel=1e-8)
    # All of it is imaged on the two grounded plates.
    assert sol.charge("bot") + sol.charge("top") == pytest.approx(
        -2e-3 * vol[6, 6, 9], rel=1e-8)


def test_a_warm_start_reaches_the_same_answer():
    g = _plates(_grid())
    es = Electrostatics(g).set_potential("bot", 0.0).set_potential("top", 1.0)
    rho = np.full((12, 12, 20), 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cold = es.solve(boundary="neumann", method="cg", rho=rho)
        again = es.solve(boundary="neumann", method="cg", rho=rho,
                         initial=cold.phi)
        warm = es.solve(boundary="neumann", method="cg", rho=1.01 * rho,
                        initial=cold.phi)
        ref = es.solve(boundary="neumann", method="direct", rho=1.01 * rho)
    # Started on the answer, CG has nothing to do; the guess is mapped right.
    assert again.iterations == 0
    assert warm.phi == pytest.approx(ref.phi, abs=1e-8)


def test_space_charge_of_the_wrong_shape_is_refused():
    g = _plates(_grid())
    es = Electrostatics(g).set_potential("bot", 0.0).set_potential("top", 1.0)
    with pytest.raises(ValueError, match="rho has shape"):
        es.solve(rho=np.zeros((12, 12, 19)))


def test_unknown_method_is_refused():
    g = _plates(_grid())
    with pytest.raises(ValueError, match="method must be"):
        _solve(g, {"bot": 0.0, "top": 1.0}, method='multigrid')


# ====================================================================== #
# Housekeeping
# ====================================================================== #

def test_the_solve_does_not_touch_the_fdtd_state():
    """A boundary-value problem has no business perturbing a time-domain run."""
    g = _plates(_grid())
    g.Ez[:] = 1.234
    before = {name: getattr(g, name).copy() for name in
              ('Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz')}
    dt, step = g.dt, g.time_step

    _solve(g, {"bot": 0.0, "top": 1.0})

    for name, arr in before.items():
        assert np.array_equal(getattr(g, name), arr)
    assert g.dt == dt and g.time_step == step


def test_potential_at_reads_the_nearest_node():
    g = _plates(_grid())
    sol = _solve(g, {"bot": 0.0, "top": 1.0})
    assert sol.potential_at(6e-3, 6e-3, 9e-3) == pytest.approx(0.5, abs=1e-12)


# ====================================================================== #
# Derived fields
# ====================================================================== #

def test_E_and_D_match_the_analytic_parallel_plate():
    """E = V/d and D = ε₀E, on the edges where the FDTD keeps them."""
    g = _plates(_grid())
    sol = _solve(g, {"bot": 0.0, "top": 1.0})
    d = 12 * DS                                      # nodes 3..15

    Ez = sol.E[2]
    assert Ez[6, 6, 8] == pytest.approx(-1.0 / d, rel=1e-12)
    assert sol.D[2][6, 6, 8] == pytest.approx(-EPS0 / d, rel=1e-12)
    # Nothing transverse, and nothing outside the gap. The tolerance is looser
    # than φ's because differencing by a 1 mm cell amplifies round-off by 1e3.
    assert np.abs(sol.E[0]).max() < 1e-9
    assert Ez[6, 6, 17] == pytest.approx(0.0, abs=1e-9)


def test_E_vanishes_inside_a_conductor_without_being_masked():
    """Every edge in there joins two nodes the solve holds at one potential."""
    g = _grid()
    ws.set_box(g, 3e-3, 9e-3, 3e-3, 9e-3, 8e-3, 12e-3, 1.0, pec=True, name="c")
    sol = _solve(g, {"c": 5.0}, boundary='ground')

    inside = np.zeros_like(g.pec_mask)
    inside[4:8, 4:8, 9:11] = True                    # strictly interior edges
    for E in sol.E:
        assert np.all(E[inside] == 0.0)


def test_D_uses_the_face_permittivity_not_the_raw_array():
    """A face on the conductor surface must not report the metal's stored ε.

    ε inside a conductor is whatever the voxeliser left there. If D read the raw
    array, stamping the metal cells back to 1 would change the surface flux —
    and so the conductor's charge — without changing the physics.
    """
    def charge_with(stamp):
        g = _grid()
        ws.set_dielectric(g, 5.0)
        ws.set_box(g, 3e-3, 9e-3, 3e-3, 9e-3, 8e-3, 12e-3, 1.0,
                   pec=True, name="c")
        if stamp:
            for arr in (g.eps_x, g.eps_y, g.eps_z):
                arr[g.pec_mask] = 1.0
        return _solve(g, {"c": 1.0}, boundary='ground').charge("c")

    assert charge_with(True) == pytest.approx(charge_with(False), rel=1e-12)


def test_E_magnitude_is_node_centred_and_non_negative():
    g = _plates(_grid())
    mag = _solve(g, {"bot": 0.0, "top": 1.0}).E_magnitude()
    assert mag.shape == (12, 12, 20)
    assert np.all(mag >= 0.0)
    assert mag[6, 6, 8] == pytest.approx(1.0 / (12 * DS), rel=1e-12)


# ====================================================================== #
# Charge and energy
# ====================================================================== #

def test_charge_on_a_parallel_plate_is_the_analytic_value():
    g = _plates(_grid())
    sol = _solve(g, {"bot": 0.0, "top": 1.0})
    # Node box is 11 cells across; the gap spans 12.
    C = EPS0 * (11 * DS) ** 2 / (12 * DS)
    assert sol.charge("top") == pytest.approx(C, rel=1e-12)
    assert sol.charge("bot") == pytest.approx(-C, rel=1e-12)


def test_an_enclosed_system_is_charge_neutral():
    """Every field line that leaves one conductor lands on another."""
    g = _plates(_grid())
    sol = _solve(g, {"bot": 0.0, "top": 1.0})
    assert sol.node_charge.sum() == pytest.approx(0.0, abs=1e-25)


def test_free_space_carries_no_charge():
    """Charge lands only where φ was pinned — that is the equation solved."""
    g = _grid()
    ws.set_box(g, 3e-3, 9e-3, 3e-3, 9e-3, 8e-3, 12e-3, 1.0, pec=True, name="c")
    sol = _solve(g, {"c": 1.0}, boundary='ground')

    free = np.ones_like(sol.node_charge, dtype=bool)
    free[sol.body_labels > 0] = False
    free[[0, -1], :, :] = free[:, [0, -1], :] = free[:, :, [0, -1]] = False
    assert np.abs(sol.node_charge[free]).max() < 1e-25


def test_energy_equals_half_sum_qv():
    """W = ½ΣQV, the identity that ties the energy to the charges."""
    g = _plates(_grid())
    sol = _solve(g, {"bot": 0.0, "top": 1.0})
    assert sol.energy == pytest.approx(
        0.5 * float((sol.node_charge * sol.phi).sum()), rel=1e-12)


def test_capacitance_from_energy_matches_capacitance_from_charge():
    """2W/V² and Q/V are different routes to the same number."""
    g = _plates(_grid())
    sol = _solve(g, {"bot": 0.0, "top": 1.0})
    assert 2 * sol.energy == pytest.approx(sol.charge("top"), rel=1e-12)


def test_energy_scales_with_the_square_of_the_drive():
    g = _plates(_grid())
    one = _solve(g, {"bot": 0.0, "top": 1.0}).energy
    three = _solve(g, {"bot": 0.0, "top": 3.0}).energy
    assert three == pytest.approx(9.0 * one, rel=1e-12)


def test_charge_on_an_unknown_conductor_is_refused():
    g = _plates(_grid())
    sol = _solve(g, {"bot": 0.0, "top": 1.0})
    with pytest.raises(KeyError, match="no conductor named"):
        sol.charge("side")


# ====================================================================== #
# Capacitance matrix
# ====================================================================== #

def _three_conductor_grid():
    g = _grid(20, 12, 12)
    ws.set_box(g, 2e-3, 6e-3, 4e-3, 8e-3, 4e-3, 8e-3, 1.0, pec=True, name="a")
    ws.set_box(g, 13e-3, 17e-3, 4e-3, 8e-3, 4e-3, 8e-3, 1.0, pec=True, name="b")
    return g


def test_maxwell_matrix_is_symmetric_with_the_expected_signs():
    """Reciprocity is a property of the operator, not of the geometry."""
    cm = capacitance_matrix(_three_conductor_grid(), boundary='ground',
                            method='direct')
    C = cm.maxwell
    assert C == pytest.approx(C.T, rel=1e-9)
    assert np.all(np.diag(C) > 0)
    assert C[0, 1] < 0 and C[1, 0] < 0


def test_mutual_capacitance_is_positive_and_row_sums_give_ground():
    cm = capacitance_matrix(_three_conductor_grid(), boundary='ground',
                            method='direct')
    mutual = cm.mutual()
    assert cm.between("a", "b") > 0
    assert mutual[0, 0] == pytest.approx(cm.to_ground("a"), rel=1e-12)
    assert cm.to_ground("a") > 0


def test_capacitance_matrix_reproduces_the_parallel_plate():
    g = _plates(_grid())
    cm = capacitance_matrix(g, boundary='neumann', method='direct')
    C = EPS0 * (11 * DS) ** 2 / (12 * DS)
    assert cm.between("top", "bot") == pytest.approx(C, rel=1e-12)


def test_capacitance_scales_exactly_with_a_uniform_permittivity():
    """C(ε_r) = ε_r·C(1) to round-off — no geometry knowledge required."""
    def cap(eps_r):
        g = _grid()
        if eps_r != 1.0:
            ws.set_dielectric(g, eps_r)
        _plates(g)
        return capacitance_matrix(g, boundary='neumann',
                                  method='direct').between("top", "bot")

    assert cap(7.0) == pytest.approx(7.0 * cap(1.0), rel=1e-12)


def test_a_conductor_shorted_to_a_driven_boundary_is_refused():
    """Driving the shield of an earthed box is a short, and says so."""
    g = _grid()
    ws.set_box(g, 0, 4e-3, 2e-3, 6e-3, 2e-3, 6e-3, 1.0, pec=True, name="wall")
    with pytest.raises(ValueError, match="short"):
        capacitance_matrix(g, ["wall"], boundary='ground', method='direct')


def test_capacitance_needs_somewhere_for_the_field_to_terminate():
    """One isolated conductor in a Neumann box has no capacitance at all."""
    g = _grid(8, 8, 8)
    ws.set_box(g, 3e-3, 5e-3, 3e-3, 5e-3, 3e-3, 5e-3, 1.0, pec=True, name="c")
    with pytest.raises(ValueError, match="every extracted capacitance is zero"):
        capacitance_matrix(g, ["c"], boundary='neumann', method='direct')


def test_a_rank_deficient_matrix_is_returned_not_refused():
    """No path to ground makes the rows sum to zero — which is correct, not broken.

    A shielded pair is the ordinary case: there is genuinely no capacitance to
    ground to report, and the mutual capacitance between them is still exact.
    """
    g = _plates(_grid())
    cm = capacitance_matrix(g, boundary='neumann', method='direct')
    assert cm.maxwell.sum(axis=1) == pytest.approx(np.zeros(2), abs=1e-25)
    assert cm.between("top", "bot") > 0


def test_parts_that_are_one_conductor_cannot_be_driven_apart():
    g = _grid()
    ws.set_box(g, 2e-3, 6e-3, 2e-3, 6e-3, 2e-3, 6e-3, 1.0, pec=True, name="a")
    ws.set_box(g, 6e-3, 10e-3, 2e-3, 6e-3, 2e-3, 6e-3, 1.0, pec=True, name="b")
    with pytest.raises(ValueError, match="same conductor"):
        capacitance_matrix(g, boundary='ground', method='direct')


# ====================================================================== #
# Against the analytic coax, and against the 2D mode solver
# ====================================================================== #

def _coax_capacitance(N, a=3e-3, b=10e-3, eps_r=2.3, Nz=4):
    ds = 24e-3 / N
    g = ws.set_vacuum(ws.create_grid(N, N, Nz, ds, ds, ds))
    c = N * ds / 2
    ws.set_coax(g, c, c, a, b, eps_r_fill=eps_r,
                name_inner="core", name_outer="shield")
    sol = _solve(g, {"core": 1.0, "shield": 0.0}, boundary='neumann',
                 method='cg')
    return g, sol.charge("core") / ((Nz - 1) * ds)


def _coax_analytic(a=3e-3, b=10e-3, eps_r=2.3):
    return 2 * np.pi * EPS0 * eps_r / np.log(b / a)


def test_coax_capacitance_approaches_the_analytic_value():
    _, C = _coax_capacitance(96)              # 12 cells per inner radius
    assert C == pytest.approx(_coax_analytic(), rel=0.05)


def test_coax_capacitance_converges_under_refinement():
    """The staircased circle is the error source, so it must shrink with h."""
    exact = _coax_analytic()
    errs = [abs(_coax_capacitance(N)[1] / exact - 1) for N in (24, 48, 96)]
    assert errs[0] > errs[1] > errs[2]
    assert errs[-1] < 0.03


def test_both_solvers_agree_on_the_coax_to_round_off():
    """The 2D mode solver and this 3D solve return the *same* C', to round-off.

    They share no code beyond the node mask: this module assembles a 3D Poisson
    operator and reads C from ``∮ε∇φ·dA`` on the conductor, the mode solver
    assembles a 2D one and reads C from its own quadratic form. Agreement to
    ~1e-15 on a staircased circle is therefore a real cross-check of both, and
    it only holds because both take their conductor nodes from the FDTD's own
    zeroed-edge masks (:func:`~wavesim_solver.parts.pec_node_mask`).

    It used to *bracket* the analytic value instead — the mode solver read low
    (−5.3% at N=48) and this read high (+6.5%) — because the mode solver sliced
    ``pec_mask`` as if it were a node mask and so modelled every conductor a
    cell short on its high side. That is the bug in
    the staircase node-mask note, commit ``7c8f238``, and this test is how it was
    found. The remaining +6.5% is shared staircase error, which
    :func:`test_coax_capacitance_converges_under_refinement` pins.
    """
    N = 48
    g, C_3d = _coax_capacitance(N)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C_2d = ws.solve_tem_modes(g, normal='z',
                                  position=24e-3 / N)[0].capacitance
    assert C_2d == pytest.approx(C_3d, rel=1e-12)
    assert abs(C_3d / _coax_analytic() - 1) < 0.10


# ====================================================================== #
# Derived quantities under the iterative solver
# ====================================================================== #

def test_cg_reproduces_the_direct_charge_and_energy():
    g = _plates(_grid())
    direct = _solve(g, {"bot": 0.0, "top": 1.0}, method='direct')
    iterative = _solve(g, {"bot": 0.0, "top": 1.0}, method='cg', rtol=1e-12)
    assert iterative.charge("top") == pytest.approx(direct.charge("top"),
                                                    rel=1e-8)
    assert iterative.energy == pytest.approx(direct.energy, rel=1e-8)


# ====================================================================== #
# Floating conductors
#
# A floating body is one unknown potential plus one Gauss's law constraint, so
# the tests come in matching pairs: the potential it settles at, against a
# closed-form divider, and the charge it holds, against the number that was
# asked for. Both are exactly representable here — three parallel plates make a
# capacitive divider whose answer the mesh can hit to round-off — which is what
# lets these demand round-off rather than a tolerance.
# ====================================================================== #

def _three_plates(g):
    """Driven plates at cells 2 and 15 with a third, floatable, at cell 8.

    Node sets 2..3, 8..9 and 15..16, so the two gaps span five and six
    intervals — deliberately unequal, so a divider that ignored the geometry and
    simply averaged the two drives would still be wrong.
    """
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 2e-3, 3e-3, 1.0, pec=True, name="bot")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 8e-3, 9e-3, 1.0, pec=True, name="mid")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 15e-3, 16e-3, 1.0, pec=True, name="top")
    return g


def _float_solve(g, potentials, floating, boundary='neumann', method='direct',
                 **kw):
    es = Electrostatics(g)
    for name, volts in potentials.items():
        es.set_potential(name, volts)
    for name, charge in floating.items():
        es.set_floating(name, charge)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return es.solve(boundary=boundary, method=method, **kw)


def test_a_floating_plate_sits_at_the_capacitive_divider():
    """Two series gaps of 5 and 6 cells put the middle plate at 5/11 of the drive.

    The plates are full width, so the two capacitors share an area that cancels
    and the divider is purely the gap ratio. Exactly representable, hence exact.
    """
    sol = _float_solve(_three_plates(_grid()), {"bot": 0.0, "top": 10.0},
                       {"mid": 0.0})
    assert sol.potential_of("mid") == pytest.approx(10.0 * 5 / 11, rel=1e-12)


def test_a_floating_conductor_holds_the_charge_it_was_given():
    """The constraint row *is* the flux out of the body, so this is an identity.

    It is still worth asserting: it is the one place the sign, the eps0 scaling
    and the reduction's row ordering all have to agree, and getting any of them
    wrong leaves a solution that looks perfectly plausible.
    """
    g = _three_plates(_grid())
    for q in (0.0, 1e-12, -3e-13):
        sol = _float_solve(g, {"bot": 0.0, "top": 0.0}, {"mid": q})
        assert sol.charge("mid") == pytest.approx(q, abs=1e-24)


def test_a_charged_floating_plate_sits_at_Q_over_C():
    """With both neighbours grounded the body is just a capacitor to ground.

    ``C = eps0*A*(1/d1 + 1/d2)`` with ``A`` the dual-cell area of the full-width
    plate — eleven dual widths, not twelve, because the end nodes own half a
    cell each (see ``_node_dual``). That the analytic value needs that detail is
    the point: it checks the charge lands on the same control volume the
    operator integrates over.
    """
    q = 1e-12
    sol = _float_solve(_three_plates(_grid()), {"bot": 0.0, "top": 0.0},
                       {"mid": q})
    area = (11 * DS) ** 2
    C = EPS0 * area * (1 / (5 * DS) + 1 / (6 * DS))
    assert sol.potential_of("mid") == pytest.approx(q / C, rel=1e-12)


def test_an_uncharged_floating_conductor_leaves_the_system_neutral():
    sol = _float_solve(_three_plates(_grid()), {"bot": 0.0, "top": 10.0},
                       {"mid": 0.0})
    total = sum(sol.charge(n) for n in ("bot", "mid", "top"))
    assert total == pytest.approx(0.0, abs=1e-24)


def test_a_floating_body_is_exactly_equipotential():
    """Not approximately: the body has one unknown, so its nodes cannot differ.

    This is the property the collapse buys over a Lagrange multiplier, which
    would satisfy the constraint only to the solver's tolerance — so it is
    asserted at zero spread, and under CG, where a tolerance would show.
    """
    g = _three_plates(_grid())
    sol = _float_solve(g, {"bot": 0.0, "top": 10.0}, {"mid": 0.0},
                       method='cg', rtol=1e-10)
    body = sol.phi[sol.body_labels == sol.part_body["mid"]]
    assert np.ptp(body) == 0.0


def test_cg_and_the_factorisation_agree_on_a_floating_body():
    g = _three_plates(_grid())
    kw = dict(potentials={"bot": 0.0, "top": 10.0}, floating={"mid": 2e-13})
    direct = _float_solve(g, method='direct', **kw)
    iterative = _float_solve(g, method='cg', rtol=1e-12, **kw)
    assert iterative.potential_of("mid") == pytest.approx(
        direct.potential_of("mid"), rel=1e-8)
    assert iterative.energy == pytest.approx(direct.energy, rel=1e-8)


def test_floating_at_zero_charge_is_not_the_same_as_grounded():
    """The distinction the API exists to make, asserted rather than assumed."""
    g = _three_plates(_grid())
    floated = _float_solve(g, {"bot": 0.0, "top": 10.0}, {"mid": 0.0})
    grounded = _float_solve(g, {"bot": 0.0, "top": 10.0, "mid": 0.0}, {})
    assert floated.potential_of("mid") > 1.0
    assert grounded.potential_of("mid") == 0.0
    assert abs(grounded.charge("mid")) > 1e-13     # ground supplied it


def test_a_floating_conductor_still_cuts_the_field():
    """A floated plate spanning the domain blocks the field, as metal does.

    It carries no net charge but is polarised — the physics that an
    'unset means grounded' model gets right for the field and wrong for the
    charge, and that leaving it out of the solve entirely gets wrong for both.
    """
    sol = _float_solve(_three_plates(_grid()), {"bot": 0.0, "top": 10.0},
                       {"mid": 0.0})
    Ez = sol.E[2][6, 6, :]
    assert np.all(np.abs(Ez[8:9]) < 1e-9)         # inside the metal
    assert np.abs(Ez[4]) > 100.0                  # lower gap is live


# -- floating: the guard rails ----------------------------------------- #

def test_floating_and_driven_are_mutually_exclusive_and_last_wins():
    g = _three_plates(_grid())
    es = Electrostatics(g)
    es.set_potential("mid", 5.0).set_floating("mid")
    assert "mid" not in es.potentials and es.floating == {"mid": 0.0}
    es.set_potential("mid", 5.0)
    assert "mid" not in es.floating and es.potentials == {"mid": 5.0}


def test_floating_a_part_shorted_to_a_driven_one_is_refused():
    g = _grid()
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 2e-3, 3e-3, 1.0, pec=True, name="a")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 3e-3, 4e-3, 1.0, pec=True, name="b")
    with pytest.raises(ValueError, match="both be held at a potential"):
        _float_solve(g, {"a": 1.0}, {"b": 0.0})


def test_shorted_floating_parts_with_different_charges_are_refused():
    g = _grid()
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 2e-3, 3e-3, 1.0, pec=True, name="a")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 3e-3, 4e-3, 1.0, pec=True, name="b")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 15e-3, 16e-3, 1.0, pec=True, name="drive")
    with pytest.raises(ValueError, match="different floating charges"):
        _float_solve(g, {"drive": 1.0}, {"a": 1e-12, "b": 2e-12})


def test_shorted_floating_parts_with_the_same_charge_are_fine():
    """One body, one surface, one charge — naming it twice is not a conflict."""
    g = _grid()
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 2e-3, 3e-3, 1.0, pec=True, name="a")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 3e-3, 4e-3, 1.0, pec=True, name="b")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 15e-3, 16e-3, 1.0, pec=True, name="drive")
    sol = _float_solve(g, {"drive": 1.0}, {"a": 1e-12, "b": 1e-12})
    assert sol.charge("a") == pytest.approx(1e-12, abs=1e-24)
    assert sol.potential_of("a") == sol.potential_of("b")


def test_a_floating_conductor_touching_a_driven_wall_is_refused():
    g = _grid()
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 0, 1e-3, 1.0, pec=True, name="onwall")
    ws.set_box(g, 0, 12e-3, 0, 12e-3, 15e-3, 16e-3, 1.0, pec=True, name="drive")
    with pytest.raises(ValueError, match="is not floating"):
        _float_solve(g, {"drive": 1.0}, {"onwall": 0.0}, boundary='ground')


def test_an_all_floating_neumann_box_is_still_singular():
    """Floating pins nothing, so it cannot rescue an undetermined constant."""
    g = _grid()
    ws.set_box(g, 4e-3, 8e-3, 4e-3, 8e-3, 4e-3, 8e-3, 1.0, pec=True, name="a")
    with pytest.raises(ValueError, match="singular"):
        _float_solve(g, {}, {"a": 0.0}, boundary='neumann')


def test_setting_floating_on_an_unknown_part_fails_immediately():
    g = _plates(_grid())
    with pytest.raises((KeyError, ValueError)):
        Electrostatics(g).set_floating("nosuchpart")


def test_the_solution_records_what_was_floated():
    sol = _float_solve(_three_plates(_grid()), {"bot": 0.0, "top": 10.0},
                       {"mid": 5e-13})
    assert sol.floating == {"mid": 5e-13}
    assert sol.floating_potentials["mid"] == pytest.approx(
        sol.potential_of("mid"))


def test_potential_of_reads_driven_conductors_too():
    sol = _float_solve(_three_plates(_grid()), {"bot": -2.0, "top": 10.0},
                       {"mid": 0.0})
    assert sol.potential_of("bot") == -2.0
    assert sol.potential_of("top") == 10.0
    with pytest.raises(KeyError):
        sol.potential_of("nosuchpart")


# ---------------------------------------------------------------------- #
# Progress reporting
# ---------------------------------------------------------------------- #

def _progress_of(method, monkeypatch):
    # Report on every CG iteration: a test-sized solve is over well inside the
    # real interval, and would otherwise show only its two end points.
    monkeypatch.setattr("wavesim_solver.electrostatics.PROGRESS_INTERVAL", 0.0)
    seen = []
    g = _plates(_grid())
    Electrostatics(g).set_potential("bot", 0.0).set_potential(
        "top", 1.0).solve(boundary='neumann', method=method,
                           progress=seen.append)
    return seen


@pytest.mark.parametrize("method", ["cg", "direct"])
def test_progress_runs_from_zero_to_one_without_stepping_back(method,
                                                              monkeypatch):
    seen = _progress_of(method, monkeypatch)
    assert seen[0] == 0.0 and seen[-1] == 1.0
    assert all(a <= b for a, b in zip(seen, seen[1:]))


def test_cg_progress_reports_between_the_end_points(monkeypatch):
    """The point of it: a long CG solve shows something other than 0 then 1."""
    seen = _progress_of("cg", monkeypatch)
    assert any(0.0 < f < 1.0 for f in seen)


def test_capacitance_progress_covers_every_solve_once(monkeypatch):
    monkeypatch.setattr("wavesim_solver.electrostatics.PROGRESS_INTERVAL", 0.0)
    seen = []
    capacitance_matrix(_three_conductor_grid(), boundary='ground',
                       method='direct', progress=seen.append)
    assert seen[0] == 0.0 and seen[-1] == pytest.approx(1.0)
    assert all(a <= b for a, b in zip(seen, seen[1:]))
    # Two conductors, two solves: the first ends exactly halfway.
    assert 0.5 in seen
