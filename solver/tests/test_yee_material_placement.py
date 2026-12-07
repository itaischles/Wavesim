"""Each Yee material component is placed at its own position, not the cell's.

``eps_x[i,j,k]`` belongs to the edge ``Ex[i,j,k]`` at ``(xc[i], y[j], z[k])`` and
``mu_x[i,j,k]`` to the face ``Hx[i,j,k]`` at ``(x[i], yc[j], zc[k])``. Placing a
material per cell instead puts each component's boundary half a cell off along
its transverse axes; for a dielectric boundary that the field runs along, that
moves the boundary by half a cell, a first-order error.

The exact case used here: a parallel-plate capacitor whose plates span the
whole box, symmetry (Neumann) side walls so there is no fringing, and two
dielectrics side by side with their boundary normal to x. Ez runs along that
boundary, so the structure is two capacitors in parallel,

    C = eps0 * (eps_r * w1 + w2) * L / d,

with ``w1``/``w2`` the widths on each side (the solved region spans node 0 to
node N-1, see ``electrostatics._node_dual``). Both the subpixel path and the
snapped path must reproduce it exactly when the boundary sits where their
sampling resolves it: a quarter cell off a node for subpixel at oversample 4, on
a grid plane for snapped. Placed per cell, both were off by half a cell's width
of dielectric.
"""

import warnings

import numpy as np
import pytest

import wavesim_solver as ws
from wavesim_solver.constants import EPS0, MU0

H = 0.5e-3
NX, NY, NZ = 21, 4, 9
EPS_R = 4.0


def _capacitor(x0, subpixel):
    grid = ws.set_vacuum(ws.create_grid(NX, NY, NZ, H))
    ws.set_box(grid, -1, x0, -1, 1, -1, 1, EPS_R, subpixel=subpixel)
    ws.set_box(grid, -1, 1, -1, 1, 0.0, H, 1.0, pec=True, name="bottom")
    ws.set_box(grid, -1, 1, -1, 1, (NZ - 1) * H, NZ * H, 1.0, pec=True, name="top")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cm = ws.capacitance_matrix(grid, names=["top", "bottom"], boundary="neumann",
                                   method="direct")
    return cm.maxwell[0, 0]


def _exact(x0):
    W, L, d = (NX - 1) * H, (NY - 1) * H, (NZ - 2) * H
    return EPS0 * (EPS_R * x0 + (W - x0)) * L / d


@pytest.mark.parametrize("x0", [7.25 * H, 8.75 * H, 12.25 * H])
def test_subpixel_dielectric_boundary_along_the_field_is_exact(x0):
    assert abs(float(_capacitor(x0, subpixel=True)) / _exact(x0) - 1) < 1e-9


@pytest.mark.parametrize("x0", [7 * H, 12 * H])
def test_snapped_dielectric_boundary_on_a_grid_plane_is_exact(x0):
    assert abs(float(_capacitor(x0, subpixel=False)) / _exact(x0) - 1) < 1e-9


def test_each_component_sits_on_its_own_yee_position():
    """A slab x in [2, 4] mm on a 0.5 mm grid (faces on nodes 4 and 8)."""
    for subpixel in (False, True):
        g = ws.set_vacuum(ws.create_grid(16, 3, 3, H))
        ws.set_box(g, 2e-3, 4e-3, -1, 1, -1, 1, EPS_R, mu_r=2.0, subpixel=subpixel)
        # Ex runs across the faces: its cells 4..7 lie inside.
        assert np.allclose(g.eps_x[4:8], EPS_R) and np.allclose(g.eps_x[[3, 8]], 1.0)
        # Ey/Ez run along the faces: half filled on the face nodes 4 and 8.
        for eps in (g.eps_y, g.eps_z):
            assert np.allclose(eps[[4, 8]], 0.5 * (EPS_R + 1.0))
            assert np.allclose(eps[5:8], EPS_R) and np.allclose(eps[[3, 9]], 1.0)
        # Hx sits on the x nodes: the face nodes are shared by both sides, and
        # Hx crosses the boundary, so it sees the harmonic mean.
        mu_face = 2 / (1 / 2.0 + 1)
        assert np.allclose(g.mu_x[[4, 8]], mu_face)
        assert np.allclose(g.mu_x[5:8], 2.0) and np.allclose(g.mu_x[[3, 9]], 1.0)
        # Hy/Hz sit at cell centres along x: whole cells.
        assert np.allclose(g.mu_y[4:8], 2.0) and np.allclose(g.mu_y[[3, 8]], 1.0)


def test_snapped_metal_drops_out_of_the_averages_beside_it():
    """A dielectric fill placed before the metal must not average in the
    vacuum left inside the metal: every edge with free cells around it
    carries the fill alone."""
    g = ws.set_vacuum(ws.create_grid(12, 12, 3, H))
    ws.set_box(g, -1, 1, -1, 1, -1, 1, EPS_R)
    ws.set_box(g, 3e-3, 6e-3, 3e-3, 6e-3, -1, 1, 1.0, pec=True)
    free_z = np.ones((12, 12), dtype=bool)
    free_z[7:12, 7:12] = False          # Ez edges with only metal around them
    assert np.allclose(g.eps_z[..., 1][free_z], EPS_R)


# --------------------------------------------------------------------------- #
# Permeability: the magnetostatic counterpart, on a parallel-plate line.
#
# A PEC slab runs along z between the two y flux walls, a port across its open
# end and the zmin wall shorting it; symmetry x walls make the field uniform
# across x. The two gaps are parallel-plate lines in parallel, each with
# inductance per length mu0*d/W for gap d and width W. A permeable region
# spanning part of the width puts layers in *series* along the flux (B crosses
# the boundary), so W/mu becomes the integral of dx/mu_r: a harmonic mean. A
# permeable layer inside one gap puts them in *parallel* (B runs along the
# boundary): an arithmetic mean. Differencing two line lengths removes every
# end effect.
# --------------------------------------------------------------------------- #

MU_R = 4.0
PNX, PNY = 9, 8
D1, D2 = 3 * H, (PNY - 1 - 5) * H            # the slab fills y cells 3 and 4
PW = (PNX - 1) * H


def _plate_line(n_line, mu_box):
    from magnetostatic_shapes import _closure, z_nodes
    from wavesim_solver.magnetostatics import Magnetostatics
    from wavesim_solver.parts import name_pec_region, pec_node_mask

    zs = z_nodes(n_line, H)
    g = ws.set_vacuum(ws.create_grid_rectilinear(
        np.arange(PNX + 1) * H, np.arange(PNY + 1) * H, zs))
    ws.set_box(g, *mu_box, 1.0, mu_r=MU_R, subpixel=True)
    ke = g.Nz - 2
    slab = np.zeros((PNX, PNY, g.Nz), dtype=bool)
    slab[:, 3:5, :ke] = True
    name_pec_region(g, slab, "slab")
    face = pec_node_mask(g)[:, :, ke]
    ta = np.zeros(slab.shape, dtype=bool)
    ta[:, :, ke] = face
    ch2 = face[:-1, :-1] & face[1:, :-1] & face[:-1, 1:] & face[1:, 1:]
    ch = np.zeros(slab.shape, dtype=bool)
    ch[:-1, :-1, ke] = ch2
    foot = np.zeros((PNX, PNY), dtype=bool)
    foot[:-1, :-1] = ch2
    tb = np.zeros(slab.shape, dtype=bool)
    tb[:, :, ke + 1] = _closure(foot)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = Magnetostatics(g).add_port("p", ta, tb, ch, 1.0).solve(
            boundary={"xmin": "symmetry", "xmax": "symmetry", "*": "flux_wall"},
            method="direct")
    return sol.flux_linkage("p"), float(zs[ke])


def _per_length(mu_box):
    (l1, e1), (l2, e2) = _plate_line(6, mu_box), _plate_line(12, mu_box)
    return (l2 - l1) / (e2 - e1)


def _parallel(a, b):
    return a * b / (a + b)


@pytest.mark.parametrize("x0", [2.25 * H, 3.75 * H])
def test_subpixel_permeability_boundary_across_the_flux_is_exact(x0):
    exact = MU0 * _parallel(D1, D2) / (x0 / MU_R + PW - x0)
    assert _per_length((-1, x0, -1, 1, -1, 1)) / exact - 1 == pytest.approx(0, abs=5e-4)


@pytest.mark.parametrize("t", [0.75 * H, 1.25 * H])
def test_subpixel_permeability_boundary_along_the_flux_is_exact(t):
    exact = _parallel(MU0 * (MU_R * t + D1 - t) / PW, MU0 * D2 / PW)
    assert _per_length((-1, 1, -1, t, -1, 1)) / exact - 1 == pytest.approx(0, abs=5e-4)
