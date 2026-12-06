"""Benchmark geometry and schema: the shapes the CST comparison is built from.

The open fractions are what the conformal solve integrates, so they are checked
against exact volumes/areas rather than against the solver.
"""

import copy

import numpy as np
import pytest

from benchmarks import analytic, geometry, schema

H = 1.0e-3


def _case(conductors, lo=-0.008, hi=0.008, n=16, dielectrics=()):
    return schema.validate_case({
        "schema": schema.CASE_SCHEMA, "id": "t", "physics": "electrostatic",
        "domain": {"min": [lo] * 3, "max": [hi] * 3,
                   "boundary": {f: "ground" for f in schema.FACES}},
        "dielectrics": list(dielectrics),
        "conductors": conductors,
        "wavesim": {"mesh": {"axis": "x", "cells_across": [n]}}})


def _sphere(r, c=(0.0, 0.0, 0.0)):
    return {"type": "sphere", "center": list(c), "radius": r}


def _grid_and_fractions(case, h=H, sub=32):
    grid = geometry.build_grid(case, h, "staircase")
    return grid, geometry.open_fractions(grid, case, sub)


def test_box_on_grid_lines_gives_exact_zero_one_fractions():
    box = {"type": "box", "min": [-0.003, -0.002, -0.004], "max": [0.002, 0.003, 0.001]}
    case = _case([{"name": "b", "role": "terminal", "drive_V": 1.0, "shape": box}])
    _, fr = _grid_and_fractions(case)
    for arr in fr.values():
        assert set(np.unique(arr)) <= {0.0, 1.0}
    # Covered x-edges: x in [-3, 2) mm (5 edges), y in [-2, 3] (6 nodes), z in [-4, 1] (6).
    assert int((fr["pec_edge_open_x"] == 0).sum()) == 5 * 6 * 6


@pytest.mark.parametrize("r, c", [(0.0047, (0.0003, -0.0002, 0.0001)),
                                  (0.0031, (0.0, 0.0, 0.0))])
def test_sphere_edge_fractions_sum_to_the_exact_chords(r, c):
    """Along each x grid line the covered edge lengths add up to the chord."""
    case = _case([{"name": "s", "role": "terminal", "drive_V": 1.0, "shape": _sphere(r, c)}])
    grid, fr = _grid_and_fractions(case)
    _, y, z = (n[:N] for n, N in zip(geometry.world_nodes(grid, case),
                                     (grid.Nx, grid.Ny, grid.Nz)))
    d2 = r * r - (y[:, None] - c[1]) ** 2 - (z[None, :] - c[2]) ** 2
    chord = 2.0 * np.sqrt(np.maximum(d2, 0.0))
    covered = ((1.0 - fr["pec_edge_open_x"]) * H).sum(axis=0)
    np.testing.assert_allclose(covered, chord, atol=1e-12)


def test_sphere_face_fractions_match_the_exact_slice_areas():
    r, c = 0.0047, (0.0003, -0.0002, 0.0001)
    case = _case([{"name": "s", "role": "terminal", "drive_V": 1.0, "shape": _sphere(r, c)}])
    grid, fr = _grid_and_fractions(case, sub=64)
    xs = geometry.world_nodes(grid, case)[0][:grid.Nx]
    for i in range(grid.Nx):
        d2 = r * r - (xs[i] - c[0]) ** 2
        exact = np.pi * max(d2, 0.0)
        got = ((1.0 - fr["pec_face_open_x"][i]) * H * H).sum()
        assert got == pytest.approx(exact, abs=0.02 * H * H + 2e-3 * exact)


def test_difference_is_base_minus_hole():
    box = {"type": "box", "min": [-0.008] * 3, "max": [0.008] * 3}
    shell = {"type": "difference", "base": box, "minus": [_sphere(0.005)]}
    case_shell = _case([{"name": "o", "role": "terminal", "drive_V": 1.0, "shape": shell}])
    case_ball = _case([{"name": "o", "role": "terminal", "drive_V": 1.0, "shape": _sphere(0.005)}])
    _, f_shell = _grid_and_fractions(case_shell)
    _, f_ball = _grid_and_fractions(case_ball)
    # Inside the box every edge is either the shell's or the ball's.
    for k in ("pec_edge_open_y", "pec_face_open_z"):
        inner = (slice(0, 16),) * 3
        np.testing.assert_allclose((1 - f_shell[k])[inner] + (1 - f_ball[k])[inner], 1.0,
                                   atol=1e-12)


def test_cylinder_chords_along_and_across_its_axis():
    cyl = {"type": "cylinder", "axis": "z", "center": [0.0, 0.0, 0.0],
           "radius": 0.003, "length": 0.006}
    a = geometry.covered_length(cyl, 2, {0: np.array(0.001), 1: np.array(0.0)},
                                -0.01, 0.01)
    assert a == pytest.approx(0.006)
    b = geometry.covered_length(cyl, 0, {1: np.array(0.0), 2: np.array(0.002)},
                                -0.01, 0.01)
    assert b == pytest.approx(0.006)
    off = geometry.covered_length(cyl, 0, {1: np.array(0.0), 2: np.array(0.004)},
                                  -0.01, 0.01)
    assert off == 0.0


def test_domain_maps_onto_nodes_zero_to_last_carried():
    case = _case([{"name": "s", "role": "terminal", "drive_V": 1.0, "shape": _sphere(0.004)}])
    grid = geometry.build_grid(case, H, "staircase")
    x = geometry.world_nodes(grid, case)[0]
    assert grid.Nx == 17
    assert x[0] == pytest.approx(-0.008) and x[grid.Nx - 1] == pytest.approx(0.008)


def test_non_integer_cell_count_is_refused():
    case = _case([{"name": "s", "role": "terminal", "drive_V": 1.0, "shape": _sphere(0.004)}])
    with pytest.raises(ValueError, match="whole number of cells"):
        geometry.build_grid(case, 0.0015, "staircase")


def test_conformal_staircase_agree_on_fully_inside_cells():
    case = _case([{"name": "s", "role": "terminal", "drive_V": 1.0, "shape": _sphere(0.0047)}])
    grid, fr = _grid_and_fractions(case)
    # A cell whose 12 edges are all covered is inside the sphere, so its centre is.
    ex, ey, ez = (fr[f"pec_edge_open_{a}"] == 0 for a in "xyz")
    lo, hi = slice(0, -1), slice(1, None)
    full = (ex[lo, lo, lo] & ex[lo, hi, lo] & ex[lo, lo, hi] & ex[lo, hi, hi]
            & ey[lo, lo, lo] & ey[hi, lo, lo] & ey[lo, lo, hi] & ey[hi, lo, hi]
            & ez[lo, lo, lo] & ez[hi, lo, lo] & ez[lo, hi, lo] & ez[hi, hi, lo])
    assert full.any()
    assert grid.pec_mask[:-1, :-1, :-1][full].all()


def test_schema_rejects_missing_boundary_face():
    case = _case([{"name": "s", "role": "terminal", "drive_V": 1.0, "shape": _sphere(0.004)}])
    bad = copy.deepcopy(case)
    del bad["domain"]["boundary"]["zmax"]
    with pytest.raises(schema.SchemaError, match="boundary"):
        schema.validate_case(bad)


def test_layered_sphere_analytic_reduces_to_the_vacuum_formula():
    from wavesim_solver.constants import EPS0
    a, b = 0.01, 0.02
    case = _case([{"name": "in", "role": "terminal", "drive_V": 2.0, "shape": _sphere(a)}],
                 lo=-0.022, hi=0.022)
    case["outputs"] = {"capacitance": True, "energy": True}
    case["analytic"] = {"model": "layered_spheres", "center": [0, 0, 0], "a": a, "b": b,
                        "layers": [{"r_out": 0.015, "eps_r": 1.0}, {"r_out": b, "eps_r": 1.0}]}
    q = analytic.quantities(case)
    C = 4 * np.pi * EPS0 * a * b / (b - a)
    assert q["capacitance"]["maxwell_F"][0][0] == pytest.approx(C, rel=1e-12)
    assert q["energy_J"] == pytest.approx(0.5 * C * 4.0, rel=1e-12)
