"""The numbers a sweep collects from each point's summary.json."""

from wavesim_agent_mcp.orchestrate import _scalars


def test_scalars_flatten_nested_numbers():
    out = _scalars({"ok": True, "steps": 10, "mode": "fdtd",
                    "electrostatic": {"energy": 2.0, "method": "cg"}})
    assert out == {"steps": 10, "electrostatic.energy": 2.0}


def test_capacitance_matrices_become_columns():
    summary = {"electrostatic": {"capacitance": {
        "names": ["A", "B"],
        "maxwell": [[2.0, -1.0], [-1.0, 3.0]],
        "mutual": [[1.0, 1.0], [1.0, 2.0]]}}}
    out = _scalars(summary)
    assert out["electrostatic.capacitance.maxwell[A,B]"] == -1.0
    assert out["electrostatic.capacitance.mutual[B,B]"] == 2.0
    assert len(out) == 8


def test_inductance_matrix_skips_filament_self_inductance():
    summary = {"magnetostatic": {
        "energy": 1e-9,
        "sources": {"Port": {"kind": "port", "current": 1.0, "resistance": 10.0,
                             "flux_linkage": 3e-8},
                    "Loop": {"kind": "loop", "current": 2.0, "flux_linkage": 1e-9}},
        "inductance": {"names": ["Port", "Loop"],
                       "matrix": [[3e-8, 1e-9], [1e-9, 5e-7]],
                       "filaments": ["Loop"]}}}
    out = _scalars(summary)
    assert out["magnetostatic.inductance.matrix[Port,Port]"] == 3e-8
    assert out["magnetostatic.inductance.matrix[Port,Loop]"] == 1e-9
    assert out["magnetostatic.inductance.matrix[Loop,Port]"] == 1e-9
    assert "magnetostatic.inductance.matrix[Loop,Loop]" not in out
    assert out["magnetostatic.sources.Port.resistance"] == 10.0
    assert out["magnetostatic.energy"] == 1e-9


def test_ragged_or_unnamed_lists_are_ignored():
    out = _scalars({"block": {"names": ["A", "B"], "matrix": [[1.0], [2.0]]},
                    "other": {"matrix": [[1.0]]}})
    assert out == {}
