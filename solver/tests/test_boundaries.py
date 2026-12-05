"""The solver must stay importable without FreeCAD, Qt, the workbench or the agent."""

import ast
import pathlib

FORBIDDEN = {"FreeCAD", "FreeCADGui", "Part", "PartDesign", "Mesh", "PySide",
             "PySide2", "PySide6", "wavesim_gui", "wavesim_settings",
             "wavesim_agent_mcp", "runner", "exporter"}


def test_solver_has_no_workbench_or_agent_imports():
    package = pathlib.Path(__file__).resolve().parents[1] / "wavesim_solver"
    violations = {}
    for path in package.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
        if names & FORBIDDEN:
            violations[path.name] = sorted(names & FORBIDDEN)
    assert not violations, violations
