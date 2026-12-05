"""The agent reaches FreeCAD only over the bridge and the solver only as a subprocess."""

import ast
import pathlib

FORBIDDEN = {"FreeCAD", "FreeCADGui", "Part", "PySide", "PySide2", "PySide6",
             "wavesim_solver", "wavesim_gui", "wavesim_settings", "runner", "exporter"}


def test_agent_does_not_import_freecad_workbench_or_solver():
    package = pathlib.Path(__file__).resolve().parents[1] / "wavesim_agent_mcp"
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
