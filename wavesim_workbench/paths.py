"""Paths owned by the FreeCAD workbench package."""

import os


def _root_from_package_file(package_file):
    return os.path.dirname(os.path.dirname(os.path.abspath(package_file)))


WORKBENCH_DIR = _root_from_package_file(__file__)
RESOURCES_DIR = os.path.join(WORKBENCH_DIR, "Resources")
ICONS_DIR = os.path.join(RESOURCES_DIR, "icons")
WORKBENCH_ICON = os.path.join(ICONS_DIR, "wavesim.svg")
# Bundled solver: the folder containing the ``wavesim_solver`` package.
SOLVER_DIR = os.path.join(WORKBENCH_DIR, "solver")
# Solver-side scripts, run by the solver Python (not FreeCAD's).
RUNNER_PATH = os.path.join(SOLVER_DIR, "runner.py")
CONSOLE_RUNNER_PATH = os.path.join(SOLVER_DIR, "console_runner.py")
EXPORTER_PATH = os.path.join(SOLVER_DIR, "exporter.py")


def bundled_solver_dir():
    """``SOLVER_DIR`` if it holds the ``wavesim_solver`` package, else ``""``."""
    if os.path.isfile(os.path.join(SOLVER_DIR, "wavesim_solver", "__init__.py")):
        return SOLVER_DIR
    return ""
