"""Paths owned by the FreeCAD workbench package."""

import os


def _root_from_package_file(package_file):
    return os.path.dirname(os.path.dirname(os.path.abspath(package_file)))


WORKBENCH_DIR = _root_from_package_file(__file__)
RESOURCES_DIR = os.path.join(WORKBENCH_DIR, "Resources")
ICONS_DIR = os.path.join(RESOURCES_DIR, "icons")
WORKBENCH_ICON = os.path.join(ICONS_DIR, "wavesim.svg")
RUNNER_PATH = os.path.join(WORKBENCH_DIR, "runner.py")
CONSOLE_RUNNER_PATH = os.path.join(WORKBENCH_DIR, "console_runner.py")
# Bundled solver: the folder containing the ``wavesim`` package.
KERNEL_DIR = os.path.join(WORKBENCH_DIR, "kernel")


def bundled_kernel_dir():
    """``KERNEL_DIR`` if it holds the ``wavesim`` package, else ``""``."""
    if os.path.isfile(os.path.join(KERNEL_DIR, "wavesim", "__init__.py")):
        return KERNEL_DIR
    return ""
