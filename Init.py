# -*- coding: utf-8 -*-
"""Non-GUI initialization for the Wavesim workbench.

FreeCAD imports this file at startup (both GUI and console modes), before
``InitGui.py``. Its job is to make the Wavesim solver package importable from
FreeCAD's bundled Python so the workbench can drive it later.

The solver ``wavesim_solver`` package is bundled under ``solver/``. A saved solver
path or the ``WAVESIM_SOLVER_PATH`` environment variable takes precedence; otherwise
the bundled solver is added to ``sys.path``.
"""

import os
import sys

import FreeCAD


# Folder containing the ``wavesim_solver`` package: saved setting > WAVESIM_SOLVER_PATH >
# bundled solver/ (see wavesim_workbench.settings.get_solver_path). The settings module
# is Qt-free and console-safe, so importing it before InitGui is fine.
_DEFAULT_WAVESIM_SOLVER_PATH = ""
try:
    from wavesim_workbench import settings as _wavesim_settings
    WAVESIM_SOLVER_PATH = _wavesim_settings.get_solver_path()
except Exception:
    WAVESIM_SOLVER_PATH = os.environ.get("WAVESIM_SOLVER_PATH", _DEFAULT_WAVESIM_SOLVER_PATH)


def _register_wavesim():
    """Put the Wavesim repository on ``sys.path`` and confirm it imports."""
    if not os.path.isdir(WAVESIM_SOLVER_PATH):
        FreeCAD.Console.PrintWarning(
            "Wavesim: solver path not found: {}\n"
            "Set the WAVESIM_SOLVER_PATH environment variable to the folder "
            "that contains the 'wavesim_solver' package.\n".format(WAVESIM_SOLVER_PATH)
        )
        return

    if WAVESIM_SOLVER_PATH not in sys.path:
        sys.path.insert(0, WAVESIM_SOLVER_PATH)

    try:
        import wavesim_solver  # noqa: F401
        FreeCAD.Console.PrintLog(
            "Wavesim: solver v{} found at {}\n".format(
                getattr(wavesim_solver, "__version__", "?"), WAVESIM_SOLVER_PATH
            )
        )
    except Exception as exc:  # pragma: no cover - diagnostic path
        FreeCAD.Console.PrintWarning(
            "Wavesim: failed to import the solver package from {}: {}\n".format(
                WAVESIM_SOLVER_PATH, exc
            )
        )


_register_wavesim()
