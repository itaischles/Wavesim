# -*- coding: utf-8 -*-
"""Run the scripting-API tests headless under FreeCAD's console.

    "<FreeCAD>\\bin\\FreeCADCmd.exe" tests\\run_api_tests.py [pattern]

Discovers ``workbench/tests/api/test_*.py`` (or ``test_<pattern>*.py``), runs
them with unittest and prints a final ``API TESTS: OK`` /
``API TESTS: FAILED`` line -- FreeCADCmd's own exit code is not reliable, so
scripts should grep for it. Optional pattern via the ``WAVESIM_API_TESTS``
environment variable too.
"""

import os
import sys
import unittest

if "__file__" in globals():
    _HERE = os.path.dirname(os.path.abspath(__file__))
else:
    _MOD_DIR = os.path.join(__import__("FreeCAD").getUserAppDataDir(), "Mod")
    _HERE = None
    for _module_name in ("wavesim", "wavesim-workbench"):
        for _tests_path in (("workbench", "tests"), ("tests",)):
            _candidate = os.path.join(_MOD_DIR, _module_name, *_tests_path)
            if os.path.isdir(os.path.join(_candidate, "api")):
                _HERE = _candidate
                break
        if _HERE is not None:
            break
    if _HERE is None:
        raise RuntimeError(
            "Could not locate the Wavesim workbench tests under {}".format(
                _MOD_DIR
            )
        )
if os.path.basename(os.path.dirname(_HERE)) == "workbench":
    _REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
else:
    _REPO_ROOT = os.path.dirname(_HERE)
for path in (_REPO_ROOT, os.path.join(_HERE, "api")):
    if path not in sys.path:
        sys.path.insert(0, path)

# Same convention as tools/check_*.py: under FreeCADCmd ``import FreeCADGui``
# succeeds but has no addCommand, which the modules' GUI halves call at import.
try:
    import FreeCADGui

    if not hasattr(FreeCADGui, "addCommand"):
        FreeCADGui.addCommand = lambda *a, **k: None
except ImportError:
    pass

_pattern = os.environ.get("WAVESIM_API_TESTS", "")
_args = [a for a in sys.argv[1:] if not a.lower().endswith(".py")]
if _args:
    _pattern = _args[-1]

_suite = unittest.defaultTestLoader.discover(
    os.path.join(_HERE, "api"),
    pattern="test_{}*.py".format(_pattern) if _pattern else "test_*.py",
    top_level_dir=os.path.join(_HERE, "api"))
_result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(_suite)
print("API TESTS: {} (ran {}, failures {}, errors {}, skipped {})".format(
    "OK" if _result.wasSuccessful() else "FAILED", _result.testsRun,
    len(_result.failures), len(_result.errors), len(_result.skipped)))
sys.stdout.flush()
