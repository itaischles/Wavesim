"""Compatibility entry point for the relocated workbench API tests."""

import os
import runpy

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RUNNER = os.path.join(_REPO_ROOT, "workbench", "tests", "run_api_tests.py")
runpy.run_path(_RUNNER, run_name="__main__")
