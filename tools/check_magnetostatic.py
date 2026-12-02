"""Compatibility launcher for the relocated workbench tool."""
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "workbench", "tools", os.path.basename(__file__)), run_name="__main__")
