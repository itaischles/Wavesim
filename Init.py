# -*- coding: utf-8 -*-
"""Non-GUI initialization for the Wavesim workbench.

FreeCAD runs this file at startup, in GUI and console mode, before
``InitGui.py``. The workbench needs nothing here: the solver runs out of
process in its own Python (``solver/runner.py``), and FreeCAD already puts this
folder on ``sys.path``, which makes ``wavesim_workbench`` importable.
"""
