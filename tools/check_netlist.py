# -*- coding: utf-8 -*-
"""Gate: the workbench's netlist parser is the solver's, byte for byte.

``wavesim_workbench/netlist.py`` is a copy of ``solver/wavesim_solver/netlist.py``:
FreeCAD's Python cannot import the solver, and the Chain panel has to check a
deck as the user types it. A parser that reads a deck one way in the panel and
another in the run would wire a different circuit than the one shown, so the
two files must be identical, and this gate says so. It also runs a few decks
through the copy, so a broken file is caught even when both sides broke alike.

Runs under any Python 3.8+ (standard library only)::

    python tools\\check_netlist.py

Exit status is meaningful; read the PASS/FAIL line either way.
"""

import importlib.util
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOLVER_COPY = os.path.join(_ROOT, "solver", "wavesim_solver", "netlist.py")
WORKBENCH_COPY = os.path.join(_ROOT, "wavesim_workbench", "netlist.py")


def _load(path):
    spec = importlib.util.spec_from_file_location("netlist_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ok = True
    with open(SOLVER_COPY, "rb") as fh:
        solver = fh.read().replace(b"\r\n", b"\n")
    with open(WORKBENCH_COPY, "rb") as fh:
        workbench = fh.read().replace(b"\r\n", b"\n")
    same = solver == workbench
    print("  [{}] the two copies are identical".format("ok" if same else "FAIL"))
    ok &= same

    net = _load(WORKBENCH_COPY)
    deck = net.parse_netlist(
        "title\nR1 a b 4.7k\nL1 b c\n+ 1n ; note\nC1 c 0 10pF\nV1 a 0 1\n")
    parsed = ([(e.kind, e.nodes, e.value) for e in deck.elements]
              == [("R", ("a", "b"), 4700.0), ("L", ("b", "c"), 1e-9),
                  ("C", ("c", "0"), 1e-11)]
              and [u.kind for u in deck.unsupported] == ["V"]
              and not deck.problems)
    print("  [{}] a deck parses".format("ok" if parsed else "FAIL"))
    ok &= parsed

    print("\nCHECK NETLIST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
