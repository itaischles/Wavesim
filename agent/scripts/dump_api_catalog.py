"""Dump the workbench scripting API catalog for the MCP server.

Run under FreeCAD's console Python (it imports the workbench)::

    "<FreeCAD>\\bin\\freecadcmd.exe" scripts\\dump_api_catalog.py

Writes ``wavesim_agent_mcp/api_catalog.json``: every function registered for the
Agent bridge with its category, parameters (name, default) and docstring. The
MCP server generates its thin pass-through tools from this file, so re-run it
whenever the workbench API changes (and bump ``API_VERSION`` there when a
change is incompatible).
"""

import inspect
import json
import os
import sys

try:
    import FreeCADGui

    if not hasattr(FreeCADGui, "addCommand"):
        FreeCADGui.addCommand = lambda *a, **k: None
except ImportError:
    pass

import wavesim_workbench
from wavesim_workbench import api  # noqa: F401  (registers every api_* module)
from wavesim_workbench.api_common import API_VERSION, registered_functions

_MISSING = "__required__"


def _default(value):
    if value is inspect.Parameter.empty:
        return _MISSING
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def _script_dir():
    if "__file__" in globals():
        return os.path.dirname(os.path.abspath(__file__))
    for arg in sys.argv:
        if arg.lower().endswith("dump_api_catalog.py"):
            return os.path.dirname(os.path.abspath(arg))
    return os.path.join(os.getcwd(), "scripts")


def main():
    target = os.path.join(os.path.dirname(_script_dir()), "wavesim_agent_mcp",
                          "api_catalog.json")
    funcs = []
    for name, (func, category) in sorted(registered_functions().items()):
        params = []
        for p in inspect.signature(func).parameters.values():
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            params.append({"name": p.name, "default": _default(p.default)})
        funcs.append({"name": name, "category": category, "params": params,
                      "doc": inspect.getdoc(func) or ""})
    catalog = {"api_version": API_VERSION,
               "workbench_version": getattr(wavesim_workbench, "__version__", "?"),
               "functions": funcs}
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(catalog, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    print("API CATALOG: wrote {} functions to {}".format(len(funcs), target))


main()
