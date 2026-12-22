# Contributing to Wavesim

Wavesim is one repository with three components. Keep them as independent as
practical: each has its own Python environment, tests and responsibilities, and
they meet only through the documented interfaces below.

## Components and ownership

| Component | Location | Runs in | Owns |
|---|---|---|---|
| **Solver** | `solver/`: package `wavesim_solver`, the solver-side scripts `runner.py`, `console_runner.py` and `exporter.py`, and `tests/` | solver Python (numpy, scipy, numba) | numerical algorithms, standalone simulation API, running jobs and exporting results, solver tests |
| **Workbench** | repository root: `Init.py`, `InitGui.py`, `wavesim_workbench/` (including `settings.py`), `Resources/`, `tests/`, `tools/` | FreeCAD's Python | FreeCAD UI, geometry translation and voxelisation, job orchestration, results import, the Agent bridge |
| **Agent** | `agent/` (package `wavesim_agent_mcp`) | its own venv | MCP tools, agent workflows and skills, client-side orchestration |

All documentation lives in `docs/`, in one folder per component
(`docs/workbench/`, `docs/solver/`, `docs/agent/`) plus the user manual
(`docs/manual/`). Each component keeps a `README.md` as its front page.

Some names are fixed by FreeCAD or by saved data:

- `Init.py` and `InitGui.py` must stay at the repository root, where FreeCAD
  looks for them.
- FreeCAD puts the repository root on `sys.path`, shared with every other
  add-on in `Mod`. Top-level packages there need names unique to Wavesim, such
  as `wavesim_workbench`.
- Saved documents store the module path of each Wavesim object's class (for
  example `wavesim_workbench.materials`). Renaming a workbench module breaks
  documents saved before the rename.
- The workbench and the agent find the solver-side scripts at
  `solver/runner.py` and `solver/exporter.py`, relative to the repository root
  (the agent's `workbench_path`).

## Dependency direction

```
agent ──XML-RPC (127.0.0.1, token)──► workbench (FreeCAD) ──job dir──► runner.py ──► wavesim_solver
  └────────subprocess───────────────► runner.py / exporter.py (solver Python) ──► wavesim_solver
```

- The solver depends on nothing else here. `wavesim_solver` must not import
  FreeCAD, Qt, `wavesim_workbench` or the agent.
- The workbench uses the solver only out of process, through `runner.py`.
  `wavesim_workbench` never imports `wavesim_solver`.
- The agent talks to FreeCAD only through the Agent bridge, and to the solver
  only by launching `runner.py`/`exporter.py`. It never imports FreeCAD, the
  workbench or the solver.

`solver/tests/test_boundaries.py` and `agent/tests/test_boundaries.py` enforce
the import rules.

## Interfaces between components

- **Job directory** (workbench → solver): `job.json` + optional
  `materials.npz` in, `results.npz` + `summary.json` out, plus `PROGRESS` /
  `STATUS` lines on stdout. The schema is in the `solver/runner.py` docstring.
- **Exporter CLI**: `<solver-python> solver\exporter.py <run_dir> <out_dir>`;
  output formats are in `docs/agent/OUTPUT_FORMATS.md`.
- **Agent bridge**: XML-RPC on 127.0.0.1 with a token, whitelisted
  `wavesim_workbench.api_*` functions only (`docs/workbench/AGENT_BRIDGE.md`,
  `docs/workbench/API_INVENTORY.md`). `PROTOCOL_VERSION`
  (`wavesim_workbench/bridge.py`) and `API_VERSION`
  (`wavesim_workbench/api_common.py`) must match `EXPECTED_PROTOCOL` /
  `EXPECTED_API_VERSION` in `agent/wavesim_agent_mcp/rpc_client.py`. After
  changing the scripting API, re-dump the agent's API catalog
  (`agent/scripts/dump_api_catalog.py`) and regenerate `docs/agent/TOOLS.md`
  (`agent/scripts/gen_tools_doc.py`).
- **Solver location**: always the bundled `solver/`. `runner.py` and
  `exporter.py` import `wavesim_solver` from their own folder; there is no
  setting, environment variable or job key that points elsewhere.

## Adding features

- Put each piece in the component that owns it: numerics in the solver, CAD
  and UI in the workbench, MCP tools in the agent. A feature that needs all
  three should change the solver first, then the job schema/runner, then the
  workbench, then the agent.
- Extend the interfaces above rather than adding new channels between
  components.
- No backward compatibility unless it is asked for: change job, result and
  document formats, properties and API signatures directly, and do not add
  migration code, compatibility shims or tests for old data.
- Do not duplicate logic across components. Where a FreeCAD-side copy is
  unavoidable (for example `wavesim_workbench/subpixel.py`,
  `wavesim_workbench/spectrum.py`), keep both in step and add a check that
  compares them.

The agent's MCP registrations, custom agent and skills live in `agent/` and
work when `agent/` is opened as the VS Code or Claude Code workspace. Its
documentation is in `docs/agent/`, outside that workspace.

## Testing

Run each component's tests in its own environment (paths are relative to the
repository root):

```powershell
# Solver (solver Python + pytest)
cd solver; <solver-python> -m pytest -q

# Agent (agent venv)
cd agent; .venv\Scripts\python.exe -m pytest -q

# Workbench API tests (headless FreeCAD; ends with "API TESTS: OK")
& "<FreeCAD>\bin\freecadcmd.exe" tests\run_api_tests.py

# Workbench path tests (any Python 3.10+)
python -m unittest tests.test_workbench_paths
```

The solver tests that run a real SPICE netlist skip unless PySpice and the
ngspice shared library are installed (`<solver-python> -m pip install PySpice`,
then `<solver-python> tools\install_ngspice.py --set-settings` on Windows).

Cross-component gates live in `tools\check_*.py`. Each script's docstring says
which Python runs it; FreeCAD-side gates write their reports next to the
script. Useful contract checks: `check_exporter.py` and `check_lumped_port.py`
(solver Python), `check_magnetostatic.py` and `check_ms_conductors.py`
(`freecadcmd`, end to end through `runner.py`), and `check_spectrum.py`
(workbench and solver spectra agree).

Only one copy of the workbench may be installed under FreeCAD's `Mod` folder
when you test.
