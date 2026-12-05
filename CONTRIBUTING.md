# Contributing to Wavesim

Wavesim is one repository with three components. Keep them as independent as
practical: each has its own Python environment, tests and responsibilities, and
they meet only through the documented interfaces below.

## Components and ownership

| Component | Location | Runs in | Owns |
|---|---|---|---|
| **Kernel** | `solver/` (package `wavesim`) | solver Python (numpy, scipy, numba) | numerical algorithms, standalone simulation API, solver tests |
| **Workbench** | repository root: `Init.py`, `InitGui.py`, `wavesim_workbench/`, `wavesim_workbench/settings.py`, `runner.py`, `console_runner.py`, `exporter.py`, `Resources/`; plus `workbench/` (docs, manual, tests, check scripts) | FreeCAD's Python; `runner.py`/`exporter.py`/`console_runner.py` run in the solver Python | FreeCAD UI, geometry translation and voxelisation, job orchestration, results import/export, the Agent bridge |
| **Agent** | `agent/` (package `wavesim_agent_mcp`) | its own venv | MCP tools, agent workflows and skills, client-side orchestration |

The FreeCAD startup files, `wavesim_workbench`, `Resources/` and the three solver-side
scripts stay at the repository root: FreeCAD discovers the workbench there,
saved documents reference `wavesim_workbench` module names, and the agent locates
`runner.py`/`exporter.py` relative to `workbench_path`. Do not move or rename
them without a compatibility plan.

## Dependency direction

```
agent ──XML-RPC (127.0.0.1, token)──► workbench (FreeCAD) ──job dir──► runner.py ──► kernel
  └────────subprocess───────────────► runner.py / exporter.py (solver Python) ──► kernel
```

- The kernel depends on nothing else here. It must not import FreeCAD, Qt,
  `wavesim_workbench`, `wavesim_settings` or the agent.
- The workbench uses the kernel only out of process, through `runner.py`.
  `wavesim_workbench` never imports `wavesim`; `Init.py` only tries the import to log
  the solver version.
- The agent talks to FreeCAD only through the Agent bridge, and to the solver
  only by launching `runner.py`/`exporter.py`. It never imports FreeCAD, the
  workbench or the kernel.

`solver/tests/test_boundaries.py` and `agent/tests/test_boundaries.py` enforce
the import rules.

## Interfaces between components

- **Job directory** (workbench → kernel): `job.json` + optional
  `materials.npz` in, `results.npz` + `summary.json` out, plus `PROGRESS` /
  `STATUS` lines on stdout. The schema is in the `runner.py` docstring.
- **Exporter CLI**: `<solver-python> exporter.py <run_dir> <out_dir>`; output
  formats are in `agent/docs/OUTPUT_FORMATS.md`.
- **Agent bridge**: XML-RPC on 127.0.0.1 with a token, whitelisted
  `wavesim_workbench.api_*` functions only (`workbench/docs/AGENT_BRIDGE.md`,
  `workbench/docs/API_INVENTORY.md`). `PROTOCOL_VERSION`
  (`wavesim_workbench/bridge.py`) and `API_VERSION` (`wavesim_workbench/api_common.py`)
  must match `EXPECTED_PROTOCOL` / `EXPECTED_API_VERSION` in
  `agent/wavesim_agent_mcp/rpc_client.py`. After changing the scripting API,
  re-dump the agent's API catalog (`agent/scripts/dump_api_catalog.py`) and
  regenerate `agent/docs/TOOLS.md` (`agent/scripts/gen_tools_doc.py`).
- **Solver location**: the workbench stamps `solver_path` into each job
  (saved setting, else `WAVESIM_SOLVER_PATH`, else the bundled `solver/`); `runner.py`
  uses the job's value, else `WAVESIM_SOLVER_PATH`, else the bundled `solver/`.

## Adding features

- Put each piece in the component that owns it: numerics in the kernel, CAD
  and UI in the workbench, MCP tools in the agent. A feature that needs all
  three should change the kernel first, then the job schema/runner, then the
  workbench, then the agent.
- Extend the interfaces above rather than adding new channels between
  components; keep job and result formats backward compatible, or bump the
  relevant version and handle old data.
- Do not duplicate logic across components. Where a FreeCAD-side copy is
  unavoidable (for example `wavesim_workbench/subpixel.py`, `wavesim_workbench/spectrum.py`),
  keep both in step and add a check that compares them.

The agent's MCP registrations, custom agent and skills live in `agent/` and
work when `agent/` is opened as the VS Code or Claude Code workspace.

## Testing

Run each component's tests in its own environment (paths are relative to the
repository root):

```powershell
# Kernel (solver Python + pytest)
cd kernel; <solver-python> -m pytest -q

# Agent (agent venv)
cd agent; .venv\Scripts\python.exe -m pytest -q

# Workbench API tests (headless FreeCAD; ends with "API TESTS: OK")
& "<FreeCAD>\bin\freecadcmd.exe" tests\run_api_tests.py

# Workbench path and launcher tests (any Python 3.10+)
python -m unittest workbench.tests.test_workbench_paths
```

Cross-component gates live in `workbench/tools/check_*.py` (the old
`tools\check_*.py` commands still work). Each script's docstring says which
Python runs it; FreeCAD-side gates write their reports next to the script.
Useful contract checks: `check_exporter.py` and `check_lumped_port.py` (solver
Python), `check_magnetostatic.py` and `check_ms_conductors.py` (`freecadcmd`,
end to end through `runner.py`), and `check_spectrum.py` (workbench and kernel
spectra agree).

Only one copy of the workbench may be installed under FreeCAD's `Mod` folder
when you test.
