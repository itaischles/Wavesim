# Architecture

```
VS Code chat (custom "Wavesim" agent, .github/agents + .github/skills)
      │ MCP (stdio)                         .vscode/mcp.json
      ▼
wavesim_agent_mcp  (this repo, Python 3.12 venv)
  server.py        tool definitions (87 tools; geometry/setup generated from api_catalog.json)
  context.py       config, current project, active document, busy guard, auto-archive
  orchestrate.py   background job export + console launch, port matrix, sweeps
  params.py units.py specs.py paths.py fingerprint.py archive.py actionlog.py
  runs.py progress.py console_wrapper.py export.py environment.py rpc_client.py
      │ XML-RPC on 127.0.0.1:<rpc_port>      │ subprocess (Wavesim Python)
      │ token, JSON envelope                 ▼
      ▼                                  console_wrapper.py ──► runner.py <run dir>
FreeCAD 1.1 GUI (visible to the user)    (new console window, Job Object:
  Wavesim workbench (master)              closing the window kills the solver;
  wavesim_gui/bridge.py  Agent bridge      output teed to run.log)
  wavesim_gui/api*.py    scripting API   exporter.py <run dir> <out dir>
                                         (CSV/PNG/GIF/Touchstone, summary.md)
```

## Components

**FreeCAD side ([workbench repo](https://github.com/itaischles/Wavesim-FreeCAD-Workbench), `master`; developed on branch `agent-bridge`)**

* `wavesim_gui/api*.py` — the GUI-free scripting API: simulation, materials,
  domain/mesh, geometry (Part), sources/ports, monitors, params/bindings,
  fingerprint, previews, job export, results loading, document operations. GUI
  commands call the same creation helpers ("one creation path"). Documented in
  the workbench's `workbench/docs/API_INVENTORY.md`.
* `wavesim_gui/bridge.py` — opt-in XML-RPC listener (toolbar *Agent Bridge
  On/Off*, auto-start setting). Binds 127.0.0.1 only, token required, dispatches
  **only** functions registered with `@api_function` (no eval/exec, no attribute
  access). Calls run one at a time on the Qt main thread via a queue + `QTimer`;
  long calls (voxelization) pump the event loop through their progress callback,
  so the GUI stays responsive and `status` keeps answering. Endpoints: `call`,
  `bridge_info`, `status`, `cancel`, `list_functions`.
* `runner.py` (existing) — solver entry point run by the Wavesim Python.
* `exporter.py` (new) — results → files, runs in the Wavesim Python.

**MCP server (this repo)**

* Owns the project layout, PARAMS.md (validation, units, expressions), SPECS.md,
  run folders, fingerprints and archiving, the action log, configuration and
  environment checks.
* Never lets the agent write arbitrary files or run code: SPECS/PARAMS have
  dedicated validated tools; every other file is produced by tools at paths
  computed by `paths.py`; reads are restricted to the project.
* Geometry/setup tools are thin, generated pass-throughs whose descriptions are
  the API docstrings (`api_catalog.json`, dumped by
  `scripts/dump_api_catalog.py` under FreeCADCmd). The server adds: the busy
  guard, dimension checks for `"=EXPR"` arguments, automatic archiving, logging,
  and activation of the project's document before every call.

## Threads and long operations

* MCP tool handlers run in worker threads (MCP SDK 2.x).
* `start_run` returns immediately; a background thread exports the job (RPC
  call that can take minutes), writes the fingerprint, then launches the console.
  During the export the model is **locked**: model-changing tools are refused.
* Port matrix: one export (drive folders), then the drives run sequentially, each
  in its own console.
* Sweep: per point set PARAMS → sync → export → run → wait → export results;
  PARAMS.md restored at the end; the model is locked for the whole sweep.
* Progress is read from files (`run_state.json`, `run.log`, `exit.json`), so a
  running solve survives an MCP server restart; the console wrapper breaks away
  from the server's job so a restart does not kill it. Orchestration (job export,
  matrix drive sequencing, sweeps) lives in server threads registered in
  `ctx.active_jobs`; only registered jobs and live solver processes count as
  *active* for archiving, and work interrupted by a restart is reported failed.
* The bridge drops a queued call whose caller already timed out, so a stale
  request never runs late against a different document.

## Versions

* `bridge_info` reports the workbench version (`wavesim_gui.__version__`), the
  bridge protocol and the scripting `API_VERSION`; the server refuses a mismatch
  (`rpc_client.EXPECTED_API_VERSION`).
* `api_catalog.json` records the API version it was dumped from (checked by the
  test suite).

## Security model

* Loopback only (both sides refuse other hosts), shared token (constant-time
  compare), token stored in FreeCAD's `wavesim_settings.json` and optionally in
  the agent config (otherwise read from FreeCAD's settings on the same machine).
* Whitelist dispatch, JSON arguments validated against the function signature,
  underscore/`progress` arguments refused.
* No code execution and no generic file write anywhere in the chain.
