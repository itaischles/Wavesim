# Wavesim AI Agent

An AI agent for VS Code (GitHub Copilot agent mode, or Claude Code) that drives an
electromagnetic simulation workflow — specification ↔ CAD → setup → run →
results — in the user's **live FreeCAD window** with the Wavesim
FDTD/electrostatic solver and its FreeCAD workbench. It consists of the custom
**Wavesim** agent and its skills ([.github/](.github/)) and the MCP tool server
`wavesim_agent_mcp`. The agent works only through a curated set of MCP tools: it
never runs code and never writes arbitrary files.

This is the `agent/` component of the combined Wavesim repository, alongside
the solver (`solver/`) and the FreeCAD workbench with the Agent bridge (repository
root).

```
VS Code chat ──MCP stdio──► wavesim_agent_mcp ──XML-RPC 127.0.0.1──► FreeCAD + Wavesim workbench (Agent bridge)
                                   └──subprocess──► runner.py / exporter.py in the Wavesim Python (visible console)
```

See [ARCHITECTURE.md](../docs/agent/ARCHITECTURE.md) for details and
[TOOLS.md](../docs/agent/TOOLS.md) for the tool catalogue. All agent
documentation is in the repository's [docs/agent](../docs/agent/) folder.

## Requirements

* Windows 10/11.
* **FreeCAD 1.1** (bundled Python 3.11).
* The **Wavesim workbench** (current `master`, which includes the scripting API
  and the Agent bridge), installed as
  `%APPDATA%\FreeCAD\v1-1\Mod\wavesim`.
* A Python (≥ 3.10) with `numpy scipy numba matplotlib pillow` for the solver
  bundled under `solver/` (the "Wavesim Python"; the workbench's Settings dialog
  calls it *Solver Python interpreter*). Optional: `PySpice` + ngspice for SPICE
  ports, `ffmpeg` on PATH for MP4 animations.
* Python ≥ 3.10 for this repository's MCP server (a venv;
  [uv](https://docs.astral.sh/uv/) recommended) and VS Code with GitHub Copilot.

## Setup

1. **Workbench** (clone it into FreeCAD's Mod folder, or update an existing one):
   ```powershell
   git clone https://github.com/itaischles/Wavesim "$env:APPDATA\FreeCAD\v1-1\Mod\wavesim"
   # existing clone:
   cd $env:APPDATA\FreeCAD\v1-1\Mod\wavesim; git checkout master; git pull
   ```
2. **Wavesim Python** (if not done yet):
   ```powershell
   <wavesim python> -m pip install numpy scipy numba matplotlib pillow
   ```
   In FreeCAD: *Wavesim → Settings* → set the solver Python (the solver path
   defaults to the bundled `solver/`).
3. **MCP server venv:**
   ```powershell
   cd <workbench>\agent
   uv venv --python 3.12 .venv
   uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
   ```
   (or `python -m venv .venv; .venv\Scripts\pip install -e ".[dev]"`).
4. **Agent config** — `%APPDATA%\wavesim-agent\config.json` (override the path
   with the `WAVESIM_AGENT_CONFIG` environment variable). Copy
   [config.example.json](config.example.json) and fill in your paths, or let the
   agent do it with `set_config` during first-time setup:

   | key | meaning |
   |---|---|
   | `freecad_bin` | FreeCAD's `bin` folder |
   | `workbench_path` | the Wavesim repository folder in `Mod` (contains `solver\runner.py`) |
   | `solver_path` | the folder containing `wavesim_solver/`; leave empty for the bundled `<workbench_path>\solver` |
   | `wavesim_python` | the Wavesim Python executable |
   | `projects_root` | folder for agent projects |
   | `rpc_host` / `rpc_port` | always `127.0.0.1` / default `9875` |
   | `rpc_token` | leave empty to use the token FreeCAD stores in its Wavesim settings |
   | `backend` | `auto`, `numba` or `numpy` |
   | `ngspice_dll` | optional, for SPICE ports |

5. **Enable the Agent bridge** in FreeCAD: switch to the Wavesim workbench and
   press *Agent Bridge On/Off* (next to *Settings*). The status bar shows
   **Agent bridge: ON (127.0.0.1:9875)**. In *Wavesim → Settings → Agent bridge*
   you can tick *Start the Agent bridge when FreeCAD starts*, change the port, and
   copy/regenerate the token.
6. **Register the MCP server in VS Code:** open the repository's `agent` folder
   (not the repository root) as the workspace —
   [.vscode/mcp.json](.vscode/mcp.json) registers the `wavesim` server
   (`${workspaceFolder}/.venv/Scripts/python.exe -m wavesim_agent_mcp.server`,
   stdio). Start it from the MCP view or the chat tools picker. To use it from
   another workspace, add the same entry to that workspace's `.vscode/mcp.json`
   (with absolute paths) or to your user MCP configuration.
   **Claude Code:** [.mcp.json](.mcp.json) registers the same server; Claude
   Code asks once to approve it when you open this folder (`/mcp` shows its
   status). Claude Code starts it from this folder, so the relative venv path
   works only with this folder open as the workspace.
7. In chat, ask the agent to run `check_environment`; every required item should
   pass.

## Using the agent

The repository ships a custom Copilot agent, **Wavesim**
([.github/agents/wavesim.agent.md](.github/agents/wavesim.agent.md)), with skills
for every phase in [.github/skills/](.github/skills/) (first-time setup, new
project, specification iterated with the live model build, setup, run, results,
sweeps, resume, and a cited physics guide). Pick **Wavesim** in the Chat view's
agent picker with FreeCAD open and the Agent bridge on. The agent can only use
the `wavesim` MCP tools (plus read-only access to load its skills).

**Claude Code:** open this folder, start a new Claude Code chat and type
`/wavesim` (optionally followed by your request, e.g. `/wavesim resume coax`).
The [wavesim skill](.claude/skills/wavesim/SKILL.md) loads the same agent file
and skills from `.github/` and maps the Copilot specifics to Claude Code. Claude
Code itself has file-edit and terminal tools; the agent's rules forbid using
them, but unlike Copilot this is not enforced by a tool list.

See [USING_THE_AGENT.md](../docs/agent/USING_THE_AGENT.md) for the user guide,
[AGENT_TEST_LOG.md](../docs/agent/AGENT_TEST_LOG.md) for the test scenarios and
[MISSING_TOOLS.md](../docs/agent/MISSING_TOOLS.md) for known tool gaps.

## Tests

```powershell
# MCP server unit tests (no FreeCAD needed)
.venv\Scripts\python.exe -m pytest -q
# + console launcher integration tests (opens console windows, runs the solver)
$env:WAVESIM_RUN_INTEGRATION=1; .venv\Scripts\python.exe -m pytest -q tests\test_runs.py
# workbench API tests (headless FreeCAD)
cd $env:APPDATA\FreeCAD\v1-1\Mod\wavesim
& "<FreeCAD>\bin\freecadcmd.exe" tests\run_api_tests.py      # ends with "API TESTS: OK"
# exporter gate (Wavesim Python)
<wavesim python> tools\check_exporter.py
# end-to-end smoke test: FreeCAD GUI open with the bridge on
.venv\Scripts\python.exe scripts\smoke_e2e.py
```

## Maintenance

* After changing the workbench scripting API: re-dump the catalog with
  `"<FreeCAD>\bin\freecadcmd.exe" scripts\dump_api_catalog.py`, then regenerate the
  tool reference with `.venv\Scripts\python.exe scripts\gen_tools_doc.py`.
* Bump `API_VERSION` (workbench `api_common.py`) and
  `EXPECTED_API_VERSION` (`rpc_client.py`) together on incompatible changes.

## Documentation

* [TOOLS.md](../docs/agent/TOOLS.md) — every tool: purpose, arguments with units,
  returns, errors, example call.
* [PARAMS_FORMAT.md](../docs/agent/PARAMS_FORMAT.md) — PARAMS.md syntax, units,
  expressions, sync and binding.
* [PROJECT_LAYOUT.md](../docs/agent/PROJECT_LAYOUT.md) — project folders, run files,
  fingerprints and automatic archiving.
* [OUTPUT_FORMATS.md](../docs/agent/OUTPUT_FORMATS.md) — exported results.
* [ARCHITECTURE.md](../docs/agent/ARCHITECTURE.md) — components, threads, security.
* [USING_THE_AGENT.md](../docs/agent/USING_THE_AGENT.md) — user guide for the Wavesim
  agent.
* [MISSING_TOOLS.md](../docs/agent/MISSING_TOOLS.md) — missing tools and known
  limitations.
* [AGENT_TEST_LOG.md](../docs/agent/AGENT_TEST_LOG.md) — agent acceptance scenarios.
