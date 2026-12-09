# Using the Wavesim agent

The **Wavesim** agent is a custom VS Code Copilot agent that takes you from a
conversation to finished electromagnetic simulation results. It drives your
**live FreeCAD window** (Wavesim workbench) and the Wavesim solver **only through
the Wavesim MCP tools** — it never writes code, runs scripts or edits files other
than your project's `SPECS.md` / `PARAMS.md` and its own configuration.

## Before you start

1. Install and configure everything as described in the [README](../../agent/README.md)
   (venv, Wavesim workbench `master`, Wavesim Python).
2. Open the repository's `agent` folder (not the repository root) in VS Code.
   The `wavesim` MCP server is registered by
   [.vscode/mcp.json](../../agent/.vscode/mcp.json); start it from the MCP view or the
   chat tools picker if VS Code asks.
3. Start **FreeCAD 1.1**, switch to the Wavesim workbench and press
   **Agent Bridge On/Off** (chain-link icon next to *Settings*; status bar:
   *Agent bridge: ON (127.0.0.1:9875)*).
   Tip: *Wavesim → Settings → Start the Agent bridge when FreeCAD starts*.
4. In the Chat view, pick the agent **Wavesim** from the agent picker.

**With Claude Code instead of Copilot:** in step 2 the server is registered by
[.mcp.json](../../agent/.mcp.json) — approve `wavesim` when Claude Code asks (check with
`/mcp`). In step 4, start a new Claude Code chat in this folder and type
`/wavesim`, optionally followed by your request. The phase skills below are not
separate slash commands in Claude Code; just tell the agent what you want.

## What a session looks like

The agent always starts by checking the configuration and environment. Then:

| Phase | What happens | You decide |
|---|---|---|
| First-time setup | One item per step: FreeCAD, workbench, bridge, Wavesim repo, Wavesim Python, projects folder, backend, optional ngspice/ffmpeg. | Paths and preferences |
| New project | Short Q&A: name, goal, FDTD, electrostatic or magnetostatic, band, size, reference geometry, what you want to know. | Answers |
| Specification & model (iterative) | Open-ended discussion while the model is built **live in FreeCAD** step by step: each decision goes into SPECS.md/PARAMS.md, then the part is drawn (all dimensions bound to PARAMS), checked and shown as a screenshot, and you react. Physics defaults are marked **Proposal** with a cited rationale. Ends with *"I think the specification and the model are complete…"* | Each build step; **approve spec + model** |
| Setup | Materials, boundaries, mesh, sources/ports, monitors; `validate_setup` with cells, memory, runtime; voxel/cross-section previews. | **"Go"** to run |
| Run | The solver opens in a **separate console window** — closing it stops the run. Ask "status?" any time for percent/ETA. | Cancel or wait |
| Results | Export to `outputs/<run>/`, key plots in chat, numbers against your Required Outputs, results loaded into FreeCAD's tree. | Next step |
| Sweep | One parameter, explicit values, total runtime estimate first; PARAMS.md is restored afterwards. | **Approve the sweep** |
| Chain | Several saved models run together, joined at "chain interface" ports through wires and R/L/C; the netlist and the cost are shown first. | **Approve the wiring** |
| Resume | In any new chat: "resume <project>" — the agent reads SPECS/PARAMS/runs and tells you where things stand. | Where to continue |

Slash commands: every skill can also be started directly, e.g. `/new-project`,
`/resume-project`, `/parametric-sweep`, `/chain-simulations`,
`/wavesim-physics-guide`.

## Rules the agent follows

- **Tools only** — no code, scripts or terminal commands, even if you ask; it
  explains and offers the tool-based way instead.
- **PARAMS.md is the single source of truth** — every number is a named parameter
  with an explicit, case-sensitive unit (`MHz` ≠ `mHz`). Change values by asking
  the agent (it uses `set_param`), not by re-creating geometry.
- **Approval gates**: spec + model approved together before the simulation
  setup; an explicit "go" before every run and before sweeps.
- **Results integrity** — when you change the model or a parameter, outdated runs
  are archived automatically (`runs/_archive`, nothing is deleted); the agent only
  quotes current results and tells you when something was archived.
- **Missing capability** — reported as a "⚠ Missing tool" block; the agent does
  not work around it. Known gaps: [MISSING_TOOLS.md](MISSING_TOOLS.md).

## Your files

Everything lives in `<projects_root>/<project_slug>/` (see
[PROJECT_LAYOUT.md](PROJECT_LAYOUT.md)): `SPECS.md`, `PARAMS.md`,
`model/<slug>.FCStd`, `previews/`, `runs/`, `sweeps/`, `outputs/` (start with
`outputs/INDEX.md` and `outputs/<run>/summary.md`), `log/actions.jsonl` (every
tool call). Output formats: [OUTPUT_FORMATS.md](OUTPUT_FORMATS.md).

You can always inspect or undo in FreeCAD yourself (each agent action is one
Ctrl+Z step). If you edit PARAMS.md or the Params sheet by hand, tell the agent —
it re-syncs (the file wins).

## Tool access of the agent

The agent's frontmatter allows only `wavesim/*` (the MCP server), `read`
(needed so the agent can load its skill files; read-only) and `todo`. It has no
edit, terminal, code-execution or web tools.

## Troubleshooting

| Symptom | What to do |
|---|---|
| "The FreeCAD Agent bridge is not reachable" | Start FreeCAD, switch on *Agent Bridge On/Off*. |
| `[AuthError]` / `[VersionMismatch]` | Ask the agent to run the first-time setup check; update the workbench branch. |
| "The model is in use by …" | A run is exporting or a sweep runs; wait, ask "status?". |
| Run shows `cancelled` | The console window was closed or the run was cancelled — not an error. |
| Agent does not use a skill | Mention it: "use the setup-simulation skill", or start it with `/setup-simulation`. |
| Wavesim tools missing in chat | Start the `wavesim` MCP server (MCP view) and check `.venv` exists. |
