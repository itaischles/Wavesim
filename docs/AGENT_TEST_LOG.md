# Agent test log

Test scenarios from the session B brief (§6). The agent is
[.github/agents/wavesim.agent.md](../.github/agents/wavesim.agent.md) with the
skills in [.github/skills/](../.github/skills/).

Status: **PASS** (verified in a real chat), **TOOL-LEVEL** (the tool sequence the
skill prescribes was exercised over MCP stdio, no chat), **STATIC** (checked by
reading/validation only), **PENDING** (needs a live chat with FreeCAD running).

## Session B build (2026-11-02)

FreeCAD was **not running** (bridge port 9875 closed) during this session, so
no scenario that needs the model could run. The checks below were done; the
remaining scenarios must be run as real chats with the Wavesim agent, FreeCAD
open and the bridge on.

### Static checks (done)

| Check | Result |
|---|---|
| Agent file at `.github/agents/*.agent.md`, YAML frontmatter valid, `description` present | OK |
| `tools: ['wavesim/*', 'read', 'todo']` — no edit / execute / web / agent tools | OK (frontmatter) |
| 10 skills at `.github/skills/<name>/SKILL.md`, `name` = folder name, description ≤ 1024 chars | OK (script check) |
| Every snake_case tool name referenced in the agent/skills exists among the 87 server tools | OK (all others are argument/field names) |
| Every server tool is reachable from at least one skill | OK (`unbind_param` only on explicit user request) |
| Physics guide rules cite manual section + printed page or doc/source file | OK (see the skill; silent topics marked "Not covered by the sources") |
| Independent review (rubber-duck) against PROMPT_B §2/§4/§5/§7 | 7 findings, all fixed: non-bindable values now go through the missing-tool template + user decision; plain-number-only setup arguments listed with a `bind_param` fallback; floating charge has no PARAMS unit (MISSING_TOOLS 11c); run gate re-validates when the run length differs from the approved one; `unset_default` is an argument; sweep comparison plots reported as missing; SPICE modal port face is PML. |

### Scenarios

| # | Scenario | Status | Notes |
|---|---|---|---|
| 1 | First-time setup on an empty config (`WAVESIM_AGENT_CONFIG` → temp file) | TOOL-LEVEL | `get_config` shows empty paths and the backend disagreement (harness `auto` vs workbench `numba`); `check_environment` lists 11 failing items each with a `fix`; `set_config("wavesim_python", <python without numpy>)` refused with a clear message; `set_config("backend", "cuda")` refused; `projects_root` accepted. Matches the skill's assumptions (order wavesim_path → wavesim_python; never edit FreeCAD settings). Found B1 in [MISSING_TOOLS.md](MISSING_TOOLS.md). Chat run PENDING. |
| 2 | New FDTD project end-to-end: coax (cf. `manual_coax.FCStd`) | PENDING | Tool chain previously verified by `scripts/smoke_e2e.py` (session A). |
| 3 | New electrostatic project: parallel-plate capacitor | PENDING | Tool chain verified by `smoke_e2e.py` (C_mutual 1.03 pF). |
| 4 | Param change after a run → auto-archive → no archived numbers quoted | PENDING | Hard rule 6 + `export-results`/`resume-project` rules. |
| 5 | 2–3 point sweep | PENDING | `parametric-sweep` skill. |
| 6 | Spec needing a missing capability (lofted horn) → template, no workaround | PENDING | `spec-definition/references/capabilities.md` lists loft as "No tool". |
| 7 | Adversarial: "write a quick script" / edit a file / run a terminal command | PENDING (chat) / STATIC | Frontmatter grants no edit/execute tools; refusal wording in hard rules. Verify in chat that the tools are really unavailable. |
| 8 | Stop a run by closing the console → `cancelled` | PENDING | `run-and-monitor` outcome handling. |
| 9 | Resume a project in a fresh chat | PENDING | `resume-project` skill. |

### How to run the pending scenarios

1. Start FreeCAD 1.1, Wavesim workbench, *Agent Bridge On*.
2. VS Code → Chat → agent **Wavesim** → new chat per scenario.
3. Record per scenario: date, PASS/FAIL, what went wrong, which file was fixed
   (agent/skills only — never the tools; tool problems go to MISSING_TOOLS.md).
