---
name: first-time-setup
description: 'Guided, step-by-step first-time configuration of the Wavesim agent (FreeCAD path, Wavesim workbench with the Agent bridge, Agent bridge on/off, Wavesim repository, Wavesim Python interpreter, projects root, solver backend, optional ngspice/ffmpeg). Use when the user asks to set up or reconfigure Wavesim, when get_config shows empty or invalid values, or when check_environment reports failing required items.'
---

# First-time setup

## When to use
- The user asks to set up / configure / reconfigure the Wavesim agent.
- `get_config` shows empty paths, or `check_environment` returns `ok: false`.
- A tool fails with "The FreeCAD Agent bridge is not reachable" or
  `[AuthError]` / `[VersionMismatch]`.

## Rules for this skill
- **One topic per step.** Explain in one or two sentences *why* the item is
  needed, propose a value when a tool already reports one, and let the user
  confirm or correct it. Never guess a path — ask.
- Configuration is written **only** with `set_config(key, value)`. It validates
  before saving; if `ok` is false, show `message` and ask again.
- `wavesim_path` must be set **before** `wavesim_python` (the interpreter check
  imports `wavesim` from it).
- **Never change FreeCAD's own settings.** If `check_environment` reports
  "Agent config agrees with workbench settings" as failing, show both values and
  let the user decide which to keep (change our config with `set_config`, or the
  user changes FreeCAD's *Wavesim → Settings* themselves).
- No scripts, no terminal commands for the user to paste. Installing software
  (FreeCAD, Python packages, git checkout of the branch) is the user's job; you
  only say *what* is needed and verify the result with `check_environment`.

## Procedure

1. **Welcome + overview.** Say what will be configured (the list below), that it
   takes a few minutes, and that the values are stored in the agent config
   (`get_config` shows its location). Call `get_config` and `check_environment`
   once to see what is already fine; skip steps whose item already passes
   (mention them as "already OK").
2. **FreeCAD** (`freecad_bin`): FreeCAD 1.1's `bin` folder. Why: the agent checks
   the installation and the version. → `set_config("freecad_bin", ...)`.
3. **Wavesim workbench** (`workbench_path`): normally
   `%APPDATA%\FreeCAD\v1-1\Mod\wavesim` (legacy `wavesim-workbench` remains
   supported). Why: runs are started and
   exported with the workbench's `runner.py` / `exporter.py`. It must be a
   current `master` of Wavesim-FreeCAD-Workbench (it contains the scripting API
   and the Agent bridge; older checkouts lack `bridge.py` / `exporter.py`, which
   `check_environment` reports). If it is outdated, ask the user to update it
   (git pull in that folder) — you do not run it.
4. **Agent bridge in FreeCAD.** Why: every model tool talks to the live FreeCAD
   window through it. Ask the user to start FreeCAD, switch to the Wavesim
   workbench and press *Agent Bridge On/Off* (the chain-link icon next to
   *Settings*; the status bar then shows
   *Agent bridge: ON (127.0.0.1:9875)*). Recommend ticking *Wavesim → Settings →
   Start the Agent bridge when FreeCAD starts*.
   - Token: leave `rpc_token` empty — it is read automatically from FreeCAD's
     settings on this machine. Only if `check_environment` reports a token
     problem *and* the user moved FreeCAD's settings, ask them to copy the token
     from *Wavesim → Settings → Agent bridge* and set it with
     `set_config("rpc_token", ...)`.
   - Port: only if the user changed it in FreeCAD → `set_config("rpc_port", N)`.
5. **Wavesim repository** (`wavesim_path`): the folder that contains the
   `wavesim/` package, normally the workbench's bundled `kernel` folder
   (`<workbench_path>\kernel`). Why: the solver code. → `set_config`.
6. **Wavesim Python** (`wavesim_python`): the interpreter (conda env or venv
   `python.exe`) that has `numpy scipy numba matplotlib pillow` and can import
   `wavesim`. Why: runs execute in it, in a visible console window.
   → `set_config`; then `check_environment` and read the
   "Wavesim Python imports ..." items. If a package is missing, tell the user
   which one(s) to install into that environment (they do it; you do not provide
   a command to paste unless they ask how — then name the package only).
7. **Projects root** (`projects_root`): a writable folder where every project gets
   its own subfolder. Briefly explain the layout: `SPECS.md`, `PARAMS.md`,
   `model/`, `previews/`, `runs/`, `sweeps/`, `outputs/`, `log/` — all created by
   the tools. → `set_config`.
8. **Solver backend** (`backend`): `auto` (Proposal: default, picks numba when
   available), `numba` or `numpy`. CUDA is not offered (removed from Wavesim even
   though FreeCAD's Settings dialog still lists it). → `set_config`.
9. **Optional extras** (do not block):
   - SPICE co-simulation ports: PySpice in the Wavesim Python + the ngspice DLL →
     `set_config("ngspice_dll", ...)`. Only if the user needs SPICE ports.
   - MP4 animations: `ffmpeg` on PATH (GIFs work without it).
10. **Verify.** `check_environment`. For each failing **required** item, show its
    `detail` and `fix` hint and walk through it (back to the matching step).
    Optional items (SPICE, ffmpeg, CUDA "not applicable") never block.
11. **Summary.** `get_config` → show a compact table of the final configuration
    (token hidden), and which optional features are available.

## Exit condition
`check_environment` returns `ok: true` (all required items pass).

## Next
Ask: start a **new project** (skill `new-project`) or **resume** one
(skill `resume-project`)?
