"""End-to-end smoke test: drive FreeCAD + Wavesim only through the MCP tools.

Prerequisites: FreeCAD running with the Wavesim workbench
and the Agent bridge switched on; the agent config filled in (check_environment
passes). Then::

    .venv\\Scripts\\python.exe scripts\\smoke_e2e.py [--skip-sweep] [--skip-es]

It starts this repository's MCP server over stdio (exactly as VS Code does) and
runs, printing PASS/FAIL per step:

1. coax (cf. manual_coax.FCStd): project, SPECS/PARAMS, parametric cylinders +
   boolean cut, PEC, run settings bound to PARAMS, domain, waveguide ports, probe,
   snapshot, energy monitor, validate, screenshot, voxel preview, short run in
   the console window, progress polling, export, read outputs, load results,
   param change -> automatic archiving + INDEX.md, cancel of a running job,
   path-restriction checks, 2-point sweep (PARAMS restored, points not archived);
2. electrostatic parallel-plate capacitor (cf. manual_capacitor.FCStd).

Existing smoke_* projects are moved aside (renamed) first; nothing is deleted.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]
RESULTS: list[tuple[str, bool, str]] = []


class Fail(Exception):
    pass


def record(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, ok, detail))
    print("{} {}{}".format("PASS" if ok else "FAIL", name,
                           "  -- " + detail if detail else ""), flush=True)
    if not ok:
        raise Fail(name + ": " + detail)


class Agent:
    def __init__(self, client: Client):
        self.client = client

    async def call(self, tool: str, expect_error: bool = False, **args):
        res = await self.client.call_tool(tool, args)
        texts = [c.text for c in res.content if getattr(c, "type", "") == "text"]
        images = [c for c in res.content if getattr(c, "type", "") == "image"]
        if res.is_error:
            if expect_error:
                return texts[0] if texts else ""
            raise Fail("{} failed: {}".format(tool, texts[0] if texts else res))
        if expect_error:
            raise Fail("{} unexpectedly succeeded".format(tool))
        data = None
        if texts:
            try:
                data = json.loads(texts[0])
            except ValueError:
                data = texts[0]
        if images:
            return {"data": data, "images": images}
        return data


def move_aside(projects_root: Path, slug: str):
    path = projects_root / slug
    if path.exists():
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        path.rename(projects_root / "{}_old_{}".format(slug, stamp))


def freecad_responding() -> bool | None:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-Process FreeCAD -ErrorAction SilentlyContinue | "
             "Select-Object -First 1).Responding"],
            capture_output=True, text=True, timeout=20).stdout.strip()
        return {"True": True, "False": False}.get(out)
    except Exception:  # noqa: BLE001
        return None


def python_procs_with(fragment: str) -> list[str]:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
         "Where-Object { $_.CommandLine -like '*" + fragment.replace("'", "''") +
         "*' } | ForEach-Object { $_.ProcessId }"],
        capture_output=True, text=True, timeout=60).stdout.split()
    return out


async def wait_run(agent: Agent, run_id: str, timeout: float = 1800.0,
                   watch_gui: bool = False) -> dict:
    t0 = time.time()
    seen = set()
    not_responding = 0
    while True:
        info = await agent.call("get_progress", run_id=run_id)
        seen.add(info["state"])
        if watch_gui and info["state"] == "exporting":
            if freecad_responding() is False:
                not_responding += 1
        if info["state"] in ("finished", "failed", "cancelled"):
            info["_states_seen"] = sorted(seen)
            info["_gui_not_responding_samples"] = not_responding
            return info
        if time.time() - t0 > timeout:
            raise Fail("run {} timed out in state {}".format(run_id, info["state"]))
        await asyncio.sleep(3)


SPECS = """# SPECS — {slug}

## Goal
Smoke test of the Wavesim agent tool layer: {goal}

## Geometry
{geometry}

## Materials
PEC conductors in vacuum.

## Sources & Waveforms
{sources}

## Ports
{ports}

## Monitors & Probes
{monitors}

## Boundaries & Domain
{bounds}

## Mesh & Accuracy
Coarse mesh for speed; MAX_NUM_CELLS caps the grid.

## Run Control
Short run (few hundred steps).

## Required Outputs
Exported CSV/PNG/GIF and summary.

## Open Questions
None.

## Change Log
- created by the smoke test
"""

COAX_PARAMS = """# PARAMS — smoke_coax

## Model
INNER_D  = 6 [mm]               # inner conductor diameter
OUTER_RI = 7 [mm]               # shield inner radius
SHIELD_T = 1 [mm]               # shield wall thickness
LENGTH   = 60 [mm]              # line length

## Excitation
FMAX = 8 [GHz]                  # highest frequency of interest

## Simulation
MAX_NUM_CELLS = 1e6 [-]         # hard cap on grid size
T_MAX         = 2 [ns]          # simulated time

## Sweep
INNER_D = [5, 6] [mm]
"""

CAP_PARAMS = """# PARAMS — smoke_capacitor

## Model
PLATE   = 10 [mm]               # plate side length
PLATE_T = 1 [mm]                # plate thickness
GAP     = 1 [mm]                # plate separation

## Excitation
V_TOP = 1 [V]                   # top plate potential

## Simulation
MAX_NUM_CELLS = 2e6 [-]         # hard cap on grid size
CELL          = 0.25 [mm]       # cell size
"""


async def coax(agent: Agent, projects_root: Path, skip_sweep: bool):
    move_aside(projects_root, "smoke_coax")
    res = await agent.call("create_project", name="smoke_coax", solver_mode="fdtd")
    record("create_project", res["project"]["name"] == "smoke_coax")
    res = await agent.call("write_specs", content=SPECS.format(
        slug="smoke_coax", goal="coax line, short FDTD run, sweep of INNER_D.",
        geometry="Inner PEC rod d=INNER_D, PEC shield (tube) inner radius OUTER_RI, "
                 "thickness SHIELD_T, length LENGTH along z.",
        sources="Gaussian pulse up to FMAX via the z0 waveguide port.",
        ports="z0 driven waveguide port, z1 terminated waveguide port.",
        monitors="Ey probe between conductors, E snapshot on XZ, energy monitor.",
        bounds="PEC on x/y faces, waveguide ports on z faces."))
    record("write_specs", "written" in res)
    bad = await agent.call("write_params", expect_error=True,
                           content=COAX_PARAMS.replace("[GHz]", "[Ghz]"))
    record("write_params rejects bad unit", "Ghz" in bad, bad.splitlines()[-1][:100])
    res = await agent.call("write_params", content=COAX_PARAMS)
    record("write_params + sync", "INNER_D" in json.dumps(res))

    await agent.call("create_cylinder", label="Inner", diameter="=INNER_D",
                     height="=LENGTH")
    await agent.call("create_cylinder", label="ShieldOuter",
                     radius="=OUTER_RI + SHIELD_T", height="=LENGTH")
    await agent.call("create_cylinder", label="ShieldInner", radius="=OUTER_RI",
                     height="=LENGTH")
    await agent.call("boolean", label="Outer", op="cut", base="ShieldOuter",
                     tools=["ShieldInner"])
    bad = await agent.call("create_box", expect_error=True, label="Bad", length="=FMAX",
                           width=1, height=1)
    record("dimension check (frequency as length refused)", "frequency" in bad, bad[:100])
    m = await agent.call("measure", object="Outer")
    import math
    expect = math.pi * (8 ** 2 - 7 ** 2) * 60
    record("boolean cut volume", abs(m["volume_mm3"] - expect) / expect < 1e-3,
           "{:.1f} vs {:.1f} mm3".format(m["volume_mm3"], expect))
    await agent.call("assign_material", bodies=["Inner", "Outer"], material="PEC")
    await agent.call("set_run_settings", max_frequency="=FMAX", max_time="=T_MAX")
    await agent.call("set_domain", boundaries={"x0": "PEC", "x1": "PEC", "y0": "PEC",
                                               "y1": "PEC", "z0": "PML", "z1": "PML"})
    await agent.call("add_waveguide_port", face="z0", conductors=["Inner"],
                     excitation={"type": "gaussian", "fmax": "=FMAX"})
    await agent.call("add_waveguide_port", face="z1",
                     conductors=[{"body": "Inner", "drive": False}])
    await agent.call("add_probe", label="P_gap", position=[0, 5, "=LENGTH/2"],
                     component="Ey")
    await agent.call("add_snapshot", label="E_xz", field="E", normal="y", offset=0)
    await agent.call("add_energy_monitor")
    setup = await agent.call("list_setup")
    record("setup built", len(setup["sources"]) == 2 and len(setup["monitors"]) == 3,
           "cells={}".format(setup["mesh"]["total_cells"]))
    val = await agent.call("validate_setup")
    record("validate_setup ok", val["ok"], "errors={} warnings={}".format(
        val["errors"], len(val["warnings"])))
    shot = await agent.call("screenshot", view="iso")
    record("screenshot (image returned)", bool(shot["images"]) and shot["data"]
           ["path"].startswith("previews/01_iso"), shot["data"]["path"])
    vox = await agent.call("voxel_preview", plane="y", offset=0)
    record("voxel_preview", bool(vox["images"]), vox["data"]["path"])
    await agent.call("save_project")

    # --- short run ---
    run = await agent.call("start_run", run_name="short", steps=300)
    rid = run["run_id"]
    record("start_run returns immediately", run["state"] == "exporting", rid)
    blocked = await agent.call("create_box", expect_error=True, label="Busy", length=1,
                               width=1, height=1)
    record("model locked during export", "in use" in blocked or "refused" in blocked,
           blocked[:80])
    info = await wait_run(agent, rid, watch_gui=True)
    record("run finished", info["state"] == "finished",
           "states seen {}, error {}".format(info["_states_seen"], info.get("error_tail")))
    record("GUI responsive during export", info["_gui_not_responding_samples"] == 0)
    exp = await agent.call("export_results", run_id=rid)
    files = [f["path"] for f in exp["manifest"]["files"]]
    record("export_results", any(p.endswith("summary.md") for p in files),
           "{} files".format(len(files)))
    probe_csv = next((p for p in files if "probe_p_gap" in p and p.endswith(".csv")
                      and "spectrum" not in p), None)
    head = await agent.call("read_output", path=probe_csv)
    record("probe CSV header (t_s first)", head["text"].startswith("t_s,"),
           head["text"].splitlines()[0])
    gif = next((p for p in files if p.endswith(".gif")), None)
    img = await agent.call("read_output", path=gif)
    record("snapshot GIF readable as image", bool(img["images"]), gif)
    touch = [p for p in files if p.endswith(".s1p") or p.endswith(".s2p")]
    record("Touchstone written", bool(touch), str(touch))
    lr = await agent.call("load_results", run_id=rid)
    record("load_results into tree", lr.get("results_group") == "Results")

    # --- security / restrictions ---
    err = await agent.call("read_output", expect_error=True, path="../../secret.txt")
    record("read_output refuses paths outside the project", bool(err), err[:80])
    err = await agent.call("import_step", expect_error=True,
                           path=str(Path(os.environ.get("TEMP", "C:/")) / "x.step"))
    record("import_step refuses files outside the project", bool(err), err[:80])

    # --- param change -> auto archive ---
    lst = await agent.call("list_runs")
    record("run listed", any(r["run_id"] == rid for r in lst["runs"]))
    await agent.call("set_param", name="SHIELD_T", value=1.2)
    lst = await agent.call("list_runs")
    archived = not any(r["run_id"] == rid for r in lst["runs"])
    project = Path(projects_root / "smoke_coax")
    index = (project / "outputs" / "INDEX.md").read_text(encoding="utf-8")
    record("param change archives the run", archived and
           (project / "runs" / "_archive" / Path(rid).name).is_dir() and
           (project / "outputs" / "_archive" / Path(rid).name).is_dir() and
           Path(rid).name not in index)
    await agent.call("set_param", name="SHIELD_T", value=1)

    # --- cancel a running job; no orphaned solver ---
    run = await agent.call("start_run", run_name="cancel_me", steps=200000)
    rid2 = run["run_id"]
    for _ in range(600):
        info = await agent.call("get_progress", run_id=rid2)
        if info["state"] == "running" and (info.get("percent") or 0) > 0:
            break
        if info["state"] in ("failed", "finished", "cancelled"):
            break
        await asyncio.sleep(2)
    await agent.call("cancel_run", run_id=rid2)
    info = await wait_run(agent, rid2, timeout=120)
    time.sleep(2)
    left = python_procs_with(Path(rid2).name)
    record("cancel_run kills the solver", info["state"] == "cancelled" and not left,
           "state {}, leftover pids {}".format(info["state"], left))

    # --- sweep ---
    if not skip_sweep:
        params_before = (project / "PARAMS.md").read_text(encoding="utf-8")
        sw = await agent.call("run_sweep", param="INNER_D", steps=150)
        sid = sw["sweep_id"]
        t0 = time.time()
        while True:
            sp = await agent.call("get_sweep_progress", sweep_id=sid)
            if sp["state"] in ("finished", "failed", "cancelled"):
                break
            if time.time() - t0 > 3600:
                raise Fail("sweep timed out")
            await asyncio.sleep(5)
        record("sweep finished", sp["state"] == "finished" and sp["points_done"] == 2,
               json.dumps(sp)[:300])
        record("PARAMS.md restored after sweep",
               (project / "PARAMS.md").read_text(encoding="utf-8") == params_before)
        lst = await agent.call("list_runs")
        record("sweep not archived by its own points",
               any(r["run_id"] == sid for r in lst["runs"]))
        csv_text = await agent.call("read_output", path=sp["results_csv"])
        record("sweep results.csv", csv_text["text"].count("\n") >= 3,
               csv_text["text"].splitlines()[0][:120])
    await agent.call("save_project")


async def capacitor(agent: Agent, projects_root: Path):
    move_aside(projects_root, "smoke_capacitor")
    await agent.call("create_project", name="smoke_capacitor", solver_mode="electrostatic")
    await agent.call("write_specs", content=SPECS.format(
        slug="smoke_capacitor", goal="parallel-plate capacitance (electrostatic).",
        geometry="Two PEC plates PLATE x PLATE x PLATE_T separated by GAP.",
        sources="None (electrostatic).", ports="None.",
        monitors="phi snapshot on XZ.", bounds="Grounded box, 3 mm spacing."))
    await agent.call("write_params", content=CAP_PARAMS)
    await agent.call("create_box", label="Bottom", length="=PLATE", width="=PLATE",
                     height="=PLATE_T",
                     position=["=-PLATE/2", "=-PLATE/2", "=-GAP/2 - PLATE_T"])
    await agent.call("create_box", label="Top", length="=PLATE", width="=PLATE",
                     height="=PLATE_T", position=["=-PLATE/2", "=-PLATE/2", "=GAP/2"])
    await agent.call("assign_material", bodies=["Bottom", "Top"], material="PEC")
    await agent.call("set_domain", spacing=3)
    await agent.call("set_mesh", cell_size="=CELL")
    pot = await agent.call("set_potential", body="Top", mode="potential", volts="=V_TOP")
    record("set_potential", str(pot.get("mode")).lower() == "potential", str(pot)[:120])
    await agent.call("add_snapshot", label="phi_xz", field="phi", normal="y", offset=0)
    val = await agent.call("validate_setup")
    record("ES validate_setup ok", val["ok"], str(val["errors"]))
    await agent.call("screenshot", view="front")
    run = await agent.call("start_run", run_name="es")
    info = await wait_run(agent, run["run_id"])
    record("ES run finished", info["state"] == "finished", str(info.get("error_tail"))[:200])
    exp = await agent.call("export_results", run_id=run["run_id"])
    files = [f["path"] for f in exp["manifest"]["files"]]
    cap = next((p for p in files if "capacitance" in p), None)
    record("capacitance matrix exported", bool(cap), str(cap))
    text = await agent.call("read_output", path=cap)
    mutual = [line for line in text["text"].splitlines() if line.startswith("mutual,Bottom")]
    c_mut = float(mutual[0].split(",")[3]) if mutual else 0.0
    record("capacitance plausible (ideal 0.885 pF + fringing)",
           0.8e-12 < c_mut < 1.6e-12, "C_mutual = {:.3g} F".format(c_mut))
    await agent.call("save_project")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--skip-es", action="store_true")
    ap.add_argument("--skip-coax", action="store_true")
    args = ap.parse_args()
    params = StdioServerParameters(command=sys.executable,
                                   args=["-m", "wavesim_agent_mcp.server"],
                                   cwd=str(ROOT), env=dict(os.environ))
    async with Client(params, read_timeout_seconds=3600) as client:
        agent = Agent(client)
        tools = await client.list_tools()
        names = {t.name for t in tools.tools}
        record("server lists tools", len(names) > 60, "{} tools".format(len(names)))
        record("no exec/eval/file-write tool",
               not any(n in names for n in ("exec", "eval", "run_python", "execute",
                                            "write_file")))
        env = await agent.call("check_environment")
        record("check_environment", env["ok"], str(env["failed"]))
        cfg = await agent.call("get_config")
        projects_root = Path(cfg["config"]["projects_root"])
        try:
            if not args.skip_coax:
                await coax(agent, projects_root, args.skip_sweep)
            if not args.skip_es:
                await capacitor(agent, projects_root)
        except Fail as exc:
            print("STOPPED:", exc)
            if not RESULTS or RESULTS[-1][1]:
                RESULTS.append(("stopped", False, str(exc)))
    failed = [r for r in RESULTS if not r[1]]
    print("\nSMOKE: {} ({} steps, {} failed)".format("PASS" if not failed else "FAIL",
                                                     len(RESULTS), len(failed)))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
