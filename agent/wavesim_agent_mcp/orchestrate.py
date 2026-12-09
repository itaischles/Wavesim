"""Background orchestration of runs, port-matrix runs and parameter sweeps.

``start_run`` returns as soon as the run folder exists; a worker thread then
exports the job from FreeCAD (voxelization -- the model is locked meanwhile),
writes ``fingerprint.json`` and ``PARAMS.snapshot.md`` and launches
``runner.py`` in a visible console (:mod:`runs`). Port-matrix runs and sweeps
chain the same steps sequentially in one thread.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import shutil
import threading
import traceback
from pathlib import Path
from typing import Any

from . import archive, fingerprint, params, progress, runs
from .context import AgentContext, ToolError

EXPORT_TIMEOUT_S = 3600.0


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json(path: Path, data: dict):
    runs.write_json_atomic(path, data)


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _env(ctx: AgentContext) -> dict:
    cfg = ctx.config()
    env = {}
    if cfg.get("ngspice_dll"):
        env["NGSPICE_LIBRARY_PATH"] = cfg["ngspice_dll"]
    return env


def _export(ctx: AgentContext, run_dir: Path, steps: int | None) -> dict:
    cfg = ctx.config()
    return ctx.call("export_job", _timeout=EXPORT_TIMEOUT_S, workdir=str(run_dir),
                    steps=steps, backend=cfg.get("backend") or None)


def _launch(ctx: AgentContext, run_dir: Path, title: str) -> int:
    return runs.launch(run_dir, ctx.require("solver_python"), ctx.runner_path(),
                       title, env=_env(ctx))


def _snapshot_params(ctx: AgentContext, run_dir: Path):
    try:
        shutil.copyfile(ctx.require_project().params_path, run_dir / "PARAMS.snapshot.md")
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# Single runs
# --------------------------------------------------------------------------- #

def prepare_run(ctx: AgentContext, run_name: str, steps: int | None,
                duration: Any | None) -> dict:
    """Synchronous checks before a run; returns the context for the worker."""
    project = ctx.require_project()
    ctx.guard_modify()
    sync = ctx.sync_params()
    if duration is not None:
        ctx.call("set_run_settings", max_time=duration)
    resolved = ctx.resolved_params()
    max_cells = None
    if "MAX_NUM_CELLS" in resolved and not resolved["MAX_NUM_CELLS"].is_string:
        max_cells = resolved["MAX_NUM_CELLS"].storage_value
    report = ctx.call("validate_setup", max_cells=max_cells)
    if not report.get("ok"):
        raise ToolError("validate_setup found errors; fix them before running:\n- " +
                        "\n- ".join(report.get("errors", [])))
    archived = ctx.auto_archive()
    run_dir = project.new_run_dir(run_name)
    return {"project": project, "run_dir": run_dir, "steps": steps,
            "validation": report, "archived": archived.get("archived", []),
            "drift": sync.get("drift", [])}


def start_run(ctx: AgentContext, run_name: str, steps: int | None = None,
              duration: Any | None = None) -> dict:
    prep = prepare_run(ctx, run_name, steps, duration)
    project, run_dir = prep["project"], prep["run_dir"]
    run_id = project.run_id(run_dir)
    mode = ctx.call("list_setup")["simulation"]["solver_mode"]
    runs.create_state(run_dir, run_id, kind="run", mode=mode, steps=steps,
                      solver=ctx.config().get("backend") or "auto")
    _snapshot_params(ctx, run_dir)
    ctx.set_busy("run", run_id, "exporting")
    ctx.job_started(run_id)

    def worker():
        try:
            try:
                fp = ctx.current_fingerprint()
                info = _export(ctx, run_dir, steps)
                fingerprint.save_fingerprint(run_dir / "fingerprint.json", fp)
                runs.update_state(run_dir, steps=info.get("steps"), mode=info.get("mode"),
                                  export_warnings=info.get("warnings", []),
                                  grid=info.get("grid"))
            except Exception as exc:  # noqa: BLE001
                cancelled = runs.read_state(run_dir).get("cancel_requested")
                runs.update_state(run_dir, state="cancelled" if cancelled else "failed",
                                  finished_at=_now(),
                                  error=None if cancelled else
                                  "job export failed: {}".format(exc))
                return
            finally:
                ctx.set_busy(None)
            if runs.read_state(run_dir).get("cancel_requested"):
                runs.update_state(run_dir, state="cancelled", finished_at=_now())
                return
            try:
                _launch(ctx, run_dir, "Wavesim run {}".format(run_id))
            except Exception as exc:  # noqa: BLE001
                runs.update_state(run_dir, state="failed", finished_at=_now(),
                                  error="launch failed: {}".format(exc))
        finally:
            ctx.job_finished(run_id)
            try:
                archive.regenerate_index(project)
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=worker, name="wavesim-run-" + run_dir.name,
                     daemon=True).start()
    return {"run_id": run_id, "state": "exporting", "run_dir": str(run_dir),
            "validation": prep["validation"], "archived_runs": prep["archived"],
            "params_drift": prep["drift"],
            "next": "Poll get_progress('{}') every ~10-30 s.".format(run_id)}

# --------------------------------------------------------------------------- #
# Chain runs
# --------------------------------------------------------------------------- #

def start_chain_run(ctx: AgentContext, run_name: str, chain: str | None = None) -> dict:
    """Validate a chain, export it into a new run folder and launch
    ``runner.py --chain`` there; returns as soon as the folder exists."""
    project = ctx.require_project()
    ctx.guard_modify()
    report = ctx.call("validate_chain", chain=chain)
    if not report.get("ok"):
        raise ToolError("validate_chain found errors; fix them before running:\n- " +
                        "\n- ".join(report.get("errors", [])))
    archived = ctx.auto_archive()
    run_dir = project.new_run_dir(run_name)
    run_id = project.run_id(run_dir)
    runs.create_state(run_dir, run_id, kind="chain", mode="chain",
                      steps=report.get("steps"),
                      solver=ctx.config().get("backend") or "auto")
    runs.update_state(run_dir, chain=chain)
    ctx.set_busy("run", run_id, "exporting")
    ctx.job_started(run_id)

    def worker():
        try:
            try:
                info = ctx.call("export_chain_job", _timeout=EXPORT_TIMEOUT_S,
                                chain=chain, workdir=str(run_dir))
                runs.update_state(run_dir, export_warnings=info.get("warnings", []),
                                  members=info.get("members"))
            except Exception as exc:  # noqa: BLE001
                cancelled = runs.read_state(run_dir).get("cancel_requested")
                runs.update_state(run_dir, state="cancelled" if cancelled else "failed",
                                  finished_at=_now(),
                                  error=None if cancelled else
                                  "chain export failed: {}".format(exc))
                return
            finally:
                ctx.set_busy(None)
            if runs.read_state(run_dir).get("cancel_requested"):
                runs.update_state(run_dir, state="cancelled", finished_at=_now())
                return
            try:
                runs.launch(run_dir, ctx.require("solver_python"), ctx.runner_path(),
                            "Wavesim chain {}".format(run_id), env=_env(ctx), chain=True)
            except Exception as exc:  # noqa: BLE001
                runs.update_state(run_dir, state="failed", finished_at=_now(),
                                  error="launch failed: {}".format(exc))
        finally:
            ctx.job_finished(run_id)
            try:
                archive.regenerate_index(project)
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=worker, name="wavesim-chain-" + run_dir.name,
                     daemon=True).start()
    return {"run_id": run_id, "state": "exporting", "run_dir": str(run_dir),
            "validation": report, "archived_runs": archived.get("archived", []),
            "next": "Poll get_progress('{}') every ~10-30 s.".format(run_id)}



def run_progress(ctx: AgentContext, run_id: str) -> dict:
    project = ctx.require_project()
    run_dir = project.run_dir(run_id)
    if not run_dir.is_dir():
        raise ToolError("Unknown run {!r} (see list_runs).".format(run_id))
    state = runs.read_state(run_dir)
    if state.get("kind") == "matrix":
        return matrix_progress(ctx, run_dir)
    _settle_orphan(ctx, run_id, run_dir, state)
    info = progress.get_progress(run_dir)
    if info["state"] == "exporting":
        try:
            st = ctx.rpc().status()
            pr = st.get("progress") or {}
            info["export_progress_percent"] = pr.get("percent")
            info["last_status"] = "exporting job (voxelizing in FreeCAD)"
        except Exception:  # noqa: BLE001
            pass
    if state.get("error"):
        info["error_tail"] = info.get("error_tail") or state["error"]
    for key in ("export_warnings", "grid"):
        if state.get(key):
            info[key] = state[key]
    info["run_id"] = run_id
    info.pop("summary", None) if info["state"] != "finished" else None
    return info


def _settle_orphan(ctx: AgentContext, run_id: str, run_dir: Path, state: dict):
    """A folder left 'exporting' with no live job (server restarted) is failed."""
    if state.get("state") == "exporting" and not ctx.job_active_for(run_id):
        runs.update_state(run_dir, state="cancelled" if state.get("cancel_requested")
                          else "failed", finished_at=_now(),
                          error=state.get("error") or
                          "job export was interrupted (the MCP server restarted)")


def cancel_run(ctx: AgentContext, run_id: str) -> dict:
    project = ctx.require_project()
    run_dir = project.run_dir(run_id)
    state = runs.read_state(run_dir)
    if not state:
        raise ToolError("Unknown run {!r}.".format(run_id))
    if state.get("kind") == "matrix":
        runs.update_state(run_dir, cancel_requested=True)
        if state.get("state") == "exporting" and ctx.job_active_for(run_id):
            try:
                ctx.rpc().cancel()
            except Exception:  # noqa: BLE001
                pass
        current = state.get("current_dir")
        if current:
            runs.cancel(current)
        if not ctx.job_active_for(run_id) and state.get("state") not in runs.TERMINAL_STATES:
            runs.update_state(run_dir, state="cancelled", finished_at=_now())
        return {"run_id": run_id, "state": "cancelling"}
    if state.get("state") == "exporting":
        runs.update_state(run_dir, cancel_requested=True)
        if ctx.job_active_for(run_id):
            try:
                ctx.rpc().cancel()
            except Exception:  # noqa: BLE001
                pass
            return {"run_id": run_id, "state": "cancelling (export)"}
        runs.update_state(run_dir, state="cancelled", finished_at=_now())
        return {"run_id": run_id, "state": "cancelled"}
    out = runs.cancel(run_dir)
    return {"run_id": run_id, "state": out.get("state")}


# --------------------------------------------------------------------------- #
# Port matrix
# --------------------------------------------------------------------------- #

def run_port_matrix(ctx: AgentContext, run_name: str, ports: list | None,
                    steps: int | None = None) -> dict:
    prep = prepare_run(ctx, run_name, steps, None)
    project, root = prep["project"], prep["run_dir"]
    run_id = project.run_id(root)
    plan = ctx.call("configure_port_matrix", ports=ports)
    runs.create_state(root, run_id, kind="matrix", mode="fdtd", steps=steps,
                      solver=ctx.config().get("backend") or "auto")
    runs.update_state(root, plan=plan, drives=[], current_dir=None)
    _snapshot_params(ctx, root)
    ctx.set_busy("port matrix", run_id, "exporting")
    ctx.job_started(run_id)

    def cancelled() -> bool:
        return bool(runs.read_state(root).get("cancel_requested"))

    def worker():
        try:
            try:
                fp = ctx.current_fingerprint()
                cfg = ctx.config()
                info = ctx.call("export_port_matrix_jobs", _timeout=EXPORT_TIMEOUT_S,
                                ports=ports, root_dir=str(root), steps=steps)
                fingerprint.save_fingerprint(root / "fingerprint.json", fp)
                drive_dirs = sorted((p for p in root.iterdir()
                                     if p.is_dir() and p.name.startswith("drive_")),
                                    key=lambda p: int(p.name.split("_")[1]))
                if cfg.get("backend"):
                    for d in drive_dirs:
                        _stamp_job(d / "job.json", cfg)
                runs.update_state(root, state="running", export=info,
                                  drives=[d.name for d in drive_dirs], started_at=_now())
            except Exception as exc:  # noqa: BLE001
                runs.update_state(root, state="cancelled" if cancelled() else "failed",
                                  finished_at=_now(),
                                  error=None if cancelled() else
                                  "matrix export failed: {}".format(exc))
                return
            finally:
                ctx.set_busy(None)
            for d in drive_dirs:
                if cancelled():
                    runs.update_state(root, state="cancelled", finished_at=_now())
                    return
                runs.create_state(d, project.run_id(d), kind="matrix_drive", mode="fdtd",
                                  steps=steps)
                runs.update_state(root, current_dir=str(d))
                _launch(ctx, d, "Wavesim {} {}".format(run_id, d.name))
                result = runs.wait(d, poll=2.0)
                if result["state"] != "finished":
                    runs.update_state(root, state=result["state"], finished_at=_now(),
                                      error="{} {}: {}".format(
                                          d.name, result["state"], result.get("error_tail")))
                    return
            runs.update_state(root, state="finished", finished_at=_now(), current_dir=None)
            _write_json(root / "summary.json", {"ok": True, "kind": "port_matrix",
                                                "drives": [d.name for d in drive_dirs]})
        except Exception as exc:  # noqa: BLE001
            runs.update_state(root, state="failed", finished_at=_now(),
                              error="{}: {}".format(type(exc).__name__, exc))
        finally:
            ctx.job_finished(run_id)
            try:
                archive.regenerate_index(project)
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=worker, name="wavesim-matrix", daemon=True).start()
    return {"run_id": run_id, "state": "exporting", "plan": plan,
            "archived_runs": prep["archived"],
            "next": "Poll get_progress('{}').".format(run_id)}


def _stamp_job(job_path: Path, cfg: dict):
    data = _read_json(job_path)
    if not data:
        return
    if cfg.get("backend"):
        data["backend"] = cfg["backend"]
    _write_json(job_path, data)


def matrix_progress(ctx: AgentContext, root: Path) -> dict:
    state = runs.read_state(root)
    rid = state.get("run_id") or ""
    if state.get("state") not in runs.TERMINAL_STATES and not ctx.job_active_for(rid):
        state = runs.update_state(root, state="failed", finished_at=_now(),
                                  error=state.get("error") or
                                  "matrix orchestration was interrupted (the MCP server "
                                  "restarted); start it again")
    drives = state.get("drives") or []
    done = 0
    current = None
    for name in drives:
        info = progress.get_progress(root / name) if (root / name / "run_state.json").exists() \
            else None
        if info and info["state"] == "finished":
            done += 1
        elif info and info["state"] in ("starting", "running"):
            current = {"drive": name, "percent": info.get("percent"),
                       "eta_s": info.get("eta_s")}
    total = len(drives) or None
    pct = None
    if total:
        pct = round(100.0 * (done + ((current or {}).get("percent") or 0) / 100.0) / total, 1)
    if state.get("state") == "finished":
        pct = 100.0
    return {"run_id": state.get("run_id"), "kind": "port_matrix",
            "state": state.get("state"), "percent": pct, "drives_done": done,
            "drives_total": total, "current": current, "error_tail": state.get("error"),
            "plan": state.get("plan")}


# --------------------------------------------------------------------------- #
# Sweeps
# --------------------------------------------------------------------------- #

def run_sweep(ctx: AgentContext, param: str | None, values: list | None, unit: str | None,
              steps: int | None, duration: Any | None, export: bool,
              exporter) -> dict:
    project = ctx.require_project()
    ctx.guard_modify()
    original_text, doc = ctx.read_params_doc()
    if values is None:
        try:
            name, points = params.sweep_points(doc, param)
        except params.ParamsError as exc:
            raise ToolError("Cannot read the ## Sweep section: {}".format(exc))
        point_texts = [(p.label, p.text, p.unit) for p in points]
    else:
        if not param:
            raise ToolError("Give the parameter to sweep.")
        name = param
        entry = doc.entry(name)
        if entry is None:
            raise ToolError("{} is not defined in PARAMS.md.".format(name))
        u = unit or entry.unit
        point_texts = [("{}{}".format(_fmt(v), "" if u == "-" else u), _fmt(v), u)
                       for v in values]
    if not point_texts:
        raise ToolError("The sweep has no values.")
    if doc.entry(name) is None:
        raise ToolError("{} is not defined in PARAMS.md.".format(name))
    # Check every point's PARAMS before touching anything.
    for _label, text, u in point_texts:
        trial = params.parse_params(params.set_value(original_text, name, text, u))
        errs = params.errors(params.validate(trial))
        if errs:
            raise ToolError("{} = {} [{}] makes PARAMS.md invalid: {}".format(
                name, text, u, errs[0].message))
    ctx.sync_params()
    if duration is not None:
        ctx.call("set_run_settings", max_time=duration)
    ctx.auto_archive()
    base_fp = ctx.current_fingerprint(excluded=[name])
    sweep_dir = project.new_sweep_dir(name)
    sweep_id = project.run_id(sweep_dir)
    sweep = {"sweep_id": sweep_id, "param": name, "points": [
        {"label": lbl, "value": text, "unit": u, "run_id": None, "state": "pending"}
        for lbl, text, u in point_texts],
        "steps": steps, "state": "running", "created_at": _now(),
        "base_fingerprint": base_fp, "export": bool(export)}
    _write_json(sweep_dir / "sweep.json", sweep)
    (sweep_dir / "PARAMS.base.md").write_text(original_text, encoding="utf-8")
    ctx.set_busy("sweep", sweep_id, "starting")
    ctx.job_started(sweep_id)
    cancel = _SWEEP_CANCEL.setdefault(sweep_id, threading.Event())

    def save():
        if cancel.is_set():
            sweep["cancel_requested"] = True
        try:
            _write_json(sweep_dir / "sweep.json", sweep)
        except OSError:
            pass

    def run_point(i, point):
        ctx.set_busy("sweep", sweep_id, "point {}/{}".format(i + 1, len(sweep["points"])))
        project.params_path.write_text(params.set_value(
            original_text, name, point["value"], point["unit"]), encoding="utf-8")
        ctx.sync_params()
        point_dir = project.sweep_point_dir(sweep_dir, name, point["label"])
        pid = project.run_id(point_dir)
        point.update(run_id=pid, state="exporting")
        save()
        runs.create_state(point_dir, pid, kind="sweep_point", steps=steps,
                          solver=ctx.config().get("backend") or "auto")
        try:
            _snapshot_params(ctx, point_dir)
            fp = ctx.current_fingerprint(excluded=[name])
            info = _export(ctx, point_dir, steps)
            fingerprint.save_fingerprint(point_dir / "fingerprint.json", fp)
            runs.update_state(point_dir, steps=info.get("steps"), mode=info.get("mode"))
            if cancel.is_set():
                raise _Cancelled()
            _launch(ctx, point_dir, "Wavesim sweep {} = {}".format(name, point["label"]))
        except _Cancelled:
            runs.update_state(point_dir, state="cancelled", finished_at=_now())
            point["state"] = "cancelled"
            return "cancelled"
        except Exception as exc:  # noqa: BLE001
            state = "cancelled" if cancel.is_set() else "failed"
            runs.update_state(point_dir, state=state, finished_at=_now(),
                              error=None if cancel.is_set() else str(exc))
            point["state"] = state
            if state == "failed":
                point["error"] = "{}: {}".format(type(exc).__name__, exc)
            return state
        point["state"] = "running"
        save()
        result = runs.wait(point_dir, poll=2.0)
        point["state"] = result["state"]
        save()
        if result["state"] == "finished" and export:
            try:
                exporter(point_dir, project.outputs_dir_for(pid))
            except Exception as exc:  # noqa: BLE001
                point["export_error"] = str(exc)
        return result["state"]

    def worker():
        try:
            try:
                for i, point in enumerate(sweep["points"]):
                    if cancel.is_set():
                        sweep["state"] = "cancelled"
                        break
                    outcome = run_point(i, point)
                    if outcome == "cancelled" or cancel.is_set():
                        sweep["state"] = "cancelled"
                        break
                else:
                    sweep["state"] = "finished" if all(
                        p["state"] == "finished" for p in sweep["points"]) else "failed"
            except Exception as exc:  # noqa: BLE001
                sweep["state"] = "failed"
                sweep["error"] = "{}: {}".format(type(exc).__name__, exc)
                sweep["traceback"] = traceback.format_exc()[-2000:]
            for point in sweep["points"]:
                if point["state"] == "pending" and sweep["state"] != "finished":
                    point["state"] = "skipped"
            try:
                project.params_path.write_text(original_text, encoding="utf-8")
                ctx.sync_params()
            except Exception as exc:  # noqa: BLE001
                sweep["restore_error"] = str(exc)
            sweep["finished_at"] = _now()
            save()
            try:
                _write_sweep_summary(project, sweep_dir, sweep)
            except Exception as exc:  # noqa: BLE001
                sweep["summary_error"] = str(exc)
                save()
        finally:
            ctx.set_busy(None)
            ctx.job_finished(sweep_id)
            _SWEEP_CANCEL.pop(sweep_id, None)
            try:
                archive.regenerate_index(project)
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=worker, name="wavesim-sweep", daemon=True).start()
    return {"sweep_id": sweep_id, "param": name,
            "points": [p["label"] for p in sweep["points"]], "state": "running",
            "next": "Poll get_sweep_progress('{}'); PARAMS.md is restored when the "
                    "sweep ends.".format(sweep_id)}


def _fmt(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def sweep_progress(ctx: AgentContext, sweep_id: str) -> dict:
    project = ctx.require_project()
    sweep_dir = project.run_dir(sweep_id)
    sweep = _read_json(sweep_dir / "sweep.json")
    if not sweep:
        raise ToolError("Unknown sweep {!r}.".format(sweep_id))
    if sweep.get("state") not in runs.TERMINAL_STATES and not ctx.job_active_for(sweep_id):
        sweep["state"] = "failed"
        sweep["error"] = sweep.get("error") or (
            "sweep orchestration was interrupted (the MCP server restarted); PARAMS.md "
            "may still hold a swept value -- compare with PARAMS.base.md in the sweep "
            "folder")
        _write_json(sweep_dir / "sweep.json", sweep)
    points = []
    for p in sweep.get("points", []):
        entry = {"label": p["label"], "run_id": p.get("run_id"), "state": p.get("state")}
        if p.get("run_id") and p.get("state") == "running":
            info = progress.get_progress(project.run_dir(p["run_id"]))
            entry.update(state=info["state"], percent=info.get("percent"),
                         eta_s=info.get("eta_s"))
        for key in ("export_error", "error"):
            if p.get(key):
                entry[key] = p[key]
        points.append(entry)
    done = sum(1 for p in points if p["state"] == "finished")
    out = {"sweep_id": sweep_id, "param": sweep.get("param"), "state": sweep.get("state"),
           "points_done": done, "points_total": len(points), "points": points}
    for key in ("error", "restore_error", "finished_at"):
        if sweep.get(key):
            out[key] = sweep[key]
    if (sweep_dir / "summary.md").exists():
        out["summary"] = project.run_id(sweep_dir / "summary.md")
        out["results_csv"] = project.run_id(sweep_dir / "results.csv")
    return out


def cancel_sweep(ctx: AgentContext, sweep_id: str) -> dict:
    project = ctx.require_project()
    sweep_dir = project.run_dir(sweep_id)
    sweep = _read_json(sweep_dir / "sweep.json")
    if not sweep:
        raise ToolError("Unknown sweep {!r}.".format(sweep_id))
    event = _SWEEP_CANCEL.get(sweep_id)
    if event is not None:
        event.set()
    sweep["cancel_requested"] = True
    if not ctx.job_active_for(sweep_id) and sweep.get("state") not in runs.TERMINAL_STATES:
        sweep["state"] = "cancelled"
    _write_json(sweep_dir / "sweep.json", sweep)
    for p in sweep.get("points", []):
        if p.get("run_id") and p.get("state") == "exporting" and event is not None:
            try:
                ctx.rpc().cancel()
            except Exception:  # noqa: BLE001
                pass
        elif p.get("run_id") and p.get("state") == "running":
            runs.cancel(project.run_dir(p["run_id"]))
    return {"sweep_id": sweep_id, "state": "cancelling" if event else sweep["state"]}


class _Cancelled(Exception):
    pass


#: sweep id -> cancel Event of the sweep worker running in this process.
_SWEEP_CANCEL: dict[str, threading.Event] = {}


def _scalars(summary: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in summary.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            out[prefix + key] = value
        elif isinstance(value, dict) and len(value) < 50:
            out.update(_scalars(value, prefix + key + "."))
            out.update(_matrix_scalars(value, prefix + key + "."))
    return out


def _matrix_scalars(block: dict, prefix: str) -> dict:
    """Flatten the square matrices of a ``{"names": [...], <matrix>: [[...]]}``
    block (capacitance, inductance) into ``<prefix><matrix>[<a>,<b>]`` columns.

    A Set Current filament's own diagonal entry depends on the mesh, so the
    names in ``filaments`` keep only their mutual entries."""
    names = block.get("names")
    if not isinstance(names, list) or not 0 < len(names) <= 10:
        return {}
    n = len(names)
    filaments = set(block.get("filaments") or [])
    out = {}
    for key, rows in block.items():
        if not (isinstance(rows, list) and len(rows) == n
                and all(isinstance(r, list) and len(r) == n for r in rows)):
            continue
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                value = rows[i][j]
                if i == j and a in filaments:
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    out["{}{}[{},{}]".format(prefix, key, a, b)] = value
    return out


def _write_sweep_summary(project, sweep_dir: Path, sweep: dict):
    rows = []
    for p in sweep["points"]:
        row = {"label": p["label"], "value": p["value"], "unit": p["unit"],
               "state": p.get("state")}
        if p.get("run_id"):
            summary = _read_json(project.run_dir(p["run_id"]) / "summary.json")
            row.update(_scalars(summary))
        rows.append(row)
    columns = ["label", "value", "unit", "state"]
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with open(sweep_dir / "results.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Sweep {} — {}".format(sweep["param"], sweep_dir.name), "",
             "- State: {}".format(sweep.get("state")),
             "- Started: {}".format(sweep.get("created_at")),
             "- Finished: {}".format(sweep.get("finished_at")),
             "- Steps per point: {}".format(sweep.get("steps") or "from max time"),
             "- PARAMS.md was restored to its pre-sweep values (PARAMS.base.md).", "",
             "| {} | state | run | wall time (s) | outputs |".format(sweep["param"]),
             "|---|---|---|---|---|"]
    for p, row in zip(sweep["points"], rows):
        out_dir = project.outputs_dir_for(p["run_id"]) if p.get("run_id") else None
        link = ""
        if out_dir is not None and (out_dir / "summary.md").exists():
            link = Path(out_dir / "summary.md").relative_to(project.root).as_posix()
        lines.append("| {} | {} | {} | {} | {} |".format(
            p["label"], p.get("state"), p.get("run_id") or "",
            row.get("wall_time_s", ""), link))
    lines += ["", "Scalar results per point (all numeric summary.json fields): "
              "`results.csv` in this folder."]
    (sweep_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
