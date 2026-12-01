"""Run inventory, stale-run archiving and ``outputs/INDEX.md``.

Archiving only ever *moves* folders into ``_archive`` siblings (runs, sweeps
and their exporter outputs); nothing is deleted. Runs without a fingerprint
are treated as current, and a run that is still active is never moved.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import fingerprint as F
from .paths import ARCHIVE, PathError, Project, unique_name

ACTIVE_STATES = ("exporting", "starting", "running")
MAX_SPARAM_LINKS = 6


@dataclass
class RunInfo:
    run_id: str
    path: Path
    kind: str                           # "run" | "sweep" | "sweep_point"
    name: str
    state: str | None = None
    created_at: str | None = None
    mode: str | None = None
    solver: str | None = None
    steps: int | None = None
    wall_time_s: float | None = None
    ok: bool | None = None
    fingerprint: dict | None = None
    run_state: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    sweep: dict = field(default_factory=dict)
    points: list["RunInfo"] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {"run_id": self.run_id, "kind": self.kind, "name": self.name, "state": self.state,
             "created_at": self.created_at, "mode": self.mode, "solver": self.solver,
             "steps": self.steps, "wall_time_s": self.wall_time_s, "ok": self.ok,
             "has_fingerprint": self.fingerprint is not None}
        if self.kind == "sweep":
            d["points"] = [p.to_dict() for p in self.points]
        return d


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _date_from_name(name: str) -> str | None:
    try:
        return _dt.datetime.strptime(name[:13], "%Y%m%d-%H%M").isoformat(timespec="minutes")
    except ValueError:
        return None


def _run_info(project: Project, path: Path, kind: str) -> RunInfo:
    rs = _read_json(path / "run_state.json")
    summary = _read_json(path / "summary.json")
    exit_info = _read_json(path / "exit.json")
    info = RunInfo(run_id=path.relative_to(project.root).as_posix(), path=path, kind=kind,
                   name=path.name, run_state=rs, summary=summary)
    info.state = rs.get("state")
    if info.state is None and summary:
        info.state = "finished" if summary.get("ok") else "failed"
    info.created_at = rs.get("created_at") or _date_from_name(path.name)
    info.mode = rs.get("mode") or summary.get("mode") or ("fdtd" if summary.get("ok") and
                                                          "dt" in summary else None)
    info.solver = rs.get("solver") or summary.get("backend")
    steps = rs.get("steps") if rs.get("steps") is not None else summary.get("steps")
    info.steps = steps if isinstance(steps, int) else None
    wall = summary.get("wall_time_s", exit_info.get("wall_s"))
    info.wall_time_s = float(wall) if isinstance(wall, (int, float)) else None
    info.ok = summary.get("ok") if "ok" in summary else None
    info.fingerprint = F.load_fingerprint(path / "fingerprint.json")
    return info


def _subdirs(d: Path) -> list[Path]:
    if not d.is_dir():
        return []
    return sorted((p for p in d.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))),
                  key=lambda p: p.name)


def scan_runs(project: Project) -> list[RunInfo]:
    """Current runs (``runs/*``) and sweeps (``sweeps/*`` with ``points``); archives skipped."""
    out = [_run_info(project, p, "run") for p in _subdirs(project.runs_dir)]
    for sdir in _subdirs(project.sweeps_dir):
        sweep = _read_json(sdir / "sweep.json")
        info = RunInfo(run_id=sdir.relative_to(project.root).as_posix(), path=sdir,
                       kind="sweep", name=sdir.name, sweep=sweep)
        info.points = [_run_info(project, p, "sweep_point") for p in _subdirs(sdir)]
        info.created_at = sweep.get("created_at") or _date_from_name(sdir.name)
        info.state = sweep.get("state") or _sweep_state(info.points)
        info.mode = next((p.mode for p in info.points if p.mode), None)
        info.fingerprint = sweep_base_fingerprint(sdir, sweep)
        walls = [p.wall_time_s for p in info.points if p.wall_time_s is not None]
        info.wall_time_s = sum(walls) if walls else None
        out.append(info)
    return out


def _sweep_state(points: list[RunInfo]) -> str | None:
    states = [p.state for p in points]
    if not states:
        return None
    if any(s in ACTIVE_STATES for s in states):
        return "running"
    if all(s == "finished" for s in states):
        return "finished"
    if any(s == "failed" for s in states):
        return "failed"
    return states[-1]


def sweep_base_fingerprint(sweep_dir: Path, sweep: dict | None = None) -> dict | None:
    """The sweep's base fingerprint (``sweep.json`` ``base_fingerprint``)."""
    sweep = sweep if sweep is not None else _read_json(sweep_dir / "sweep.json")
    for key in ("base_fingerprint", "fingerprint"):
        fp = sweep.get(key)
        if isinstance(fp, dict):
            return fp
    return None


def default_is_active(run_dir: Path) -> bool:
    """Conservative fallback: active when run_state.json says so (no pid check)."""
    return _read_json(Path(run_dir) / "run_state.json").get("state") in ACTIVE_STATES


def _any_active(info: RunInfo, is_active: Callable[[Path], bool]) -> bool:
    if info.kind == "sweep":
        return any(is_active(p.path) for p in info.points) or (
            info.sweep.get("state") in ACTIVE_STATES and is_active(info.path))
    return bool(is_active(info.path))


def _move(src: Path, dst_parent: Path, name: str) -> Path:
    dst_parent.mkdir(parents=True, exist_ok=True)
    dst = dst_parent / name
    shutil.move(str(src), str(dst))
    return dst


def _archive_info(project: Project, info: RunInfo) -> str:
    """Move a run/sweep and its outputs into the archives; returns the new run id."""
    if info.kind == "run":
        archive_parent = project.runs_archive_dir
    elif info.kind == "sweep":
        archive_parent = project.sweeps_archive_dir
    else:
        raise PathError("sweep points are archived with their whole sweep")
    outputs = project.outputs_dir / info.name
    name = unique_name(archive_parent, info.name, project.outputs_archive_dir)
    dst = _move(info.path, archive_parent, name)
    if outputs.is_dir():
        _move(outputs, project.outputs_archive_dir, name)
    return dst.relative_to(project.root).as_posix()


def archive_stale(project: Project, current_fp: dict,
                  is_active: Callable[[Path], bool] | None = None) -> list[str]:
    """Archive every stale, inactive run/sweep; returns the archived (old) run ids."""
    is_active = is_active or default_is_active
    archived = []
    for info in scan_runs(project):
        if info.fingerprint is None:
            continue
        stale, _ = F.is_stale(info.fingerprint, current_fp)
        if not stale or _any_active(info, is_active):
            continue
        _archive_info(project, info)
        archived.append(info.run_id)
    if archived:
        regenerate_index(project)
    return archived


def archive_run(project: Project, run_id: str,
                is_active: Callable[[Path], bool] | None = None) -> str:
    """Manually archive ``runs/<x>`` or a whole ``sweeps/<s>``; returns the new id."""
    is_active = is_active or default_is_active
    path = project.run_dir(run_id)
    if not path.is_dir():
        raise PathError("run {} does not exist".format(run_id))
    rid = project.run_id(path)
    parts = rid.split("/")
    if ARCHIVE in parts:
        raise PathError("{} is already archived".format(rid))
    if parts[0] == "sweeps" and len(parts) != 2:
        raise PathError("sweep points are archived with their whole sweep; archive "
                        "sweeps/{}".format(parts[1]))
    if parts[0] == "runs":
        info = _run_info(project, path, "run")
    else:
        info = next(i for i in scan_runs(project) if i.run_id == rid)
    if _any_active(info, is_active):
        raise PathError("{} is still active; cancel it before archiving".format(rid))
    new_id = _archive_info(project, info)
    regenerate_index(project)
    return new_id


# --------------------------------------------------------------------------- #
# INDEX.md
# --------------------------------------------------------------------------- #

def _fmt_duration(s: float | None) -> str:
    if s is None:
        return ""
    if s < 60:
        return "{:.1f} s".format(s)
    if s < 3600:
        return "{:.1f} min".format(s / 60)
    return "{:.2f} h".format(s / 3600)


def _fmt_date(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        return _dt.datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso


def _cell(text: Any) -> str:
    return "" if text is None else str(text).replace("|", "\\|").replace("\n", " ")


def _links(project: Project, info: RunInfo) -> str:
    rel_parts = info.run_id.split("/")[1:]
    out_dir = project.outputs_dir.joinpath(*rel_parts)
    rel = "/".join(rel_parts)
    links = []
    if (out_dir / "summary.md").is_file():
        links.append("[summary](<{}/summary.md>)".format(rel))
    sdir = out_dir / "sparams"
    if sdir.is_dir():
        files = sorted(p for p in sdir.iterdir() if p.is_file())
        for p in files[:MAX_SPARAM_LINKS]:
            links.append("[{}](<{}/sparams/{}>)".format(p.name, rel, p.name))
        if len(files) > MAX_SPARAM_LINKS:
            links.append("(+{} more)".format(len(files) - MAX_SPARAM_LINKS))
    if info.kind == "sweep":
        for name in ("summary.md", "results.csv"):
            if (info.path / name).is_file():
                links.append("[{}](<../{}/{}>)".format(name, info.run_id, name))
    return " ".join(links)


def render_index(project: Project, runs: list[RunInfo] | None = None) -> str:
    runs = scan_runs(project) if runs is None else runs
    lines = ["# Runs \u2014 {}".format(project.slug), "",
             "Current (non-archived) runs. Regenerated automatically; archived runs are in "
             "`_archive/`.", ""]
    if not runs:
        lines.append("_No runs yet._")
        return "\n".join(lines) + "\n"
    lines += ["| Run | Date | Mode | Steps | Duration | State | Outputs |",
              "|---|---|---|---|---|---|---|"]

    def row(info: RunInfo, label: str) -> str:
        return "| {} | {} | {} | {} | {} | {} | {} |".format(
            _cell(label), _cell(_fmt_date(info.created_at)), _cell(info.mode or ""),
            _cell(info.steps if info.steps is not None else ""),
            _cell(_fmt_duration(info.wall_time_s)), _cell(info.state or ""),
            _links(project, info))

    for info in sorted(runs, key=lambda i: i.name):
        if info.kind == "sweep":
            lines.append(row(info, "`{}` (sweep, {} points)".format(info.run_id,
                                                                     len(info.points))))
            for p in info.points:
                lines.append(row(p, "\u21b3 `{}`".format(p.run_id)))
        else:
            lines.append(row(info, "`{}`".format(info.run_id)))
    return "\n".join(lines) + "\n"


def regenerate_index(project: Project) -> Path:
    """Rewrite ``outputs/INDEX.md`` from the current runs."""
    project.outputs_dir.mkdir(parents=True, exist_ok=True)
    path = project.index_path
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(render_index(project), encoding="utf-8")
    os.replace(tmp, path)
    return path
