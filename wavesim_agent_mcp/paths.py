"""Project folder layout -- the only place project paths are built.

Layout (see the harness brief)::

    <projects_root>/<slug>/
      SPECS.md  PARAMS.md
      model/<slug>.FCStd
      previews/<NN>_<view>.png
      runs/<YYYYMMDD-HHMM>_<run_slug>/          runs/_archive/...
      sweeps/<YYYYMMDD-HHMM>_<param_slug>/<PARAM>=<value>/   sweeps/_archive/...
      outputs/<run folder name>/                outputs/_archive/...
      outputs/INDEX.md
      log/actions.jsonl

A *run id* is the run folder relative to the project root with forward
slashes (``runs/20261102-1040_coax_short``, ``sweeps/<s>/CYL_D=3mm``). Every
helper that accepts a user/agent supplied path goes through
:meth:`Project.safe_resolve`, which refuses anything outside the project.
"""

from __future__ import annotations

import datetime as _dt
import os
import re
from pathlib import Path

ARCHIVE = "_archive"
_SLUG_BAD = re.compile(r"[^a-z0-9_-]+")
_PREVIEW_RE = re.compile(r"^(\d+)_.*\.png$", re.IGNORECASE)
_PARAM_SAFE = re.compile(r"[^A-Za-z0-9_]+")
_LABEL_SAFE = re.compile(r"[^A-Za-z0-9._+-]+")


class PathError(ValueError):
    """A path or name the agent supplied cannot be used."""


def slugify(name: str) -> str:
    """Lowercase ``[a-z0-9_-]`` slug; spaces and dots become ``_``."""
    if not isinstance(name, str):
        raise PathError("name must be a string")
    s = name.strip().lower()
    s = re.sub(r"[\s.]+", "_", s)
    s = _SLUG_BAD.sub("_", s)
    s = re.sub(r"_+", "_", s)
    s = re.sub(r"-+", "-", s)
    s = s.strip("_-")
    if not s:
        raise PathError("name {!r} has no usable characters; use letters, digits, '_' or "
                        "'-'".format(name))
    return s


def unique_name(directory: Path | str, base: str, *also_in: Path | str) -> str:
    """*base*, or ``base-2``, ``base-3``... so it is free in *directory* (and *also_in*)."""
    dirs = [Path(directory), *(Path(d) for d in also_in)]
    candidate, n = base, 1
    while any((d / candidate).exists() for d in dirs):
        n += 1
        candidate = "{}-{}".format(base, n)
    return candidate


def _stamp(now: _dt.datetime | None) -> str:
    return (now or _dt.datetime.now()).strftime("%Y%m%d-%H%M")


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


class Project:
    """A project folder ``<projects_root>/<slug>``."""

    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.slug = self.root.name

    @classmethod
    def from_slug(cls, projects_root: Path | str, name: str) -> "Project":
        return cls(Path(projects_root) / slugify(name))

    def __repr__(self) -> str:
        return "Project({!r})".format(str(self.root))

    def __eq__(self, other) -> bool:
        return isinstance(other, Project) and other.root == self.root

    def __hash__(self) -> int:
        return hash(self.root)

    # -- fixed layout ------------------------------------------------------ #
    @property
    def specs_path(self) -> Path:
        return self.root / "SPECS.md"

    @property
    def params_path(self) -> Path:
        return self.root / "PARAMS.md"

    @property
    def model_dir(self) -> Path:
        return self.root / "model"

    @property
    def model_path(self) -> Path:
        return self.model_dir / "{}.FCStd".format(self.slug)

    @property
    def previews_dir(self) -> Path:
        return self.root / "previews"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def runs_archive_dir(self) -> Path:
        return self.runs_dir / ARCHIVE

    @property
    def sweeps_dir(self) -> Path:
        return self.root / "sweeps"

    @property
    def sweeps_archive_dir(self) -> Path:
        return self.sweeps_dir / ARCHIVE

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def outputs_archive_dir(self) -> Path:
        return self.outputs_dir / ARCHIVE

    @property
    def index_path(self) -> Path:
        return self.outputs_dir / "INDEX.md"

    @property
    def log_dir(self) -> Path:
        return self.root / "log"

    @property
    def actions_log_path(self) -> Path:
        return self.log_dir / "actions.jsonl"

    def exists(self) -> bool:
        return self.root.is_dir()

    def ensure_layout(self) -> "Project":
        for d in (self.root, self.model_dir, self.previews_dir, self.runs_dir, self.sweeps_dir,
                  self.outputs_dir, self.log_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self

    # -- previews ---------------------------------------------------------- #
    def next_preview_path(self, view: str) -> Path:
        """``previews/<NN>_<view>.png`` with NN one above the highest existing number."""
        highest = 0
        if self.previews_dir.is_dir():
            for p in self.previews_dir.iterdir():
                m = _PREVIEW_RE.match(p.name)
                if m:
                    highest = max(highest, int(m.group(1)))
        self.previews_dir.mkdir(parents=True, exist_ok=True)
        return self.previews_dir / "{:02d}_{}.png".format(highest + 1, slugify(view))

    # -- runs / sweeps ----------------------------------------------------- #
    def new_run_dir(self, run_name: str, now: _dt.datetime | None = None) -> Path:
        """Create and return ``runs/<YYYYMMDD-HHMM>_<slug>`` (``-2``... on collision)."""
        base = "{}_{}".format(_stamp(now), slugify(run_name))
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        name = unique_name(self.runs_dir, base, self.outputs_dir)
        path = self.runs_dir / name
        path.mkdir()
        return path

    def new_sweep_dir(self, param: str, now: _dt.datetime | None = None) -> Path:
        """Create and return ``sweeps/<YYYYMMDD-HHMM>_<param_slug>``."""
        base = "{}_{}".format(_stamp(now), slugify(param))
        self.sweeps_dir.mkdir(parents=True, exist_ok=True)
        name = unique_name(self.sweeps_dir, base, self.outputs_dir)
        path = self.sweeps_dir / name
        path.mkdir()
        return path

    def sweep_point_dir(self, sweep_dir: Path | str, param: str, value_label: str) -> Path:
        """Create and return ``<sweep_dir>/<PARAM>=<value_label>``."""
        sweep_dir = self.safe_resolve(sweep_dir, must_exist=True)
        if sweep_dir.parent != self.sweeps_dir.resolve():
            raise PathError("{} is not a sweep folder of this project".format(sweep_dir))
        p = _PARAM_SAFE.sub("_", param.strip()).strip("_")
        label = _LABEL_SAFE.sub("_", str(value_label).strip()).strip("_")
        if not p or not label or label in (".", ".."):
            raise PathError("invalid sweep point {!r}={!r}".format(param, value_label))
        path = sweep_dir / "{}={}".format(p, label)
        path.mkdir(exist_ok=True)
        return path

    def run_id(self, path: Path | str) -> str:
        """Run id (forward-slash path relative to the project root) of a run folder."""
        p = self.safe_resolve(path)
        return p.relative_to(self.root).as_posix()

    def run_dir(self, run_id: str) -> Path:
        """Folder of *run_id*; a bare folder name is looked up under ``runs/``."""
        if not isinstance(run_id, str) or not run_id.strip():
            raise PathError("run id must be a non-empty string like 'runs/<folder>'")
        rid = run_id.strip().replace("\\", "/")
        if rid.startswith("/") or ":" in rid:
            raise PathError("run id {!r} must be relative to the project, like "
                            "'runs/<folder>'".format(run_id))
        rid = rid.strip("/")
        parts = rid.split("/")
        if len(parts) == 1:
            parts = ["runs", parts[0]]
        if any(p in ("", ".", "..") for p in parts):
            raise PathError("invalid run id {!r}".format(run_id))
        if parts[0] == "runs":
            body = parts[2:] if len(parts) > 1 and parts[1] == ARCHIVE else parts[1:]
            ok = len(body) == 1
        elif parts[0] == "sweeps":
            body = parts[2:] if len(parts) > 1 and parts[1] == ARCHIVE else parts[1:]
            ok = len(body) in (1, 2)
        else:
            ok = False
        if not ok:
            raise PathError("invalid run id {!r}: expected runs/<folder>, sweeps/<sweep> or "
                            "sweeps/<sweep>/<PARAM>=<value>".format(run_id))
        return self.safe_resolve("/".join(parts))

    def _map_under(self, run_id: str, target: Path) -> Path:
        rid = self.run_id(self.run_dir(run_id))
        parts = rid.split("/")[1:]                      # drop runs/ | sweeps/
        return target.joinpath(*parts)

    def outputs_dir_for(self, run_id: str) -> Path:
        """``outputs/<run folder>`` (sweep points: ``outputs/<sweep>/<PARAM>=<v>``)."""
        return self._map_under(run_id, self.outputs_dir)

    def archive_dir_for(self, run_id: str) -> Path:
        """Archive location of a run or whole sweep (before collision suffixing)."""
        rid = self.run_id(self.run_dir(run_id))
        parts = rid.split("/")
        if parts[1] == ARCHIVE:
            raise PathError("{} is already archived".format(rid))
        if parts[0] == "sweeps" and len(parts) != 2:
            raise PathError("sweep points are archived with their whole sweep; archive "
                            "sweeps/{}".format(parts[1]))
        base = self.runs_archive_dir if parts[0] == "runs" else self.sweeps_archive_dir
        return base / parts[1]

    # -- safety ------------------------------------------------------------ #
    def safe_resolve(self, rel_or_abs: Path | str, must_exist: bool = False,
                     allow_dirs: bool = True) -> Path:
        """Resolve a project-relative (or absolute) path, refusing anything outside."""
        if rel_or_abs is None or str(rel_or_abs).strip() == "":
            raise PathError("empty path")
        raw = Path(str(rel_or_abs).strip())
        candidate = raw if raw.is_absolute() else self.root / raw
        if not raw.is_absolute() and raw.drive:
            raise PathError("path {!r} is outside the project folder".format(str(rel_or_abs)))
        resolved = Path(os.path.realpath(candidate))
        root = Path(os.path.realpath(self.root))
        if not _is_within(resolved, root):
            raise PathError("path {!r} is outside the project folder {}".format(
                str(rel_or_abs), self.root))
        if must_exist and not resolved.exists():
            raise PathError("{} does not exist".format(resolved.relative_to(root).as_posix()
                                                       or "."))
        if not allow_dirs and resolved.is_dir():
            raise PathError("{} is a folder, a file is expected".format(
                resolved.relative_to(root).as_posix() or "."))
        return resolved


def list_projects(projects_root: Path | str) -> list[dict]:
    """Projects (folders with SPECS.md, PARAMS.md or model/) under *projects_root*."""
    root = Path(projects_root)
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir(), key=lambda p: p.name):
        if not d.is_dir() or d.name.startswith((".", "_")):
            continue
        proj = Project(d)
        has = {"has_specs": proj.specs_path.is_file(), "has_params": proj.params_path.is_file(),
               "has_model": proj.model_path.is_file()}
        if not (has["has_specs"] or has["has_params"] or proj.model_dir.is_dir()):
            continue
        mtime = max((p.stat().st_mtime for p in (proj.specs_path, proj.params_path,
                                                 proj.model_path) if p.exists()),
                    default=d.stat().st_mtime)
        out.append({"slug": d.name, "path": str(proj.root), **has,
                    "modified": _dt.datetime.fromtimestamp(mtime).astimezone().isoformat(
                        timespec="seconds")})
    return out
