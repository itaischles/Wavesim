"""Server-side state shared by the MCP tools.

One :class:`AgentContext` per server process holds the configuration, the
bridge client, the current project, and the "busy" guard that keeps the model
still while a job export or a sweep is using it. It also implements the two
cross-cutting rules every tool relies on:

* **the project's document is the active FreeCAD document** before any
  model call (:meth:`AgentContext.ensure_doc`);
* **stale results are archived automatically** whenever the model may have
  changed (:meth:`AgentContext.auto_archive`): the current fingerprint (PARAMS
  values + the workbench's geometry/setup hashes + versions) is compared with
  every run's, stale runs (and their outputs) move to ``_archive``, and
  ``outputs/INDEX.md`` is regenerated.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from . import __version__
from . import archive, config, fingerprint, params, runs
from .actionlog import agent_home
from .paths import PathError, Project, slugify
from .rpc_client import BridgeError, RpcClient

try:  # MCPServer passes the message of its own ToolError through to the model.
    from mcp.server.mcpserver.exceptions import ToolError as _MCPToolError
except ImportError:  # pragma: no cover
    _MCPToolError = Exception


class ToolError(_MCPToolError):
    """A user-fixable problem reported back to the agent as the tool error."""


_STATE_FILE = "server_state.json"


class AgentContext:
    def __init__(self):
        self._lock = threading.RLock()
        self._rpc: RpcClient | None = None
        self._rpc_key = None
        self.project: Project | None = None
        self.doc_name: str | None = None
        self.busy: dict | None = None
        self.active_jobs: set[str] = set()
        self._restore_project()

    # -- config / bridge ------------------------------------------------- #

    def config(self) -> dict:
        return config.get_config()

    def rpc(self) -> RpcClient:
        cfg = self.config()
        key = (cfg.get("rpc_host"), config.effective_port(cfg),
               config.effective_token(cfg))
        with self._lock:
            if self._rpc is None or key != self._rpc_key:
                if not key[2]:
                    raise ToolError(
                        "No bridge token: enable the Agent bridge in FreeCAD once "
                        "(Wavesim -> Agent Bridge On/Off) so it generates one, or "
                        "set_config('rpc_token', <token from Wavesim -> Settings>).")
                self._rpc = RpcClient(key[0] or "127.0.0.1", key[1], key[2])
                self._rpc_key = key
            return self._rpc

    def require(self, key: str) -> str:
        value = self.config().get(key)
        if not value:
            raise ToolError("Config '{}' is not set; use set_config (see "
                            "check_environment).".format(key))
        return str(value)

    def runner_path(self) -> Path:
        return Path(self.require("workbench_path")) / "solver" / "runner.py"

    def exporter_path(self) -> Path:
        return Path(self.require("workbench_path")) / "solver" / "exporter.py"

    # -- project --------------------------------------------------------- #

    def _restore_project(self):
        try:
            data = json.loads((agent_home() / _STATE_FILE).read_text(encoding="utf-8"))
            root = Path(data.get("project_root", ""))
            if root.is_dir() and (root / "PARAMS.md").exists():
                self.project = Project(root)
        except (OSError, ValueError):
            pass

    def set_project(self, project: Project | None, doc_name: str | None = None):
        self.project = project
        self.doc_name = doc_name
        try:
            home = agent_home()
            home.mkdir(parents=True, exist_ok=True)
            (home / _STATE_FILE).write_text(json.dumps(
                {"project_root": str(project.root) if project else ""}), encoding="utf-8")
        except OSError:
            pass

    def projects_root(self) -> Path:
        root = Path(self.require("projects_root"))
        root.mkdir(parents=True, exist_ok=True)
        return root

    def project_by_name(self, name: str) -> Project:
        slug = slugify(name)
        project = Project(self.projects_root() / slug)
        if not project.exists():
            raise ToolError("No project {!r} under {} (list_projects shows the existing "
                            "ones).".format(slug, self.projects_root()))
        return project

    def require_project(self) -> Project:
        if self.project is None or not self.project.exists():
            raise ToolError("No project is open. Use open_project or create_project first.")
        return self.project

    def project_root_or_none(self):
        return self.project.root if self.project is not None else None

    # -- FreeCAD document -------------------------------------------------- #

    def ensure_doc(self) -> str:
        """Make the project's .FCStd the active FreeCAD document; return its name.

        The document this server created/opened for the project is preferred
        (a stale document with the same file name -- e.g. after the folder was
        moved -- is ignored); otherwise any open document with that file, else
        the file is opened.
        """
        project = self.require_project()
        rpc = self.rpc()
        model = os.path.normcase(str(project.model_path.resolve()))
        docs = rpc.call("list_documents")
        matching = [d for d in docs if d.get("path") and
                    os.path.normcase(os.path.abspath(d["path"])) == model]
        preferred = [d for d in matching if d["name"] == self.doc_name]
        for doc in preferred or matching:
            if not doc.get("active"):
                rpc.call("set_active_document", doc=doc["name"])
            self.doc_name = doc["name"]
            return doc["name"]
        if not project.model_path.is_file():
            raise ToolError("The project model {} is missing.".format(project.model_path))
        info = rpc.call("open_document", path=str(project.model_path))
        self.doc_name = info["name"]
        return info["name"]

    def call(self, function: str, /, _timeout: float | None = None, **kwargs) -> Any:
        """Bridge call on the project's document (made active first)."""
        self.ensure_doc()
        return self.rpc().call(function, _timeout=_timeout, **kwargs)

    # -- busy guard ------------------------------------------------------- #

    def guard_modify(self):
        busy = self.busy
        if busy:
            raise ToolError(
                "The model is in use by {} {!r} (state: {}); model changes are refused "
                "until it is done. Poll get_progress / get_sweep_progress.".format(
                    busy.get("kind"), busy.get("id"), busy.get("phase", "running")))

    def set_busy(self, kind: str | None, ident: str | None = None, phase: str = ""):
        with self._lock:
            self.busy = None if kind is None else {"kind": kind, "id": ident,
                                                   "phase": phase}

    # -- params / fingerprint -------------------------------------------- #

    def read_params_doc(self):
        project = self.require_project()
        try:
            text = project.params_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise ToolError("PARAMS.md is missing; write it with write_params.")
        return text, params.parse_params(text)

    def resolved_params(self) -> dict:
        _text, doc = self.read_params_doc()
        issues = params.errors(params.validate(doc))
        if issues:
            raise ToolError("PARAMS.md has errors:\n" + "\n".join(
                "line {}: {}".format(i.line, i.message) for i in issues))
        return params.resolve(doc)

    def sync_params(self) -> dict:
        """Push PARAMS.md into FreeCAD's Params sheet; returns the sync report."""
        resolved = self.resolved_params()
        payload = {}
        _text, doc = self.read_params_doc()
        descriptions = {e.name: e.description for e in doc.entries}
        for name, rp in resolved.items():
            payload[name] = {"value": rp.storage_value,
                             "unit": "-" if rp.is_string else
                             params.U.STORAGE_UNIT.get(rp.dimension, "-"),
                             "description": descriptions.get(name, "")}
        return self.call("sync_params_to_spreadsheet", params=payload)

    def current_fingerprint(self, excluded=()) -> dict:
        resolved = self.resolved_params()
        model_fp = self.call("model_fingerprint")
        versions = {"harness": __version__,
                    "workbench": model_fp.get("workbench_version"),
                    "api": model_fp.get("api_version")}
        return fingerprint.make_fingerprint(resolved, model_fp, versions, excluded)

    def is_active(self, run_dir: Path) -> bool:
        """Whether a run, matrix or sweep folder is still being worked on.

        Background jobs of this server process (export threads, matrix and
        sweep workers) are tracked in memory; a solver process is checked by
        pid. A folder left 'exporting'/'running' by a server that has since
        restarted is therefore not considered active.
        """
        run_dir = Path(run_dir)
        project = self.project
        if project is not None:
            try:
                if self.job_active_for(project.run_id(run_dir)):
                    return True
            except Exception:  # noqa: BLE001
                pass
        state = runs.read_state(run_dir)
        if state.get("state") in ("starting", "running") and state.get("pid"):
            return runs.run_alive(run_dir, state)
        return False

    def job_active_for(self, run_id: str) -> bool:
        """True when a live background job owns *run_id* (or its parent sweep)."""
        return any(run_id == j or run_id.startswith(j + "/") for j in list(self.active_jobs))

    def job_started(self, ident: str):
        with self._lock:
            self.active_jobs.add(ident)

    def job_finished(self, ident: str):
        with self._lock:
            self.active_jobs.discard(ident)

    def auto_archive(self) -> dict:
        """Archive stale runs; returns ``{"archived": [...]}`` or a ``skipped`` note."""
        if self.project is None:
            return {"archived": []}
        if self.busy and self.busy.get("kind") == "sweep":
            return {"archived": [], "skipped": "sweep in progress"}
        try:
            fp = self.current_fingerprint()
        except ToolError as exc:
            return {"archived": [], "skipped": "cannot fingerprint: {}".format(
                str(exc).splitlines()[0])}
        except BridgeError as exc:
            return {"archived": [], "skipped": "bridge: {}".format(exc)}
        archived = archive.archive_stale(self.project, fp, self.is_active)
        archive.regenerate_index(self.project)
        return {"archived": archived}

    def resolve_in_project(self, path: str, must_exist: bool = True) -> Path:
        project = self.require_project()
        try:
            return project.safe_resolve(path, must_exist=must_exist)
        except PathError as exc:
            raise ToolError(str(exc))
