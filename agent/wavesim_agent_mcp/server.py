"""Wavesim MCP server: the tool surface the Wavesim agent uses.

Run with ``wavesim-agent-mcp`` (stdio transport). Tools fall in two groups:

* **hand-written tools** (environment, projects, SPECS/PARAMS, runs, sweeps,
  results, previews) that own the project layout, the PARAMS source of truth,
  run folders and archiving;
* **generated pass-through tools** for the workbench scripting API (geometry,
  materials, mesh/domain, sources/ports, monitors, setup inspection), built
  from ``api_catalog.json`` (dumped from the workbench by
  ``scripts/dump_api_catalog.py``); their descriptions are the API
  docstrings.

Every call is appended to the project's ``log/actions.jsonl``. Any tool that
may change the model refuses while a job export or sweep is using it, and is
followed by the automatic stale-run archiving.
"""

from __future__ import annotations

import functools
import inspect
import json
import re
from pathlib import Path
from typing import Annotated, Any, Optional

from mcp.server.mcpserver import Image, MCPServer
from pydantic import Field

from . import archive, config, environment, orchestrate, params, specs
from . import units as U
from .actionlog import logged
from .context import AgentContext, ToolError
from .export import (IMAGE_SUFFIXES, MAX_IMAGE_BYTES, is_text, list_files,
                     read_text, run_exporter)
from .paths import PathError, Project, list_projects as _list_projects, slugify
from .rpc_client import BridgeError

INSTRUCTIONS = """\
Tools for building and running Wavesim electromagnetic simulations in the user's
live FreeCAD window. Workflow: check_environment -> create_project/open_project ->
write_specs + write_params (PARAMS.md is the source of truth for every number) ->
geometry tools (dimensions as '3 mm' or '=PARAM_EXPR') -> materials, mesh/domain,
sources/ports, monitors -> validate_setup -> screenshot -> start_run ->
get_progress -> export_results -> read_output. Units are case-sensitive
(MHz != mHz). Stale results are archived automatically when the model changes.
The agent cannot run code or write arbitrary files; ask the user when a tool is
missing."""

ctx = AgentContext()
server = MCPServer("wavesim", instructions=INSTRUCTIONS)


def _error_text(exc: Exception) -> str:
    if isinstance(exc, BridgeError):
        text = "[{}] {}".format(exc.error_type, exc)
        if exc.traceback_summary:
            text += "\n(trace: {})".format("; ".join(exc.traceback_summary[-3:]))
        return text
    return str(exc)


def tool(name: str | None = None, *, modifies: bool = False):
    """Register a tool with logging, the busy guard and auto-archiving."""

    def deco(fn):
        tool_name = name or fn.__name__

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with logged(tool_name, kwargs, ctx.project_root_or_none) as call:
                try:
                    if modifies:
                        ctx.guard_modify()
                    result = fn(*args, **kwargs)
                    if modifies and ctx.project is not None:
                        arch = ctx.auto_archive()
                        if isinstance(result, dict) and (arch.get("archived")
                                                         or arch.get("skipped")):
                            result.setdefault("archived_runs", arch.get("archived", []))
                            if arch.get("skipped"):
                                result.setdefault("archive_note", arch["skipped"])
                except (ToolError, BridgeError, PathError, params.ParamsError) as exc:
                    raise ToolError(_error_text(exc)) from None
                except Exception as exc:  # noqa: BLE001 -- report, never hide
                    raise ToolError("Internal error in {}: {}: {}".format(
                        tool_name, type(exc).__name__, exc)) from exc
                call.result = result
                return result

        server.add_tool(wrapper, name=tool_name, description=inspect.getdoc(fn))
        return fn

    return deco


# =========================================================================== #
# Environment / config
# =========================================================================== #

@tool()
def check_environment() -> dict:
    """Check everything the agent needs and return a pass/fail checklist with fix hints.

    Use first in every session and whenever something fails unexpectedly. Items:
    FreeCAD found, workbench (with Agent bridge) found + version, Agent bridge
    reachable / token valid / API version match, the Wavesim Python imports wavesim_solver,
    numpy, scipy, numba, matplotlib, pillow; optional SPICE (PySpice/ngspice) and
    ffmpeg; projects root writable; disagreements between this config and FreeCAD's
    Wavesim settings (reported, never changed). ``ok`` is false if a required item
    fails; each failing item has a ``fix`` hint (often a set_config call)."""
    return environment.check_environment()


@tool()
def get_config() -> dict:
    """Show the agent configuration (%APPDATA%/wavesim-agent/config.json).

    Keys: freecad_bin, workbench_path, solver_python, projects_root,
    rpc_host (always 127.0.0.1), rpc_port (default 9875), rpc_token (hidden;
    empty = use the token FreeCAD stored in Wavesim -> Settings), backend
    (auto|numba|numpy), ngspice_dll (optional)."""
    cfg = config.get_config()
    shown = dict(cfg)
    shown["rpc_token"] = "***" if cfg.get("rpc_token") else \
        ("(from FreeCAD settings)" if config.effective_token(cfg) else "")
    return {"config_path": str(config.config_path()), "config": shown,
            "workbench_disagreements": config.compare_with_workbench(cfg)}


@tool()
def set_config(key: Annotated[str, Field(description="Config key, see get_config.")],
               value: Annotated[Any, Field(description="New value (paths as strings).")]
               ) -> dict:
    """Set one configuration value, validated before it is saved.

    Paths must exist; solver_python must import numpy and wavesim_solver (from
    workbench_path's solver folder -- set that first); projects_root must be
    writable; rpc_host must
    be 127.0.0.1; rpc_port 1024..65535; backend auto|numba|numpy. Returns
    {ok, key, value, message}; nothing is saved when ok is false."""
    res = config.set_config(key, value)
    if not res["ok"]:
        raise ToolError("{}: {}".format(key, res["message"]))
    return res


# =========================================================================== #
# Projects
# =========================================================================== #

def _project_brief(project: Project) -> dict:
    return {"name": project.slug, "root": str(project.root),
            "model": str(project.model_path)}


@tool()
def list_projects() -> dict:
    """List the projects under projects_root and show which one is open."""
    root = ctx.projects_root()
    return {"projects_root": str(root), "projects": _list_projects(root),
            "current": ctx.project.slug if ctx.project else None}


@tool()
def create_project(name: Annotated[str, Field(description=(
        "Project name; it is slugified to lowercase [a-z0-9_-] (e.g. 'Coax 50 ohm' -> "
        "'coax_50_ohm')."))],
                   solver_mode: Annotated[str, Field(description=(
                       "'fdtd' (full-wave time domain, default), 'electrostatic' or "
                       "'magnetostatic'."))
                   ] = "fdtd") -> dict:
    """Create a new project and open it in FreeCAD.

    Creates <projects_root>/<slug>/ with SPECS.md and PARAMS.md templates, the
    folders (model, previews, runs, sweeps, outputs, log), a new FreeCAD document
    with the Params spreadsheet and the Wavesim Simulation container (Domain,
    Materials with Vacuum + PEC, Sources, Monitors), saved as
    model/<slug>.FCStd. The new project becomes the current one. Fails if the
    project already exists (use open_project)."""
    slug = slugify(name)
    ctx.guard_modify()
    project = Project(ctx.projects_root() / slug)
    if project.exists():
        raise ToolError("Project {!r} already exists; use open_project.".format(slug))
    if solver_mode not in ("fdtd", "electrostatic", "magnetostatic"):
        raise ToolError("solver_mode must be 'fdtd', 'electrostatic' or "
                        "'magnetostatic'.")
    project.ensure_layout()
    project.specs_path.write_text(specs.template(slug), encoding="utf-8")
    project.params_path.write_text(params.template(slug), encoding="utf-8")
    rpc = ctx.rpc()
    doc = rpc.call("new_document", name=slug)
    rpc.call("new_simulation", doc=doc["name"], mode=solver_mode)
    rpc.call("save_document", doc=doc["name"], path=str(project.model_path))
    ctx.set_project(project, doc_name=doc["name"])
    sync = ctx.sync_params()
    rpc.call("save_document", doc=doc["name"])
    archive.regenerate_index(project)
    return {"project": _project_brief(project), "solver_mode": solver_mode,
            "params_sync": sync,
            "next": "Fill SPECS.md (write_specs) and PARAMS.md (write_params) before "
                    "building geometry."}


@tool()
def open_project(name: Annotated[str, Field(description="Project name or slug.")]) -> dict:
    """Make a project current and open (or activate) its model in FreeCAD.

    Also re-checks PARAMS.md against the FreeCAD Params sheet and archives runs that
    no longer match the model."""
    project = ctx.project_by_name(name)
    if ctx.busy and project != ctx.project:
        ctx.guard_modify()
    ctx.set_project(project, doc_name=ctx.doc_name if project == ctx.project else None)
    doc = ctx.ensure_doc()
    out = {"project": _project_brief(project), "document": doc}
    try:
        out["params_sync"] = ctx.sync_params()
    except ToolError as exc:
        out["params_problem"] = str(exc)
    out["archived_runs"] = ctx.auto_archive().get("archived", [])
    return out


@tool(modifies=True)
def save_project() -> dict:
    """Save the project's FreeCAD model (model/<slug>.FCStd)."""
    ctx.require_project()
    doc = ctx.ensure_doc()
    return {"saved": ctx.rpc().call("save_document", doc=doc)}


@tool()
def project_status() -> dict:
    """Overview of the current project: paths, SPECS/PARAMS validity, setup summary,
    current runs and their states, previews, and whether the model is busy."""
    project = ctx.require_project()
    out = {"project": _project_brief(project), "busy": ctx.busy}
    if project.specs_path.exists():
        issues = specs.validate_specs(project.specs_path.read_text(encoding="utf-8"),
                                      project.slug)
        out["specs_issues"] = [i.message for i in issues]
    _text, doc = ctx.read_params_doc()
    out["params_issues"] = ["line {}: {}".format(i.line, i.message)
                            for i in params.validate(doc)]
    out["runs"] = [r.to_dict() for r in archive.scan_runs(project)]
    out["previews"] = sorted(p.name for p in project.previews_dir.glob("*.png"))
    try:
        setup = ctx.call("list_setup")
        out["setup"] = {
            "solver_mode": setup["simulation"]["solver_mode"],
            "cells": setup["mesh"]["total_cells"],
            "materials": [(m["label"], m["bodies"]) for m in setup["materials"]],
            "sources": [s["label"] for s in setup["sources"]],
            "monitors": [m["label"] for m in setup["monitors"]]}
    except (BridgeError, ToolError) as exc:
        out["setup_error"] = _error_text(exc)
    return out


# =========================================================================== #
# SPECS / PARAMS
# =========================================================================== #

@tool()
def read_specs() -> dict:
    """Read SPECS.md (the requirements document) of the current project."""
    project = ctx.require_project()
    return {"content": project.specs_path.read_text(encoding="utf-8")}


@tool()
def write_specs(content: Annotated[str, Field(description=(
        "Full SPECS.md text. Required sections in this order: '# SPECS — <slug>', "
        "'## Goal', '## Geometry', '## Materials', '## Sources & Waveforms', '## Ports', "
        "'## Monitors & Probes', '## Boundaries & Domain', '## Mesh & Accuracy', "
        "'## Run Control', '## Required Outputs', '## Open Questions', '## Change Log'. "
        "Content under each heading is free-form."))]) -> dict:
    """Replace SPECS.md after validating its required sections (nothing is written on
    error). Keep the Change Log section up to date with every change of intent."""
    project = ctx.require_project()
    issues = specs.validate_specs(content, project.slug)
    errors = [i for i in issues if getattr(i, "severity", "error") == "error"]
    if errors:
        raise ToolError("SPECS.md not written:\n- " + "\n- ".join(i.message for i in errors))
    project.specs_path.write_text(content if content.endswith("\n") else content + "\n",
                                  encoding="utf-8")
    return {"written": str(project.specs_path),
            "warnings": [i.message for i in issues if i not in errors]}


def _resolved_table(doc) -> list[dict]:
    try:
        resolved = params.resolve(doc)
    except params.ParamsError:
        return []
    return [{"name": r.name, "group": r.group, "unit": r.unit, "dimension": r.dimension,
             "value": r.value_si if r.is_string else r.storage_value,
             "storage_unit": "-" if r.is_string else U.STORAGE_UNIT.get(r.dimension, "-"),
             "expr": r.expr} for r in resolved.values()]


@tool()
def read_params() -> dict:
    """Read PARAMS.md with every parameter resolved (values in storage units: mm, Hz,
    s, deg, SI otherwise), the sweep definitions and any validation issues."""
    text, doc = ctx.read_params_doc()
    return {"content": text, "resolved": _resolved_table(doc),
            "sweeps": [{"name": e.name, "values": e.value_text, "unit": e.unit}
                       for e in doc.sweeps],
            "issues": ["line {} [{}]: {}".format(i.line, i.severity, i.message)
                       for i in params.validate(doc)]}


def _sync_report(sync: dict) -> dict:
    return {k: v for k, v in sync.items() if v}


@tool(modifies=True)
def write_params(content: Annotated[str, Field(description=(
        "Full PARAMS.md text. Format: '# PARAMS — <slug>', groups '## Model', "
        "'## Materials', '## Excitation', '## Ports', '## Monitors', '## Simulation', "
        "'## Sweep'; lines 'NAME = value [unit]  # description' with UPPER_SNAKE_CASE "
        "names (no unit suffix), required case-sensitive unit (mm, GHz, mHz, ns, ohm, "
        "pF, deg, -, ...), values as numbers, quoted strings or expressions of other "
        "params with + - * / ( ). Sweep lines: 'NAME = [v1, v2, v3] [unit]'."))]) -> dict:
    """Validate PARAMS.md, write it and sync it into FreeCAD (the file is the source of
    truth).

    On any error nothing is written and the errors (with line numbers) are returned.
    After writing, values are pushed into the Params spreadsheet and the model is
    recomputed. The report lists created/updated names, drift (cells edited by hand in
    FreeCAD that were overwritten), unknown_references (bindings to names that no
    longer exist), unused names and recompute errors."""
    project = ctx.require_project()
    doc = params.parse_params(content)
    issues = params.validate(doc)
    errs = params.errors(issues)
    if errs:
        raise ToolError("PARAMS.md not written:\n" + "\n".join(
            "line {}: {}".format(i.line, i.message) for i in errs))
    if doc.title_slug and doc.title_slug != project.slug:
        raise ToolError("Title must be '# PARAMS — {}'.".format(project.slug))
    old = project.params_path.read_text(encoding="utf-8") if project.params_path.exists() \
        else None
    project.params_path.write_text(content if content.endswith("\n") else content + "\n",
                                   encoding="utf-8")
    try:
        sync = ctx.sync_params()
    except Exception:
        if old is not None:
            project.params_path.write_text(old, encoding="utf-8")
        raise
    return {"written": str(project.params_path), "sync": _sync_report(sync),
            "warnings": ["line {}: {}".format(i.line, i.message) for i in issues
                         if i not in errs]}


@tool(modifies=True)
def sync_params() -> dict:
    """Push PARAMS.md into FreeCAD again (e.g. after the user edited the Params sheet or
    the file by hand). The file wins; overwritten cells are reported as drift."""
    return {"sync": _sync_report(ctx.sync_params())}


@tool()
def get_param(name: Annotated[str, Field(description="Parameter name, e.g. 'F_CENTER'.")]
              ) -> dict:
    """One resolved parameter: value (storage unit), unit, dimension, expression, group."""
    _text, doc = ctx.read_params_doc()
    entry = doc.entry(name)
    if entry is None:
        raise ToolError("{} is not defined in PARAMS.md.".format(name))
    resolved = {r["name"]: r for r in _resolved_table(doc)}
    out = {"name": name, "line": entry.line, "value_text": entry.value_text,
           "unit": entry.unit, "description": entry.description}
    out.update(resolved.get(name, {}))
    return out


@tool(modifies=True)
def set_param(name: Annotated[str, Field(description="Parameter name (existing or new).")],
              value: Annotated[Any, Field(description=(
                  "Number, quoted string, or expression of other params, e.g. 2.4, "
                  "'\"FR4\"', 'CYL_D/2'."))],
              unit: Annotated[Optional[str], Field(description=(
                  "Unit (case-sensitive). Optional for an existing parameter (keeps its "
                  "unit)."))] = None,
              description: Annotated[Optional[str], Field(description=(
                  "Description; required when adding a new parameter."))] = None,
              group: Annotated[Optional[str], Field(description=(
                  "Group for a NEW parameter: Model, Materials, Excitation, Ports, "
                  "Monitors, Simulation."))] = None) -> dict:
    """Change (or add) one PARAMS.md line, validate the whole file, then sync to FreeCAD.

    Only that line is rewritten; nothing changes if the result would be invalid."""
    project = ctx.require_project()
    text, _doc = ctx.read_params_doc()
    new_text = params.set_value(text, name, value, unit, group=group,
                                description=description)
    doc = params.parse_params(new_text)
    errs = params.errors(params.validate(doc))
    if errs:
        raise ToolError("Not changed:\n" + "\n".join(
            "line {}: {}".format(i.line, i.message) for i in errs))
    project.params_path.write_text(new_text, encoding="utf-8")
    sync = ctx.sync_params()
    return {"param": get_param(name), "sync": _sync_report(sync)}


def _expr_dimension(expr: str) -> str | None:
    """Dimension of a PARAMS expression ('=A/2'), or None if it cannot be computed."""
    body = expr.strip().lstrip("=").strip()
    try:
        resolved = ctx.resolved_params()
        node = params.parse_expression(body)
        env = {}
        for name, rp in resolved.items():
            if rp.is_string:
                continue
            env[name] = (float(rp.value_si), U.dim_vector(rp.dimension))
        missing = [n for n in params.expression_names(node) if n not in env]
        if missing:
            raise ToolError("Unknown parameter(s) in {!r}: {} (define them in "
                            "PARAMS.md first).".format(expr, ", ".join(missing)))
        _value, dim = params._evaluate(node, env)
        return U.dimension_name(dim)
    except ToolError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ToolError("Invalid expression {!r}: {}".format(expr, exc))


@tool(modifies=True)
def bind_param(object: Annotated[str, Field(description="Object label or name.")],
               property: Annotated[str, Field(description=(
                   "Property name, e.g. 'Radius', 'Height', 'Frequency', 'MaxFrequency', "
                   "'Position.x', 'Placement.Base.z'."))],
               expression: Annotated[str, Field(description=(
                   "Expression over PARAMS names, e.g. '=CYLINDER_DIAMETER/2'."))]) -> dict:
    """Drive an object property by a PARAMS expression (geometry or Wavesim setup).

    The expression's dimension must match the property's (a frequency cannot drive
    a length); the property then follows PARAMS.md on every sync."""
    dim = _expr_dimension(expression)
    prop_dim = ctx.call("property_dimension_of", obj=object, prop=property)["dimension"]
    if prop_dim and dim != prop_dim:
        raise ToolError("{} is a {} but {}.{} expects a {}.".format(
            expression, dim, object, property, prop_dim))
    return ctx.call("bind_param", obj=object, prop=property, expression=expression)


@tool(modifies=True)
def unbind_param(object: Annotated[str, Field(description="Object label or name.")],
                 property: Annotated[str, Field(description="Bound property.")]) -> dict:
    """Remove a parameter binding (the property keeps its current value)."""
    return ctx.call("unbind_param", obj=object, prop=property)


@tool()
def list_bindings() -> dict:
    """Every property driven by a PARAMS expression, with the parameters it uses."""
    return {"bindings": ctx.call("list_bindings")}


# =========================================================================== #
# Generated pass-through tools (workbench API)
# =========================================================================== #

_CATALOG_PATH = Path(__file__).with_name("api_catalog.json")
_HIDDEN_PARAMS = {"doc", "sim", "progress"}

#: API function -> (tool name, modifies model). Functions not listed here are
#: not exposed directly (document ops, run plumbing, params sync, fingerprint...).
_PROXIES = {
    # geometry
    "create_box": ("create_box", True), "create_cylinder": ("create_cylinder", True),
    "create_sphere": ("create_sphere", True), "create_cone": ("create_cone", True),
    "create_torus": ("create_torus", True), "create_wedge": ("create_wedge", True),
    "create_extruded_polygon": ("create_extruded_polygon", True),
    "boolean": ("boolean", True), "transform": ("transform", True),
    "mirror": ("mirror", True), "linear_array": ("linear_array", True),
    "polar_array": ("polar_array", True), "fillet": ("fillet", True),
    "chamfer": ("chamfer", True), "measure": ("measure", False),
    "check_geometry": ("check_geometry", False), "delete_object": ("delete_object", True),
    "rename_object": ("rename_object", True), "list_objects": ("list_objects", False),
    # simulation / mesh / domain
    "set_solver_mode": ("set_solver_mode", True), "set_run_settings": ("set_run_settings", True),
    "set_domain": ("set_domain", True), "set_mesh": ("set_mesh", True),
    "mesh_info": ("mesh_info", False), "refine_body": ("refine_body", True),
    # materials
    "create_material": ("create_material", True), "assign_material": ("assign_material", True),
    "unassign_material": ("unassign_material", True), "set_material": ("set_material", True),
    "list_materials": ("list_materials", False),
    # excitation / electrostatics / magnetostatics / port matrix
    "add_source": ("add_source", True), "add_gaussian_beam": ("add_gaussian_beam", True),
    "add_lumped_port": ("add_lumped_port", True), "add_waveguide_port": ("add_waveguide_port", True),
    "set_excitation": ("set_excitation", True), "set_potential": ("set_potential", True),
    "add_current_loop": ("add_current_loop", True),
    "add_current_port": ("add_current_port", True),
    "configure_port_matrix": ("configure_port_matrix", False),
    # monitors
    "add_probe": ("add_probe", True), "add_snapshot": ("add_snapshot", True),
    "add_energy_monitor": ("add_energy_monitor", True),
    "add_dissipation_monitor": ("add_dissipation_monitor", True),
    "add_voltage_monitor": ("add_voltage_monitor", True),
    "add_current_monitor": ("add_current_monitor", True),
    "add_field_line_monitor": ("add_field_line_monitor", True),
    "set_monitor_path": ("set_monitor_path", True),
    # setup inspection / editing
    "list_setup": ("list_setup", False), "get_object_props": ("get_object", False),
    "set_object_props": ("modify_object", True),
    "delete_setup_object": ("delete_setup_object", True),
    # view only
    "cross_section": ("cross_section", False), "set_visibility": ("set_visibility", False),
    # chains (runs: start_chain_run / load_results)
    "new_chain": ("new_chain", True), "add_chain_member": ("add_chain_member", True),
    "remove_chain_member": ("remove_chain_member", True),
    "connect_interfaces": ("connect_interfaces", True),
    "add_chain_element": ("add_chain_element", True),
    "set_chain_circuit": ("set_chain_circuit", True),
    "chain_netlist": ("chain_netlist", False), "list_chain": ("list_chain", False),
    "validate_chain": ("validate_chain", False),
}

_COMMON_FOOTER = (
    "\n\nQuantities: a plain number uses the default unit stated above (mm for lengths, "
    "Hz, s, deg, ohm, F, H, V, A, S/m); a string '<number> <unit>' with a case-sensitive "
    "unit ('2.4 GHz', '50 mHz' is millihertz); or a PARAMS expression '=NAME/2' which "
    "binds the property to PARAMS.md. Objects are referenced by label (or internal "
    "name).")

#: Argument-name -> expected dimension, for checking '=EXPR' arguments.
_ARG_DIMENSIONS = [
    (re.compile(r"angle"), "angle"),
    (re.compile(r"freq|fmax"), "frequency"),
    (re.compile(r"time|duration"), "time"),
    (re.compile(r"resist"), "resistance"), (re.compile(r"capacit"), "capacitance"),
    (re.compile(r"inductan"), "inductance"), (re.compile(r"volt"), "voltage"),
    (re.compile(r"sigma"), "conductivity"),
    (re.compile(r"^(eps|mu|amplitude|count)$"), "dimensionless"),
    (re.compile(r"radius|diameter|length|width|height|size|spacing|offset|position|"
                r"translate|center|centre|thickness|waist|distance|point|cell|"
                r"^[xyz][12]?(min|max)?$|base"), "length"),
]


def _expected_dim(arg: str) -> str | None:
    for pattern, dim in _ARG_DIMENSIONS:
        if pattern.search(arg.lower()):
            return dim
    return None


def _check_expr_args(kwargs: dict):
    """Refuse '=EXPR' arguments whose dimension clearly mismatches the argument."""

    def walk(arg, value):
        if isinstance(value, str) and value.strip().startswith("="):
            want = _expected_dim(arg)
            got = _expr_dimension(value)
            if want and got != want:
                raise ToolError("{} = {!r}: the expression is a {} but {} expects a {}."
                                .format(arg, value, got, arg, want))
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(arg, item)
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(key if _expected_dim(key) else arg, item)

    for key, value in kwargs.items():
        walk(key, value)


def _param_docs(doc: str) -> dict:
    out = {}
    current = None
    for line in doc.splitlines():
        m = re.match(r"\s*:param\s+([\w, ]+):\s*(.*)", line)
        if m:
            names = [n.strip() for n in m.group(1).split(",")]
            current = names
            for n in names:
                out[n] = m.group(2).strip()
            continue
        if re.match(r"\s*:(returns?|raises?)\b", line):
            current = None
            continue
        if current and line.strip():
            for n in current:
                out[n] += " " + line.strip()
        elif not line.strip():
            current = None
    return out


def _make_proxy(entry: dict, tool_name: str, modifies: bool):
    api_name = entry["name"]
    pdocs = _param_docs(entry["doc"])
    sig_params = []
    annotations = {}
    for p in entry["params"]:
        if p["name"] in _HIDDEN_PARAMS:
            continue
        rename = "object" if p["name"] == "obj" else p["name"]
        desc = pdocs.get(p["name"], "")
        required = p["default"] == "__required__"
        ann = Annotated[Any, Field(description=desc or rename)]
        default = inspect.Parameter.empty if required else None
        if not required and p["default"] not in (None, "__required__"):
            desc = "{} (default {})".format(desc, json.dumps(p["default"])) \
                if desc else "default {}".format(json.dumps(p["default"]))
            ann = Annotated[Any, Field(description=desc)]
        sig_params.append(inspect.Parameter(rename, inspect.Parameter.KEYWORD_ONLY,
                                            default=default, annotation=ann))
        annotations[rename] = ann

    def proxy(**kwargs):
        kwargs = {("obj" if k == "object" else k): v for k, v in kwargs.items()
                  if v is not None}
        _check_expr_args(kwargs)
        result = ctx.call(api_name, **kwargs)
        return result if isinstance(result, dict) else {"result": result}

    proxy.__signature__ = inspect.Signature(sig_params)
    proxy.__annotations__ = annotations
    proxy.__name__ = tool_name
    proxy.__doc__ = entry["doc"] + _COMMON_FOOTER
    proxy.__qualname__ = tool_name
    tool(tool_name, modifies=modifies)(proxy)


def _register_proxies():
    try:
        catalog = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    for entry in catalog.get("functions", []):
        spec = _PROXIES.get(entry["name"])
        if spec:
            _make_proxy(entry, *spec)


_register_proxies()


@tool()
def validate_setup(throughput: Annotated[Optional[float], Field(description=(
        "Assumed solver speed in cell-updates per second for the runtime estimate "
        "(default 1e8). Calibrate from a previous run: cells*steps/wall_time_s."))] = None
                   ) -> dict:
    """Check the setup before a run (nothing is voxelized or written).

    Errors (run refused): no geometry assigned, invalid shapes, grid above PARAMS
    MAX_NUM_CELLS, sources/monitors outside the domain, no excitation (FDTD), no
    conductor (electrostatic), no current source or a broken DC Current Port
    (magnetostatic), non-positive max time/frequency. Warnings: solids
    without material, overlapping bodies, objects in the PML, lossy-material time
    step, PML shell geometry, a DC Current Port's return path, ... Estimates: cells,
    memory, dt, steps, runtime."""
    resolved = ctx.resolved_params()
    max_cells = None
    if "MAX_NUM_CELLS" in resolved and not resolved["MAX_NUM_CELLS"].is_string:
        max_cells = resolved["MAX_NUM_CELLS"].storage_value
    out = ctx.call("validate_setup", max_cells=max_cells, throughput=throughput)
    out["max_cells_from_params"] = max_cells
    return out


@tool(modifies=True)
def import_step(path: Annotated[str, Field(description=(
        "Path of a .step/.stp file INSIDE the current project folder (relative to the "
        "project root, e.g. 'imports/antenna.step'). Ask the user to copy the file there."))],
                label_prefix: Annotated[Optional[str], Field(description=(
                    "Optional prefix for the imported objects' labels."))] = None) -> dict:
    """Import a STEP file into the model (read-only access, project folder only)."""
    file = ctx.resolve_in_project(path, must_exist=True)
    if file.suffix.lower() not in (".step", ".stp"):
        raise ToolError("Only .step/.stp files can be imported.")
    res = ctx.call("import_step", path=str(file), label_prefix=label_prefix)
    return res if isinstance(res, dict) else {"objects": res}


# =========================================================================== #
# Previews
# =========================================================================== #

def _image_result(info: dict, path: Path):
    project = ctx.require_project()
    info = dict(info)
    info["path"] = path.relative_to(project.root).as_posix()
    return [json.dumps(info, indent=1), Image(path=str(path))]


@tool()
def screenshot(view: Annotated[str, Field(description=(
        "iso | front | back | top | bottom | left | right | current"))] = "iso",
               width: Annotated[int, Field(description="Pixels, 64..4096.")] = 1280,
               height: Annotated[int, Field(description="Pixels, 64..4096.")] = 960):
    """Capture the FreeCAD 3D view (fit to the model) and show it in chat.

    Saved as previews/<NN>_<view>.png in the project; returns the path and the image.
    Use after every significant geometry/setup step so the user can confirm it."""
    project = ctx.require_project()
    path = project.next_preview_path(view)
    info = ctx.call("screenshot", view=view, path=str(path), width=width, height=height)
    return _image_result(info, path)


@tool()
def capture_window(object: Annotated[str, Field(description=(
        "A setup object (port, monitor, material...) or a result leaf, by label or "
        "name."))],
                   options: Annotated[Optional[dict], Field(description=(
                       "Settings applied first, as a user would click them: "
                       "{\"combo\": [\"Bz\"], \"check\": {\"Vectors\": false}, "
                       "\"xlim\": [x0, x1], \"ylim\": [y0, y1]}. combo picks, in each "
                       "drop-down that offers it, the item with that text; check sets a "
                       "checkbox by its label; xlim/ylim (plot units) zoom a result "
                       "plot."))] = None,
                   width: Annotated[Optional[int], Field(description=(
                       "Resize a result window first (pixels)."))] = None,
                   height: Annotated[Optional[int], Field(description=(
                       "Resize a result window first (pixels)."))] = None):
    """Capture an object's task panel, or a result's window, and show it in chat.

    For what screenshot cannot reach: a setup object's panel (what a double-click
    opens) is captured and closed without applying anything; a result leaf's window
    is opened, set up, captured and closed. Saved as previews/<NN>_<object>.png in
    the project; returns the path and the image."""
    project = ctx.require_project()
    path = project.next_preview_path(object)
    info = ctx.call("capture_window", obj=object, path=str(path), options=options,
                    width=width, height=height)
    return _image_result(info, path)


@tool()
def voxel_preview(plane: Annotated[str, Field(description="Slice normal: x, y or z.")] = "z",
                  offset: Annotated[Any, Field(description=(
                      "Slice position along that axis (default unit mm; default: domain "
                      "centre)."))] = None,
                  quantity: Annotated[str, Field(description=(
                      "material (eps + PEC black) | eps | sigma | pec"))] = "material"):
    """Show what the solver will see: the voxelized materials on one grid slice.

    Voxelizes the model (can take a while on fine grids), saves
    previews/<NN>_voxels_<plane>.png and returns it. Use to check that thin features
    and gaps survive the mesh."""
    project = ctx.require_project()
    path = project.next_preview_path("voxels_{}".format(plane))
    info = ctx.call("voxel_preview", plane=plane, offset=offset, path=str(path),
                    quantity=quantity, _timeout=1800)
    return _image_result(info, path)


# =========================================================================== #
# Runs
# =========================================================================== #

@tool()
def start_run(run_name: Annotated[str, Field(description=(
        "Short name, slugified into runs/<YYYYMMDD-HHMM>_<name>/ (e.g. 'baseline')."))],
              steps: Annotated[Optional[int], Field(description=(
                  "FDTD time steps for this run only (default: from the max time and the "
                  "CFL step). Use a few hundred for a quick check."))] = None,
              duration: Annotated[Any, Field(description=(
                  "Simulated time span, e.g. '5 ns' (sets the Simulation's max time "
                  "permanently; prefer a PARAMS binding for repeatability)."))] = None
              ) -> dict:
    """Start a simulation run; returns immediately with a run_id.

    Steps: sync PARAMS -> validate_setup (errors refuse the run) -> archive stale runs
    -> new run folder -> job export in FreeCAD (voxelization; model changes are
    refused meanwhile) -> fingerprint.json + PARAMS.snapshot.md -> runner.py starts in
    a separate, visible console window (closing it cancels the run). Poll
    get_progress(run_id)."""
    return orchestrate.start_run(ctx, run_name, steps, duration)


@tool()
def start_chain_run(run_name: Annotated[str, Field(description=(
        "Short name, slugified into runs/<YYYYMMDD-HHMM>_<name>/."))],
                    chain: Annotated[Optional[str], Field(description=(
                        "The chain's document (name or label); default: the active "
                        "document."))] = None) -> dict:
    """Run a chain: its member simulations together, joined by its circuit.

    Steps: validate_chain (errors refuse the run) -> new run folder -> every member
    voxelized into its own job folder there (the model is locked meanwhile) ->
    runner.py --chain starts in a separate, visible console window. Poll
    get_progress(run_id); load_results(run_id) then fills the chain's Results group
    (each interface's V/I) and each open member document's."""
    return orchestrate.start_chain_run(ctx, run_name, chain)


@tool()
def get_progress(run_id: Annotated[str, Field(description=(
        "Run id from start_run/list_runs, e.g. 'runs/20261102-1040_baseline'."))]) -> dict:
    """Progress of a run or port-matrix run.

    state: exporting | starting | running | finished | failed | cancelled; percent,
    elapsed_s, eta_s, last_status (runner STATUS line), error_tail (traceback for a
    failed run). 'cancelled' means the console window was closed or cancel_run was
    used; 'failed' means the solver exited with an error."""
    return orchestrate.run_progress(ctx, run_id)


@tool()
def cancel_run(run_id: Annotated[str, Field(description="Run, matrix or sweep id.")]
               ) -> dict:
    """Cancel a run (kills the solver), a port-matrix run, or a whole sweep."""
    if run_id.startswith("sweeps/") and run_id.count("/") == 1:
        return orchestrate.cancel_sweep(ctx, run_id)
    return orchestrate.cancel_run(ctx, run_id)


@tool()
def list_runs() -> dict:
    """Current runs and sweeps of the project (stale ones are archived first) with
    state, date, solver mode, steps and wall time. Archived runs are in
    runs/_archive and are not listed."""
    project = ctx.require_project()
    arch = ctx.auto_archive()
    items = []
    for info in archive.scan_runs(project):
        d = info.to_dict()
        if info.kind == "run" and info.state in archive.ACTIVE_STATES:
            try:
                d.update({k: v for k, v in orchestrate.run_progress(ctx, info.run_id).items()
                          if k in ("state", "percent", "eta_s")})
            except Exception:  # noqa: BLE001
                pass
        out_dir = project.outputs_dir_for(info.run_id)
        d["exported"] = (out_dir / "summary.md").exists()
        items.append(d)
    return {"runs": items, "archived_now": arch.get("archived", []),
            "index": project.run_id(project.index_path)}


@tool()
def load_results(run_id: Annotated[str, Field(description="Finished run id.")]) -> dict:
    """Load a finished run's results into FreeCAD's tree (Results group / Port Matrix;
    for a chain run the chain's Results and each open member document's) so the user
    can double-click result nodes to plot them."""
    project = ctx.require_project()
    run_dir = project.run_dir(run_id)
    state = orchestrate.runs.read_state(run_dir)
    if state.get("kind") == "chain":
        return ctx.call("load_chain_results", chain=state.get("chain"),
                        workdir=str(run_dir))
    if state.get("kind") == "matrix":
        ports = (state.get("plan") or {}).get("ports")
        names = [p.get("name") or p.get("label") if isinstance(p, dict) else p
                 for p in ports or []]
        return ctx.call("load_port_matrix_results", root_dir=str(run_dir),
                        ports=names or None)
    return ctx.call("load_results", workdir=str(run_dir))


@tool()
def archive_run(run_id: Annotated[str, Field(description=(
        "Run or sweep id to move into _archive (with its outputs). Nothing is deleted."))]
                ) -> dict:
    """Manually archive a run or a whole sweep (never a running one)."""
    project = ctx.require_project()
    new_id = archive.archive_run(project, run_id, ctx.is_active)
    archive.regenerate_index(project)
    return {"archived": run_id, "now": new_id}


@tool()
def run_port_matrix(run_name: Annotated[str, Field(description="Short name for the run.")],
                    ports: Annotated[Optional[list], Field(description=(
                        "Port labels to include (>= 2 matrix-capable ports); default: all."
                    ))] = None,
                    steps: Annotated[Optional[int], Field(description=(
                        "Time steps per drive (default from max time)."))] = None) -> dict:
    """Run an N-port matrix: one solver run per driven port (sequentially, each in its
    own console window), giving Z and S-parameters after export_results. Returns
    immediately; poll get_progress(run_id)."""
    return orchestrate.run_port_matrix(ctx, run_name, ports, steps)


@tool()
def run_sweep(param: Annotated[Optional[str], Field(description=(
        "Parameter to sweep (default: the one in PARAMS.md '## Sweep')."))] = None,
              values: Annotated[Optional[list], Field(description=(
                  "Explicit values (numbers) instead of the ## Sweep list."))] = None,
              unit: Annotated[Optional[str], Field(description=(
                  "Unit of 'values' (default: the parameter's unit)."))] = None,
              steps: Annotated[Optional[int], Field(description="Time steps per point.")]
              = None,
              duration: Annotated[Any, Field(description="Simulated time span, e.g. '5 ns'.")]
              = None,
              export: Annotated[bool, Field(description=(
                  "Export results of every point (default true)."))] = True) -> dict:
    """Parametric sweep: for each value set the param -> sync -> export job -> run
    (sequentially) -> export results. Writes sweeps/<...>/summary.md and results.csv
    (scalar results vs parameter). PARAMS.md is restored afterwards. Model changes
    are refused while it runs. Poll get_sweep_progress(sweep_id)."""
    return orchestrate.run_sweep(ctx, param, values, unit, steps, duration, export,
                                 lambda run_dir, out_dir: run_exporter(ctx, run_dir, out_dir))


@tool()
def get_sweep_progress(sweep_id: Annotated[str, Field(description="Sweep id from run_sweep.")]
                       ) -> dict:
    """State of a sweep: points done/total, each point's state and progress, and the
    summary/results.csv paths once finished."""
    return orchestrate.sweep_progress(ctx, sweep_id)


# =========================================================================== #
# Results
# =========================================================================== #

@tool()
def export_results(run_id: Annotated[str, Field(description="Finished run (or matrix) id.")],
                   z0: Annotated[Optional[float], Field(description=(
                       "Reference impedance for S-parameters in ohm (default 50)."))] = None,
                   mp4: Annotated[bool, Field(description=(
                       "Also write MP4 animations (needs ffmpeg)."))] = False) -> dict:
    """Export a finished run to outputs/<run>/: CSV (time series with t_s first, spectra
    with f_Hz), PNG plots, GIF animations of snapshots, Touchstone .sNp for ports,
    electrostatic capacitance/charges, magnetostatic sources, inductance and
    coupling matrices and current-monitor readings, summary.md and manifest.json (see
    docs/agent/OUTPUT_FORMATS.md). Updates outputs/INDEX.md."""
    project = ctx.require_project()
    ctx.auto_archive()
    run_dir = project.run_dir(run_id)
    if not run_dir.is_dir():
        raise ToolError("Run {} does not exist (it may have been archived as stale; see "
                        "list_runs).".format(run_id))
    state = orchestrate.run_progress(ctx, run_id).get("state")
    if state != "finished":
        raise ToolError("Run {} is {}, not finished.".format(run_id, state))
    res = run_exporter(ctx, run_dir, project.outputs_dir_for(run_id), z0, mp4)
    archive.regenerate_index(project)
    return res


@tool()
def list_outputs(run_id: Annotated[str, Field(description="Run id.")]) -> dict:
    """Files exported for a run (path relative to the project, kind, description)."""
    project = ctx.require_project()
    out_dir = project.outputs_dir_for(run_id)
    if not out_dir.is_dir():
        raise ToolError("No outputs for {} yet; run export_results first.".format(run_id))
    try:
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        files = [{"path": (out_dir / f["path"]).relative_to(project.root).as_posix(),
                  "kind": f.get("kind"), "description": f.get("description")}
                 for f in manifest.get("files", [])]
        return {"outputs_dir": project.run_id(out_dir), "files": files,
                "errors": manifest.get("errors", []), "warnings": manifest.get("warnings", [])}
    except (OSError, ValueError, KeyError):
        return {"outputs_dir": project.run_id(out_dir), "files": list_files(project, out_dir)}


@tool()
def read_output(path: Annotated[str, Field(description=(
        "File inside the project, relative to its root (e.g. "
        "'outputs/20261102-1040_baseline/summary.md'). Text (csv, md, json, log, sNp) "
        "is returned as text; png/gif/jpg as an image."))],
                offset: Annotated[int, Field(description=(
                    "Character offset for long text files (see 'truncated')."))] = 0):
    """Read a result/run/project file (read-only, restricted to the project folder)."""
    file = ctx.resolve_in_project(path, must_exist=True)
    if not file.is_file():
        raise ToolError("{} is not a file.".format(path))
    suffix = file.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        if file.stat().st_size > MAX_IMAGE_BYTES:
            raise ToolError("Image too large to return ({} bytes).".format(file.stat().st_size))
        return [json.dumps({"path": path, "bytes": file.stat().st_size}),
                Image(path=str(file))]
    if is_text(file):
        return read_text(file, offset)
    raise ToolError("Cannot read {} files; use list_outputs to find CSV/MD/PNG files."
                    .format(suffix or "extension-less"))


def main():
    server.run("stdio")


if __name__ == "__main__":
    main()
