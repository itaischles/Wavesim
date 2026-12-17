"""Generate docs/agent/TOOLS.md (repository root) from the MCP server's own tool registry.

    .venv\\Scripts\\python.exe scripts\\gen_tools_doc.py

Re-run after changing a tool or re-dumping the API catalog, so the document
the agent and its skills are written against is exactly what the server exposes.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wavesim_agent_mcp import server  # noqa: E402

GROUPS = [
    ("Environment & configuration", ["check_environment", "get_config", "set_config"]),
    ("Projects", ["list_projects", "create_project", "open_project", "save_project",
                  "project_status"]),
    ("SPECS.md and PARAMS.md", ["read_specs", "write_specs", "read_params", "write_params",
                                "sync_params", "get_param", "set_param", "bind_param",
                                "unbind_param", "list_bindings"]),
    ("Geometry", ["create_box", "create_cylinder", "create_sphere", "create_cone",
                  "create_torus", "create_wedge", "create_extruded_polygon", "boolean",
                  "transform", "mirror", "linear_array", "polar_array", "fillet", "chamfer",
                  "import_step", "measure", "check_geometry", "list_objects", "rename_object",
                  "delete_object"]),
    ("Simulation, mesh and domain", ["set_solver_mode", "set_run_settings", "set_domain",
                                     "set_mesh", "mesh_info", "refine_body"]),
    ("Materials", ["create_material", "assign_material", "unassign_material", "set_material",
                   "list_materials"]),
    ("Sources, ports, potentials and currents", ["add_source", "add_gaussian_beam",
                                                 "add_lumped_port", "add_waveguide_port",
                                                 "set_excitation", "set_potential",
                                                 "add_current_loop", "add_current_port",
                                                 "configure_port_matrix"]),
    ("Monitors", ["add_probe", "add_snapshot", "add_energy_monitor", "add_dissipation_monitor",
                  "add_voltage_monitor", "add_current_monitor", "add_field_line_monitor",
                  "set_monitor_path"]),
    ("Setup inspection and editing", ["list_setup", "get_object", "modify_object",
                                      "delete_setup_object", "validate_setup"]),
    ("Previews", ["screenshot", "capture_window", "voxel_preview", "cross_section",
                  "set_visibility"]),
    ("Runs, port matrix and sweeps", ["start_run", "get_progress", "cancel_run", "list_runs",
                                      "load_results", "archive_run", "run_port_matrix",
                                      "run_sweep", "get_sweep_progress"]),
    ("Chains", ["new_chain", "add_chain_member", "remove_chain_member",
                "connect_interfaces", "add_chain_element", "set_chain_circuit",
                "chain_netlist", "list_chain", "validate_chain", "start_chain_run"]),
    ("Results", ["export_results", "list_outputs", "read_output"]),
]

EXAMPLES = {
    "check_environment": {},
    "set_config": {"key": "projects_root", "value": "D:/wavesim-projects"},
    "create_project": {"name": "Patch antenna 2G4", "solver_mode": "fdtd"},
    "open_project": {"name": "patch_antenna_2g4"},
    "write_params": {"content": "# PARAMS — coax\n\n## Model\nINNER_D = 6 [mm]  # pin\n..."},
    "set_param": {"name": "SUBSTRATE_H", "value": 1.6, "unit": "mm"},
    "get_param": {"name": "F_CENTER"},
    "bind_param": {"object": "Substrate", "property": "Height",
                   "expression": "=SUBSTRATE_H"},
    "unbind_param": {"object": "Substrate", "property": "Height"},
    "import_step": {"path": "imports/housing.step"},
    "validate_setup": {},
    "screenshot": {"view": "iso"},
    "capture_window": {"object": "Port1"},
    "add_current_loop": {"circle": {"center": [0, 0, 0], "radius": 10, "normal": "z"},
                         "current": "500 mA"},
    "add_current_port": {"terminal_a": {"object": "Ring", "face": {"normal": "+y"}},
                         "terminal_b": {"object": "Ring", "face": {"normal": "-y"}},
                         "current": 1},
    "voxel_preview": {"plane": "z", "offset": "0.8 mm"},
    "start_run": {"run_name": "baseline", "steps": 400},
    "get_progress": {"run_id": "runs/20261102-1040_baseline"},
    "cancel_run": {"run_id": "runs/20261102-1040_baseline"},
    "load_results": {"run_id": "runs/20261102-1040_baseline"},
    "archive_run": {"run_id": "runs/20261102-1040_baseline"},
    "run_port_matrix": {"run_name": "matrix", "steps": 2000},
    "run_sweep": {"param": "INNER_D", "values": [5, 6, 7], "unit": "mm"},
    "get_sweep_progress": {"sweep_id": "sweeps/20261102-1100_inner_d"},
    "export_results": {"run_id": "runs/20261102-1040_baseline"},
    "list_outputs": {"run_id": "runs/20261102-1040_baseline"},
    "read_output": {"path": "outputs/20261102-1040_baseline/summary.md"},
    "get_object": {"object": "Port 1"},
    "modify_object": {"object": "Probe (Ez)", "props": {"Position": [0, 0, "=H/2"]}},
    "delete_setup_object": {"object": "Probe (Ez)"},
    "delete_object": {"object": "Old box"},
    "rename_object": {"object": "Box", "new_label": "Substrate"},
    "measure": {"object": "Outer"},
}

ERRORS = """\
## Errors

A failing tool returns an MCP error result whose text starts with
`Error executing tool <name>:` followed by one of:

| Text starts with | Meaning | What the agent should do |
|---|---|---|
| (plain sentence) | Validation failed in the server (bad unit, missing project, path outside the project, model busy, run not finished, PARAMS error with line numbers) | Fix the input and retry, or tell the user |
| `[ApiError]` | The workbench refused the change (unknown object, duplicate label, out-of-range value, wrong solver mode, no edge matched a selector, ...) | Fix the arguments; use `list_objects` / `list_setup` / `get_object` to inspect |
| `[UsageError]` | Argument names/types do not match the API function | Re-read this document |
| `[AuthError]` / `[VersionMismatch]` | Token wrong / workbench and server versions differ | `check_environment`, then ask the user |
| `[Timeout]` | FreeCAD did not answer in time (the operation may still finish) | Poll `project_status`, retry later |
| `[InternalError]` / `Internal error in` | A bug; a short trace is attached | Report it to the user verbatim |
| `The FreeCAD Agent bridge is not reachable` | FreeCAD closed or bridge switched off | Ask the user to start FreeCAD and switch on *Wavesim → Agent Bridge* |
| `The model is in use by ...` | A job export or a sweep holds the model | Wait; poll `get_progress` / `get_sweep_progress` |
"""

HEADER = """\
# Wavesim agent — MCP tool catalogue

Generated by `scripts/gen_tools_doc.py` from the running server's tool registry
(do not edit by hand). Server: `wavesim_agent_mcp` {version}; workbench scripting
API version {api}. {count} tools.

This is the reference the Wavesim agent and its skills (`.github/`) are written
against. Read
[ARCHITECTURE.md](ARCHITECTURE.md), [PARAMS_FORMAT.md](PARAMS_FORMAT.md),
[PROJECT_LAYOUT.md](PROJECT_LAYOUT.md) and [OUTPUT_FORMATS.md](OUTPUT_FORMATS.md)
alongside it.

## Conventions (all tools)

* **No document/simulation arguments.** Every tool works on the *current project*
  (`create_project` / `open_project`); its FreeCAD document is activated
  automatically.
* **Objects** are referenced by their **label** (unique) or internal name.
* **Quantities.** A plain number is read in the argument's default unit — mm for
  lengths, Hz, s, deg, ohm, F, H, V, A, S/m — as stated per argument. A string
  `"<number> <unit>"` uses a **case-sensitive** unit from the whitelist (`"2.4 GHz"`;
  `"50 mHz"` is millihertz, not megahertz). A string starting with `=` is a
  **PARAMS expression** (`"=SUBSTRATE_H/2"`, names from PARAMS.md, `+ - * / ( )`);
  the property is bound to it and follows PARAMS.md. The server refuses an
  expression whose dimension does not fit the argument (a frequency as a length).
* **Units whitelist:** `m mm um nm cm | Hz kHz MHz GHz THz mHz | s ms us ns ps fs |
  S/m | ohm kohm Mohm mohm | F mF uF nF pF fF | H mH uH nH pH | V mV kV | A mA uA |
  deg rad | -`.
* **Edge/face selectors** (fillet, chamfer, port terminals) are declarative,
  never indices: `{{"type": "all"}}`, `{{"parallel_to": "z"}}`, `{{"normal": "+z"}}`
  (faces), `{{"at_z": 1.6}}` (also `at_x`, `at_y`), `{{"near_point": [x, y, z]}}`,
  combinable (AND), optional `"tolerance"`.
* **Undo.** Each model-changing call is one FreeCAD undo step (Ctrl+Z works for
  the user).
* **Busy model.** While a run's job export or a sweep is using the model, every
  model-changing tool is refused with "The model is in use by ...".
* **Automatic archiving.** After every model-changing tool (and before
  `list_runs`, `start_run`, `export_results`), runs whose fingerprint no longer
  matches the model are moved to `runs/_archive` (with their outputs) and
  `outputs/INDEX.md` is regenerated; the result then contains `archived_runs`.
* **Logging.** Every call is appended to `<project>/log/actions.jsonl`.
* **Returns** are JSON objects; FreeCAD objects are described as
  `{{"name", "label", "type", "properties": {{...}}, "expressions": {{...}}}}` with
  lengths in mm, frequencies in Hz, times in s, angles in deg. `screenshot`,
  `voxel_preview` and image `read_output` also return the image itself.
* There is **no** tool to run code or write arbitrary files — by design.

## Typical workflow

1. `check_environment` (fix anything failing with `set_config` or by asking the user).
2. `create_project` (or `list_projects` + `open_project`).
3. `write_specs` (requirements, open questions), then `write_params` (every number).
4. Geometry tools with `"=PARAM"` dimensions; `screenshot`.
5. `create_material` / `assign_material`; `set_run_settings`, `set_mesh`, `set_domain`.
6. Sources/ports, monitors; `list_setup`, `validate_setup`, `voxel_preview`.
7. `start_run` → poll `get_progress` → `export_results` → `list_outputs` / `read_output`
   → optionally `load_results`.
8. Changes: `set_param` (stale runs archive themselves), `run_sweep`, `run_port_matrix`.
"""


def _schema_rows(schema: dict) -> list[str]:
    props = schema.get("properties", {})
    required = set(schema.get("required", []))
    rows = []
    for name, spec in props.items():
        typ = spec.get("type")
        if not typ and "anyOf" in spec:
            typ = "/".join(s.get("type", "?") for s in spec["anyOf"] if s.get("type") != "null")
        typ = typ or "any (JSON)"
        default = "" if name in required else json.dumps(spec.get("default"))
        desc = (spec.get("description") or "").replace("\n", " ").replace("|", "\\|")
        rows.append("| `{}` | {} | {} | {} | {} |".format(
            name, typ, "yes" if name in required else "no", default, desc))
    return rows


def _example(tool, schema) -> str:
    if tool in EXAMPLES:
        return json.dumps(EXAMPLES[tool], ensure_ascii=False)
    return ""


def main():
    tools = {t.name: t for t in asyncio.run(server.server.list_tools())}
    catalog = json.loads(server._CATALOG_PATH.read_text(encoding="utf-8"))
    from wavesim_agent_mcp import __version__
    out = [HEADER.format(version=__version__, api=catalog["api_version"], count=len(tools))]
    out.append("## Index\n")
    for title, names in GROUPS:
        out.append("* **{}:** {}".format(title, ", ".join(
            "[`{}`](#{})".format(n, n) for n in names if n in tools)))
    listed = {n for _t, names in GROUPS for n in names}
    missing = sorted(set(tools) - listed)
    if missing:
        GROUPS.append(("Other", missing))
        out.append("* **Other:** " + ", ".join("`{}`".format(n) for n in missing))
    out.append("")
    out.append(ERRORS)
    for title, names in GROUPS:
        out.append("## {}\n".format(title))
        for name in names:
            t = tools.get(name)
            if t is None:
                continue
            desc = (t.description or "").strip()
            desc = re.sub(r"\n(Quantities: a plain number.*)$", "", desc, flags=re.S)
            out.append("### {}\n".format(name))
            out.append(desc + "\n")
            rows = _schema_rows(t.input_schema)
            if rows:
                out.append("| Argument | Type | Required | Default | Description |")
                out.append("|---|---|---|---|---|")
                out.extend(rows)
                out.append("")
            else:
                out.append("_No arguments._\n")
            ex = _example(name, t.input_schema)
            if ex:
                out.append("Example call: `{}({})`\n".format(name, ex))
    target = ROOT.parent / "docs" / "agent" / "TOOLS.md"
    target.write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("wrote {} ({} tools)".format(target, len(tools)))


if __name__ == "__main__":
    main()
