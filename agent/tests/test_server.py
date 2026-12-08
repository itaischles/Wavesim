"""Offline checks of the MCP tool surface (no FreeCAD needed)."""

import asyncio
import json

from wavesim_agent_mcp import server


def _tools():
    return {t.name: t for t in asyncio.run(server.server.list_tools())}


def test_catalog_tools_registered():
    tools = _tools()
    for name in ("create_box", "fillet", "add_waveguide_port", "add_probe", "set_mesh",
                 "validate_setup", "screenshot", "start_run", "get_progress",
                 "export_results", "read_output", "run_sweep", "write_params",
                 "check_environment", "modify_object", "get_object",
                 "add_current_loop", "add_current_port", "capture_window"):
        assert name in tools, name


def test_no_code_execution_or_raw_document_tools():
    tools = _tools()
    forbidden = {"exec", "eval", "execute", "run_python", "write_file", "new_document",
                 "open_document", "save_document", "close_document", "export_job",
                 "sync_params_to_spreadsheet", "model_fingerprint", "get_object_props",
                 "set_object_props", "new_simulation"}
    assert not forbidden & set(tools)


def test_generated_schemas_hide_doc_and_sim():
    for tool in _tools().values():
        props = tool.input_schema.get("properties", {})
        assert "doc" not in props and "sim" not in props and "progress" not in props, \
            tool.name


def test_param_docs_parsing():
    doc = ("Make it.\n\n:param label: unique label.\n:param width, height: pixels\n"
           "    continued.\n:returns: x")
    out = server._param_docs(doc)
    assert out["label"] == "unique label."
    assert out["width"] == out["height"] == "pixels continued."


def test_expected_dimensions():
    assert server._expected_dim("radius") == "length"
    assert server._expected_dim("max_frequency") == "frequency"
    assert server._expected_dim("angle") == "angle"
    assert server._expected_dim("volts") == "voltage"
    assert server._expected_dim("label") is None


def test_catalog_matches_expected_api_version():
    from wavesim_agent_mcp.rpc_client import EXPECTED_API_VERSION
    catalog = json.loads(server._CATALOG_PATH.read_text(encoding="utf-8"))
    assert catalog["api_version"] == EXPECTED_API_VERSION
    names = {f["name"] for f in catalog["functions"]}
    assert set(server._PROXIES) <= names
