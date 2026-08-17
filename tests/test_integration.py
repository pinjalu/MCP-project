"""End-to-end test of a realistic multi-project session.

Unlike the per-tool tests in test_server.py (each of which starts from a
fresh, empty registry), this test keeps ONE server and ONE registry alive
across every step - the same way a real MCP client conversation would -
to prove the tools stay correct and isolated when chained together, not
just when called one at a time in isolation.
"""

import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def test_full_multi_project_session(tmp_path):
    # --- Set up two real, different projects on disk ---
    backend_dir = tmp_path / "backend"
    backend_dir.mkdir()
    (backend_dir / "pyproject.toml").write_text("[project]\nname='backend'\n")
    (backend_dir / "pytest.ini").write_text("[pytest]\n")
    (backend_dir / ".git").mkdir()
    (backend_dir / "src").mkdir()
    (backend_dir / "src" / "main.py").write_text("print('hello')")

    frontend_dir = tmp_path / "frontend"
    frontend_dir.mkdir()
    (frontend_dir / "package.json").write_text("{}")
    (frontend_dir / ".git").mkdir()

    registry = ProjectRegistry()
    mcp = create_server(registry)

    # --- Register both projects in one session ---
    backend_reg = _payload(_call(mcp, "register_project", {"path": str(backend_dir)}))
    frontend_reg = _payload(_call(mcp, "register_project", {"path": str(frontend_dir)}))
    backend_id = backend_reg["project_id"]
    frontend_id = frontend_reg["project_id"]
    assert backend_id != frontend_id

    # --- list_projects sees both ---
    listed = [json.loads(item.text) for item in _call(mcp, "list_projects", {}).content]
    assert {p["project_id"] for p in listed} == {backend_id, frontend_id}

    # --- get_project fetches the right one ---
    fetched_backend = _payload(_call(mcp, "get_project", {"project_id": backend_id}))
    assert fetched_backend["path"] == str(backend_dir.resolve())

    # --- scan_project: backend and frontend each see only their own clues ---
    backend_scan = _payload(_call(mcp, "scan_project", {"project_id": backend_id}))
    frontend_scan = _payload(_call(mcp, "scan_project", {"project_id": frontend_id}))
    assert set(backend_scan["markers_found"]) == {"pyproject.toml", "pytest.ini", ".git"}
    assert set(frontend_scan["markers_found"]) == {"package.json", ".git"}

    # --- get_project_structure: backend's tree shows its own files only ---
    backend_structure = _payload(_call(mcp, "get_project_structure", {"project_id": backend_id}))
    top_level_names = {c["name"] for c in backend_structure["structure"]["children"]}
    assert "src" in top_level_names
    assert "package.json" not in top_level_names  # never leaks frontend's files

    # --- get_project_profile: each project is correctly and separately profiled ---
    backend_profile = _payload(_call(mcp, "get_project_profile", {"project_id": backend_id}))
    frontend_profile = _payload(_call(mcp, "get_project_profile", {"project_id": frontend_id}))
    assert backend_profile["languages"] == ["python"]
    assert backend_profile["test_frameworks"] == ["pytest"]
    assert backend_profile["has_git"] is True
    assert frontend_profile["languages"] == ["javascript"]

    # --- remove_project: cleaning up the frontend doesn't touch the backend ---
    _call(mcp, "remove_project", {"project_id": frontend_id})

    remaining = [json.loads(item.text) for item in _call(mcp, "list_projects", {}).content]
    assert {p["project_id"] for p in remaining} == {backend_id}

    with pytest.raises(ToolError):
        _call(mcp, "get_project", {"project_id": frontend_id})

    # backend is still fully intact and scannable after frontend's removal
    still_there = _payload(_call(mcp, "get_project", {"project_id": backend_id}))
    assert still_there["project_id"] == backend_id

    # removing frontend from the registry never touched its real folder
    assert frontend_dir.exists()
    assert (frontend_dir / "package.json").exists()
