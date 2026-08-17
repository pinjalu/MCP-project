import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server


def _call(mcp, name, arguments):
    """Call an MCP tool the same way a real MCP client would, synchronously."""
    return asyncio.run(mcp.call_tool(name, arguments))


def test_register_project_tool_returns_project_info(tmp_path):
    registry = ProjectRegistry()
    mcp = create_server(registry)

    result = _call(mcp, "register_project", {"path": str(tmp_path)})

    payload = json.loads(result.content[0].text)
    assert payload["path"] == str(tmp_path.resolve())
    assert payload["name"] == tmp_path.name
    assert payload["project_id"]

    # the tool actually stored it in the registry, not just returned a fake response
    assert registry.get(payload["project_id"]).path == payload["path"]


def test_register_project_tool_rejects_missing_path():
    registry = ProjectRegistry()
    mcp = create_server(registry)

    with pytest.raises(ToolError):
        _call(mcp, "register_project", {"path": "C:/definitely/not/a/real/path/hopefully"})


def test_register_project_tool_uses_its_own_injected_registry(tmp_path):
    registry_a = ProjectRegistry()
    registry_b = ProjectRegistry()
    mcp_a = create_server(registry_a)

    _call(mcp_a, "register_project", {"path": str(tmp_path)})

    assert registry_a.list()
    assert not registry_b.list()


def test_list_projects_returns_empty_list_when_none_registered():
    mcp = create_server(ProjectRegistry())

    result = _call(mcp, "list_projects", {})

    assert result.content == []


def test_list_projects_returns_all_registered_projects(tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    registry = ProjectRegistry()
    mcp = create_server(registry)
    _call(mcp, "register_project", {"path": str(dir_a)})
    _call(mcp, "register_project", {"path": str(dir_b)})

    result = _call(mcp, "list_projects", {})

    payloads = [json.loads(item.text) for item in result.content]
    ids = {p["project_id"] for p in payloads}
    assert ids == {"a", "b"}


def test_get_project_returns_the_matching_project(tmp_path):
    registry = ProjectRegistry()
    mcp = create_server(registry)
    registered = _call(mcp, "register_project", {"path": str(tmp_path)})
    registered_payload = json.loads(registered.content[0].text)

    result = _call(mcp, "get_project", {"project_id": registered_payload["project_id"]})

    payload = json.loads(result.content[0].text)
    assert payload == registered_payload


def test_get_project_rejects_unknown_id():
    mcp = create_server(ProjectRegistry())

    with pytest.raises(ToolError):
        _call(mcp, "get_project", {"project_id": "ghost"})


def test_remove_project_deletes_it_from_the_registry(tmp_path):
    registry = ProjectRegistry()
    mcp = create_server(registry)
    registered = _call(mcp, "register_project", {"path": str(tmp_path)})
    project_id = json.loads(registered.content[0].text)["project_id"]

    removed_result = _call(mcp, "remove_project", {"project_id": project_id})
    removed_payload = json.loads(removed_result.content[0].text)

    assert removed_payload["project_id"] == project_id
    assert not registry.list()
    with pytest.raises(ToolError):
        _call(mcp, "get_project", {"project_id": project_id})


def test_remove_project_does_not_delete_the_real_folder(tmp_path):
    registry = ProjectRegistry()
    mcp = create_server(registry)
    registered = _call(mcp, "register_project", {"path": str(tmp_path)})
    project_id = json.loads(registered.content[0].text)["project_id"]

    _call(mcp, "remove_project", {"project_id": project_id})

    assert tmp_path.exists()


def test_remove_project_rejects_unknown_id():
    mcp = create_server(ProjectRegistry())

    with pytest.raises(ToolError):
        _call(mcp, "remove_project", {"project_id": "ghost"})


def test_scan_project_tool_returns_markers_for_registered_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    registry = ProjectRegistry()
    mcp = create_server(registry)
    registered = _call(mcp, "register_project", {"path": str(tmp_path)})
    project_id = json.loads(registered.content[0].text)["project_id"]

    result = _call(mcp, "scan_project", {"project_id": project_id})
    payload = json.loads(result.content[0].text)

    assert payload["project_id"] == project_id
    assert "pyproject.toml" in payload["markers_found"]


def test_scan_project_tool_only_sees_its_own_registered_folder(tmp_path):
    project_a_dir = tmp_path / "project-a"
    project_b_dir = tmp_path / "project-b"
    project_a_dir.mkdir()
    project_b_dir.mkdir()
    (project_a_dir / "pyproject.toml").write_text("[project]\n")
    (project_b_dir / "package.json").write_text("{}")

    registry = ProjectRegistry()
    mcp = create_server(registry)
    reg_a = _call(mcp, "register_project", {"path": str(project_a_dir)})
    project_a_id = json.loads(reg_a.content[0].text)["project_id"]
    _call(mcp, "register_project", {"path": str(project_b_dir)})

    result = _call(mcp, "scan_project", {"project_id": project_a_id})
    payload = json.loads(result.content[0].text)

    assert payload["markers_found"] == ["pyproject.toml"]


def test_scan_project_tool_rejects_unknown_project_id():
    mcp = create_server(ProjectRegistry())

    with pytest.raises(ToolError):
        _call(mcp, "scan_project", {"project_id": "ghost"})


def test_get_project_structure_tool_returns_tree(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')")

    registry = ProjectRegistry()
    mcp = create_server(registry)
    registered = _call(mcp, "register_project", {"path": str(tmp_path)})
    project_id = json.loads(registered.content[0].text)["project_id"]

    result = _call(mcp, "get_project_structure", {"project_id": project_id})
    payload = json.loads(result.content[0].text)

    assert payload["project_id"] == project_id
    names = {c["name"] for c in payload["structure"]["children"]}
    assert "app.py" in names


def test_get_project_structure_tool_only_sees_its_own_registered_folder(tmp_path):
    project_a_dir = tmp_path / "project-a"
    project_b_dir = tmp_path / "project-b"
    project_a_dir.mkdir()
    project_b_dir.mkdir()
    (project_a_dir / "a_only.py").write_text("...")
    (project_b_dir / "b_only.py").write_text("...")

    registry = ProjectRegistry()
    mcp = create_server(registry)
    reg_a = _call(mcp, "register_project", {"path": str(project_a_dir)})
    project_a_id = json.loads(reg_a.content[0].text)["project_id"]
    _call(mcp, "register_project", {"path": str(project_b_dir)})

    result = _call(mcp, "get_project_structure", {"project_id": project_a_id})
    payload = json.loads(result.content[0].text)

    names = {c["name"] for c in payload["structure"]["children"]}
    assert names == {"a_only.py"}


def test_get_project_structure_tool_rejects_invalid_max_depth(tmp_path):
    registry = ProjectRegistry()
    mcp = create_server(registry)
    registered = _call(mcp, "register_project", {"path": str(tmp_path)})
    project_id = json.loads(registered.content[0].text)["project_id"]

    with pytest.raises(ToolError):
        _call(mcp, "get_project_structure", {"project_id": project_id, "max_depth": 0})


def test_get_project_structure_tool_rejects_unknown_project_id():
    mcp = create_server(ProjectRegistry())

    with pytest.raises(ToolError):
        _call(mcp, "get_project_structure", {"project_id": "ghost"})


def test_get_project_profile_tool_detects_python_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / ".git").mkdir()

    registry = ProjectRegistry()
    mcp = create_server(registry)
    registered = _call(mcp, "register_project", {"path": str(tmp_path)})
    project_id = json.loads(registered.content[0].text)["project_id"]

    result = _call(mcp, "get_project_profile", {"project_id": project_id})
    payload = json.loads(result.content[0].text)

    assert payload["project_id"] == project_id
    assert payload["languages"] == ["python"]
    assert payload["test_frameworks"] == ["pytest"]
    assert payload["has_git"] is True


def test_get_project_profile_tool_only_sees_its_own_registered_folder(tmp_path):
    project_a_dir = tmp_path / "project-a"
    project_b_dir = tmp_path / "project-b"
    project_a_dir.mkdir()
    project_b_dir.mkdir()
    (project_a_dir / "pyproject.toml").write_text("[project]\n")
    (project_b_dir / "package.json").write_text("{}")

    registry = ProjectRegistry()
    mcp = create_server(registry)
    reg_a = _call(mcp, "register_project", {"path": str(project_a_dir)})
    project_a_id = json.loads(reg_a.content[0].text)["project_id"]
    _call(mcp, "register_project", {"path": str(project_b_dir)})

    result = _call(mcp, "get_project_profile", {"project_id": project_a_id})
    payload = json.loads(result.content[0].text)

    assert payload["languages"] == ["python"]


def test_get_project_profile_tool_rejects_unknown_project_id():
    mcp = create_server(ProjectRegistry())

    with pytest.raises(ToolError):
        _call(mcp, "get_project_profile", {"project_id": "ghost"})
