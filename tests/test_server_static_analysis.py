"""Tool-level tests for run_static_analysis (Phase 1 spec items 11, 20).

Runs through the real MCP call_tool() path, same style as
test_server_bug_scan.py. No mocking is needed for the core cases: ruff
genuinely is on this machine's PATH and bandit genuinely is not, so a real
registered project exercises the tool's actual "one tool ran, one didn't"
behavior end-to-end."""

import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server
from mcp_project.static_analyzers import is_tool_available
from mcp_project.test_history import TestRunStore

_HAS_REAL_RUFF = is_tool_available("ruff")


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def _register(mcp, path):
    return _payload(_call(mcp, "register_project", {"path": str(path)}))["project_id"]


def _new_server():
    return create_server(ProjectRegistry(), TestRunStore())


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_run_static_analysis_tool_end_to_end_against_a_real_project(tmp_path):
    (tmp_path / "buggy.py").write_text("def f():\n    return undefined_name\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "run_static_analysis", {"project_id": project_id}))

    assert payload["project_id"] == project_id
    assert payload["status"] == "COMPLETED"
    by_tool = {a["tool"]: a for a in payload["analyzers"]}
    assert by_tool["ruff"]["status"] == "COMPLETED"
    assert by_tool["bandit"]["status"] == "UNAVAILABLE"  # genuinely not installed on this machine
    assert any(f["location"]["file"] == "buggy.py" for f in payload["findings"])
    assert all(f["source"] == "static_analysis" for f in payload["findings"])
    assert all(f["status"] != "CONFIRMED_BUG" for f in payload["findings"])


def test_run_static_analysis_response_shape_is_well_formed(tmp_path):
    (tmp_path / "clean.py").write_text("x = 1\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "run_static_analysis", {"project_id": project_id}))

    assert set(payload.keys()) == {"project_id", "status", "analyzers", "findings"}
    assert isinstance(payload["analyzers"], list)
    assert isinstance(payload["findings"], list)
    for analyzer in payload["analyzers"]:
        assert set(analyzer.keys()) == {"tool", "status", "finding_count", "duration", "errors", "warnings"}


# --- 11: invalid project ---


def test_run_static_analysis_raises_for_unknown_project_id():
    mcp = _new_server()

    with pytest.raises(ToolError):
        _call(mcp, "run_static_analysis", {"project_id": "does-not-exist"})


def test_run_static_analysis_rejects_out_of_range_timeout(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "run_static_analysis", {"project_id": project_id, "timeout": 0})

    with pytest.raises(ToolError):
        _call(mcp, "run_static_analysis", {"project_id": project_id, "timeout": 10_000})


def test_run_static_analysis_only_ever_touches_its_own_registered_project(tmp_path):
    """Project isolation, same guarantee every other tool in this server
    provides: registering two projects and scanning one must never surface
    a finding from the other."""
    project_a = tmp_path / "a"
    project_b = tmp_path / "b"
    project_a.mkdir()
    project_b.mkdir()
    (project_a / "only_in_a.py").write_text("def f():\n    return undefined_in_a\n")
    (project_b / "clean.py").write_text("x = 1\n")

    mcp = _new_server()
    id_a = _register(mcp, project_a)
    _register(mcp, project_b)

    payload = _payload(_call(mcp, "run_static_analysis", {"project_id": id_a}))

    for finding in payload["findings"]:
        assert "only_in_a.py" in finding["location"]["file"] or finding["location"]["file"] is None
