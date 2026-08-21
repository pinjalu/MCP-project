"""Tool-level tests for the Step 4 bug-investigation tools. Mirrors the
style of test_server_testing.py: call through the real MCP call_tool()
path, and prove project isolation for the investigation."""

import asyncio
import json
import subprocess

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project.bug_models import BugInvestigationStore
from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server
from mcp_project.test_history import TestRunStore


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def _register(mcp, path):
    return _payload(_call(mcp, "register_project", {"path": str(path)}))["project_id"]


def _new_server():
    return create_server(ProjectRegistry(), TestRunStore(), BugInvestigationStore())


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def test_start_bug_investigation_tool_returns_full_report(tmp_path):
    (tmp_path / "checkout.py").write_text("class Checkout:\n    pass\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(
        _call(
            mcp,
            "start_bug_investigation",
            {"project_id": project_id, "bug_description": "Why is the checkout API failing?"},
        )
    )

    assert payload["investigation_id"] == "bug-investigation-1"
    assert payload["status"] == "completed"
    assert payload["context"]["identified_keywords"] == ["checkout", "api"]
    assert any(c["file"] == "checkout.py" for c in payload["related_code"])
    assert "root_cause_assessment" in payload


def test_start_bug_investigation_tool_rejects_unknown_project_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "start_bug_investigation", {"project_id": "ghost", "bug_description": "checkout is broken"})


def test_start_bug_investigation_tool_flags_symptom_free_descriptions(tmp_path):
    """No error message, no endpoint, and no strong code match for a
    generic 'check my project for bugs' ask - the report should say so and
    point at start_bug_scan_task instead of silently looking complete."""
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(
        _call(mcp, "start_bug_investigation", {"project_id": project_id, "bug_description": "check my project for bugs"})
    )

    assert any("start_bug_scan_task" in limitation for limitation in payload["limitations"])


def test_bug_investigation_stage_getters_return_matching_data(tmp_path):
    (tmp_path / "checkout.py").write_text("class Checkout:\n    pass\n")
    (tmp_path / "test_checkout.py").write_text("def test_checkout():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    started = _payload(
        _call(mcp, "start_bug_investigation", {"project_id": project_id, "bug_description": "checkout is broken"})
    )
    investigation_id = started["investigation_id"]

    context = _payload(_call(mcp, "get_bug_context", {"investigation_id": investigation_id}))
    assert context == started["context"]

    related_code = _payload(_call(mcp, "find_related_code", {"investigation_id": investigation_id}))
    assert related_code["related_code"] == started["related_code"]

    related_tests = _payload(_call(mcp, "get_related_tests", {"investigation_id": investigation_id}))
    assert related_tests["related_tests"] == started["related_tests"]

    logs = _payload(_call(mcp, "get_error_logs", {"investigation_id": investigation_id}))
    assert logs["logs"] == started["errors"]

    changes = _payload(_call(mcp, "get_recent_code_changes", {"investigation_id": investigation_id}))
    assert changes["changes"] == started["recent_changes"]

    timeline = _payload(_call(mcp, "build_bug_timeline", {"investigation_id": investigation_id}))
    assert timeline["timeline"] == started["timeline"]


def test_get_bug_context_tool_rejects_unknown_investigation_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "get_bug_context", {"investigation_id": "bug-investigation-999"})


def test_bug_investigation_only_sees_its_own_registered_project(tmp_path):
    project_a_dir = tmp_path / "project-a"
    project_b_dir = tmp_path / "project-b"
    project_a_dir.mkdir()
    project_b_dir.mkdir()
    (project_a_dir / "checkout.py").write_text("class Checkout:\n    pass\n")
    (project_b_dir / "checkout.py").write_text("class Checkout:\n    pass\n")  # same name, different project!

    mcp = _new_server()
    project_a_id = _register(mcp, project_a_dir)
    _register(mcp, project_b_dir)

    report = _payload(
        _call(mcp, "start_bug_investigation", {"project_id": project_a_id, "bug_description": "checkout is broken"})
    )

    for item in report["related_code"]:
        assert str(project_a_dir.resolve()) not in item["file"]  # paths are project-relative, never absolute
    assert report["project_id"] == project_a_id


def test_bug_investigation_finds_related_git_changes(tmp_path):
    _run_git(["init", "-q", "-b", "main"], tmp_path)
    _run_git(["config", "user.email", "test@example.com"], tmp_path)
    _run_git(["config", "user.name", "Test User"], tmp_path)
    (tmp_path / "checkout.py").write_text("v1")
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Initial checkout"], tmp_path)
    (tmp_path / "checkout.py").write_text("v2")
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Update checkout total calculation"], tmp_path)

    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    report = _payload(
        _call(mcp, "start_bug_investigation", {"project_id": project_id, "bug_description": "checkout is broken"})
    )

    messages = [c["message"] for c in report["recent_changes"]]
    assert "Update checkout total calculation" in messages
