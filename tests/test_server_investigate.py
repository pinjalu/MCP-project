"""Tool-level tests for the Step 6 unified investigation tools. Mirrors
the style of every other test_server_*.py file: call through the real
MCP call_tool() path, and prove project isolation."""

import asyncio
import json
import subprocess

import mlflow
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project.bug_models import BugInvestigationStore
from mcp_project.investigation_models import InvestigationStore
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
    return create_server(ProjectRegistry(), TestRunStore(), BugInvestigationStore(), InvestigationStore())


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _init_repo(path):
    _run_git(["init", "-q", "-b", "main"], path)
    _run_git(["config", "user.email", "test@example.com"], path)
    _run_git(["config", "user.name", "Test User"], path)


def _commit_all(path, message):
    _run_git(["add", "-A"], path)
    _run_git(["commit", "-q", "-m", message], path)


def test_investigate_tool_routes_to_bug_domain(tmp_path):
    (tmp_path / "checkout.py").write_text("class Checkout:\n    pass\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "investigate", {"project_id": project_id, "question": "Why is checkout failing?"}))

    assert payload["domains"] == ["bug"]
    assert payload["type"] == "bug"
    assert payload["status"] == "completed"


def test_investigate_tool_routes_cross_domain_for_flagship_question(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(
        _call(
            mcp,
            "investigate",
            {"project_id": project_id, "question": "Why did the ML service performance degrade after the latest code change?"},
        )
    )

    assert set(payload["domains"]) == {"bug", "ml"}
    assert payload["type"] == "cross_domain"


def test_investigate_tool_falls_back_to_bug_when_no_keywords_match(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "investigate", {"project_id": project_id, "question": "zzz qqq xyz"}))

    assert payload["domains"] == ["bug"]
    assert any("domain does this question belong" in u["question"] for u in payload["unknowns"])


def test_investigate_tool_rejects_unknown_project_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "investigate", {"project_id": "ghost", "question": "why is checkout failing?"})


def test_investigate_tool_returns_evidence_timeline_and_conclusion(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "checkout.py").write_text("class Checkout:\n    pass\n")
    _commit_all(tmp_path, "Update checkout total calculation")

    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "investigate", {"project_id": project_id, "question": "Why is checkout failing?"}))

    assert isinstance(payload["evidence"], list)
    assert isinstance(payload["timeline"], list)
    assert "conclusion" in payload
    assert payload["conclusion"]["confidence"] in ("high", "medium", "low", "unknown")


def test_get_investigation_graph_tool_returns_nodes_and_edges(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "checkout.py").write_text("v1")
    _commit_all(tmp_path, "initial")
    (tmp_path / "checkout.py").write_text("v2")
    _commit_all(tmp_path, "Update checkout total calculation")

    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    investigation_id = _payload(_call(mcp, "investigate", {"project_id": project_id, "question": "Why is checkout failing?"}))["id"]

    payload = _payload(_call(mcp, "get_investigation_graph", {"investigation_id": investigation_id}))

    assert any(n["id"] == "file:checkout.py" for n in payload["nodes"])


def test_get_investigation_graph_tool_rejects_unknown_investigation_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "get_investigation_graph", {"investigation_id": "investigation-999"})


def test_trace_evidence_tool_explains_a_commit_to_file_edge(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "checkout.py").write_text("v1")
    _commit_all(tmp_path, "initial")
    (tmp_path / "checkout.py").write_text("v2")
    _commit_all(tmp_path, "Update checkout total calculation")

    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    investigation_id = _payload(_call(mcp, "investigate", {"project_id": project_id, "question": "Why is checkout failing?"}))["id"]

    payload = _payload(_call(mcp, "trace_evidence", {"investigation_id": investigation_id, "entity_id": "file:checkout.py"}))

    assert payload["entity_id"] == "file:checkout.py"
    assert any(e["relationship"] == "modifies" for e in payload["edges"])


def test_trace_evidence_tool_rejects_unknown_entity_id(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    investigation_id = _payload(_call(mcp, "investigate", {"project_id": project_id, "question": "Why is checkout failing?"}))["id"]

    with pytest.raises(ToolError):
        _call(mcp, "trace_evidence", {"investigation_id": investigation_id, "entity_id": "file:does-not-exist.py"})


def test_investigate_tool_only_sees_its_own_registered_project(tmp_path):
    project_a_dir = tmp_path / "project-a"
    project_b_dir = tmp_path / "project-b"
    project_a_dir.mkdir()
    project_b_dir.mkdir()
    (project_a_dir / "checkout.py").write_text("class Checkout:\n    pass\n")
    (project_b_dir / "checkout.py").write_text("class Checkout:\n    pass\n")  # same filename, different project

    mcp = _new_server()
    project_a_id = _register(mcp, project_a_dir)
    _register(mcp, project_b_dir)

    payload = _payload(_call(mcp, "investigate", {"project_id": project_a_id, "question": "Why is checkout failing?"}))

    assert payload["project_id"] == project_a_id
    for node in payload["graph"]["nodes"]:
        assert str(project_b_dir.resolve()) not in node["id"]


def test_list_runs_tool_returns_newest_first(tmp_path):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("customer-churn")
    with mlflow.start_run(run_name="run-a"):
        mlflow.log_metric("f1", 0.8)
    with mlflow.start_run(run_name="run-b"):
        mlflow.log_metric("f1", 0.9)

    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    experiments = _payload(_call(mcp, "list_experiments", {"project_id": project_id}))["experiments"]
    experiment_id = next(e["experiment_id"] for e in experiments if e["name"] == "customer-churn")

    payload = _payload(_call(mcp, "list_runs", {"project_id": project_id, "experiment_id": experiment_id}))

    assert [r["run_name"] for r in payload["runs"]] == ["run-b", "run-a"]
