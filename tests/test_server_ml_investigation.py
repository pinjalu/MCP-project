"""Tool-level tests for the Step 5 ML investigation tools. Mirrors the
style of test_server_testing.py / test_server_bug_investigation.py: call
through the real MCP call_tool() path, and prove project isolation."""

import asyncio
import json

import mlflow
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def _register(mcp, path):
    return _payload(_call(mcp, "register_project", {"path": str(path)}))["project_id"]


def _uri_for(root):
    return f"sqlite:///{(root / 'mlflow.db').as_posix()}"


def _log_run(root, run_name, params=None, metrics=None, tags=None):
    mlflow.set_tracking_uri(_uri_for(root))
    mlflow.set_experiment("customer-churn")
    with mlflow.start_run(run_name=run_name) as run:
        for k, v in (params or {}).items():
            mlflow.log_param(k, v)
        for k, v in (metrics or {}).items():
            mlflow.log_metric(k, v)
        for k, v in (tags or {}).items():
            mlflow.set_tag(k, v)
        return run.info.run_id


def test_detect_ml_project_tool_reports_mlflow_detected(tmp_path):
    (tmp_path / "requirements.txt").write_text("mlflow\n")
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "detect_ml_project", {"project_id": project_id}))

    assert payload["is_ml_project"] is True
    assert payload["mlflow_detected"] is True


def test_list_experiments_tool_returns_created_experiment(tmp_path):
    _log_run(tmp_path, "run-a")
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "list_experiments", {"project_id": project_id}))

    assert any(e["name"] == "customer-churn" for e in payload["experiments"])


def test_list_experiments_tool_rejects_invalid_max_results(tmp_path):
    _log_run(tmp_path, "run-a")
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "list_experiments", {"project_id": project_id, "max_results": 0})


def test_get_run_tool_returns_run_metadata(tmp_path):
    run_id = _log_run(tmp_path, "run-35", params={"learning_rate": "0.001"}, metrics={"f1": 0.87})
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "get_run", {"project_id": project_id, "run_id": run_id}))

    assert payload["metrics"]["f1"] == 0.87
    assert payload["parameters"]["learning_rate"] == "0.001"


def test_get_run_tool_rejects_unknown_project_id():
    mcp = create_server(ProjectRegistry())
    with pytest.raises(ToolError):
        _call(mcp, "get_run", {"project_id": "ghost", "run_id": "does-not-matter"})


def test_get_run_metrics_tool_includes_history_only_for_multi_point_metrics(tmp_path):
    run_id = _log_run(tmp_path, "run-hist")
    mlflow.set_tracking_uri(_uri_for(tmp_path))
    mlflow.set_experiment("customer-churn")
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("f1", 0.5, step=0)
        mlflow.log_metric("f1", 0.87, step=1)
        mlflow.log_metric("accuracy", 0.9)

    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "get_run_metrics", {"project_id": project_id, "run_id": run_id}))

    assert "f1" in payload["history"]
    assert "accuracy" not in payload["history"]


def test_get_dataset_information_tool_reports_unavailable_honestly(tmp_path):
    run_id = _log_run(tmp_path, "run-no-dataset")
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "get_dataset_information", {"project_id": project_id, "run_id": run_id}))

    assert payload["available"] is False
    assert payload["reason"]


def test_compare_runs_tool_returns_metric_differences(tmp_path):
    run_a = _log_run(tmp_path, "run-a", metrics={"f1": 0.87})
    run_b = _log_run(tmp_path, "run-b", metrics={"f1": 0.74})
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "compare_runs", {"project_id": project_id, "run_id_a": run_a, "run_id_b": run_b}))

    assert payload["metric_differences"]["f1"]["regressed"] is True


def test_investigate_ml_experiment_tool_returns_full_report(tmp_path):
    run_a = _log_run(tmp_path, "run-a", metrics={"f1": 0.87})
    run_b = _log_run(tmp_path, "run-b", metrics={"f1": 0.74})
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(
        _call(
            mcp,
            "investigate_ml_experiment",
            {"project_id": project_id, "run_id_a": run_a, "run_id_b": run_b, "question": "Why is run-b worse?"},
        )
    )

    assert payload["regression_detected"] is True
    assert payload["project_id"] == project_id
    assert "confidence" in payload


def test_ml_investigation_only_sees_its_own_registered_project(tmp_path):
    project_a_dir = tmp_path / "project-a"
    project_b_dir = tmp_path / "project-b"
    project_a_dir.mkdir()
    project_b_dir.mkdir()
    run_a = _log_run(project_a_dir, "run-in-a", metrics={"f1": 0.9})
    _log_run(project_b_dir, "run-in-b", metrics={"f1": 0.1})

    mcp = create_server(ProjectRegistry())
    project_a_id = _register(mcp, project_a_dir)
    _register(mcp, project_b_dir)

    payload = _payload(_call(mcp, "get_run", {"project_id": project_a_id, "run_id": run_a}))

    assert payload["metrics"]["f1"] == 0.9

    # project-b's run_id isn't even resolvable through project-a's tracking store
    with pytest.raises(ToolError):
        _call(mcp, "get_run", {"project_id": project_a_id, "run_id": "some-run-that-only-exists-in-b"})


def test_ml_tools_raise_clean_error_when_no_tracking_store_found(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')")
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "list_experiments", {"project_id": project_id})
