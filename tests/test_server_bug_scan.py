"""Tool-level tests for the background bug-scan tools (start_bug_scan_task /
get_bug_scan_task_status / stop_bug_scan_task). Mirrors
test_server_testing.py's background-QA-task test style: call through the
real MCP call_tool() path. Every test here uses dry_run=True so it never
needs a real Ollama instance - only the LLM-review path (exercised directly
in test_code_review_scan.py, with the LLM boundary mocked) needs that."""

import asyncio
import json
import time

import pytest
from mcp.server.mcpserver.exceptions import ToolError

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
    return create_server(ProjectRegistry(), TestRunStore())


def _wait_for_bug_scan_task(mcp, task_id, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = _payload(_call(mcp, "get_bug_scan_task_status", {"task_id": task_id}))
        if payload["status"] != "running":
            return payload
        time.sleep(0.05)
    raise AssertionError(f"Bug scan task {task_id} did not reach a terminal status within {timeout}s")


def test_start_bug_scan_task_tool_runs_in_background_and_completes(tmp_path):
    (tmp_path / "app.py").write_text('ADMIN_PASSWORD = "hunter2-real-value"\n')
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    start_payload = _payload(_call(mcp, "start_bug_scan_task", {"project_id": project_id, "dry_run": True}))
    assert "task_id" in start_payload
    assert start_payload["task_id"].startswith("bug-scan-task-")

    final = _wait_for_bug_scan_task(mcp, start_payload["task_id"])

    assert final["status"] == "completed"
    assert final["result"]["pattern_finding_count"] == 1
    assert final["result"]["model_used"] is None


def test_start_bug_scan_task_tool_reports_progress_steps_while_running(tmp_path):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    start_payload = _payload(_call(mcp, "start_bug_scan_task", {"project_id": project_id, "dry_run": True}))
    final = _wait_for_bug_scan_task(mcp, start_payload["task_id"])

    assert any("Selecting source files" in s for s in final["steps"])
    assert any(s.startswith("Done. Verdict") for s in final["steps"])


def test_start_bug_scan_task_tool_uses_a_separate_id_namespace_from_qa_tasks(tmp_path):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    qa_payload = _payload(_call(mcp, "start_qa_task", {"project_id": project_id, "dry_run": True}))
    scan_payload = _payload(_call(mcp, "start_bug_scan_task", {"project_id": project_id, "dry_run": True}))

    assert qa_payload["task_id"] != scan_payload["task_id"]
    assert qa_payload["task_id"].startswith("qa-task-")
    assert scan_payload["task_id"].startswith("bug-scan-task-")
    _wait_for_bug_scan_task(mcp, scan_payload["task_id"])


def test_start_bug_scan_task_tool_rejects_unknown_project_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "start_bug_scan_task", {"project_id": "ghost", "dry_run": True})


def test_start_bug_scan_task_tool_rejects_non_positive_max_files(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "start_bug_scan_task", {"project_id": project_id, "max_files": 0})


def test_start_bug_scan_task_tool_rejects_an_unknown_provider(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "start_bug_scan_task", {"project_id": project_id, "provider": "anthropic"})


def test_start_bug_scan_task_tool_accepts_a_provider_override(tmp_path, monkeypatch):
    from mcp_project import code_review_scan

    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    captured = {}
    monkeypatch.setattr(
        code_review_scan.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: captured.update(model=model, provider=provider) or "[]",
    )
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    start_payload = _payload(_call(mcp, "start_bug_scan_task", {"project_id": project_id, "model": "gpt-4o-mini", "provider": "openai"}))
    final = _wait_for_bug_scan_task(mcp, start_payload["task_id"])

    assert final["status"] == "completed"
    assert captured == {"model": "gpt-4o-mini", "provider": "openai"}
    assert final["result"]["provider_used"] == "openai"


def test_start_bug_scan_task_tool_accepts_a_grok_provider_override(tmp_path, monkeypatch):
    from mcp_project import code_review_scan

    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    captured = {}
    monkeypatch.setattr(
        code_review_scan.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: captured.update(model=model, provider=provider) or "[]",
    )
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    start_payload = _payload(_call(mcp, "start_bug_scan_task", {"project_id": project_id, "model": "grok-4.6", "provider": "grok"}))
    final = _wait_for_bug_scan_task(mcp, start_payload["task_id"])

    assert final["status"] == "completed"
    assert captured == {"model": "grok-4.6", "provider": "grok"}
    assert final["result"]["provider_used"] == "grok"


def test_start_bug_scan_task_tool_accepts_a_groq_provider_override(tmp_path, monkeypatch):
    from mcp_project import code_review_scan

    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    captured = {}
    monkeypatch.setattr(
        code_review_scan.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: captured.update(model=model, provider=provider) or "[]",
    )
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    start_payload = _payload(
        _call(mcp, "start_bug_scan_task", {"project_id": project_id, "model": "openai/gpt-oss-120b", "provider": "groq"})
    )
    final = _wait_for_bug_scan_task(mcp, start_payload["task_id"])

    assert final["status"] == "completed"
    assert captured == {"model": "openai/gpt-oss-120b", "provider": "groq"}
    assert final["result"]["provider_used"] == "groq"


def test_get_bug_scan_task_status_tool_rejects_unknown_task_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "get_bug_scan_task_status", {"task_id": "ghost"})


def test_get_bug_scan_task_status_tool_rejects_negative_wait_seconds(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    start_payload = _payload(_call(mcp, "start_bug_scan_task", {"project_id": project_id, "dry_run": True}))
    _wait_for_bug_scan_task(mcp, start_payload["task_id"])

    with pytest.raises(ToolError):
        _call(mcp, "get_bug_scan_task_status", {"task_id": start_payload["task_id"], "wait_seconds": -1})


def test_get_bug_scan_task_status_tool_rejects_wait_seconds_over_the_max(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    start_payload = _payload(_call(mcp, "start_bug_scan_task", {"project_id": project_id, "dry_run": True}))
    _wait_for_bug_scan_task(mcp, start_payload["task_id"])

    with pytest.raises(ToolError):
        _call(mcp, "get_bug_scan_task_status", {"task_id": start_payload["task_id"], "wait_seconds": 301})


def test_get_bug_scan_task_status_tool_with_wait_seconds_returns_an_already_completed_task_immediately(tmp_path):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    start_payload = _payload(_call(mcp, "start_bug_scan_task", {"project_id": project_id, "dry_run": True}))
    _wait_for_bug_scan_task(mcp, start_payload["task_id"])

    start = time.monotonic()
    payload = _payload(_call(mcp, "get_bug_scan_task_status", {"task_id": start_payload["task_id"], "wait_seconds": 50}))
    elapsed = time.monotonic() - start

    assert payload["status"] == "completed"
    assert elapsed < 5


def test_get_bug_scan_task_status_tool_exposes_partial_findings_while_still_running(tmp_path, monkeypatch):
    """End-to-end through the real MCP call_tool() path: a scan that's
    still 'running' must expose real, structured findings gathered so far
    (verdict='RUNNING'), not just step text - the whole point of surfacing
    partial results instead of making a poller wait for full completion."""
    import threading

    from mcp_project import code_review_scan

    (tmp_path / "app.py").write_text('ADMIN_PASSWORD = "hunter2-real-value"\n')
    release = threading.Event()

    def _blocking_generate_text(prompt, model=None, provider=None):
        release.wait(timeout=10)
        return "[]"

    monkeypatch.setattr(code_review_scan.llm_client, "generate_text", _blocking_generate_text)
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    start_payload = None

    try:
        start_payload = _payload(_call(mcp, "start_bug_scan_task", {"project_id": project_id}))

        deadline = time.monotonic() + 10
        payload = None
        while time.monotonic() < deadline:
            payload = _payload(_call(mcp, "get_bug_scan_task_status", {"task_id": start_payload["task_id"]}))
            if payload.get("result") is not None:
                break
            time.sleep(0.05)

        assert payload["status"] == "running"
        assert payload["result"]["verdict"] == "RUNNING"
        assert payload["result"]["pattern_finding_count"] == 1
    finally:
        release.set()  # let the blocked batch call return so the background thread can exit cleanly
        if start_payload:
            _wait_for_bug_scan_task(mcp, start_payload["task_id"])


def test_stop_bug_scan_task_tool_sets_the_cancel_flag(tmp_path):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    start_payload = _payload(_call(mcp, "start_bug_scan_task", {"project_id": project_id, "dry_run": True}))

    stop_payload = _payload(_call(mcp, "stop_bug_scan_task", {"task_id": start_payload["task_id"]}))

    assert stop_payload["cancel_requested"] is True
    _wait_for_bug_scan_task(mcp, start_payload["task_id"])  # let the background thread finish before the test exits


def test_stop_bug_scan_task_tool_rejects_unknown_task_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "stop_bug_scan_task", {"task_id": "ghost"})
