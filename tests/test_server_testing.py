"""Tool-level tests for the Step 3 test-investigation tools. Mirrors
test_server_investigation.py's style: call through the real MCP
call_tool() path, and prove isolation/security for every risky tool."""

import asyncio
import json
import time

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project import server as server_module
from mcp_project.qa_task_store import QATaskStore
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


def _wait_for_qa_task(mcp, task_id, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = _payload(_call(mcp, "get_qa_task_status", {"task_id": task_id}))
        if payload["status"] != "running":
            return payload
        time.sleep(0.05)
    raise AssertionError(f"QA task {task_id} did not reach a terminal status within {timeout}s")


# --- discovery ---


def test_discover_tests_tool_detects_pytest(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "discover_tests", {"project_id": project_id}))

    assert payload["framework"] == "pytest"
    assert payload["test_files"] == ["test_sample.py"]


def test_discover_tests_tool_reports_confidence_and_evidence(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    (tmp_path / "requirements.txt").write_text("pytest\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "discover_tests", {"project_id": project_id}))

    assert payload["tests_detected"] is True
    assert payload["confidence"] == "high"
    assert any("dependency" in e for e in payload["evidence"])


def test_list_test_cases_tool_returns_cases(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "list_test_cases", {"project_id": project_id, "test_file": "test_sample.py"}))

    assert payload["test_cases"] == [{"name": "test_ok", "line": 1, "class": None}]


def test_get_test_case_tool_returns_source_and_framework(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(
        _call(mcp, "get_test_case", {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_ok"})
    )

    assert payload["framework"] == "pytest"
    assert "def test_ok" in payload["source"]


def test_get_test_case_tool_rejects_unknown_project_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "get_test_case", {"project_id": "ghost", "test_file": "x.py", "test_name": "test_x"})


# --- authoring ---


def test_write_test_file_tool_creates_a_real_file(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(
        _call(
            mcp,
            "write_test_file",
            {"project_id": project_id, "test_file": "test_new.py", "content": "def test_ok():\n    assert True\n"},
        )
    )

    assert payload == {"path": "test_new.py", "created": True, "size_bytes": len(b"def test_ok():\n    assert True\n")}
    assert (tmp_path / "test_new.py").read_text() == "def test_ok():\n    assert True\n"


def test_write_test_file_tool_then_run_test_file_reports_a_real_pass(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    _call(
        mcp,
        "write_test_file",
        {"project_id": project_id, "test_file": "test_generated.py", "content": "def test_ok():\n    assert 1 + 1 == 2\n"},
    )
    result = _payload(_call(mcp, "run_test_file", {"project_id": project_id, "test_file": "test_generated.py"}))

    assert result["status"] == "passed"


def test_write_test_file_tool_rejects_non_test_filename(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "write_test_file", {"project_id": project_id, "test_file": "main.py", "content": "print(1)"})
    assert not (tmp_path / "main.py").exists()


def test_write_test_file_tool_rejects_path_traversal(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "write_test_file", {"project_id": project_id, "test_file": "../test_escape.py", "content": "x"})


def test_write_test_file_tool_rejects_unknown_project_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "write_test_file", {"project_id": "ghost", "test_file": "test_x.py", "content": "x"})


# --- execution ---


def test_run_test_tool_reports_passing(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(
        _call(mcp, "run_test", {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_ok"})
    )

    assert payload["status"] == "passed"
    assert payload["run_id"] == "run-1"


def test_run_test_tool_reports_failing(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_bad():\n    assert 1 == 2\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(
        _call(mcp, "run_test", {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_bad"})
    )

    assert payload["status"] == "failed"


def test_run_test_tool_rejects_invalid_timeout(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(
            mcp,
            "run_test",
            {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_ok", "timeout": 0},
        )


def test_run_test_tool_rejects_path_traversal(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "run_test", {"project_id": project_id, "test_file": "../../.env", "test_name": "test_ok"})


def test_run_test_tool_rejects_unknown_test_name(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(
            mcp,
            "run_test",
            {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_does_not_exist"},
        )


def test_run_test_tool_only_runs_within_its_own_registered_project(tmp_path):
    project_a_dir = tmp_path / "project-a"
    project_b_dir = tmp_path / "project-b"
    project_a_dir.mkdir()
    project_b_dir.mkdir()
    (project_a_dir / "test_sample.py").write_text("def test_shared_name():\n    assert True\n")
    (project_b_dir / "test_sample.py").write_text("def test_shared_name():\n    assert False\n")

    mcp = _new_server()
    project_a_id = _register(mcp, project_a_dir)
    _register(mcp, project_b_dir)

    payload = _payload(
        _call(
            mcp,
            "run_test",
            {"project_id": project_a_id, "test_file": "test_sample.py", "test_name": "test_shared_name"},
        )
    )

    assert payload["status"] == "passed"  # project-a's version, not project-b's failing one


def test_run_test_file_tool_reports_pass_fail_counts(tmp_path):
    (tmp_path / "test_sample.py").write_text(
        "def test_one():\n    assert True\n\n\ndef test_two():\n    assert False\n"
    )
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "run_test_file", {"project_id": project_id, "test_file": "test_sample.py"}))

    assert payload["passed"] == 1
    assert payload["failed"] == 1
    assert len(payload["failures"]) == 1


def test_run_test_suite_tool_reports_totals(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_one():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "run_test_suite", {"project_id": project_id}))

    assert payload["total"] == 1
    assert payload["passed"] == 1


# --- output / failure / stack trace ---


def test_get_test_output_tool_returns_captured_output(tmp_path):
    # pytest only echoes a test's own print() output for FAILING tests by
    # default (passing tests have their stdout captured and suppressed) -
    # so this asserts on pytest's own terminal summary, which is always
    # present, rather than on print() output that a passing test won't show.
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    run_id = _payload(
        _call(mcp, "run_test", {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_ok"})
    )["run_id"]

    payload = _payload(_call(mcp, "get_test_output", {"project_id": project_id, "run_id": run_id}))

    assert "1 passed" in payload["stdout"]


def test_get_test_failure_tool_returns_structured_failure(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_bad():\n    assert 1 == 2\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    run_id = _payload(
        _call(mcp, "run_test", {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_bad"})
    )["run_id"]

    payload = _payload(_call(mcp, "get_test_failure", {"project_id": project_id, "run_id": run_id}))

    assert payload["exception"] == "AssertionError"
    assert payload["file"] == "test_sample.py"


def test_get_stack_trace_tool_returns_frames(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_bad():\n    assert 1 == 2\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    run_id = _payload(
        _call(mcp, "run_test", {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_bad"})
    )["run_id"]

    payload = _payload(_call(mcp, "get_stack_trace", {"project_id": project_id, "run_id": run_id}))

    assert payload["frames"][0]["file"] == "test_sample.py"
    assert payload["frames"][0]["function"] == "test_bad"


# --- history / compare ---


def test_get_test_history_tool_returns_recorded_runs(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    _call(mcp, "run_test", {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_ok"})
    _call(mcp, "run_test", {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_ok"})

    payload = _payload(_call(mcp, "get_test_history", {"project_id": project_id, "test_name": "test_ok"}))

    assert len(payload["runs"]) == 2
    assert all(r["status"] == "passed" for r in payload["runs"])


def test_compare_test_runs_tool_detects_status_change(tmp_path):
    test_path = tmp_path / "test_sample.py"
    test_path.write_text("def test_flip():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    run_a = _payload(
        _call(mcp, "run_test", {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_flip"})
    )["run_id"]

    test_path.write_text("def test_flip():\n    assert False\n")
    run_b = _payload(
        _call(mcp, "run_test", {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_flip"})
    )["run_id"]

    payload = _payload(
        _call(mcp, "compare_test_runs", {"project_id": project_id, "run_id_a": run_a, "run_id_b": run_b})
    )

    assert payload["status_changed"] is True
    assert payload["previous_status"] == "passed"
    assert payload["current_status"] == "failed"


# --- investigate_test_failure (wiring-level; full scenario is in the dedicated integration test) ---


def test_investigate_test_failure_tool_returns_result_for_passing_test(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(
        _call(
            mcp,
            "investigate_test_failure",
            {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_ok"},
        )
    )

    assert payload["status"] == "passed"
    assert payload["confidence"] == "low"
    assert payload["evidence"] == []


def test_investigate_test_failure_tool_returns_evidence_for_failing_test(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_bad():\n    assert 1 == 2\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(
        _call(
            mcp,
            "investigate_test_failure",
            {"project_id": project_id, "test_file": "test_sample.py", "test_name": "test_bad"},
        )
    )

    assert payload["status"] == "failed"
    assert payload["failure"]["type"] == "AssertionError"
    assert any(e["type"] == "stack_trace" for e in payload["evidence"])
    assert payload["classification"]["classification"] == "TEST_FAILURE"
    assert any("test file itself" in e for e in payload["classification"]["evidence"])


def test_investigate_test_failure_tool_rejects_unknown_project_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(
            mcp,
            "investigate_test_failure",
            {"project_id": "ghost", "test_file": "test_sample.py", "test_name": "test_ok"},
        )


# --- test_project (the AI QA/Test Engineer workflow) ---


def test_test_project_tool_runs_existing_tests_without_generation(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "test_project", {"project_id": project_id, "generate_missing_tests": False}))

    assert payload["tests_detected"] is True
    assert payload["existing_run"]["status"] == "passed"
    assert payload["generated_tests"] == []


def test_test_project_tool_dry_run_only_analyzes(tmp_path):
    (tmp_path / "auth.py").write_text("def login(username, password):\n    pass\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "test_project", {"project_id": project_id, "dry_run": True}))

    assert payload["generated_tests"] == []
    assert len(payload["gaps"]) == 1
    assert payload["gaps"][0]["name"] == "login"


def test_test_project_tool_rejects_unknown_project_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "test_project", {"project_id": "ghost"})


def test_test_project_tool_rejects_negative_max_generated_tests(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    with pytest.raises(ToolError):
        _call(mcp, "test_project", {"project_id": project_id, "max_generated_tests": -1})


def test_test_project_tool_accepts_a_model_override_for_generation(tmp_path, monkeypatch):
    from mcp_project import test_generation

    (tmp_path / "auth.py").write_text("def login(a, b):\n    pass\n")
    captured_models = []
    monkeypatch.setattr(
        test_generation.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: captured_models.append(model) or "def test_x():\n    assert True\n",
    )
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    _call(mcp, "test_project", {"project_id": project_id, "model": "qwen2.5:3b"})

    assert captured_models == ["qwen2.5:3b"]


def test_test_project_tool_accepts_a_provider_override_for_generation(tmp_path, monkeypatch):
    from mcp_project import test_generation

    (tmp_path / "auth.py").write_text("def login(a, b):\n    pass\n")
    captured_providers = []
    monkeypatch.setattr(
        test_generation.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: captured_providers.append(provider) or "def test_x():\n    assert True\n",
    )
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    _call(mcp, "test_project", {"project_id": project_id, "model": "gpt-4o-mini", "provider": "openai"})

    assert captured_providers == ["openai"]


def test_test_project_tool_rejects_an_unknown_provider(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    with pytest.raises(ToolError):
        _call(mcp, "test_project", {"project_id": project_id, "provider": "anthropic"})


# --- background QA tasks: start_qa_task / get_qa_task_status / stop_qa_task ---


def test_start_qa_task_tool_runs_in_background_and_completes(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    start_payload = _payload(_call(mcp, "start_qa_task", {"project_id": project_id, "dry_run": True}))
    assert "task_id" in start_payload

    final = _wait_for_qa_task(mcp, start_payload["task_id"])

    assert final["status"] == "completed"
    assert final["result"]["tests_detected"] is True


def test_start_qa_task_tool_reports_progress_steps_while_running(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    start_payload = _payload(_call(mcp, "start_qa_task", {"project_id": project_id, "dry_run": True}))
    final = _wait_for_qa_task(mcp, start_payload["task_id"])

    assert any("Detecting test framework" in s for s in final["steps"])
    assert any("Done. Verdict" in s for s in final["steps"])


def test_get_qa_task_status_tool_rejects_unknown_task_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "get_qa_task_status", {"task_id": "ghost"})


def test_get_qa_task_status_tool_rejects_negative_wait_seconds(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    start_payload = _payload(_call(mcp, "start_qa_task", {"project_id": project_id, "dry_run": True}))
    _wait_for_qa_task(mcp, start_payload["task_id"])

    with pytest.raises(ToolError):
        _call(mcp, "get_qa_task_status", {"task_id": start_payload["task_id"], "wait_seconds": -1})


def test_get_qa_task_status_tool_rejects_wait_seconds_over_the_max(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    start_payload = _payload(_call(mcp, "start_qa_task", {"project_id": project_id, "dry_run": True}))
    _wait_for_qa_task(mcp, start_payload["task_id"])

    with pytest.raises(ToolError):
        _call(mcp, "get_qa_task_status", {"task_id": start_payload["task_id"], "wait_seconds": 301})


def test_get_qa_task_status_tool_with_wait_seconds_returns_an_already_completed_task_immediately(tmp_path):
    """wait_seconds is a ceiling, not a fixed delay - an already-finished
    task must come back right away, not after waiting the full window."""
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    start_payload = _payload(_call(mcp, "start_qa_task", {"project_id": project_id, "dry_run": True}))
    _wait_for_qa_task(mcp, start_payload["task_id"])

    start = time.monotonic()
    payload = _payload(_call(mcp, "get_qa_task_status", {"task_id": start_payload["task_id"], "wait_seconds": 50}))
    elapsed = time.monotonic() - start

    assert payload["status"] == "completed"
    assert elapsed < 5


# --- _get_task_status_with_wait: the shared blocking-poll helper, unit-tested directly ---


def test_get_task_status_with_wait_returns_immediately_if_already_done():
    store = QATaskStore()
    task = store.create("proj")
    store.mark_completed(task.task_id, {"verdict": "PASSING"})

    result = server_module._get_task_status_with_wait(store, task.task_id, wait_seconds=50)

    assert result["status"] == "completed"


def test_get_task_status_with_wait_picks_up_a_completion_that_happens_during_the_wait(monkeypatch):
    store = QATaskStore()
    task = store.create("proj")

    def _fake_sleep(seconds):
        # simulates the background worker thread finishing the task while
        # this function is "waiting" - completion happens between two
        # store.get() calls inside the wait loop.
        store.mark_completed(task.task_id, {"verdict": "PASSING"})

    monkeypatch.setattr(server_module.time, "sleep", _fake_sleep)

    result = server_module._get_task_status_with_wait(store, task.task_id, wait_seconds=50)

    assert result["status"] == "completed"


def test_get_task_status_with_wait_gives_up_honestly_once_the_ceiling_elapses():
    """Never fabricates completion - a task that genuinely never finishes
    within wait_seconds comes back as "running", not silently blocked
    forever or falsely reported done."""
    store = QATaskStore()
    task = store.create("proj")  # never marked completed

    result = server_module._get_task_status_with_wait(store, task.task_id, wait_seconds=1)

    assert result["status"] == "running"


def test_stop_qa_task_tool_sets_the_cancel_flag(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    start_payload = _payload(_call(mcp, "start_qa_task", {"project_id": project_id, "dry_run": True}))

    stop_payload = _payload(_call(mcp, "stop_qa_task", {"task_id": start_payload["task_id"]}))

    assert stop_payload["cancel_requested"] is True
    _wait_for_qa_task(mcp, start_payload["task_id"])  # let the background thread finish before the test exits


def test_stop_qa_task_tool_rejects_unknown_task_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "stop_qa_task", {"task_id": "ghost"})


def test_start_qa_task_tool_rejects_unknown_project_id():
    mcp = _new_server()
    with pytest.raises(ToolError):
        _call(mcp, "start_qa_task", {"project_id": "ghost"})


def test_start_qa_task_tool_rejects_negative_max_generated_tests(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    with pytest.raises(ToolError):
        _call(mcp, "start_qa_task", {"project_id": project_id, "max_generated_tests": -1})


def test_start_qa_task_tool_rejects_an_unknown_provider(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    with pytest.raises(ToolError):
        _call(mcp, "start_qa_task", {"project_id": project_id, "provider": "anthropic"})
