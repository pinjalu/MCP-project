"""End-to-end test of the full Test Case Failure Investigator: a real,
throwaway git repo with a controlled pass -> fail transition, investigated
through the actual investigate_test_failure MCP tool.

Story: a project has a passing test. We record that passing run (this
becomes the "previous successful run" history evidence). Then a real
regression is introduced and committed - the source file the test depends
on is changed so it now raises where it used to succeed. We investigate
again and verify the system connects: failure -> stack trace -> the
specific source file -> that file having changed in the most recent commit
-> the prior passing run -> HIGH confidence, backed by named evidence.
"""

import asyncio
import json
import subprocess

from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server
from mcp_project.test_history import TestRunStore

AUTH_LOGIC_WORKING = (
    "class TokenValidationError(Exception):\n"
    "    pass\n"
    "\n"
    "\n"
    "def validate_token(token):\n"
    "    if token == 'expired':\n"
    "        raise TokenValidationError('Token has expired')\n"
    "    return True\n"
)

AUTH_LOGIC_BROKEN = (
    "class TokenValidationError(Exception):\n"
    "    pass\n"
    "\n"
    "\n"
    "def validate_token(token):\n"
    "    raise TokenValidationError('Token has expired')\n"
)

TEST_AUTH = (
    "from auth_logic import validate_token\n"
    "\n"
    "\n"
    "def test_validate_token():\n"
    "    assert validate_token('good') is True\n"
)


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def test_investigate_test_failure_finds_the_regression(tmp_path):
    # --- commit 1: a working version ---
    _run_git(["init", "-q", "-b", "main"], tmp_path)
    _run_git(["config", "user.email", "test@example.com"], tmp_path)
    _run_git(["config", "user.name", "Test User"], tmp_path)

    (tmp_path / "auth_logic.py").write_text(AUTH_LOGIC_WORKING)
    (tmp_path / "test_auth.py").write_text(TEST_AUTH)
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Add token validation"], tmp_path)

    registry = ProjectRegistry()
    store = TestRunStore()
    mcp = create_server(registry, store)
    project_id = _payload(_call(mcp, "register_project", {"path": str(tmp_path)}))["project_id"]

    # --- investigate while it still passes: seeds history with a PASSED run ---
    passing_result = _payload(
        _call(
            mcp,
            "investigate_test_failure",
            {"project_id": project_id, "test_file": "test_auth.py", "test_name": "test_validate_token"},
        )
    )
    assert passing_result["status"] == "passed"
    assert passing_result["confidence"] == "low"

    # --- commit 2: introduce a real regression ---
    (tmp_path / "auth_logic.py").write_text(AUTH_LOGIC_BROKEN)
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Break token validation"], tmp_path)

    # --- investigate the failure ---
    result = _payload(
        _call(
            mcp,
            "investigate_test_failure",
            {"project_id": project_id, "test_file": "test_auth.py", "test_name": "test_validate_token"},
        )
    )

    assert result["test"] == "test_validate_token"
    assert result["status"] == "failed"

    # Failure was parsed into structured facts, not raw text
    assert "TokenValidationError" in result["failure"]["type"]
    assert result["failure"]["message"] == "Token has expired"

    # Evidence connects the failure to the actual source file, not the test file
    evidence_types = {e["type"] for e in result["evidence"]}
    assert "stack_trace" in evidence_types
    assert "git_change" in evidence_types
    assert "history" in evidence_types

    stack_evidence = next(e for e in result["evidence"] if e["type"] == "stack_trace")
    assert stack_evidence["file"] == "auth_logic.py"

    git_evidence = [e for e in result["evidence"] if e["type"] == "git_change"]
    assert any(e["file"] == "auth_logic.py" for e in git_evidence)

    # Deterministic confidence: previous PASSED run + commit changed + the
    # failing file is exactly what changed between them = "high"
    assert result["confidence"] == "high"
    assert "auth_logic.py" in result["likely_cause"]

    # --- get_test_history shows both runs, oldest first ---
    history = _payload(_call(mcp, "get_test_history", {"project_id": project_id, "test_name": "test_validate_token"}))
    assert [r["status"] for r in history["runs"]] == ["passed", "failed"]

    # --- compare_test_runs independently confirms the same story ---
    run_a, run_b = history["runs"][0]["run_id"], history["runs"][1]["run_id"]
    comparison = _payload(
        _call(mcp, "compare_test_runs", {"project_id": project_id, "run_id_a": run_a, "run_id_b": run_b})
    )
    assert comparison["status_changed"] is True
    assert comparison["commit_changed"] is True
    assert any(f["path"] == "auth_logic.py" for f in comparison["changed_files"])
