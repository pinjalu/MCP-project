"""Phase 6 (Step 14 scenarios 18-20, Step 15's restart demo): tool-level
tests for list_investigations/get_investigation/get_finding_history, plus
the real "does it survive a restart" demo. Same conventions as every other
server-level test file (test_server_investigate_project.py etc.): LLM
boundary always mocked, ruff genuinely runs for real where the fixture
project is used.

conftest.py's autouse fixture points MCP_PROJECT_DB_PATH at ONE file for
the whole test - so two separate create_server() calls WITHIN one test
share the same on-disk database, exactly like two MCP server processes (or
one restarted process) pointed at the same investigations.db would."""

import asyncio
import json
import os
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project import ai_investigator, fix_generator, project_investigation_orchestrator, reproduction_engine
from mcp_project.bug_scan_models import CodeScanReport
from mcp_project.database import Database
from mcp_project.registry import ProjectRegistry
from mcp_project.repositories.finding_repository import FindingRepository
from mcp_project.server import create_server
from mcp_project.static_analyzers import is_tool_available
from mcp_project.test_history import TestRunStore

_HAS_REAL_RUFF = is_tool_available("ruff")
FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "static_analysis_demo"


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def _register(mcp, path):
    return _payload(_call(mcp, "register_project", {"path": str(path)}))["project_id"]


def _new_server():
    return create_server(ProjectRegistry(), TestRunStore())


def _no_bug_scan(monkeypatch, project_id):
    monkeypatch.setattr(project_investigation_orchestrator.code_review_scan, "run_bug_scan", lambda *a, **kw: CodeScanReport(project_id=project_id, findings=[], verdict="COMPLETED"))


def _multi_purpose_llm_mock(prompt, model=None, provider=None):
    if "pytest reproduction test" in prompt:
        return json.dumps({
            "test_code": "from buggy_module import get_total\n\ndef test_repro():\n    get_total([1, 2, 3])\n",
            "expected_exception": "NameError", "expected_message": "tota",
            "expected_behavior": "raises NameError because tota is never assigned", "target_function": "get_total",
        })
    if "investigating ONE static-analysis" in prompt:
        return json.dumps({
            "is_likely_bug": True, "root_cause": "'tota' is referenced but never assigned - likely a typo for 'total'.",
            "confidence": "high", "facts": [{"statement": "get_total returns tota, which is undefined.", "evidence_ids": ["ev-1"]}],
            "hypotheses": [], "unknowns": [],
        })
    return "This project was scanned and one real bug was found and verified by actually running the code."


# --- 18: list_investigations ---


def test_list_investigations_returns_runs_for_the_project_most_recent_first(tmp_path, monkeypatch):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    _no_bug_scan(monkeypatch, project_id)

    first = _payload(_call(mcp, "investigate_project", {"project_id": project_id}))
    second = _payload(_call(mcp, "investigate_project", {"project_id": project_id}))

    listed = _payload(_call(mcp, "list_investigations", {"project_id": project_id}))

    ids = [i["investigation_id"] for i in listed["investigations"]]
    assert ids[0] == second["investigation_id"]
    assert second["investigation_id"] in ids and first["investigation_id"] in ids
    assert all(i["project_id"] == project_id for i in listed["investigations"])


def test_list_investigations_raises_for_unknown_project():
    mcp = _new_server()

    with pytest.raises(ToolError):
        _call(mcp, "list_investigations", {"project_id": "does-not-exist"})


def test_list_investigations_respects_limit(tmp_path, monkeypatch):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    _no_bug_scan(monkeypatch, project_id)
    for _ in range(3):
        _call(mcp, "investigate_project", {"project_id": project_id})

    listed = _payload(_call(mcp, "list_investigations", {"project_id": project_id, "limit": 2}))

    assert len(listed["investigations"]) == 2


# --- 19: get_investigation ---


def test_get_investigation_returns_the_full_report_and_findings(tmp_path, monkeypatch):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    _no_bug_scan(monkeypatch, project_id)

    run = _payload(_call(mcp, "investigate_project", {"project_id": project_id}))

    fetched = _payload(_call(mcp, "get_investigation", {"investigation_id": run["investigation_id"]}))

    assert fetched["investigation_id"] == run["investigation_id"]
    assert fetched["project_id"] == project_id
    assert fetched["status"] == run["status"]
    assert fetched["report"] is not None
    assert fetched["report"]["project_id"] == project_id
    assert isinstance(fetched["findings"], list)


def test_get_investigation_raises_for_unknown_id():
    mcp = _new_server()

    with pytest.raises(ToolError):
        _call(mcp, "get_investigation", {"investigation_id": "INV-does-not-exist"})


# --- 20: get_finding_history ---


def test_get_finding_history_returns_findings_across_multiple_investigations(tmp_path, monkeypatch):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    _no_bug_scan(monkeypatch, project_id)

    _call(mcp, "investigate_project", {"project_id": project_id})
    _call(mcp, "investigate_project", {"project_id": project_id})

    history = _payload(_call(mcp, "get_finding_history", {"project_id": project_id}))

    assert history["project_id"] == project_id
    assert isinstance(history["findings"], list)


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_get_finding_history_filters_by_file(monkeypatch):
    mcp = _new_server()
    project_id = _register(mcp, FIXTURE_ROOT)
    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(project_investigation_orchestrator.llm_client, "generate_text", _multi_purpose_llm_mock)
    _no_bug_scan(monkeypatch, project_id)

    _call(mcp, "investigate_project", {"project_id": project_id})

    matching = _payload(_call(mcp, "get_finding_history", {"project_id": project_id, "file": "buggy_module.py"}))
    assert matching["findings"]
    assert all(f["file"] == "buggy_module.py" for f in matching["findings"])

    nonmatching = _payload(_call(mcp, "get_finding_history", {"project_id": project_id, "file": "no_such_file.py"}))
    assert nonmatching["findings"] == []

    by_status = _payload(_call(mcp, "get_finding_history", {"project_id": project_id, "status": "NOT_A_REAL_STATUS"}))
    assert by_status["findings"] == []


# --- 9 (test_database.py's own repository-level coverage, exercised here
# through the real MCP tool flow): verify_fix's result is persisted ---


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_verify_fix_result_is_persisted_and_readable_after_restart(monkeypatch):
    mcp = _new_server()
    project_id = _register(mcp, FIXTURE_ROOT)
    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", _multi_purpose_llm_mock)

    def _fix_mock(prompt, model=None, provider=None):
        if "proposing ONE small source-code fix" in prompt:
            return json.dumps({
                "finding_id": "unified-finding-1", "root_cause": "'tota' is a typo for 'total'",
                "explanation": "Return the correctly-spelled local variable.", "confidence": "high",
                "expected_effect": "get_total no longer raises NameError",
                "changes": [{"file": "buggy_module.py", "start_line": 14, "end_line": 14, "original_content": '    return tota  # undefined name (typo for "total") - ruff F821\n', "replacement_content": "    return total\n"}],
            })
        return _multi_purpose_llm_mock(prompt, model, provider)

    monkeypatch.setattr(fix_generator.llm_client, "generate_text", _fix_mock)

    scan = _payload(_call(mcp, "run_static_analysis", {"project_id": project_id}))
    finding_id = scan["findings"][0]["finding_id"]
    _call(mcp, "investigate_finding", {"project_id": project_id, "finding_id": finding_id})
    _call(mcp, "verify_finding", {"project_id": project_id, "finding_id": finding_id})

    fix_result = _payload(_call(mcp, "verify_fix", {"project_id": project_id, "finding_id": finding_id}))
    assert fix_result["status"] == "FIX_VERIFIED"

    # simulate a restart: a fresh FindingRepository reading the same DB file
    repo = FindingRepository(Database(db_path=Path(os.environ["MCP_PROJECT_DB_PATH"])))
    stored = repo.get_fix_verification(project_id, finding_id)
    assert stored is not None
    assert json.loads(stored)["status"] == "FIX_VERIFIED"


# --- Step 15: real restart demo ---


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_investigation_survives_a_simulated_server_restart(monkeypatch):
    """Runs investigate_project() for real (real ruff, real dedup/
    prioritization/policy, real isolated-workspace reproduction - only LLM
    TEXT mocked, same convention as every other real demo in this
    project), then builds a BRAND NEW server (fresh ProjectRegistry, fresh
    in-memory stores - everything a real process restart would lose)
    pointed at the SAME on-disk database, and confirms get_investigation
    still returns the complete investigation: status, findings, and the
    VERIFIED_BUG's own verification detail."""
    mcp = _new_server()
    project_id = _register(mcp, FIXTURE_ROOT)
    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(project_investigation_orchestrator.llm_client, "generate_text", _multi_purpose_llm_mock)
    _no_bug_scan(monkeypatch, project_id)

    before = _payload(_call(mcp, "investigate_project", {"project_id": project_id}))
    investigation_id = before["investigation_id"]
    assert any(f["result_category"] == "VERIFIED_BUG" for f in before["findings"])

    # --- simulate a full server restart: an entirely new server, new
    # registry, new in-memory stores - nothing carried over except the
    # on-disk database file (shared via MCP_PROJECT_DB_PATH, see module
    # docstring) ---
    restarted_mcp = _new_server()

    after = _payload(_call(restarted_mcp, "get_investigation", {"investigation_id": investigation_id}))

    assert after["investigation_id"] == investigation_id
    assert after["status"] == before["status"]
    assert after["findings_detected"] == before["findings_detected"]
    stored_findings = {f["finding_id"]: f for f in after["findings"]}
    assert stored_findings  # at least one finding survived the restart
    report_findings = {e["finding"]["finding_id"]: e for e in after["report"]["findings"]}
    verified_entry = next(e for e in report_findings.values() if e["result_category"] == "VERIFIED_BUG")
    assert verified_entry["reproduction"]["exception_type"] == "NameError"
    assert verified_entry["verification"]["status"] == "VERIFIED_BUG"
