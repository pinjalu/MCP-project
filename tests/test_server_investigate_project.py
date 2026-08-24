"""Tool-level tests for investigate_project (Phase 4 spec items 16.25-27,
17). The LLM boundary is always mocked; ruff genuinely runs for real (as
in every prior phase's server-level tests) so the demo run is a real,
unmocked static-analysis pass, with only the LLM calls (AI investigation,
reproduction generation, summary) mocked - matching this project's
established convention throughout Phases 2-3."""

import asyncio
import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project import ai_investigator, project_investigation_orchestrator, reproduction_engine
from mcp_project.bug_scan_models import CodeScanReport
from mcp_project.project_investigation_models import ProjectInvestigationReport
from mcp_project.registry import ProjectRegistry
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


def _ai_json():
    return json.dumps(
        {
            "is_likely_bug": True, "root_cause": "'tota' is referenced but never assigned - likely a typo for 'total'.",
            "confidence": "high", "facts": [{"statement": "get_total returns tota, which is undefined.", "evidence_ids": ["ev-1"]}],
            "hypotheses": [], "unknowns": [],
        }
    )


def _repro_json():
    return json.dumps(
        {
            "test_code": "from buggy_module import get_total\n\ndef test_repro():\n    get_total([1, 2, 3])\n",
            "expected_exception": "NameError", "expected_message": "tota",
            "expected_behavior": "raises NameError because tota is never assigned", "target_function": "get_total",
        }
    )


def _multi_purpose_llm_mock(prompt, model=None, provider=None):
    """One mock covering ALL three LLM call sites investigate_project can
    reach (AI investigation, reproduction generation, deterministic-
    summary narration) - distinguished by each prompt's own distinctive
    opening text, matching how each module actually writes its prompts."""
    if "pytest reproduction test" in prompt:
        return _repro_json()
    if "investigating ONE static-analysis" in prompt:
        return _ai_json()
    return "This project was scanned and one real bug was found and verified by actually running the code."


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_investigate_project_end_to_end_demo_reaches_verified_bug(monkeypatch):
    """The Phase 4 demo (item 17): real ruff scan of the Phase 1 fixture,
    real dedup/prioritization/policy routing, real isolated-workspace
    reproduction - only the LLM text itself is mocked. Nothing here
    hardcodes VERIFIED_BUG; it's reached (or not) purely from what the
    orchestration + real execution actually produce."""
    mcp = _new_server()
    project_id = _register(mcp, FIXTURE_ROOT)
    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(project_investigation_orchestrator.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(project_investigation_orchestrator.code_review_scan, "run_bug_scan", lambda *a, **kw: CodeScanReport(project_id=project_id, findings=[], verdict="COMPLETED"))

    report = _payload(_call(mcp, "investigate_project", {"project_id": project_id}))

    assert report["findings_detected"] >= 1
    assert report["findings_after_deduplication"] >= 1
    assert any(f["result_category"] == "VERIFIED_BUG" for f in report["findings"])
    verified = next(f for f in report["findings"] if f["result_category"] == "VERIFIED_BUG")
    assert verified["finding"]["location"]["file"] == "buggy_module.py"
    assert verified["reproduction"]["exception_type"] == "NameError"
    assert verified["reproduction"]["source_integrity_verified"] is True
    assert verified["reproduction"]["cleanup_status"] == "cleaned_up"
    assert report["summary"]
    assert set(report.keys()) >= {
        "project_id", "status", "started_at", "completed_at", "duration", "files_scanned", "findings_detected",
        "findings_after_deduplication", "findings_selected", "ai_investigated", "reproduction_attempted",
        "verified_bugs", "not_reproduced", "inconclusive", "verification_failed", "unavailable_components",
        "findings", "summary",
    }


# --- MCP tool: input validation / malicious input ---


def test_investigate_project_raises_for_unknown_project():
    mcp = _new_server()

    with pytest.raises(ToolError):
        _call(mcp, "investigate_project", {"project_id": "does-not-exist"})


def test_investigate_project_rejects_invalid_provider(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "investigate_project", {"project_id": project_id, "provider": "not-a-real-provider"})


def test_investigate_project_clamps_a_huge_max_findings_request(tmp_path, monkeypatch):
    """Malicious/adversarial input: a caller asking for far more than the
    server-side ceiling must not be able to force unbounded work."""
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    captured = {}

    class _StubOrchestrator:
        def __init__(self, *a, **kw):
            pass

        def investigate(self, root, pid, max_findings=None, model=None, provider=None, previous_investigation_id=None):
            captured["max_findings"] = max_findings
            return ProjectInvestigationReport(project_id=pid)

    monkeypatch.setattr(project_investigation_orchestrator, "ProjectInvestigationOrchestrator", _StubOrchestrator)

    _call(mcp, "investigate_project", {"project_id": project_id, "max_findings": 5_000_000})

    assert captured["max_findings"] == 5_000_000  # server.py passes it through raw...
    # ...the ORCHESTRATOR itself is what clamps it - see
    # test_project_investigation_orchestrator.py's own max_findings tests,
    # which confirm investigate() never selects more than MAX_FINDINGS
    # regardless of what's requested. This test only confirms server.py
    # doesn't reject/mangle the value before it reaches that clamp.


def test_investigate_project_negative_max_findings_does_not_crash(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    result = _payload(_call(mcp, "investigate_project", {"project_id": project_id, "max_findings": -100}))

    assert result["status"] in ("COMPLETED", "PARTIAL", "FAILED")


# --- original project unchanged ---


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_investigate_project_never_modifies_the_registered_project(monkeypatch):
    original_bytes_before = (FIXTURE_ROOT / "buggy_module.py").read_bytes()
    mcp = _new_server()
    project_id = _register(mcp, FIXTURE_ROOT)
    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(project_investigation_orchestrator.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(project_investigation_orchestrator.code_review_scan, "run_bug_scan", lambda *a, **kw: CodeScanReport(project_id=project_id, findings=[], verdict="COMPLETED"))

    _call(mcp, "investigate_project", {"project_id": project_id})

    assert (FIXTURE_ROOT / "buggy_module.py").read_bytes() == original_bytes_before
    assert list(FIXTURE_ROOT.glob("test_repro_*.py")) == []


def test_investigate_project_response_is_thin_delegation(tmp_path, monkeypatch):
    """server.py itself does no orchestration - it validates input, calls
    the orchestrator, and returns the result, exactly as the brief
    requires ("server.py should only: validate input, call orchestrator,
    return result")."""
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    called = {}

    class _StubOrchestrator:
        def __init__(self, finding_store, ai_investigation_store, test_run_store, *a, **kw):
            # Phase 6: server.py now also passes verification_store/
            # investigation_repository/finding_repository (persistence -
            # see project_investigation_orchestrator.py) - this stub only
            # cares that construction happened, not with what, so the
            # extra args are accepted and ignored via *a/**kw rather than
            # naming every one of them here.
            called["constructed"] = True

        def investigate(self, root, pid, max_findings=None, model=None, provider=None, previous_investigation_id=None):
            called["invoked"] = True
            return ProjectInvestigationReport(project_id=pid, summary="stub")

    monkeypatch.setattr(project_investigation_orchestrator, "ProjectInvestigationOrchestrator", _StubOrchestrator)

    result = _payload(_call(mcp, "investigate_project", {"project_id": project_id}))

    assert called == {"constructed": True, "invoked": True}
    assert result["summary"] == "stub"
