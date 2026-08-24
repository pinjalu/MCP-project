"""Tool-level tests for verify_fix (Phase 5 spec Step 9's real demo, plus
MCP-layer scenarios). The LLM boundary is always mocked; ruff genuinely
runs for real (as in every prior phase's server-level tests) so the demo
is a real, unmocked static-analysis pass feeding a real reproduction run
and a real patched-workspace re-run - only the LLM TEXT itself is mocked,
matching this project's established convention throughout Phases 2-5."""

import asyncio
import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project import ai_investigator, fix_generator, fix_verification_engine, reproduction_engine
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


def _fix_json():
    return json.dumps(
        {
            "finding_id": "unified-finding-1", "root_cause": "'tota' is a typo for 'total'",
            "explanation": "Return the correctly-spelled local variable.", "confidence": "high",
            "expected_effect": "get_total no longer raises NameError",
            "changes": [{"file": "buggy_module.py", "start_line": 14, "end_line": 14, "original_content": '    return tota  # undefined name (typo for "total") - ruff F821\n', "replacement_content": "    return total\n"}],
        }
    )


def _multi_purpose_llm_mock(prompt, model=None, provider=None):
    if "proposing ONE small source-code fix" in prompt:
        return _fix_json()
    if "pytest reproduction test" in prompt:
        return _repro_json()
    if "investigating ONE static-analysis" in prompt:
        return _ai_json()
    return "unexpected prompt in test"


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_verify_fix_full_demo_reaches_fix_verified(monkeypatch):
    """Phase 5 Step 9's real demo, end to end:
      1. static analysis finds the bug (real ruff)
      2. AI investigates it (mocked LLM text, real evidence gathering)
      3. reproduction verifies it for real (real isolated workspace + pytest)
      4. AI generates a fix (mocked LLM text)
      5. the fix is applied ONLY in a second, separate temporary workspace
      6. the SAME reproduction test passes against the patched copy (real)
      7. the regression suite (= the repro test itself, for this bare
         fixture with no other tests) still passes (real)
      8. the ORIGINAL project is confirmed unchanged
      9. final result: FIX_VERIFIED - reached by real execution, not
         hardcoded anywhere in the tool or engine.
    """
    original_bytes_before = (FIXTURE_ROOT / "buggy_module.py").read_bytes()
    mcp = _new_server()
    project_id = _register(mcp, FIXTURE_ROOT)
    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", _multi_purpose_llm_mock)
    monkeypatch.setattr(fix_generator.llm_client, "generate_text", _multi_purpose_llm_mock)

    # 1. static analysis
    scan = _payload(_call(mcp, "run_static_analysis", {"project_id": project_id}))
    finding_id = scan["findings"][0]["finding_id"]

    # 2. AI investigation
    _call(mcp, "investigate_finding", {"project_id": project_id, "finding_id": finding_id})

    # 3. reproduction/verification
    verify_result = _payload(_call(mcp, "verify_finding", {"project_id": project_id, "finding_id": finding_id}))
    assert verify_result["verification"]["status"] == "VERIFIED_BUG"

    # 4-9. fix generation + isolated verification
    fix_result = _payload(_call(mcp, "verify_fix", {"project_id": project_id, "finding_id": finding_id}))

    assert fix_result["status"] == "FIX_VERIFIED"
    assert fix_result["reproduction_before"]["reproduced"] is True
    assert fix_result["reproduction_after"] == {"status": "passed", "reproduced": False}
    assert fix_result["regression_run"]["status"] == "passed"
    assert fix_result["cleanup_status"] == "cleaned_up"
    assert fix_result["source_integrity_verified"] is True
    assert fix_result["proposal"]["changes"][0]["file"] == "buggy_module.py"

    # original project untouched throughout the ENTIRE pipeline
    assert (FIXTURE_ROOT / "buggy_module.py").read_bytes() == original_bytes_before
    assert list(FIXTURE_ROOT.glob("test_repro_*.py")) == []


# --- MCP tool: prerequisites / input validation ---


def test_verify_fix_raises_without_a_prior_verify_finding_call(tmp_path):
    (tmp_path / "buggy.py").write_text("x = 1\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "verify_fix", {"project_id": project_id, "finding_id": "does-not-exist"})


def test_verify_fix_raises_for_unknown_project():
    mcp = _new_server()

    with pytest.raises(ToolError):
        _call(mcp, "verify_fix", {"project_id": "does-not-exist", "finding_id": "f-1"})


def test_verify_fix_rejects_invalid_provider(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "verify_fix", {"project_id": project_id, "finding_id": "f-1", "provider": "not-a-real-provider"})


def test_verify_fix_rejects_out_of_range_timeout(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "verify_fix", {"project_id": project_id, "finding_id": "f-1", "timeout": 0})


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_verify_fix_reports_verification_failed_if_the_bug_was_never_confirmed(monkeypatch):
    """verify_finding() ran but did NOT reach VERIFIED_BUG (mocked to
    NOT_REPRODUCED here) - verify_fix() must not silently "upgrade" that
    and attempt a fix anyway."""
    mcp = _new_server()
    project_id = _register(mcp, FIXTURE_ROOT)
    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", _multi_purpose_llm_mock)

    scan = _payload(_call(mcp, "run_static_analysis", {"project_id": project_id}))
    finding_id = scan["findings"][0]["finding_id"]
    _call(mcp, "investigate_finding", {"project_id": project_id, "finding_id": finding_id})

    # force a reproduction attempt that does NOT reproduce
    monkeypatch.setattr(
        reproduction_engine.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: json.dumps({"test_code": "def test_repro():\n    assert True\n", "expected_exception": None, "expected_message": None, "expected_behavior": "n/a", "target_function": None}),
    )
    verify_result = _payload(_call(mcp, "verify_finding", {"project_id": project_id, "finding_id": finding_id}))
    assert verify_result["verification"]["status"] != "VERIFIED_BUG"

    def _should_not_be_called(*a, **kw):
        raise AssertionError("fix generation must not be attempted for a non-VERIFIED_BUG finding")

    monkeypatch.setattr(fix_generator.llm_client, "generate_text", _should_not_be_called)

    fix_result = _payload(_call(mcp, "verify_fix", {"project_id": project_id, "finding_id": finding_id}))

    assert fix_result["status"] == "FIX_VERIFICATION_FAILED"
