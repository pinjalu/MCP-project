"""Tool-level tests for verify_finding (Phase 3 spec items 16.14/16.21).
The LLM boundary is always mocked; ruff genuinely runs for real (as in
test_server_static_analysis.py/test_server_investigate_finding.py) so a
finding_id/AI-investigation are obtained the same way a real caller
would - by calling run_static_analysis then investigate_finding first."""

import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project import ai_investigator, reproduction_engine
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


def _ai_investigation_json():
    return json.dumps({"is_likely_bug": True, "root_cause": "tota is undefined", "confidence": "high", "facts": [], "hypotheses": [], "unknowns": []})


def _repro_json():
    return json.dumps(
        {
            "test_code": "from buggy import get_total\n\ndef test_repro():\n    get_total([1, 2, 3])\n",
            "expected_exception": "NameError", "expected_message": None,
            "expected_behavior": "raises NameError because tota is never assigned", "target_function": "get_total",
        }
    )


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_verify_finding_end_to_end_reaches_verified_bug(tmp_path, monkeypatch):
    (tmp_path / "buggy.py").write_text("def get_total(items):\n    total = 0\n    for i in items:\n        total += i\n    return tota\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    scan = _payload(_call(mcp, "run_static_analysis", {"project_id": project_id}))
    finding_id = scan["findings"][0]["finding_id"]

    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _ai_investigation_json())
    _call(mcp, "investigate_finding", {"project_id": project_id, "finding_id": finding_id})

    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _repro_json())
    result = _payload(_call(mcp, "verify_finding", {"project_id": project_id, "finding_id": finding_id}))

    assert result["reproduction"]["status"] == "REPRODUCED"
    assert result["reproduction"]["reproduced"] is True
    assert result["reproduction"]["cleanup_status"] == "cleaned_up"
    assert result["reproduction"]["source_integrity_verified"] is True
    assert result["verification"]["status"] == "VERIFIED_BUG"
    assert result["verification"]["method"] == "reproduction_test"


def test_verify_finding_raises_without_a_prior_ai_investigation(tmp_path):
    (tmp_path / "buggy.py").write_text("x = 1\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "verify_finding", {"project_id": project_id, "finding_id": "does-not-exist"})


def test_verify_finding_raises_for_unknown_project():
    mcp = _new_server()

    with pytest.raises(ToolError):
        _call(mcp, "verify_finding", {"project_id": "does-not-exist", "finding_id": "f-1"})


def test_verify_finding_rejects_invalid_provider(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "verify_finding", {"project_id": project_id, "finding_id": "f-1", "provider": "not-a-real-provider"})


def test_verify_finding_rejects_out_of_range_timeout(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "verify_finding", {"project_id": project_id, "finding_id": "f-1", "timeout": 0})


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_verify_finding_response_shape(tmp_path, monkeypatch):
    (tmp_path / "buggy.py").write_text("def get_total(items):\n    total = 0\n    for i in items:\n        total += i\n    return tota\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    scan = _payload(_call(mcp, "run_static_analysis", {"project_id": project_id}))
    finding_id = scan["findings"][0]["finding_id"]
    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _ai_investigation_json())
    _call(mcp, "investigate_finding", {"project_id": project_id, "finding_id": finding_id})
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _repro_json())

    result = _payload(_call(mcp, "verify_finding", {"project_id": project_id, "finding_id": finding_id}))

    assert set(result.keys()) == {"reproduction", "verification"}
    assert "finding_id" in result["reproduction"]
    assert "finding_id" in result["verification"]


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_verify_finding_never_modifies_the_registered_project(tmp_path, monkeypatch):
    (tmp_path / "buggy.py").write_text("def get_total(items):\n    total = 0\n    for i in items:\n        total += i\n    return tota\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)
    original_bytes_before = (tmp_path / "buggy.py").read_bytes()

    scan = _payload(_call(mcp, "run_static_analysis", {"project_id": project_id}))
    finding_id = scan["findings"][0]["finding_id"]
    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _ai_investigation_json())
    _call(mcp, "investigate_finding", {"project_id": project_id, "finding_id": finding_id})
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _repro_json())

    _call(mcp, "verify_finding", {"project_id": project_id, "finding_id": finding_id})

    assert (tmp_path / "buggy.py").read_bytes() == original_bytes_before
    assert list(tmp_path.glob("test_repro_*.py")) == []  # generated test never lands in the real project
