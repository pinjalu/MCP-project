"""Tool-level tests for investigate_finding (Phase 2). The LLM boundary is
always mocked (see test_ai_investigator.py's own docstring for why); ruff
genuinely runs for real here (as in test_server_static_analysis.py) so a
finding_id is obtained the same way a real caller would - by calling
run_static_analysis first."""

import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project import ai_investigator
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


def _valid_llm_json():
    return json.dumps(
        {
            "is_likely_bug": True,
            "false_positive_likelihood": "low",
            "root_cause": "undefined_name was never assigned",
            "confidence": "medium",
            "facts": [],
            "hypotheses": [{"statement": "likely a typo", "confidence": "medium"}],
            "unknowns": [],
        }
    )


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_investigate_finding_end_to_end_after_a_real_scan(tmp_path, monkeypatch):
    (tmp_path / "buggy.py").write_text("def f():\n    return undefined_name\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    scan_payload = _payload(_call(mcp, "run_static_analysis", {"project_id": project_id}))
    finding_id = scan_payload["findings"][0]["finding_id"]

    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _valid_llm_json())

    result = _payload(_call(mcp, "investigate_finding", {"project_id": project_id, "finding_id": finding_id}))

    assert result["finding_id"] == finding_id
    assert result["project_id"] == project_id
    assert result["is_likely_bug"] is True
    assert result["root_cause"] == "undefined_name was never assigned"
    assert len(result["hypotheses"]) == 1
    assert "evidence_considered" in result


def test_investigate_finding_raises_for_unknown_finding_id(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "investigate_finding", {"project_id": project_id, "finding_id": "does-not-exist"})


def test_investigate_finding_raises_for_unknown_project_id():
    mcp = _new_server()

    with pytest.raises(ToolError):
        _call(mcp, "investigate_finding", {"project_id": "does-not-exist", "finding_id": "f-1"})


def test_investigate_finding_rejects_invalid_provider(tmp_path):
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "investigate_finding", {"project_id": project_id, "finding_id": "f-1", "provider": "not-a-real-provider"})


def test_investigate_finding_cannot_see_a_finding_from_a_different_project(tmp_path, monkeypatch):
    """Findings are stored per (project_id, finding_id) - a caller can't
    reach into another project's finding by re-using the same id string."""
    project_a = tmp_path / "a"
    project_b = tmp_path / "b"
    project_a.mkdir()
    project_b.mkdir()
    (project_a / "buggy.py").write_text("def f():\n    return undefined_name\n")
    (project_b / "clean.py").write_text("x = 1\n")

    mcp = _new_server()
    id_a = _register(mcp, project_a)
    id_b = _register(mcp, project_b)

    scan_a = _payload(_call(mcp, "run_static_analysis", {"project_id": id_a}))
    if not scan_a["findings"]:
        pytest.skip("no finding produced (ruff likely unavailable in this environment)")
    finding_id = scan_a["findings"][0]["finding_id"]

    with pytest.raises(ToolError):
        _call(mcp, "investigate_finding", {"project_id": id_b, "finding_id": finding_id})


def test_investigate_finding_llm_failure_still_returns_a_structured_result(tmp_path, monkeypatch):
    (tmp_path / "buggy.py").write_text("def f():\n    return undefined_name\n")
    mcp = _new_server()
    project_id = _register(mcp, tmp_path)

    scan_payload = _payload(_call(mcp, "run_static_analysis", {"project_id": project_id}))
    if not scan_payload["findings"]:
        pytest.skip("no finding produced (ruff likely unavailable in this environment)")
    finding_id = scan_payload["findings"][0]["finding_id"]

    def _raise(prompt, model=None, provider=None):
        raise ConnectionError("unreachable")

    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", _raise)

    result = _payload(_call(mcp, "investigate_finding", {"project_id": project_id, "finding_id": finding_id}))

    assert result["is_likely_bug"] is None
    assert len(result["unknowns"]) == 1
    assert any("LLM call failed" in lim for lim in result["limitations"])
