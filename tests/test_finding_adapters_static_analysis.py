"""Tests for finding_adapters.py's ruff/bandit -> UnifiedFinding
conversion: category mapping, status conservatism, and evidence
preservation (Phase 1 spec items 16-18)."""

import pytest

from mcp_project import finding_adapters
from mcp_project.static_analysis_models import ANALYZER_STATUS_COMPLETED, StaticAnalysisFinding, StaticAnalysisResult
from mcp_project.unified_models import (
    CATEGORY_BUG,
    CATEGORY_MAINTAINABILITY,
    CATEGORY_PERFORMANCE,
    CATEGORY_SECURITY,
    CATEGORY_STYLE,
    CATEGORY_TYPE,
    FINDING_SOURCE_STATIC_ANALYSIS,
    FINDING_STATUS_POTENTIAL_ISSUE,
    FINDING_STATUS_PROBABLE_BUG,
)


def _ruff_finding(rule="F821", **kw):
    return StaticAnalysisFinding(tool="ruff", file="a.py", line=10, column=5, rule=rule, message="Undefined name `x`", **kw)


def _bandit_finding(confidence="high", severity="high", **kw):
    return StaticAnalysisFinding(
        tool="bandit", file="a.py", line=20, column=1, rule="B105", test_name="hardcoded_password_string",
        message="Possible hardcoded password", severity=severity, confidence=confidence, **kw,
    )


# --- 16: UnifiedFinding conversion ---


def test_from_static_analysis_result_dispatches_by_tool():
    ruff_result = StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_COMPLETED, findings=[_ruff_finding()])
    bandit_result = StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_COMPLETED, findings=[_bandit_finding()])

    ruff_findings = finding_adapters.from_static_analysis_result(ruff_result)
    bandit_findings = finding_adapters.from_static_analysis_result(bandit_result)

    assert len(ruff_findings) == 1
    assert len(bandit_findings) == 1
    assert ruff_findings[0].source == FINDING_SOURCE_STATIC_ANALYSIS
    assert bandit_findings[0].source == FINDING_SOURCE_STATIC_ANALYSIS
    assert ruff_findings[0].metadata == {"tool": "ruff"}
    assert bandit_findings[0].metadata == {"tool": "bandit"}


def test_static_analysis_source_is_not_overloaded_with_tool_name():
    """Per the brief: source stays the plain "static_analysis" constant -
    the tool identity lives in metadata, never appended to source."""
    result = StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_COMPLETED, findings=[_ruff_finding()])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    assert finding.source == "static_analysis"


def test_ruff_finding_never_reaches_confirmed_bug():
    result = StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_COMPLETED, findings=[_ruff_finding()])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    assert finding.status == FINDING_STATUS_POTENTIAL_ISSUE


def test_bandit_high_confidence_promotes_to_probable_bug_never_confirmed():
    result = StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_COMPLETED, findings=[_bandit_finding(confidence="high")])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    assert finding.status == FINDING_STATUS_PROBABLE_BUG
    assert finding.status != "CONFIRMED_BUG"


@pytest.mark.parametrize("confidence", ["medium", "low", None])
def test_bandit_non_high_confidence_stays_potential_issue(confidence):
    result = StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_COMPLETED, findings=[_bandit_finding(confidence=confidence)])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    assert finding.status == FINDING_STATUS_POTENTIAL_ISSUE


# --- 17: category mapping ---


@pytest.mark.parametrize(
    "rule,expected_category",
    [
        ("F401", CATEGORY_BUG),
        ("F821", CATEGORY_BUG),
        ("E501", CATEGORY_STYLE),
        ("W291", CATEGORY_STYLE),
        ("S307", CATEGORY_SECURITY),
        ("B006", CATEGORY_BUG),
        ("C901", CATEGORY_MAINTAINABILITY),
        ("PERF401", CATEGORY_PERFORMANCE),
        ("ANN001", CATEGORY_TYPE),
        ("XYZ999", CATEGORY_BUG),  # unmapped/uncertain -> falls back to "bug", per the brief
    ],
)
def test_ruff_rule_prefix_maps_to_documented_category(rule, expected_category):
    result = StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_COMPLETED, findings=[_ruff_finding(rule=rule)])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    assert finding.category == expected_category


def test_ruff_finding_with_no_rule_falls_back_to_bug_category():
    result = StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_COMPLETED, findings=[_ruff_finding(rule=None)])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    assert finding.category == CATEGORY_BUG


def test_bandit_finding_always_maps_to_security_category():
    result = StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_COMPLETED, findings=[_bandit_finding()])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    assert finding.category == CATEGORY_SECURITY


def test_bandit_severity_is_preserved_not_invented():
    result = StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_COMPLETED, findings=[_bandit_finding(severity="low")])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    assert finding.severity == "low"


def test_bandit_invalid_severity_falls_back_to_low_not_invented_high():
    result = StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_COMPLETED, findings=[_bandit_finding(severity="not-a-real-severity")])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    assert finding.severity == "low"


# --- 18: evidence preservation ---


def test_evidence_traces_back_to_the_original_tool_output():
    result = StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_COMPLETED, findings=[_ruff_finding(rule="F821")])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    assert len(finding.evidence) == 1
    ev = finding.evidence[0]
    assert ev.type == "static_analysis"
    assert ev.source == "ruff"
    assert ev.file == "a.py"
    assert ev.line == 10
    assert "F821" in ev.description
    assert ev.metadata["rule"] == "F821"
    assert ev.metadata["tool"] == "ruff"


def test_bandit_evidence_preserves_test_name_and_tool_confidence():
    result = StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_COMPLETED, findings=[_bandit_finding(confidence="high", severity="high")])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    ev = finding.evidence[0]
    assert ev.metadata["test_name"] == "hardcoded_password_string"
    assert ev.metadata["tool_confidence"] == "high"
    assert ev.metadata["tool_severity"] == "high"
    assert ev.confidence == "likely"  # bandit HIGH confidence maps to evidence-level "likely"


def test_ruff_evidence_confidence_defaults_to_possible_never_invented():
    """Ruff has no confidence signal at all - Evidence.confidence must
    stay at the honest default, never promoted to "likely"."""
    result = StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_COMPLETED, findings=[_ruff_finding()])

    finding = finding_adapters.from_static_analysis_result(result)[0]

    assert finding.evidence[0].confidence == "possible"
