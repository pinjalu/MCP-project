"""Tests for static_analysis_service.py: multiple analyzers running
together, partial-failure tolerance, and connecting static-analysis
results into finding_dedup.py (Phase 1 spec items 14, 15, 19)."""

from pathlib import Path

from mcp_project import static_analysis_service
from mcp_project.static_analysis_models import (
    ANALYZER_STATUS_COMPLETED,
    ANALYZER_STATUS_FAILED,
    ANALYZER_STATUS_UNAVAILABLE,
    StaticAnalysisFinding,
    StaticAnalysisResult,
)


class _FakeAnalyzer:
    """A minimal stand-in for StaticAnalyzer, so these tests exercise the
    SERVICE's orchestration logic (fan-out, partial failure, dedup wiring)
    without depending on any real or mocked subprocess machinery - that's
    static_analyzers.py's own test file's job."""

    def __init__(self, name, result=None, raise_error=None):
        self.name = name
        self._result = result
        self._raise_error = raise_error

    def run(self, root, timeout=60):
        if self._raise_error is not None:
            raise self._raise_error
        return self._result


def _finding(tool, file, line, rule="F821"):
    return StaticAnalysisFinding(tool=tool, file=file, line=line, rule=rule, message=f"issue in {file}")


# --- 14: multiple analyzers ---


def test_runs_every_configured_analyzer_and_reports_each_by_name(tmp_path):
    ruff = _FakeAnalyzer("ruff", StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_COMPLETED, findings=[_finding("ruff", "a.py", 1)]))
    bandit = _FakeAnalyzer("bandit", StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_UNAVAILABLE))

    result = static_analysis_service.run_static_analysis(tmp_path, "proj-1", analyzers=[ruff, bandit])

    tools = {a["tool"] for a in result["analyzers"]}
    assert tools == {"ruff", "bandit"}


def test_overall_status_completed_when_at_least_one_analyzer_completes(tmp_path):
    """Matches the brief's own example: bandit UNAVAILABLE, ruff
    COMPLETED -> overall "COMPLETED", not "PARTIAL" or "FAILED"."""
    ruff = _FakeAnalyzer("ruff", StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_COMPLETED, findings=[_finding("ruff", "a.py", 1)]))
    bandit = _FakeAnalyzer("bandit", StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_UNAVAILABLE))

    result = static_analysis_service.run_static_analysis(tmp_path, "proj-1", analyzers=[ruff, bandit])

    assert result["status"] == "COMPLETED"
    by_tool = {a["tool"]: a for a in result["analyzers"]}
    assert by_tool["ruff"]["status"] == ANALYZER_STATUS_COMPLETED
    assert by_tool["ruff"]["finding_count"] == 1
    assert by_tool["bandit"]["status"] == ANALYZER_STATUS_UNAVAILABLE
    assert by_tool["bandit"]["finding_count"] == 0


def test_overall_status_no_analyzers_available_when_everything_is_unavailable(tmp_path):
    ruff = _FakeAnalyzer("ruff", StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_UNAVAILABLE))
    bandit = _FakeAnalyzer("bandit", StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_UNAVAILABLE))

    result = static_analysis_service.run_static_analysis(tmp_path, "proj-1", analyzers=[ruff, bandit])

    assert result["status"] == "NO_ANALYZERS_AVAILABLE"
    assert result["findings"] == []


def test_overall_status_failed_when_every_analyzer_fails(tmp_path):
    ruff = _FakeAnalyzer("ruff", StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_FAILED, errors=["boom"]))

    result = static_analysis_service.run_static_analysis(tmp_path, "proj-1", analyzers=[ruff])

    assert result["status"] == "FAILED"


# --- 15: one analyzer failure while another succeeds ---


def test_one_analyzer_failing_does_not_stop_another_from_succeeding(tmp_path):
    ruff = _FakeAnalyzer("ruff", StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_FAILED, errors=["crashed"]))
    bandit = _FakeAnalyzer("bandit", StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_COMPLETED, findings=[_finding("bandit", "b.py", 5, rule="B105")]))

    result = static_analysis_service.run_static_analysis(tmp_path, "proj-1", analyzers=[ruff, bandit])

    by_tool = {a["tool"]: a for a in result["analyzers"]}
    assert by_tool["ruff"]["status"] == ANALYZER_STATUS_FAILED
    assert by_tool["bandit"]["status"] == ANALYZER_STATUS_COMPLETED
    assert result["status"] == "COMPLETED"  # bandit's success is enough
    assert len(result["findings"]) == 1


def test_an_analyzer_that_raises_unexpectedly_is_caught_not_propagated(tmp_path):
    """Even a bug inside a provider itself (not just a subprocess-level
    failure the provider already handles) must not crash the whole tool
    call - the service catches it and reports that one analyzer as
    FAILED."""
    ruff = _FakeAnalyzer("ruff", raise_error=RuntimeError("provider bug"))
    bandit = _FakeAnalyzer("bandit", StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_COMPLETED, findings=[]))

    result = static_analysis_service.run_static_analysis(tmp_path, "proj-1", analyzers=[ruff, bandit])

    by_tool = {a["tool"]: a for a in result["analyzers"]}
    assert by_tool["ruff"]["status"] == "FAILED"
    assert "provider bug" in by_tool["ruff"]["errors"][0]
    assert by_tool["bandit"]["status"] == ANALYZER_STATUS_COMPLETED


# --- 19: deduplication wiring ---


def test_ruff_and_bandit_findings_at_the_same_location_generally_do_not_merge(tmp_path):
    """Real, tested limitation - same pattern Phase 0 found between
    bug_service and code_review_scan: ruff's adapter always titles a
    finding "<rule>: <message>" (e.g. "S307: Use of possibly insecure
    function") while bandit's adapter titles it from test_name alone (e.g.
    "blacklist") - even at the exact same file/line/category, these
    normalize to different dedup keys, so they do NOT merge. Deliberately
    NOT "fixed" here: reconciling adapter-specific title conventions is
    exactly the kind of judgment call later phases (or a title-
    normalization pass specifically) would own, not a Phase 1 concern."""
    ruff_result = StaticAnalysisResult(
        tool="ruff", status=ANALYZER_STATUS_COMPLETED,
        findings=[StaticAnalysisFinding(tool="ruff", file="a.py", line=20, rule="S307", message="Use of possibly insecure function")],
    )
    bandit_result = StaticAnalysisResult(
        tool="bandit", status=ANALYZER_STATUS_COMPLETED,
        findings=[StaticAnalysisFinding(tool="bandit", file="a.py", line=20, rule="B307", test_name="blacklist", message="eval used", severity="medium", confidence="high")],
    )
    ruff = _FakeAnalyzer("ruff", ruff_result)
    bandit = _FakeAnalyzer("bandit", bandit_result)

    result = static_analysis_service.run_static_analysis(tmp_path, "proj-1", analyzers=[ruff, bandit])

    assert len(result["findings"]) == 2


def test_two_findings_sharing_file_line_category_and_title_do_merge(tmp_path):
    """The positive path: connects static-analysis output to
    finding_dedup.py for real - two findings (here, both ruff-shaped,
    which IS realistic: the same rule matching the same line twice would
    only happen from two independent scans, but this proves the wiring
    works whenever the deterministic key genuinely lines up, exactly as
    it does today for two CodeFindings within one code_review_scan
    batch)."""
    ruff_result = StaticAnalysisResult(
        tool="ruff", status=ANALYZER_STATUS_COMPLETED,
        findings=[
            StaticAnalysisFinding(tool="ruff", file="a.py", line=20, rule="F821", message="Undefined name `x`"),
        ],
    )
    duplicate_result = StaticAnalysisResult(
        tool="ruff", status=ANALYZER_STATUS_COMPLETED,
        findings=[
            StaticAnalysisFinding(tool="ruff", file="a.py", line=20, rule="F821", message="Undefined name `x`"),
        ],
    )
    first = _FakeAnalyzer("ruff", ruff_result)
    second = _FakeAnalyzer("ruff", duplicate_result)

    result = static_analysis_service.run_static_analysis(tmp_path, "proj-1", analyzers=[first, second])

    assert len(result["findings"]) == 1
    assert result["findings"][0]["metadata"]["merged_from"]


def test_findings_at_different_locations_are_not_merged(tmp_path):
    ruff_result = StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_COMPLETED, findings=[_finding("ruff", "a.py", 1)])
    bandit_result = StaticAnalysisResult(tool="bandit", status=ANALYZER_STATUS_COMPLETED, findings=[_finding("bandit", "b.py", 99, rule="B105")])
    ruff = _FakeAnalyzer("ruff", ruff_result)
    bandit = _FakeAnalyzer("bandit", bandit_result)

    result = static_analysis_service.run_static_analysis(tmp_path, "proj-1", analyzers=[ruff, bandit])

    assert len(result["findings"]) == 2


def test_response_is_json_serializable_and_includes_project_id(tmp_path):
    import json

    ruff = _FakeAnalyzer("ruff", StaticAnalysisResult(tool="ruff", status=ANALYZER_STATUS_UNAVAILABLE))

    result = static_analysis_service.run_static_analysis(tmp_path, "proj-1", analyzers=[ruff])

    assert result["project_id"] == "proj-1"
    json.dumps(result)  # must not raise
