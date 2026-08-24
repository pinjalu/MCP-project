from mcp_project.evidence import Evidence
from mcp_project.finding_dedup import deduplicate_findings
from mcp_project.unified_models import (
    FINDING_STATUS_NOT_A_BUG,
    FINDING_STATUS_POTENTIAL_ISSUE,
    FINDING_STATUS_PROBABLE_BUG,
    Location,
    UnifiedFinding,
)


def _finding(finding_id, file, line, category="reliability", title="Swallowed exception", status=FINDING_STATUS_POTENTIAL_ISSUE, source="bug_scan", severity="low", evidence_id=None):
    evidence = [Evidence(id=evidence_id, type="static_pattern", source=source, description="d")] if evidence_id else []
    return UnifiedFinding(
        finding_id=finding_id, category=category, title=title, description="d", severity=severity,
        status=status, location=Location(file=file, line=line), evidence=evidence, source=source,
    )


def test_distinct_locations_are_not_merged():
    findings = [_finding("f1", "a.py", 10), _finding("f2", "b.py", 20)]

    result = deduplicate_findings(findings)

    assert len(result) == 2


def test_same_file_line_category_and_title_merges_into_one():
    findings = [
        _finding("f1", "a.py", 42, evidence_id="ev-1", source="bug_scan"),
        _finding("f2", "a.py", 42, evidence_id="ev-2", source="bug_scan"),
    ]

    result = deduplicate_findings(findings)

    assert len(result) == 1
    assert result[0].metadata["merged_from"] == ["f1", "f2"]
    assert {e.id for e in result[0].evidence} == {"ev-1", "ev-2"}


def test_merge_combines_sources_from_different_pipelines():
    findings = [
        _finding("f1", "a.py", 42, source="bug_scan"),
        _finding("f2", "a.py", 42, source="symptom_investigation"),
    ]

    result = deduplicate_findings(findings)

    assert result[0].source == "bug_scan+symptom_investigation"


def test_different_title_at_same_location_is_not_merged():
    """Deliberately strict: the brief's own example (differently-worded
    findings about the same underlying defect) is NOT expected to merge
    without matching titles - that needs semantic judgment, an explicit
    non-goal for this phase."""
    findings = [
        _finding("f1", "auth.py", 10, title="Possible swallowed exception"),
        _finding("f2", "auth.py", 10, title="Authentication failure"),
    ]

    result = deduplicate_findings(findings)

    assert len(result) == 2


def test_title_normalization_ignores_case_and_punctuation():
    findings = [
        _finding("f1", "a.py", 1, title="Possible SQL Injection!"),
        _finding("f2", "a.py", 1, title="possible sql injection"),
    ]

    result = deduplicate_findings(findings)

    assert len(result) == 1


def test_merge_keeps_the_most_bug_like_status_not_the_weakest():
    findings = [
        _finding("f1", "a.py", 1, status=FINDING_STATUS_POTENTIAL_ISSUE),
        _finding("f2", "a.py", 1, status=FINDING_STATUS_PROBABLE_BUG),
    ]

    result = deduplicate_findings(findings)

    assert result[0].status == FINDING_STATUS_PROBABLE_BUG


def test_merge_never_lets_not_a_bug_suppress_a_stronger_signal():
    findings = [
        _finding("f1", "a.py", 1, status=FINDING_STATUS_NOT_A_BUG),
        _finding("f2", "a.py", 1, status=FINDING_STATUS_PROBABLE_BUG),
    ]

    result = deduplicate_findings(findings)

    assert result[0].status == FINDING_STATUS_PROBABLE_BUG


def test_merge_takes_the_more_severe_severity():
    findings = [
        _finding("f1", "a.py", 1, severity="low"),
        _finding("f2", "a.py", 1, severity="critical"),
    ]

    result = deduplicate_findings(findings)

    assert result[0].severity == "critical"


def test_single_finding_group_still_gets_reassigned_a_unified_id():
    findings = [_finding("f1", "a.py", 1)]

    result = deduplicate_findings(findings)

    assert result[0].finding_id == "unified-finding-1"
    assert "merged_from" not in result[0].metadata


def test_findings_with_no_location_are_still_deduped_on_category_and_title():
    findings = [
        UnifiedFinding(finding_id="f1", category="root_cause_candidate", title="Recent change in x.py", description="d"),
        UnifiedFinding(finding_id="f2", category="root_cause_candidate", title="Recent change in x.py", description="d"),
    ]

    result = deduplicate_findings(findings)

    assert len(result) == 1


def test_empty_input_returns_empty_list():
    assert deduplicate_findings([]) == []
