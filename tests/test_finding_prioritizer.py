"""Tests for finding_prioritizer.py - deterministic scoring (Phase 4 spec
items 13/14)."""

from mcp_project.finding_prioritizer import (
    PRIORITY_CRITICAL,
    PRIORITY_HIGH,
    PRIORITY_INFO,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    prioritize,
    prioritize_all,
)
from mcp_project.unified_models import CATEGORY_BUG, CATEGORY_SECURITY, CATEGORY_STYLE, FINDING_SOURCE_TEST_FAILURE, Location, UnifiedFinding


def _finding(**kw):
    defaults = dict(finding_id="f-1", category=CATEGORY_BUG, title="t", description="d", severity="low", status="UNCERTAIN", confidence="unknown", source="static_analysis")
    defaults.update(kw)
    return UnifiedFinding(**defaults)


def test_severity_contributes_points():
    low = prioritize(_finding(severity="low"))
    critical = prioritize(_finding(severity="critical"))

    assert critical.score > low.score
    assert any("severity=critical" in r for r in critical.reasons)


def test_status_contributes_points_confirmed_higher_than_potential_issue():
    potential = prioritize(_finding(status="POTENTIAL_ISSUE"))
    probable = prioritize(_finding(status="PROBABLE_BUG"))

    assert probable.score > potential.score


def test_not_a_bug_status_is_penalized():
    uncertain = prioritize(_finding(status="UNCERTAIN"))
    not_a_bug = prioritize(_finding(status="NOT_A_BUG"))

    assert not_a_bug.score < uncertain.score


def test_confidence_contributes_points():
    low_conf = prioritize(_finding(confidence="low"))
    high_conf = prioritize(_finding(confidence="high"))

    assert high_conf.score > low_conf.score


def test_security_category_adds_a_bonus():
    plain = prioritize(_finding(category=CATEGORY_BUG))
    security = prioritize(_finding(category=CATEGORY_SECURITY))

    assert security.score > plain.score
    assert any("security" in r for r in security.reasons)


def test_test_failure_source_adds_a_bonus():
    plain = prioritize(_finding(source="static_analysis"))
    test_failure = prioritize(_finding(source=FINDING_SOURCE_TEST_FAILURE))

    assert test_failure.score > plain.score


def test_recent_git_change_adds_a_bonus():
    no_history = prioritize(_finding(related_commits=[]))
    recent_change = prioritize(_finding(related_commits=["abc123"]))

    assert recent_change.score > no_history.score


def test_application_source_file_scores_higher_than_test_file():
    app_code = prioritize(_finding(location=Location(file="app.py")))
    test_code = prioritize(_finding(location=Location(file="test_app.py")))

    assert app_code.score > test_code.score


def test_duplicate_count_adds_a_capped_bonus():
    single_source = prioritize(_finding(metadata={}))
    two_sources = prioritize(_finding(metadata={"merged_from": ["a", "b"]}))
    many_sources = prioritize(_finding(metadata={"merged_from": ["a", "b", "c", "d", "e", "f", "g"]}))

    assert two_sources.score > single_source.score
    assert many_sources.score > two_sources.score
    assert many_sources.score - two_sources.score < 100  # capped, not unbounded


def test_priority_tiers_are_ordered_by_score():
    critical = _finding(severity="critical", status="CONFIRMED_BUG", confidence="high", category=CATEGORY_SECURITY)
    # severity="info" deliberately isn't in the severity point table (only
    # critical/high/medium/low are) - contributes 0, same as every other
    # factor here, landing at score=0 (below even the LOW threshold).
    info = _finding(severity="info", status="UNCERTAIN", confidence="unknown", category=CATEGORY_STYLE, location=Location(file="test_x.py"))

    critical_priority = prioritize(critical)
    info_priority = prioritize(info)

    assert critical_priority.priority == PRIORITY_CRITICAL
    assert info_priority.priority == PRIORITY_INFO
    assert critical_priority.score > info_priority.score


def test_prioritization_is_deterministic_across_repeated_calls():
    """Same finding in -> same FindingPriority out, every time - no
    randomness, no wall-clock dependence, no LLM call anywhere."""
    finding = _finding(severity="high", status="PROBABLE_BUG", confidence="medium", category=CATEGORY_SECURITY, related_commits=["abc"])

    results = [prioritize(finding) for _ in range(20)]

    assert len({r.score for r in results}) == 1
    assert len({r.priority for r in results}) == 1
    assert len({tuple(r.reasons) for r in results}) == 1


def test_prioritize_all_preserves_input_order():
    findings = [_finding(finding_id=f"f-{i}", severity="low") for i in range(5)]

    priorities = prioritize_all(findings)

    assert [p.finding_id for p in priorities] == [f.finding_id for f in findings]


def test_every_finding_priority_has_at_least_one_reason_when_score_is_nonzero():
    finding = _finding(severity="high")

    priority = prioritize(finding)

    assert priority.score > 0
    assert priority.reasons
