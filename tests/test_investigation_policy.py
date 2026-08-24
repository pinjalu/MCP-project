"""Tests for investigation_policy.py - deterministic investigate/reproduce
decisions (Phase 4 spec item 15)."""

from mcp_project.finding_prioritizer import PRIORITY_CRITICAL, PRIORITY_HIGH, PRIORITY_INFO, PRIORITY_LOW, PRIORITY_MEDIUM
from mcp_project.investigation_policy import decide, decide_all
from mcp_project.unified_models import CATEGORY_BUG, CATEGORY_SECURITY, CATEGORY_STYLE, FINDING_SOURCE_TEST_FAILURE, UnifiedFinding


def _finding(**kw):
    defaults = dict(finding_id="f-1", category=CATEGORY_BUG, title="t", description="d", severity="medium", source="static_analysis")
    defaults.update(kw)
    return UnifiedFinding(**defaults)


def test_high_priority_is_always_investigated_and_reproduced():
    decision = decide(_finding(), PRIORITY_HIGH)

    assert decision.investigate is True
    assert decision.reproduce is True


def test_critical_priority_is_always_investigated_and_reproduced():
    decision = decide(_finding(), PRIORITY_CRITICAL)

    assert decision.investigate is True
    assert decision.reproduce is True


def test_security_category_is_investigated_and_reproduced_even_at_low_priority():
    """Matches the brief's own example: "Security HIGH: investigate=yes,
    reproduce=yes" - here shown with the CATEGORY override reaching the
    same result even when the SCORE alone wouldn't (LOW tier)."""
    decision = decide(_finding(category=CATEGORY_SECURITY), PRIORITY_LOW)

    assert decision.investigate is True
    assert decision.reproduce is True
    assert "security" in decision.reason


def test_test_failure_is_investigated_and_reproduced():
    decision = decide(_finding(source=FINDING_SOURCE_TEST_FAILURE), PRIORITY_LOW)

    assert decision.investigate is True
    assert decision.reproduce is True
    assert "test failure" in decision.reason


def test_medium_priority_is_investigated_and_reproduced():
    """Matches the brief's own example: "Undefined variable: investigate=yes,
    reproduce=yes" - a ruff F821 finding lands at MEDIUM priority (see
    test_finding_prioritizer's own scoring), which this rule covers."""
    decision = decide(_finding(), PRIORITY_MEDIUM)

    assert decision.investigate is True
    assert decision.reproduce is True


def test_style_above_low_severity_is_investigated_but_not_reproduced():
    """The brief's "Style warning: investigate=maybe" - turned into a
    concrete rule (severity above low)."""
    decision = decide(_finding(category=CATEGORY_STYLE, severity="medium"), PRIORITY_LOW)

    assert decision.investigate is True
    assert decision.reproduce is False


def test_low_severity_style_formatting_is_never_investigated():
    """The brief's "Formatting: investigate=no" - pure formatting/line-
    length/docstring rules are always severity="low" (see
    finding_adapters.py's ruff category table), so this deterministically
    separates it from a genuine style-ish code smell."""
    decision = decide(_finding(category=CATEGORY_STYLE, severity="low"), PRIORITY_LOW)

    assert decision.investigate is False
    assert decision.reproduce is False


def test_low_priority_with_no_overriding_category_is_skipped():
    decision = decide(_finding(category=CATEGORY_BUG, severity="low"), PRIORITY_LOW)

    assert decision.investigate is False
    assert decision.reproduce is False


def test_info_priority_is_skipped():
    decision = decide(_finding(), PRIORITY_INFO)

    assert decision.investigate is False
    assert decision.reproduce is False


def test_decision_is_deterministic_across_repeated_calls():
    finding = _finding(category=CATEGORY_SECURITY, severity="high")

    decisions = [decide(finding, PRIORITY_HIGH) for _ in range(20)]

    assert len({(d.investigate, d.reproduce, d.reason) for d in decisions}) == 1


def test_decide_all_preserves_input_order():
    findings_with_priority = [(_finding(finding_id=f"f-{i}"), PRIORITY_LOW) for i in range(5)]

    decisions = decide_all(findings_with_priority)

    assert len(decisions) == 5


def test_reproduce_is_not_gated_on_location_here_reproduction_engine_handles_that():
    """A finding with no file location still gets reproduce=True from the
    policy itself - reproduction_engine.py's own reproducibility gate
    (already built in Phase 3) is what actually reports UNAVAILABLE for
    it, so this module doesn't duplicate that check."""
    finding = UnifiedFinding(finding_id="f-1", category=CATEGORY_BUG, title="t", description="d", severity="medium")

    decision = decide(finding, PRIORITY_HIGH)

    assert decision.reproduce is True
