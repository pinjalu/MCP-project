from mcp_project.evidence import Evidence
from mcp_project.unified_models import (
    FINDING_SOURCES,
    FINDING_STATUS_POTENTIAL_ISSUE,
    FINDING_STATUSES,
    VERIFICATION_STATUS_NOT_VERIFIED,
    VERIFICATION_STATUSES,
    Hypothesis,
    Location,
    UnifiedBugReport,
    UnifiedFinding,
    Verification,
)


def test_unified_finding_defaults_are_conservative():
    """A bare-minimum UnifiedFinding must never claim more than it knows:
    UNCERTAIN status, unknown confidence, not verified."""
    finding = UnifiedFinding(finding_id="f-1", category="bug", title="t", description="d")

    assert finding.status == "UNCERTAIN"
    assert finding.confidence == "unknown"
    assert finding.verification_status == VERIFICATION_STATUS_NOT_VERIFIED
    assert finding.location == Location()
    assert finding.evidence == []


def test_unified_finding_can_carry_embedded_evidence():
    ev = Evidence(id="ev-1", type="stack_trace", source="test_run", description="boom", file="a.py", line=10)
    finding = UnifiedFinding(
        finding_id="f-1", category="bug", title="t", description="d",
        location=Location(file="a.py", line=10), evidence=[ev], source="bug_scan",
    )

    assert finding.evidence[0].id == "ev-1"
    assert finding.location.file == "a.py"


def test_finding_status_vocabulary_matches_the_brief():
    assert FINDING_STATUSES == ("POTENTIAL_ISSUE", "PROBABLE_BUG", "CONFIRMED_BUG", "NOT_A_BUG", "UNCERTAIN")


def test_verification_status_vocabulary_matches_the_brief():
    """Phase 0's original six, plus VERIFIED_BUG/INCONCLUSIVE - added in
    Phase 3 (reproduction_engine.py) per that phase's own instruction to
    "extend [Verification] minimally" rather than replace it. Purely
    additive: none of the original six changed meaning or were removed."""
    assert VERIFICATION_STATUSES == (
        "NOT_VERIFIED", "REPRODUCED", "NOT_REPRODUCED", "VERIFIED_FIXED", "VERIFICATION_FAILED", "NOT_APPLICABLE",
        "VERIFIED_BUG", "INCONCLUSIVE",
    )


def test_finding_sources_include_the_six_requested_plus_symptom_investigation():
    requested = {"bug_scan", "static_analysis", "test_failure", "git_analysis", "manual", "ml_analysis"}
    assert requested.issubset(set(FINDING_SOURCES))
    assert "symptom_investigation" in FINDING_SOURCES


def test_finding_status_and_verification_status_are_independent_fields():
    """A finding can be a PROBABLE_BUG while still NOT_VERIFIED - these two
    concepts must never be conflated into one field."""
    finding = UnifiedFinding(
        finding_id="f-1", category="bug", title="t", description="d",
        status=FINDING_STATUS_POTENTIAL_ISSUE, verification_status=VERIFICATION_STATUS_NOT_VERIFIED,
    )

    assert finding.status == "POTENTIAL_ISSUE"
    assert finding.verification_status == "NOT_VERIFIED"


def test_hypothesis_and_verification_shapes_exist_but_are_not_wired_to_anything():
    hypothesis = Hypothesis(hypothesis_id="h-1", statement="maybe X causes Y")
    verification = Verification(verification_id="v-1", finding_id="f-1")

    assert hypothesis.confidence == "unknown"
    assert verification.status == VERIFICATION_STATUS_NOT_VERIFIED
    assert verification.method is None


def test_unified_bug_report_composes_findings_hypotheses_verifications():
    report = UnifiedBugReport(
        report_id="r-1",
        project_id="proj-1",
        findings=[UnifiedFinding(finding_id="f-1", category="bug", title="t", description="d")],
        hypotheses=[Hypothesis(hypothesis_id="h-1", statement="s")],
        verifications=[Verification(verification_id="v-1", finding_id="f-1")],
    )

    assert len(report.findings) == 1
    assert len(report.hypotheses) == 1
    assert len(report.verifications) == 1
