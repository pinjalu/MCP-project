from mcp_project.bug_investigation_coordinator import BugInvestigationCoordinator
from mcp_project.bug_models import BugEvidence, BugInvestigationReport, RootCauseAssessment
from mcp_project.bug_scan_models import CodeFinding, CodeScanReport


def _bug_report():
    return BugInvestigationReport(
        investigation_id="bug-investigation-1", project_id="proj-1", bug_description="checkout is broken",
        status="completed", context={}, related_code=[], related_tests=[], errors=[], recent_changes=[], timeline=[],
        evidence=[BugEvidence(type="stack_trace", source="test_run", description="d", file="checkout.py", line=12)],
        root_cause_assessment=RootCauseAssessment(candidate_cause="Recent change in checkout.py", confidence="high", status="likely"),
    )


def _scan_report():
    return CodeScanReport(
        project_id="proj-1",
        findings=[
            CodeFinding(file="checkout.py", line=12, severity="medium", category="bug", title="Recent change in checkout.py", description="d", reproduction="r", confidence="likely", source="llm_review"),
        ],
        pattern_finding_count=0, llm_finding_count=1, verdict="COMPLETED",
    )


def test_consolidate_with_no_reports_returns_empty_list():
    coordinator = BugInvestigationCoordinator()

    assert coordinator.consolidate() == []


def test_consolidate_with_only_bug_report():
    coordinator = BugInvestigationCoordinator()

    findings = coordinator.consolidate(bug_report=_bug_report())

    assert len(findings) == 1
    assert findings[0].source == "symptom_investigation"


def test_consolidate_with_only_scan_report():
    coordinator = BugInvestigationCoordinator()

    findings = coordinator.consolidate(scan_report=_scan_report())

    assert len(findings) == 1
    assert findings[0].source == "bug_scan"


def test_consolidate_keeps_cross_pipeline_findings_separate_when_categories_differ():
    """bug_service and code_review_scan both landed on checkout.py:12 with
    the SAME title ("Recent change in checkout.py"), but the two pipelines
    use structurally DIFFERENT category vocabularies - bug_service's
    adapter always emits "root_cause_candidate" (finding_adapters.py),
    while CodeFinding.category is constrained to "bug"/"security"/
    "reliability" (bug_scan_models.py). Because finding_dedup.py's
    deterministic key includes category, these do NOT merge even though a
    human would recognize them as the same lead - a known, documented
    Phase 0 limitation (see PHASE 0 RESULT), not a bug: the brief
    explicitly asked for strict matching with no LLM/semantic judgment in
    this phase."""
    coordinator = BugInvestigationCoordinator()

    findings = coordinator.consolidate(bug_report=_bug_report(), scan_report=_scan_report())

    assert len(findings) == 2
    assert {f.source for f in findings} == {"symptom_investigation", "bug_scan"}


def test_consolidate_merges_same_pipeline_overlap_within_one_scan_report():
    """Two CodeFindings sharing file/line/category/title (e.g. surfaced
    independently by the pattern pre-filter and a re-run of the LLM
    review) DO merge - same category vocabulary, so the deterministic key
    lines up."""
    scan_report = _scan_report()
    scan_report.findings.append(
        CodeFinding(file="checkout.py", line=12, severity="medium", category="bug", title="Recent change in checkout.py", description="d2", reproduction="r2", confidence="possible", source="pattern:x"),
    )
    coordinator = BugInvestigationCoordinator()

    findings = coordinator.consolidate(scan_report=scan_report)

    assert len(findings) == 1
    assert len(findings[0].evidence) == 2


def test_consolidate_does_not_mutate_the_input_reports():
    bug_report = _bug_report()
    original_evidence_count = len(bug_report.evidence)
    coordinator = BugInvestigationCoordinator()

    coordinator.consolidate(bug_report=bug_report)

    assert len(bug_report.evidence) == original_evidence_count
    assert bug_report.root_cause_assessment.candidate_cause == "Recent change in checkout.py"
