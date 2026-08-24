from mcp_project import finding_adapters
from mcp_project.bug_models import BugEvidence, BugInvestigationReport, RootCauseAssessment
from mcp_project.bug_scan_models import CodeFinding, CodeScanReport
from mcp_project.evidence import Evidence
from mcp_project.investigation_models import Conclusion, Finding, Investigation
from mcp_project.unified_models import (
    FINDING_STATUS_NOT_A_BUG,
    FINDING_STATUS_POTENTIAL_ISSUE,
    FINDING_STATUS_PROBABLE_BUG,
    FINDING_STATUS_UNCERTAIN,
)

# --- bug_service.py adapter ---


def _bug_report(status="likely", confidence="high", candidate="Recent change in checkout.py"):
    return BugInvestigationReport(
        investigation_id="bug-investigation-1",
        project_id="proj-1",
        bug_description="checkout is broken",
        status="completed",
        context={"identified_keywords": ["checkout"]},
        affected_components=["checkout"],
        related_code=[{"file": "checkout.py", "reason": "filename contains 'checkout'", "relevance": "high"}],
        related_tests=[{"file": "test_checkout.py", "test": "test_total", "reason": "x"}],
        errors=[],
        recent_changes=[{"commit": "abc123", "author": "a", "message": "fix", "date": "2026-08-17T10:00:00", "files": ["checkout.py"]}],
        timeline=[],
        evidence=[
            BugEvidence(type="stack_trace", source="test_run", description="Failure traced to checkout.py:12", confidence="likely", file="checkout.py", line=12),
        ],
        root_cause_assessment=RootCauseAssessment(candidate_cause=candidate, supporting_evidence=["x"], confidence=confidence, status=status),
        limitations=["some limitation"],
    )


def test_bug_investigation_report_with_no_candidate_cause_produces_no_findings():
    report = _bug_report(candidate=None)
    report.root_cause_assessment.candidate_cause = None

    findings = finding_adapters.from_bug_investigation_report(report)

    assert findings == []


def test_bug_investigation_report_produces_one_finding_with_evidence_and_related_items():
    report = _bug_report()

    findings = finding_adapters.from_bug_investigation_report(report)

    assert len(findings) == 1
    f = findings[0]
    assert f.title == "Recent change in checkout.py"
    assert f.source == "symptom_investigation"
    assert f.location.file == "checkout.py"
    assert f.location.line == 12
    assert len(f.evidence) == 1
    assert "checkout.py" in f.related_files
    assert "test_checkout.py::test_total" in f.related_tests
    assert "abc123" in f.related_commits


def test_bug_investigation_report_status_mapping_never_reaches_confirmed_bug():
    for status in ("confirmed", "likely", "possible", "unknown"):
        report = _bug_report(status=status)
        findings = finding_adapters.from_bug_investigation_report(report)
        assert findings[0].status != "CONFIRMED_BUG"

    assert finding_adapters.from_bug_investigation_report(_bug_report(status="confirmed"))[0].status == FINDING_STATUS_PROBABLE_BUG
    assert finding_adapters.from_bug_investigation_report(_bug_report(status="possible"))[0].status == FINDING_STATUS_POTENTIAL_ISSUE
    assert finding_adapters.from_bug_investigation_report(_bug_report(status="unknown"))[0].status == FINDING_STATUS_UNCERTAIN


# --- code_review_scan.py adapter ---


def _scan_report():
    return CodeScanReport(
        project_id="proj-1",
        model_used="qwen2.5:3b",
        provider_used="ollama",
        files_scanned=2,
        files_skipped=[],
        findings=[
            CodeFinding(file="a.py", line=5, severity="high", category="security", title="Possible hardcoded secret", description="d", reproduction="r", confidence="possible", source="pattern:hardcoded_secret"),
            CodeFinding(file="b.py", line=1, severity="low", category="reliability", title="Silently swallowed exception", description="d", reproduction="r", confidence="likely", source="llm_review"),
        ],
        pattern_finding_count=1,
        llm_finding_count=1,
        verdict="COMPLETED",
        duration=1.0,
        limitations=[],
    )


def test_code_scan_report_produces_one_finding_per_code_finding():
    findings = finding_adapters.from_code_scan_report(_scan_report())

    assert len(findings) == 2
    assert {f.location.file for f in findings} == {"a.py", "b.py"}
    assert all(f.source == "bug_scan" for f in findings)


def test_code_scan_report_confidence_maps_to_status_conservatively():
    findings = finding_adapters.from_code_scan_report(_scan_report())
    by_file = {f.location.file: f for f in findings}

    assert by_file["a.py"].status == FINDING_STATUS_POTENTIAL_ISSUE  # confidence="possible"
    assert by_file["b.py"].status == FINDING_STATUS_PROBABLE_BUG  # confidence="likely"
    assert all(f.status != "CONFIRMED_BUG" for f in findings)


def test_code_scan_report_finding_embeds_evidence_with_reproduction_metadata():
    findings = finding_adapters.from_code_scan_report(_scan_report())

    ev = findings[0].evidence[0]
    assert ev.type == "static_pattern"
    assert ev.metadata["reproduction"] == "r"


# --- investigation_engine.py adapter ---


def _investigation():
    evidence = [
        Evidence(id="evidence-1", type="test_failure", source="test_run", description="test_checkout failed", confidence="likely", file="checkout.py", metadata={"domain": "test"}),
        Evidence(id="evidence-2", type="metric", source="mlflow", description="f1 regressed", confidence="likely", metadata={"domain": "ml"}),
    ]
    findings = [
        Finding(id="finding-1", title="Related test failure", description="d", evidence_ids=["evidence-1"], confidence="medium", status="supported", category="test_failure"),
        Finding(id="finding-2", title="Contradicted lead", description="d", evidence_ids=["evidence-2"], confidence="low", status="contradicted", category="unknown"),
    ]
    return Investigation(
        id="investigation-1", project_id="proj-1", question="why did checkout fail?", type="cross_domain",
        domains=["bug", "test"], status="completed", evidence=evidence, findings=findings,
        conclusion=Conclusion(summary="s", root_cause="checkout.py", confidence="medium", evidence_ids=["evidence-1"]),
    )


def test_investigation_produces_one_finding_per_investigation_finding():
    findings = finding_adapters.from_investigation(_investigation())

    assert len(findings) == 2
    assert findings[0].category == "test_failure"
    assert findings[0].source == "test_failure"
    assert findings[0].location.file == "checkout.py"


def test_investigation_contradicted_finding_maps_to_not_a_bug():
    findings = finding_adapters.from_investigation(_investigation())

    assert findings[1].status == FINDING_STATUS_NOT_A_BUG
    assert findings[1].source == "ml_analysis"


def test_investigation_finding_with_no_matching_evidence_id_gets_empty_location():
    investigation = _investigation()
    investigation.findings = [Finding(id="finding-1", title="t", description="d", evidence_ids=["does-not-exist"], confidence="low", status="unconfirmed", category="unknown")]

    findings = finding_adapters.from_investigation(investigation)

    assert findings[0].location.file is None
    assert findings[0].status == FINDING_STATUS_UNCERTAIN
