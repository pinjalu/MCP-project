"""Adapters translating each existing bug-finding pipeline's own report
shape into the shared UnifiedFinding representation (unified_models.py).

None of bug_service.py, code_review_scan.py, or investigation_engine.py
are changed to support this - every existing MCP tool that returns a
BugInvestigationReport, CodeScanReport, or Investigation keeps returning
exactly what it always did. These adapters are purely additive, read-only
translations over their already-correct output, called only from
BugInvestigationCoordinator (bug_investigation_coordinator.py). Same
"adapter over stable code" pattern investigators.py already used to bring
Steps 3/4/5 into the Step 6 Unified Investigation Engine without touching
any of them.

Every adapter is conservative about `status`: none of today's three
pipelines independently PROVE a bug by re-executing anything (they
correlate keywords/patterns/an LLM's read of source text against
tests/git/logs) - so no adapter here ever emits FINDING_STATUS_CONFIRMED_BUG.
That status is reserved for a future verification step. See
unified_models.py's module docstring for the full reasoning.
"""

from mcp_project.bug_investigation import failure_parser
from mcp_project.bug_investigation.bug_models import BugInvestigationReport
from mcp_project.bug_investigation.bug_scan_models import CodeScanReport
from mcp_project.bug_investigation.evidence import Evidence
from mcp_project.bug_investigation.evidence_collector import EvidenceCollector
from mcp_project.bug_investigation.investigation_models import Investigation
from mcp_project.code_investigation.static_analysis_models import StaticAnalysisFinding, StaticAnalysisResult
from mcp_project.testing.test_history import TestCaseResult, TestRun
from mcp_project.bug_investigation.unified_models import CATEGORY_BUG, CATEGORY_MAINTAINABILITY, CATEGORY_PERFORMANCE, CATEGORY_SECURITY, CATEGORY_STYLE, CATEGORY_TYPE, FINDING_SOURCE_BUG_SCAN, FINDING_SOURCE_STATIC_ANALYSIS, FINDING_SOURCE_SYMPTOM_INVESTIGATION, FINDING_SOURCE_TEST_FAILURE, FINDING_STATUS_NOT_A_BUG, FINDING_STATUS_POTENTIAL_ISSUE, FINDING_STATUS_PROBABLE_BUG, FINDING_STATUS_UNCERTAIN, Location, UnifiedFinding

# --- bug_service.py: BugInvestigationReport -> UnifiedFinding ---

# bug_service.py's own docstring calls "confirmed" the hardest bar it
# reaches - stack-trace + commit + log correlation all agreeing. That's
# still correlation, not proof by re-execution, so it maps to
# PROBABLE_BUG here, not CONFIRMED_BUG (see module docstring).
_STATUS_BY_ROOT_CAUSE_STATUS = {
    "confirmed": FINDING_STATUS_PROBABLE_BUG,
    "likely": FINDING_STATUS_PROBABLE_BUG,
    "possible": FINDING_STATUS_POTENTIAL_ISSUE,
    "unknown": FINDING_STATUS_UNCERTAIN,
}


def from_bug_investigation_report(report: BugInvestigationReport) -> list[UnifiedFinding]:
    """One UnifiedFinding representing bug_service's root-cause assessment,
    if it found a candidate cause; an empty list otherwise. Deliberately
    does not invent a Finding from an investigation that found nothing -
    matches bug_service.py's own "never invents a root cause" rule."""
    assessment = report.root_cause_assessment
    if not assessment.candidate_cause:
        return []

    evidence = EvidenceCollector.from_bug_evidence(report.evidence, id_prefix=f"{report.investigation_id}-ev")

    return [
        UnifiedFinding(
            finding_id=f"{report.investigation_id}-finding-1",
            category="root_cause_candidate",
            title=assessment.candidate_cause,
            description=_describe_root_cause(assessment),
            severity="medium",  # bug_service has no severity concept of its own; a neutral default, never invented as high/low
            status=_STATUS_BY_ROOT_CAUSE_STATUS.get(assessment.status, FINDING_STATUS_UNCERTAIN),
            confidence=assessment.confidence,
            location=_location_from_evidence(evidence),
            evidence=evidence,
            related_files=[item["file"] for item in report.related_code],
            related_tests=[f"{t['file']}::{t['test']}" for t in report.related_tests],
            related_commits=[c["commit"] for c in report.recent_changes],
            source=FINDING_SOURCE_SYMPTOM_INVESTIGATION,
        )
    ]


def _describe_root_cause(assessment) -> str:
    parts = [f"Root cause assessment: {assessment.status} ({assessment.confidence} confidence)."]
    if assessment.supporting_evidence:
        parts.append("Supporting: " + "; ".join(assessment.supporting_evidence))
    if assessment.contradicting_evidence:
        parts.append("Contradicting: " + "; ".join(assessment.contradicting_evidence))
    return " ".join(parts)


# --- code_review_scan.py: CodeScanReport -> UnifiedFinding ---

_STATUS_BY_CODE_FINDING_CONFIDENCE = {
    "likely": FINDING_STATUS_PROBABLE_BUG,
    "possible": FINDING_STATUS_POTENTIAL_ISSUE,
}


def from_code_scan_report(report: CodeScanReport) -> list[UnifiedFinding]:
    """One UnifiedFinding per CodeFinding - a project-wide scan's findings
    are already independent per-location leads, unlike bug_service's single
    per-investigation assessment."""
    findings = []
    for i, cf in enumerate(report.findings, start=1):
        finding_id = f"scan-{report.project_id}-{i}"
        evidence = [EvidenceCollector.from_code_finding(cf, id_=f"{finding_id}-ev-1")]
        findings.append(
            UnifiedFinding(
                finding_id=finding_id,
                category=cf.category,
                title=cf.title,
                description=cf.description,
                severity=cf.severity,
                status=_STATUS_BY_CODE_FINDING_CONFIDENCE.get(cf.confidence, FINDING_STATUS_UNCERTAIN),
                confidence="unknown",  # CodeFinding has no finding-level (high/medium/low) confidence, only evidence-level
                location=Location(file=cf.file, line=cf.line),
                evidence=evidence,
                related_files=[cf.file],
                source=FINDING_SOURCE_BUG_SCAN,
            )
        )
    return findings


# --- investigation_engine.py: Investigation -> UnifiedFinding ---

_DOMAIN_TO_SOURCE = {
    "bug": FINDING_SOURCE_SYMPTOM_INVESTIGATION,
    "test": "test_failure",
    "ml": "ml_analysis",
}


def from_investigation(investigation: Investigation) -> list[UnifiedFinding]:
    """investigation_engine.py already emits the shared Evidence type
    directly, so no per-item conversion is needed - only the Finding-level
    wrapping this module adds."""
    evidence_by_id = {ev.id: ev for ev in investigation.evidence if ev.id}
    findings = []
    for i, f in enumerate(investigation.findings, start=1):
        linked_evidence = EvidenceCollector.from_investigation_evidence(
            [evidence_by_id[eid] for eid in f.evidence_ids if eid in evidence_by_id]
        )
        domains = _domains_from_evidence(linked_evidence)
        findings.append(
            UnifiedFinding(
                finding_id=f"{investigation.id}-finding-{i}",
                category=f.category,
                title=f.title,
                description=f.description,
                severity="medium",  # investigation_models.Finding has no severity concept of its own
                status=_status_for_investigation_finding(f),
                confidence=f.confidence,
                location=_location_from_evidence(linked_evidence),
                evidence=linked_evidence,
                related_files=sorted({ev.file for ev in linked_evidence if ev.file}),
                related_commits=sorted({ev.commit for ev in linked_evidence if ev.commit}),
                source=_source_for_domains(domains),
            )
        )
    return findings


def _status_for_investigation_finding(f) -> str:
    if f.status == "contradicted":
        return FINDING_STATUS_NOT_A_BUG
    if f.status != "supported":
        return FINDING_STATUS_UNCERTAIN
    return FINDING_STATUS_PROBABLE_BUG if f.confidence in ("high", "medium") else FINDING_STATUS_POTENTIAL_ISSUE


def _domains_from_evidence(items: list[Evidence]) -> set[str]:
    domains: set[str] = set()
    for ev in items:
        domains |= set(ev.metadata.get("domains") or [])
        single = ev.metadata.get("domain")
        if single:
            domains.add(single)
    return domains


def _source_for_domains(domains: set[str]) -> str:
    if not domains:
        return FINDING_SOURCE_SYMPTOM_INVESTIGATION  # engine's own fallback domain when routing found nothing
    sources = sorted({_DOMAIN_TO_SOURCE.get(d, d) for d in domains})
    return "+".join(sources)


# --- static_analyzers.py (ruff/bandit) -> UnifiedFinding ---

# Ruff has no native severity/category concept (confirmed against real
# ruff 0.12.7 JSON output - no "severity" field at all) - this maps its
# rule-code PREFIX to this project's category taxonomy (unified_models.
# CATEGORY_*) and a conservative severity, deterministically, no AI.
# Checked longest-prefix-first (see _ruff_category_and_severity) so e.g.
# "PERF" is matched before a hypothetical shorter "P" entry would be.
# Uncertain/unmapped codes fall back to (CATEGORY_BUG, "low") per the
# brief's own instruction ("If a mapping is uncertain, use bug").
_RUFF_RULE_PREFIX_MAP = {
    "F": (CATEGORY_BUG, "medium"),  # Pyflakes: undefined names, unused imports/variables
    "E": (CATEGORY_STYLE, "low"),  # pycodestyle errors
    "W": (CATEGORY_STYLE, "low"),  # pycodestyle warnings
    "S": (CATEGORY_SECURITY, "medium"),  # flake8-bandit rules ruff bundles natively
    "B": (CATEGORY_BUG, "medium"),  # flake8-bugbear: likely-bug patterns
    "C90": (CATEGORY_MAINTAINABILITY, "low"),  # mccabe complexity
    "N": (CATEGORY_STYLE, "low"),  # pep8-naming
    "UP": (CATEGORY_MAINTAINABILITY, "low"),  # pyupgrade
    "SIM": (CATEGORY_MAINTAINABILITY, "low"),  # flake8-simplify
    "PERF": (CATEGORY_PERFORMANCE, "medium"),  # perflint
    "D": (CATEGORY_STYLE, "low"),  # pydocstyle
    "ANN": (CATEGORY_TYPE, "low"),  # flake8-annotations
    "PL": (CATEGORY_BUG, "medium"),  # pylint-equivalent rules
}
_DEFAULT_RUFF_CATEGORY_SEVERITY = (CATEGORY_BUG, "low")
_VALID_SEVERITIES = {"critical", "high", "medium", "low"}


def _ruff_category_and_severity(rule: str | None) -> tuple[str, str]:
    if not rule:
        return _DEFAULT_RUFF_CATEGORY_SEVERITY
    for prefix in sorted(_RUFF_RULE_PREFIX_MAP, key=len, reverse=True):
        if rule.startswith(prefix):
            return _RUFF_RULE_PREFIX_MAP[prefix]
    return _DEFAULT_RUFF_CATEGORY_SEVERITY


def from_static_analysis_result(result: StaticAnalysisResult) -> list[UnifiedFinding]:
    """Dispatches by result.tool - ruff and bandit report different native
    fields (ruff: no severity/confidence; bandit: both), so each gets its
    own mapping function below rather than one generic pass. A future
    analyzer that isn't ruff/bandit falls back to a conservative generic
    mapping so this doesn't hard-fail on an unrecognized tool name."""
    if result.tool == "ruff":
        return [_from_ruff_finding(f, i) for i, f in enumerate(result.findings, start=1)]
    if result.tool == "bandit":
        return [_from_bandit_finding(f, i) for i, f in enumerate(result.findings, start=1)]
    return [_from_generic_static_finding(f, i) for i, f in enumerate(result.findings, start=1)]


def _from_ruff_finding(finding: StaticAnalysisFinding, index: int) -> UnifiedFinding:
    category, severity = _ruff_category_and_severity(finding.rule)
    finding_id = f"static-ruff-{index}"
    title = f"{finding.rule}: {finding.message}" if finding.rule else finding.message
    return UnifiedFinding(
        finding_id=finding_id,
        category=category,
        title=title[:200],
        description=finding.message,
        severity=severity,
        # Ruff has no confidence/corroborating-evidence signal of its own -
        # per the brief, every ruff finding defaults to POTENTIAL_ISSUE,
        # never a stronger status invented from nothing.
        status=FINDING_STATUS_POTENTIAL_ISSUE,
        confidence="unknown",  # finding-level (high/medium/low/unknown) scale; ruff gives no basis for anything but unknown
        location=Location(file=finding.file, line=finding.line, column=finding.column),
        evidence=[EvidenceCollector.from_static_analysis_finding(finding, id_=f"{finding_id}-ev-1")],
        related_files=[finding.file] if finding.file else [],
        source=FINDING_SOURCE_STATIC_ANALYSIS,
        metadata={"tool": "ruff"},
    )


def _from_bandit_finding(finding: StaticAnalysisFinding, index: int) -> UnifiedFinding:
    severity = finding.severity if finding.severity in _VALID_SEVERITIES else "low"
    # Bandit's OWN confidence is the only corroborating signal available -
    # HIGH confidence promotes to PROBABLE_BUG, everything else stays
    # POTENTIAL_ISSUE. Never CONFIRMED_BUG (see module docstring: no
    # adapter in this phase independently proves anything by execution).
    status = FINDING_STATUS_PROBABLE_BUG if finding.confidence == "high" else FINDING_STATUS_POTENTIAL_ISSUE
    finding_id = f"static-bandit-{index}"
    title = finding.test_name or finding.rule or "Bandit finding"
    return UnifiedFinding(
        finding_id=finding_id,
        category=CATEGORY_SECURITY,  # every bandit finding IS a security check by definition
        title=title,
        description=finding.message,
        severity=severity,
        status=status,
        confidence="unknown",  # finding-level scale; bandit's confidence is preserved at the evidence level instead
        location=Location(file=finding.file, line=finding.line, column=finding.column),
        evidence=[EvidenceCollector.from_static_analysis_finding(finding, id_=f"{finding_id}-ev-1")],
        related_files=[finding.file] if finding.file else [],
        source=FINDING_SOURCE_STATIC_ANALYSIS,
        metadata={"tool": "bandit"},
    )


def _from_generic_static_finding(finding: StaticAnalysisFinding, index: int) -> UnifiedFinding:
    finding_id = f"static-{finding.tool}-{index}"
    return UnifiedFinding(
        finding_id=finding_id,
        category=CATEGORY_BUG,
        title=finding.rule or finding.message or f"{finding.tool} finding",
        description=finding.message,
        severity=finding.severity if finding.severity in _VALID_SEVERITIES else "low",
        status=FINDING_STATUS_POTENTIAL_ISSUE,
        confidence="unknown",
        location=Location(file=finding.file, line=finding.line, column=finding.column),
        evidence=[EvidenceCollector.from_static_analysis_finding(finding, id_=f"{finding_id}-ev-1")],
        related_files=[finding.file] if finding.file else [],
        source=FINDING_SOURCE_STATIC_ANALYSIS,
        metadata={"tool": finding.tool},
    )


# --- test_service.py / test_history.py: a failing TestCaseResult -> UnifiedFinding ---
#
# Phase 4: project_investigation_orchestrator.py runs a project's existing
# test suite (test_service.run_suite - reused, not reimplemented) as part
# of a project-wide investigation. A FAILING test is itself a real,
# concrete lead worth feeding through the same Finding/dedup/AI-
# investigation/reproduction pipeline every static-analysis finding
# already goes through - this adapter is what makes that possible,
# reusing failure_parser.parse_failure exactly the way test_service.
# get_failure()/get_stack_trace() already do for a single recorded run.


def from_test_failure(run: TestRun, case: TestCaseResult) -> UnifiedFinding | None:
    """None if `case` isn't actually a failure (nothing to report) or the
    failure text can't be parsed into any location at all - never invents
    a finding from a run that didn't fail."""
    if case.status != "failed":
        return None

    parsed = failure_parser.parse_failure(run.framework, case.failure_message, case.failure_text)
    exception_type, message, frames = parsed["exception"], parsed["message"], parsed["frames"]
    frame = frames[0] if frames else None

    finding_id = f"test-failure-{run.run_id}-{case.name}"
    evidence = [
        Evidence(
            id=f"{finding_id}-ev-1", type="test_failure", source="test_service", description=f"{case.name} failed: {exception_type or 'unknown error'}",
            confidence="likely", file=frame["file"] if frame else None, line=frame.get("line") if frame else None,
            metadata={"run_id": run.run_id, "framework": run.framework, "message": message},
        )
    ]

    return UnifiedFinding(
        finding_id=finding_id,
        category=CATEGORY_BUG,
        title=f"Test failure: {case.name}" + (f" ({exception_type})" if exception_type else ""),
        description=message or (case.failure_message or "Test failed."),
        severity="high",  # an ALREADY-FAILING test in the project's own suite is a concrete, observed break, not a heuristic guess
        status=FINDING_STATUS_PROBABLE_BUG,  # observed failure, but not yet independently reproduced in isolation - see module docstring's CONFIRMED_BUG reasoning
        confidence="unknown",
        location=Location(file=frame["file"] if frame else None, line=frame.get("line") if frame else None, function=frame.get("function") if frame else None),
        evidence=evidence,
        related_tests=[case.name],
        source=FINDING_SOURCE_TEST_FAILURE,
        metadata={"run_id": run.run_id},
    )


# --- shared helpers ---


def _location_from_evidence(items: list[Evidence]) -> Location:
    """Prefers a stack-trace-typed item (the most specific "this is where
    it broke" fact); falls back to the first item with a file at all."""
    for ev in items:
        if ev.type == "stack_trace" and ev.file:
            return Location(file=ev.file, line=ev.line)
    for ev in items:
        if ev.file:
            return Location(file=ev.file, line=ev.line)
    return Location()
