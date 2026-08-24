from mcp_project.bug_models import BugEvidence
from mcp_project.bug_scan_models import CodeFinding
from mcp_project.evidence import Evidence
from mcp_project.evidence_collector import EvidenceCollector


def test_from_bug_evidence_copies_every_field():
    items = [
        BugEvidence(type="stack_trace", source="test_run", description="boom", confidence="likely", file="a.py", line=10, commit="abc123", timestamp="2026-08-17T10:00:00"),
    ]

    result = EvidenceCollector.from_bug_evidence(items)

    assert len(result) == 1
    ev = result[0]
    assert ev.type == "stack_trace"
    assert ev.source == "test_run"
    assert ev.description == "boom"
    assert ev.confidence == "likely"
    assert ev.file == "a.py"
    assert ev.line == 10
    assert ev.commit == "abc123"
    assert ev.timestamp == "2026-08-17T10:00:00"


def test_from_bug_evidence_assigns_sequential_ids_with_prefix():
    items = [
        BugEvidence(type="code", source="code_search", description="a"),
        BugEvidence(type="code", source="code_search", description="b"),
    ]

    result = EvidenceCollector.from_bug_evidence(items, id_prefix="inv-1-ev")

    assert [e.id for e in result] == ["inv-1-ev-1", "inv-1-ev-2"]


def test_from_bug_evidence_handles_empty_list():
    assert EvidenceCollector.from_bug_evidence([]) == []


def test_from_code_finding_marks_pattern_source_as_static_pattern_type():
    finding = CodeFinding(
        file="a.py", line=5, severity="high", category="security", title="t", description="d",
        reproduction="r", confidence="possible", source="pattern:hardcoded_secret",
    )

    ev = EvidenceCollector.from_code_finding(finding, id_="ev-1")

    assert ev.type == "static_pattern"
    assert ev.source == "pattern:hardcoded_secret"
    assert ev.file == "a.py"
    assert ev.line == 5
    assert ev.metadata["reproduction"] == "r"
    assert ev.metadata["severity"] == "high"
    assert ev.metadata["category"] == "security"


def test_from_code_finding_marks_llm_source_as_llm_code_review_type():
    finding = CodeFinding(
        file="b.py", line=1, severity="low", category="bug", title="t", description="d",
        reproduction="r", confidence="likely", source="llm_review",
    )

    ev = EvidenceCollector.from_code_finding(finding, id_="ev-1")

    assert ev.type == "llm_code_review"


def test_from_investigation_evidence_is_a_passthrough():
    items = [Evidence(id="e-1", type="metric", source="mlflow", description="f1 regressed")]

    result = EvidenceCollector.from_investigation_evidence(items)

    assert result == items
    assert result is not items  # a copy of the list, not the same list object
