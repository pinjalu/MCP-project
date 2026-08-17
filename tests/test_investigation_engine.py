"""Unit tests for InvestigationEngine's pure merge/dedup/findings/
conclusion logic, using hand-built InvestigatorResult objects rather than
real investigators - the investigators themselves are tested in
test_investigators.py; this file tests what the engine does AFTER it gets
their results."""

from mcp_project.evidence import Evidence
from mcp_project.investigation_engine import _build_conclusion, _build_findings, _dedup_evidence, _merge_results
from mcp_project.investigation_graph import InvestigationEdge, InvestigationNode
from mcp_project.investigation_models import TimelineEvent, Unknown
from mcp_project.investigators import InvestigatorResult


def _ev(id_, type_, description, confidence="possible", domain=None, **kw):
    ev = Evidence(id=id_, type=type_, source="test", description=description, confidence=confidence, **kw)
    if domain:
        ev.metadata["domain"] = domain
    return ev


# --- _dedup_evidence ---


def test_dedup_evidence_merges_identical_facts_from_two_domains():
    evidence = [
        _ev("a1", "git_commit", "commit abc changed x.py", domain="bug"),
        _ev("b1", "git_commit", "commit abc changed x.py", domain="ml"),
    ]

    deduped, remap = _dedup_evidence(evidence)

    assert len(deduped) == 1
    assert set(deduped[0].metadata["domains"]) == {"bug", "ml"}
    assert remap["a1"] == remap["b1"] == deduped[0].id


def test_dedup_evidence_keeps_distinct_facts_separate():
    evidence = [_ev("a1", "metric", "f1 regressed", domain="ml"), _ev("a2", "dataset", "digest changed", domain="ml")]

    deduped, remap = _dedup_evidence(evidence)

    assert len(deduped) == 2
    assert remap["a1"] != remap["a2"]


def test_dedup_evidence_assigns_sequential_final_ids():
    evidence = [_ev("x", "metric", "a"), _ev("y", "metric", "b")]

    deduped, _ = _dedup_evidence(evidence)

    assert [e.id for e in deduped] == ["evidence-1", "evidence-2"]


# --- _merge_results ---


def test_merge_results_remaps_edge_evidence_ids_across_dedup():
    node_a = InvestigationNode(id="commit:abc", type="commit", label="abc", project_id="project-a")
    node_b = InvestigationNode(id="file:x.py", type="file", label="x.py", project_id="project-a")

    result_bug = InvestigatorResult(
        domain="bug",
        evidence=[_ev("local-1", "git_commit", "commit abc changed x.py")],
        nodes=[node_a, node_b],
        edges=[InvestigationEdge(source="commit:abc", target="file:x.py", relationship="modifies", evidence_ids=["local-1"])],
    )
    result_ml = InvestigatorResult(
        domain="ml",
        evidence=[_ev("local-1", "git_commit", "commit abc changed x.py")],  # same fact, same local id, different domain
    )

    evidence, timeline, graph, unknowns, candidates = _merge_results([result_bug, result_ml])

    assert len(evidence) == 1  # deduped across domains
    assert graph.edges[0].evidence_ids == [evidence[0].id]  # edge correctly points at the SURVIVING evidence id


def test_merge_results_merges_timeline_and_sorts_by_timestamp():
    result_a = InvestigatorResult(domain="bug", timeline_events=[TimelineEvent(timestamp="2026-08-17T10:00:00", type="log", description="late", source="x")])
    result_b = InvestigatorResult(domain="ml", timeline_events=[TimelineEvent(timestamp="2026-08-17T09:00:00", type="metric_change", description="early", source="y")])

    _, timeline, _, _, _ = _merge_results([result_a, result_b])

    assert [e.description for e in timeline] == ["early", "late"]


def test_merge_results_collects_unknowns_and_candidates_from_every_domain():
    result_a = InvestigatorResult(domain="bug", unknowns=[Unknown(question="q1", reason="r1", impact="i1")], candidate="Code change", candidate_confidence="high")
    result_b = InvestigatorResult(domain="ml", candidate="Dataset change", candidate_confidence="medium")

    _, _, _, unknowns, candidates = _merge_results([result_a, result_b])

    assert len(unknowns) == 1
    assert ("Code change", "high", "bug") in candidates
    assert ("Dataset change", "medium", "ml") in candidates


# --- _build_findings ---


def test_build_findings_only_promotes_likely_confidence_evidence():
    evidence = [_ev("evidence-1", "metric", "f1 regressed", confidence="likely"), _ev("evidence-2", "dataset", "digest changed", confidence="possible")]

    findings = _build_findings(evidence, [])

    assert len(findings) == 1
    assert findings[0].category == "regression"


def test_build_findings_adds_a_root_cause_candidate_finding_per_candidate():
    evidence = [_ev("evidence-1", "git_commit", "commit abc changed x.py", confidence="likely", domain="bug")]

    findings = _build_findings(evidence, [("Code change", "high", "bug")])

    candidate_findings = [f for f in findings if f.category == "root_cause_candidate"]
    assert len(candidate_findings) == 1
    assert candidate_findings[0].title == "Code change"
    assert candidate_findings[0].evidence_ids == ["evidence-1"]


# --- _build_conclusion ---


def test_build_conclusion_picks_highest_confidence_candidate():
    evidence = [_ev("evidence-1", "git_commit", "x", confidence="likely", domain="bug")]

    conclusion = _build_conclusion([("Dataset change", "medium", "ml"), ("Code change", "high", "bug")], evidence)

    assert conclusion.root_cause == "Code change"
    assert conclusion.confidence == "high"
    assert "Dataset change" in conclusion.limitations[0]


def test_build_conclusion_unknown_when_no_candidates():
    conclusion = _build_conclusion([], [])

    assert conclusion.root_cause is None
    assert conclusion.confidence == "unknown"
    assert conclusion.limitations
