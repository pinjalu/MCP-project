"""The Investigation Engine - the top-level orchestrator for cross-domain
investigation. This is what the new investigate() MCP tool delegates to.

Routing is deterministic keyword matching via each Investigator's own
supports(question) - not an LLM, per the Step 6 design notes. Known
limitation, stated plainly rather than hidden: a question phrased in words
none of the investigators recognize won't route correctly. If NOTHING
matches, we fall back to the Bug investigator (the most general-purpose
one - it already gathers code, git, test, and log evidence on its own)
and record that fallback as an Unknown in the result, rather than
returning an empty investigation.
"""

from datetime import datetime
from pathlib import Path

from mcp_project.bug_investigation.bug_models import BugInvestigationStore
from mcp_project.bug_investigation.evidence import Evidence
from mcp_project.bug_investigation.investigation_graph import InvestigationEdge, InvestigationGraph
from mcp_project.bug_investigation.investigation_models import Conclusion, Finding, Investigation, InvestigationStore, TimelineEvent, Unknown
from mcp_project.bug_investigation.investigators import BugInvestigator, InvestigatorResult, MLInvestigator, TestInvestigator
from mcp_project.core.registry import ProjectRegistry
from mcp_project.testing.test_history import TestRunStore
from mcp_project.core.time_utils import IST

_CONFIDENCE_ORDER = {"high": 0, "medium": 1, "low": 2, "unknown": 3}

# Evidence types worth surfacing as their own Finding, and what category
# that Finding belongs to. Only "likely"-confidence evidence becomes a
# Finding (see _build_findings) - "possible"-confidence evidence still
# lives in `investigation.evidence`, just not promoted to a headline.
_FINDING_CATEGORY_BY_EVIDENCE_TYPE = {
    "metric": "regression",
    "test_failure": "test_failure",
    "stack_trace": "test_failure",
    "git_commit": "code_change",
    "git_diff": "code_change",
    "dataset": "data_change",
    "parameter": "configuration_change",
    "feature_schema": "data_change",
    "model": "code_change",
}


class GraphEntityNotFoundError(Exception):
    pass


class InvestigationEngine:
    def __init__(
        self,
        registry: ProjectRegistry,
        test_run_store: TestRunStore,
        bug_investigation_store: BugInvestigationStore,
        investigation_store: InvestigationStore,
    ) -> None:
        self.registry = registry
        self.test_run_store = test_run_store
        self.bug_investigation_store = bug_investigation_store
        self.investigation_store = investigation_store
        self.investigators = [BugInvestigator(), TestInvestigator(), MLInvestigator()]

    def investigate(self, project_id: str, question: str) -> Investigation:
        project = self.registry.get(project_id)
        root = Path(project.path)

        activated = [inv for inv in self.investigators if inv.supports(question)]
        routing_fallback = not activated
        if routing_fallback:
            activated = [self.investigators[0]]  # Bug: the most general-purpose investigator

        domains = [inv.domain for inv in activated]
        investigation = Investigation(
            id=self.investigation_store.next_investigation_id(),
            project_id=project_id,
            question=question,
            type="cross_domain" if len(domains) > 1 else domains[0],
            domains=domains,
            status="running",
        )
        self.investigation_store.save(investigation)

        investigation.status = "collecting_evidence"
        results: list[InvestigatorResult] = []
        for inv in activated:
            try:
                results.append(inv.investigate(root, project_id, question, self))
            except Exception as e:
                results.append(
                    InvestigatorResult(
                        domain=inv.domain,
                        unknowns=[
                            Unknown(
                                question=f"What did {inv.domain} investigation find?",
                                reason=str(e),
                                impact=f"{inv.domain} evidence could not be gathered",
                            )
                        ],
                    )
                )

        evidence, timeline, graph, unknowns, candidates = _merge_results(results)

        if routing_fallback:
            unknowns.append(
                Unknown(
                    question="Which domain does this question belong to?",
                    reason="No keywords in the question matched a specific investigation domain; defaulted to bug investigation.",
                    impact="Test- or ML-specific evidence may have been missed.",
                )
            )

        investigation.status = "analyzing"
        investigation.evidence = evidence
        investigation.timeline = timeline
        investigation.graph = graph
        investigation.findings = _build_findings(evidence, candidates)
        investigation.unknowns = unknowns
        investigation.conclusion = _build_conclusion(candidates, evidence)
        investigation.confidence = investigation.conclusion.confidence
        investigation.status = "completed"
        investigation.updated_at = datetime.now(IST)
        self.investigation_store.save(investigation)
        return investigation

    def get_graph(self, investigation_id: str) -> InvestigationGraph:
        return self.investigation_store.get(investigation_id).graph

    def trace_evidence(self, investigation_id: str, entity_id: str, max_depth: int = 3) -> dict:
        investigation = self.investigation_store.get(investigation_id)
        graph = investigation.graph
        if not any(n.id == entity_id for n in graph.nodes):
            raise GraphEntityNotFoundError(f"No node '{entity_id}' in investigation '{investigation_id}'")

        evidence_by_id = {ev.id: ev for ev in investigation.evidence if ev.id}
        visited_nodes = {entity_id}
        collected_edges = []
        collected_edge_keys = set()
        frontier = {entity_id}

        for _ in range(max_depth):
            next_frontier = set()
            for edge in graph.edges:
                if edge.source in frontier or edge.target in frontier:
                    key = (edge.source, edge.target, edge.relationship)
                    if key not in collected_edge_keys:
                        collected_edge_keys.add(key)
                        collected_edges.append(edge)
                    next_frontier.add(edge.source)
                    next_frontier.add(edge.target)
            next_frontier -= visited_nodes
            if not next_frontier:
                break
            visited_nodes |= next_frontier
            frontier = next_frontier

        nodes = [n.model_dump() for n in graph.nodes if n.id in visited_nodes]
        edges = []
        for e in collected_edges:
            evidence = [evidence_by_id[eid].model_dump() for eid in e.evidence_ids if eid in evidence_by_id]
            edges.append({"source": e.source, "target": e.target, "relationship": e.relationship, "confidence": e.confidence, "evidence": evidence})

        return {"entity_id": entity_id, "nodes": nodes, "edges": edges}


# --- merging investigator results ---


def _merge_results(results: list[InvestigatorResult]):
    raw_evidence: list[Evidence] = []
    local_to_raw: dict[tuple, str] = {}
    counter = 0
    for result in results:
        for ev in result.evidence:
            counter += 1
            raw_id = f"raw-{counter}"
            local_to_raw[(result.domain, ev.id)] = raw_id
            ev.id = raw_id
            ev.metadata.setdefault("domain", result.domain)
            raw_evidence.append(ev)

    all_edges: list[InvestigationEdge] = []
    for result in results:
        for edge in result.edges:
            edge.evidence_ids = [local_to_raw.get((result.domain, eid), eid) for eid in edge.evidence_ids]
            all_edges.append(edge)

    deduped_evidence, raw_to_final = _dedup_evidence(raw_evidence)

    for edge in all_edges:
        remapped = [raw_to_final.get(eid, eid) for eid in edge.evidence_ids]
        seen: list[str] = []
        for eid in remapped:
            if eid not in seen:
                seen.append(eid)
        edge.evidence_ids = seen

    graph = InvestigationGraph()
    for result in results:
        for node in result.nodes:
            graph.add_node(node)
    for edge in all_edges:
        graph.add_edge(edge)

    timeline: list[TimelineEvent] = []
    for result in results:
        for event in result.timeline_events:
            event.id = f"event-{len(timeline) + 1}"
            timeline.append(event)
    timeline = _merge_timeline(timeline)

    unknowns = [u for result in results for u in result.unknowns]
    candidates = [(result.candidate, result.candidate_confidence, result.domain) for result in results if result.candidate]

    return deduped_evidence, timeline, graph, unknowns, candidates


def _dedup_evidence(evidence: list[Evidence]) -> tuple[list[Evidence], dict[str, str]]:
    """Same (type, description) discovered by two investigators collapses
    into ONE Evidence entry, with both domains recorded in metadata
    ("domains": [...]) instead of two near-identical items - e.g. the same
    git commit found independently by the bug and ML investigators. Returns
    (deduped list, a map from every ORIGINAL raw id to the id it now
    resolves to) so callers can rewrite graph edges that referenced a
    since-merged-away id."""
    key_to_kept: dict[tuple, Evidence] = {}
    raw_id_to_key: dict[str, tuple] = {}
    order: list[tuple] = []

    for ev in evidence:
        key = (ev.type, ev.description)
        raw_id_to_key[ev.id] = key
        if key in key_to_kept:
            kept = key_to_kept[key]
            domains = set(kept.metadata.get("domains") or ([kept.metadata["domain"]] if kept.metadata.get("domain") else []))
            if ev.metadata.get("domain"):
                domains.add(ev.metadata["domain"])
            if domains:
                kept.metadata["domains"] = sorted(domains)
                kept.metadata.pop("domain", None)
        else:
            key_to_kept[key] = ev
            order.append(key)

    deduped = [key_to_kept[k] for k in order]
    for i, e in enumerate(deduped, start=1):
        e.id = f"evidence-{i}"

    final_remap = {raw_id: key_to_kept[key].id for raw_id, key in raw_id_to_key.items()}
    return deduped, final_remap


def _merge_timeline(events: list[TimelineEvent]) -> list[TimelineEvent]:
    """Chronological events (real timestamps) sorted first; events with no
    known timestamp listed after, never guessed into a false position."""
    dated = sorted((e for e in events if e.timestamp), key=lambda e: e.timestamp)
    undated = [e for e in events if not e.timestamp]
    return dated + undated


def _evidence_domains(ev: Evidence) -> set[str]:
    domains = set(ev.metadata.get("domains") or [])
    single = ev.metadata.get("domain")
    if single:
        domains.add(single)
    return domains


def _build_findings(evidence: list[Evidence], candidates: list[tuple]) -> list[Finding]:
    findings: list[Finding] = []

    for ev in evidence:
        if ev.confidence != "likely":
            continue
        category = _FINDING_CATEGORY_BY_EVIDENCE_TYPE.get(ev.type)
        if category is None:
            continue
        findings.append(
            Finding(
                id=f"finding-{len(findings) + 1}", title=ev.description, description=ev.description,
                evidence_ids=[ev.id] if ev.id else [], confidence=ev.confidence, status="supported", category=category,
            )
        )

    for cause, confidence, domain in candidates:
        domain_evidence_ids = [ev.id for ev in evidence if domain in _evidence_domains(ev) and ev.id]
        findings.append(
            Finding(
                id=f"finding-{len(findings) + 1}", title=cause,
                description=f"Candidate root cause identified by {domain} investigation.",
                evidence_ids=domain_evidence_ids, confidence=confidence,
                status="supported" if confidence in ("high", "medium") else "unconfirmed",
                category="root_cause_candidate",
            )
        )

    return findings


def _build_conclusion(candidates: list[tuple], evidence: list[Evidence]) -> Conclusion:
    if not candidates:
        return Conclusion(
            summary="No clear root cause candidate was identified from the available evidence.",
            root_cause=None, confidence="unknown", evidence_ids=[],
            limitations=["No investigator produced a candidate cause for this question."],
        )

    ranked = sorted(candidates, key=lambda c: _CONFIDENCE_ORDER.get(c[1], 3))
    top_cause, top_confidence, top_domain = ranked[0]
    supporting_ids = [ev.id for ev in evidence if top_domain in _evidence_domains(ev) and ev.id]

    other_causes = [c for c, _, d in ranked[1:] if d != top_domain]
    limitations = []
    if other_causes:
        limitations.append(f"Other candidate causes were also identified and not ruled out: {', '.join(other_causes)}.")

    return Conclusion(
        summary=f"The strongest evidence points to: {top_cause}.",
        root_cause=top_cause, confidence=top_confidence, evidence_ids=supporting_ids, limitations=limitations,
    )
