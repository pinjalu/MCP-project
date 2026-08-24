"""In-memory investigation graph: nodes and edges connecting entities
discovered during an investigation (commits, files, tests, runs, ...),
with meaningful edges traceable back to the Evidence that justified them.

Plain in-memory lists on the Investigation record, not a graph database.
That's the right call at this scale: one investigation touches a handful
to a few dozen nodes (not millions), it never needs to persist across a
server restart (same tradeoff every store in this project has made since
Step 1's ProjectRegistry), and the only query this step needs is "what's
connected to X" - a plain filter over a list, not a graph algorithm. A
real graph database would earn its place if investigations started
spanning thousands of commits/runs, needed to persist and be queried
across restarts, or needed genuine multi-hop graph algorithms - none of
which apply here.

Node ids are deliberately human-readable and self-describing
("commit:abc123", "file:preprocessing.py", "test:test_checkout.py::test_x",
"run:0b591f79...") rather than opaque generated ids - that's what lets
add_node() de-duplicate for free (the same commit discovered by two
different investigators collapses into one node with no extra bookkeeping)
and what makes a raw graph dump readable without a lookup table.
"""

from pydantic import BaseModel, Field


class InvestigationNode(BaseModel):
    id: str
    # "commit" | "file" | "function" | "test" | "run" | "model" | "dataset" | "log_event" | "deployment"
    # Phase 4 (project_investigation_orchestrator.py) adds four more, same
    # free-form-str/documented-vocabulary convention, no structural change:
    # "finding" | "hypothesis" | "reproduction" | "verification" - one
    # graph node per stage a UnifiedFinding passed through on its way to a
    # verdict, so trace_evidence-style traversal works across a whole
    # project investigation the same way it already does for Step 6.
    type: str
    label: str
    project_id: str
    metadata: dict = Field(default_factory=dict)


class InvestigationEdge(BaseModel):
    source: str  # node id
    target: str  # node id
    relationship: str  # "modifies" | "contains" | "tests" | "fails" | "uses_commit" | "uses_dataset" |
    # "uses_feature" | "produces" | "uses_model" | "deployed_as" | "precedes" | "caused_by_candidate" | "related_to"
    # Phase 4 adds: "located_in" | "tested_by" | "changed_by" | "investigated_by" | "reproduced_by" | "verified_by"
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: str = "possible"
    metadata: dict = Field(default_factory=dict)


class InvestigationGraph(BaseModel):
    nodes: list[InvestigationNode] = Field(default_factory=list)
    edges: list[InvestigationEdge] = Field(default_factory=list)

    def add_node(self, node: InvestigationNode) -> None:
        if not any(n.id == node.id for n in self.nodes):
            self.nodes.append(node)

    def add_edge(self, edge: InvestigationEdge) -> None:
        """Same (source, target, relationship) discovered twice merges its
        evidence_ids into the existing edge instead of duplicating it -
        this is exactly how two investigators independently finding "commit
        abc123 modifies preprocessing.py" ends up as ONE edge with two
        pieces of corroborating evidence, not two identical edges."""
        for existing in self.edges:
            if existing.source == edge.source and existing.target == edge.target and existing.relationship == edge.relationship:
                for eid in edge.evidence_ids:
                    if eid not in existing.evidence_ids:
                        existing.evidence_ids.append(eid)
                return
        self.edges.append(edge)

    def related_node_ids(self, node_id: str) -> list[str]:
        related = set()
        for edge in self.edges:
            if edge.source == node_id:
                related.add(edge.target)
            if edge.target == node_id:
                related.add(edge.source)
        return sorted(related)
