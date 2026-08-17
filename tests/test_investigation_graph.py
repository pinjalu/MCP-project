from mcp_project.investigation_graph import InvestigationEdge, InvestigationGraph, InvestigationNode


def _node(id_, type_="file"):
    return InvestigationNode(id=id_, type=type_, label=id_, project_id="project-a")


def test_add_node_deduplicates_by_id():
    graph = InvestigationGraph()
    graph.add_node(_node("file:a.py"))
    graph.add_node(_node("file:a.py"))

    assert len(graph.nodes) == 1


def test_add_edge_merges_evidence_ids_for_duplicate_relationship():
    graph = InvestigationGraph()
    graph.add_edge(InvestigationEdge(source="commit:abc", target="file:a.py", relationship="modifies", evidence_ids=["evidence-1"]))
    graph.add_edge(InvestigationEdge(source="commit:abc", target="file:a.py", relationship="modifies", evidence_ids=["evidence-2"]))

    assert len(graph.edges) == 1
    assert graph.edges[0].evidence_ids == ["evidence-1", "evidence-2"]


def test_add_edge_keeps_distinct_relationships_separate():
    graph = InvestigationGraph()
    graph.add_edge(InvestigationEdge(source="commit:abc", target="file:a.py", relationship="modifies"))
    graph.add_edge(InvestigationEdge(source="test:x", target="file:a.py", relationship="tests"))

    assert len(graph.edges) == 2


def test_related_node_ids_finds_both_directions():
    graph = InvestigationGraph()
    graph.add_edge(InvestigationEdge(source="commit:abc", target="file:a.py", relationship="modifies"))
    graph.add_edge(InvestigationEdge(source="test:x", target="file:a.py", relationship="tests"))

    related = graph.related_node_ids("file:a.py")

    assert related == ["commit:abc", "test:x"]


def test_related_node_ids_empty_for_isolated_node():
    graph = InvestigationGraph()
    graph.add_node(_node("file:isolated.py"))

    assert graph.related_node_ids("file:isolated.py") == []
