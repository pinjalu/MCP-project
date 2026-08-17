import pytest

from mcp_project.investigation_models import Investigation, InvestigationNotFoundError, InvestigationStore


def test_next_investigation_id_is_unique_and_sequential():
    store = InvestigationStore()
    assert store.next_investigation_id() == "investigation-1"
    assert store.next_investigation_id() == "investigation-2"


def test_store_and_retrieve_an_investigation():
    store = InvestigationStore()
    investigation = Investigation(
        id=store.next_investigation_id(), project_id="project-a", question="why is checkout failing?", type="bug",
    )
    store.save(investigation)

    fetched = store.get(investigation.id)

    assert fetched == investigation


def test_get_unknown_investigation_id_raises():
    store = InvestigationStore()
    with pytest.raises(InvestigationNotFoundError):
        store.get("investigation-999")


def test_investigation_defaults_to_created_status_and_empty_collections():
    investigation = Investigation(id="investigation-1", project_id="project-a", question="why?", type="bug")

    assert investigation.status == "created"
    assert investigation.evidence == []
    assert investigation.timeline == []
    assert investigation.findings == []
    assert investigation.unknowns == []
    assert investigation.conclusion is None
    assert investigation.graph.nodes == []
    assert investigation.graph.edges == []
