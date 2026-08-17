import pytest

from mcp_project.bug_models import BugInvestigation, BugInvestigationNotFoundError, BugInvestigationStore


def test_next_investigation_id_is_unique_and_sequential():
    store = BugInvestigationStore()
    assert store.next_investigation_id() == "bug-investigation-1"
    assert store.next_investigation_id() == "bug-investigation-2"


def test_store_and_retrieve_an_investigation():
    store = BugInvestigationStore()
    investigation = BugInvestigation(
        investigation_id=store.next_investigation_id(), project_id="project-a", bug_description="checkout is broken"
    )
    store.save(investigation)

    fetched = store.get(investigation.investigation_id)

    assert fetched == investigation


def test_get_unknown_investigation_id_raises():
    store = BugInvestigationStore()
    with pytest.raises(BugInvestigationNotFoundError):
        store.get("bug-investigation-999")


def test_investigation_defaults_to_created_status_with_no_stage_data():
    investigation = BugInvestigation(investigation_id="bug-investigation-1", project_id="project-a", bug_description="x")

    assert investigation.status == "created"
    assert investigation.context is None
    assert investigation.evidence is None
