import pytest

from mcp_project.ai_investigation_store import AIInvestigationNotFoundError, AIInvestigationStore
from mcp_project.ai_investigator import AIInvestigationResult


def _result(finding_id="f-1"):
    return AIInvestigationResult(investigation_id=f"ai-investigation-{finding_id}", project_id="proj-1", finding_id=finding_id)


def test_save_then_get_returns_the_same_result():
    store = AIInvestigationStore()

    store.save("proj-1", _result("f-1"))

    fetched = store.get("proj-1", "f-1")
    assert fetched.finding_id == "f-1"


def test_get_raises_for_unknown_finding():
    store = AIInvestigationStore()

    with pytest.raises(AIInvestigationNotFoundError):
        store.get("proj-1", "does-not-exist")


def test_isolated_per_project():
    store = AIInvestigationStore()
    store.save("proj-a", _result("f-1"))

    with pytest.raises(AIInvestigationNotFoundError):
        store.get("proj-b", "f-1")


def test_saving_again_overwrites_last_write_wins():
    store = AIInvestigationStore()
    store.save("proj-1", AIInvestigationResult(investigation_id="i-1", project_id="proj-1", finding_id="f-1", root_cause="first"))

    store.save("proj-1", AIInvestigationResult(investigation_id="i-1", project_id="proj-1", finding_id="f-1", root_cause="second"))

    assert store.get("proj-1", "f-1").root_cause == "second"
