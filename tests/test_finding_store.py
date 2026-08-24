import pytest

from mcp_project.finding_store import UnifiedFindingNotFoundError, UnifiedFindingStore
from mcp_project.unified_models import UnifiedFinding


def _finding(finding_id="f-1"):
    return UnifiedFinding(finding_id=finding_id, category="bug", title="t", description="d")


def test_save_batch_then_get_returns_the_same_finding():
    store = UnifiedFindingStore()

    store.save_batch("proj-1", [_finding("f-1")])

    fetched = store.get("proj-1", "f-1")
    assert fetched.finding_id == "f-1"


def test_get_raises_for_unknown_finding_id():
    store = UnifiedFindingStore()

    with pytest.raises(UnifiedFindingNotFoundError):
        store.get("proj-1", "does-not-exist")


def test_same_finding_id_is_isolated_per_project():
    """finding_dedup.py restarts numbering at "unified-finding-1" for
    every scan - two DIFFERENT projects' findings must never collide."""
    store = UnifiedFindingStore()
    store.save_batch("proj-a", [_finding("unified-finding-1")])
    store.save_batch("proj-b", [_finding("unified-finding-1")])

    a = store.get("proj-a", "unified-finding-1")
    b = store.get("proj-b", "unified-finding-1")

    assert a.finding_id == b.finding_id == "unified-finding-1"
    with pytest.raises(UnifiedFindingNotFoundError):
        store.get("proj-c", "unified-finding-1")


def test_save_batch_saves_multiple_findings_at_once():
    store = UnifiedFindingStore()

    store.save_batch("proj-1", [_finding("f-1"), _finding("f-2")])

    assert store.get("proj-1", "f-1").finding_id == "f-1"
    assert store.get("proj-1", "f-2").finding_id == "f-2"


def test_rerunning_save_batch_overwrites_same_id_last_write_wins():
    store = UnifiedFindingStore()
    store.save_batch("proj-1", [UnifiedFinding(finding_id="f-1", category="bug", title="first", description="d")])

    store.save_batch("proj-1", [UnifiedFinding(finding_id="f-1", category="bug", title="second", description="d")])

    assert store.get("proj-1", "f-1").title == "second"
