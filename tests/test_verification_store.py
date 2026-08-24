import pytest

from mcp_project.reproduction_models import ReproductionResult
from mcp_project.unified_models import Verification
from mcp_project.verification_store import VerificationNotFoundError, VerificationStore


def _pair(finding_id="f-1", status="VERIFIED_BUG"):
    return (
        ReproductionResult(finding_id=finding_id, status="REPRODUCED", reproduced=True),
        Verification(verification_id=f"v-{finding_id}", finding_id=finding_id, status=status, method="reproduction_test"),
    )


def test_save_then_get_returns_the_same_pair():
    store = VerificationStore()
    reproduction, verification = _pair()

    store.save("proj-1", reproduction, verification)

    fetched_repro, fetched_verif = store.get("proj-1", "f-1")
    assert fetched_repro.finding_id == "f-1"
    assert fetched_verif.status == "VERIFIED_BUG"


def test_get_raises_for_unknown_finding():
    store = VerificationStore()

    with pytest.raises(VerificationNotFoundError):
        store.get("proj-1", "does-not-exist")


def test_isolated_per_project():
    store = VerificationStore()
    reproduction, verification = _pair()
    store.save("proj-a", reproduction, verification)

    with pytest.raises(VerificationNotFoundError):
        store.get("proj-b", "f-1")


def test_saving_again_overwrites_last_write_wins():
    store = VerificationStore()
    store.save("proj-1", *_pair(status="NOT_REPRODUCED"))

    store.save("proj-1", *_pair(status="VERIFIED_BUG"))

    _, verification = store.get("proj-1", "f-1")
    assert verification.status == "VERIFIED_BUG"
