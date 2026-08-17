import pytest

from mcp_project.test_history import TestRun, TestRunNotFoundError, TestRunStore


def _make_run(store, project_id="project-a", test_name="test_login", status="passed"):
    run_id = store.next_run_id()
    run = TestRun(
        run_id=run_id,
        project_id=project_id,
        scope="test",
        test_file="tests/test_auth.py",
        test_name=test_name,
        framework="pytest",
        status=status,
        exit_code=0 if status == "passed" else 1,
        duration=0.1,
    )
    return store.save(run)


def test_store_and_retrieve_a_run():
    store = TestRunStore()
    saved = _make_run(store)

    fetched = store.get(saved.run_id)

    assert fetched == saved


def test_get_unknown_run_id_raises():
    store = TestRunStore()
    with pytest.raises(TestRunNotFoundError):
        store.get("run-999")


def test_next_run_id_is_unique_and_sequential():
    store = TestRunStore()
    assert store.next_run_id() == "run-1"
    assert store.next_run_id() == "run-2"


def test_history_for_returns_only_matching_project_and_test():
    store = TestRunStore()
    _make_run(store, project_id="project-a", test_name="test_login", status="passed")
    _make_run(store, project_id="project-a", test_name="test_login", status="failed")
    _make_run(store, project_id="project-a", test_name="test_logout", status="passed")
    _make_run(store, project_id="project-b", test_name="test_login", status="passed")

    history = store.history_for("project-a", "test_login")

    assert [r.status for r in history] == ["passed", "failed"]
