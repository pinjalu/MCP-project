import pytest

from mcp_project.qa_task_store import QATaskNotFoundError, QATaskStore


def test_create_returns_a_running_task_with_no_steps():
    store = QATaskStore()

    task = store.create("proj-1")

    assert task.project_id == "proj-1"
    assert task.status == "running"
    assert task.steps == []
    assert task.result is None
    assert task.cancel_requested is False


def test_create_assigns_unique_sequential_task_ids():
    store = QATaskStore()

    first = store.create("proj-1")
    second = store.create("proj-1")

    assert first.task_id != second.task_id


def test_create_uses_the_default_qa_task_id_prefix():
    store = QATaskStore()

    task = store.create("proj-1")

    assert task.task_id == "qa-task-1"


def test_create_uses_a_custom_id_prefix():
    """A second store instance (id_prefix="bug-scan-task") backs the
    project-wide bug scan's background tasks - same generic QATask shape,
    a different id namespace so a bug-scan task_id is never confused with a
    QA task_id."""
    store = QATaskStore(id_prefix="bug-scan-task")

    task = store.create("proj-1")

    assert task.task_id == "bug-scan-task-1"


def test_get_returns_the_current_task_state():
    store = QATaskStore()
    task = store.create("proj-1")

    fetched = store.get(task.task_id)

    assert fetched.task_id == task.task_id
    assert fetched.project_id == "proj-1"


def test_get_raises_for_unknown_task_id():
    store = QATaskStore()

    with pytest.raises(QATaskNotFoundError):
        store.get("does-not-exist")


def test_append_step_accumulates_in_order():
    store = QATaskStore()
    task = store.create("proj-1")

    store.append_step(task.task_id, "step one")
    store.append_step(task.task_id, "step two")

    assert store.get(task.task_id).steps == ["step one", "step two"]


def test_append_step_also_accepts_structured_dict_events():
    """web/app.py's chat task (a third QATaskStore instance) appends
    structured {"type": ...} event dicts instead of plain strings, so the
    frontend can render live thinking/tool-call progress - QA/bug-scan's
    own plain-string steps are unaffected (see test above)."""
    store = QATaskStore()
    task = store.create("proj-1")

    store.append_step(task.task_id, {"type": "thinking"})
    store.append_step(task.task_id, {"type": "tool_call", "name": "register_project", "arguments": {}, "result": "ok"})

    assert store.get(task.task_id).steps == [
        {"type": "thinking"},
        {"type": "tool_call", "name": "register_project", "arguments": {}, "result": "ok"},
    ]


def test_append_step_on_unknown_task_id_does_not_raise():
    """The background worker thread calls this fire-and-forget - it should
    never crash the whole QA run just because, say, the task was somehow
    already cleared."""
    store = QATaskStore()

    store.append_step("does-not-exist", "irrelevant")  # must not raise


def test_update_partial_result_sets_result_without_changing_status():
    store = QATaskStore()
    task = store.create("proj-1")

    store.update_partial_result(task.task_id, {"verdict": "RUNNING", "findings": []})

    fetched = store.get(task.task_id)
    assert fetched.result == {"verdict": "RUNNING", "findings": []}
    assert fetched.status == "running"


def test_update_partial_result_can_be_overwritten_by_a_later_call():
    store = QATaskStore()
    task = store.create("proj-1")

    store.update_partial_result(task.task_id, {"verdict": "RUNNING", "findings": []})
    store.update_partial_result(task.task_id, {"verdict": "RUNNING", "findings": ["a"]})

    assert store.get(task.task_id).result == {"verdict": "RUNNING", "findings": ["a"]}


def test_update_partial_result_on_unknown_task_id_does_not_raise():
    """Fire-and-forget, like append_step - must never crash the background
    worker thread just because the task was somehow already cleared."""
    store = QATaskStore()

    store.update_partial_result("does-not-exist", {"verdict": "RUNNING"})  # must not raise


def test_is_cancel_requested_defaults_to_false():
    store = QATaskStore()
    task = store.create("proj-1")

    assert store.is_cancel_requested(task.task_id) is False


def test_request_cancel_sets_the_flag():
    store = QATaskStore()
    task = store.create("proj-1")

    result = store.request_cancel(task.task_id)

    assert result.cancel_requested is True
    assert store.is_cancel_requested(task.task_id) is True


def test_request_cancel_raises_for_unknown_task_id():
    store = QATaskStore()

    with pytest.raises(QATaskNotFoundError):
        store.request_cancel("does-not-exist")


def test_mark_completed_sets_status_and_result():
    store = QATaskStore()
    task = store.create("proj-1")

    store.mark_completed(task.task_id, {"verdict": "PASSING"})

    fetched = store.get(task.task_id)
    assert fetched.status == "completed"
    assert fetched.result == {"verdict": "PASSING"}


def test_mark_completed_with_cancelled_verdict_sets_cancelled_status():
    store = QATaskStore()
    task = store.create("proj-1")

    store.mark_completed(task.task_id, {"verdict": "CANCELLED"})

    assert store.get(task.task_id).status == "cancelled"


def test_mark_failed_sets_status_and_error():
    store = QATaskStore()
    task = store.create("proj-1")

    store.mark_failed(task.task_id, "boom")

    fetched = store.get(task.task_id)
    assert fetched.status == "failed"
    assert fetched.error == "boom"


def test_get_returns_an_independent_copy_not_a_live_reference():
    """Callers (e.g. an HTTP handler serializing the response) must not be
    able to mutate internal store state, and later appends by the
    background worker must not retroactively change an already-returned
    snapshot."""
    store = QATaskStore()
    task = store.create("proj-1")

    snapshot = store.get(task.task_id)
    store.append_step(task.task_id, "a new step")

    assert snapshot.steps == []
