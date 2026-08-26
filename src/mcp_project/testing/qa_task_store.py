"""In-memory tracking for background test_project() runs, so the "Run
Tests" web panel can show live progress and support cancellation instead of
one opaque multi-minute wait.

Same in-memory, lost-on-restart tradeoff every store in this project has
made since Step 1's ProjectRegistry - this one additionally needs a lock
because, unlike every other store, it's WRITTEN from a background worker
thread (the actual qa_orchestrator.run_qa_workflow call, started via
threading.Thread so the start_qa_task tool can return immediately) while
being READ from the MCP server's normal request-handling code concurrently.
"""

import threading
from datetime import datetime

from pydantic import BaseModel, Field

from mcp_project.core.time_utils import IST


class QATask(BaseModel):
    task_id: str
    project_id: str
    status: str = "running"  # "running" | "completed" | "failed" | "cancelled"
    # Untyped list, not list[str]: QA/bug-scan tasks append plain string
    # step messages, but web/app.py's chat task (a third QATaskStore
    # instance, id_prefix="chat-task") appends structured {"type": ...}
    # event dicts instead, so the frontend can render live "thinking"/
    # tool-call progress instead of one opaque wait. Purely additive -
    # QA/bug-scan behavior is unchanged, this only widens what's ALSO
    # accepted.
    steps: list = Field(default_factory=list)
    result: dict | None = None
    error: str | None = None
    cancel_requested: bool = False
    started_at: datetime = Field(default_factory=lambda: datetime.now(IST))


class QATaskNotFoundError(Exception):
    """Raised when a task_id doesn't correspond to any tracked QATask."""


class QATaskStore:
    """Owns the collection of background QA task runs. Every method takes
    the same lock and get() returns a deep copy, so a reader never observes
    a half-mutated task while the background worker thread is appending a
    step or marking completion.

    Despite the name, QATask's shape (status/steps/result/error/
    cancel_requested) is entirely generic - a second instance, with
    id_prefix="bug-scan-task", backs the project-wide bug scan's background
    tasks too (see code_review_scan.py/server.py), rather than a duplicate
    store class for what is exactly the same lifecycle."""

    def __init__(self, id_prefix: str = "qa-task") -> None:
        self._tasks: dict[str, QATask] = {}
        self._counter = 0
        self._lock = threading.Lock()
        self._id_prefix = id_prefix

    def create(self, project_id: str) -> QATask:
        with self._lock:
            self._counter += 1
            task = QATask(task_id=f"{self._id_prefix}-{self._counter}", project_id=project_id)
            self._tasks[task.task_id] = task
            return task.model_copy(deep=True)

    def get(self, task_id: str) -> QATask:
        with self._lock:
            task = self._get_locked(task_id)
            return task.model_copy(deep=True)

    def append_step(self, task_id: str, message) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task.steps.append(message)

    def update_partial_result(self, task_id: str, result: dict) -> None:
        """Fire-and-forget, like append_step - publishes a task's current
        IN-PROGRESS result (e.g. findings gathered so far) WITHOUT changing
        status away from "running", so a poller sees real partial progress
        instead of nothing until the task fully completes. Silently no-ops
        for an unknown task_id, same as append_step - the background worker
        thread calling this must never crash the whole run just because,
        say, the task was somehow already cleared."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task.result = result

    def is_cancel_requested(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            return task.cancel_requested if task is not None else False

    def request_cancel(self, task_id: str) -> QATask:
        with self._lock:
            task = self._get_locked(task_id)
            task.cancel_requested = True
            return task.model_copy(deep=True)

    def mark_completed(self, task_id: str, result: dict) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task.status = "cancelled" if result.get("verdict") == "CANCELLED" else "completed"
                task.result = result

    def mark_failed(self, task_id: str, error: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task.status = "failed"
                task.error = error

    def _get_locked(self, task_id: str) -> QATask:
        task = self._tasks.get(task_id)
        if task is None:
            raise QATaskNotFoundError(f"No task with id '{task_id}'")
        return task
