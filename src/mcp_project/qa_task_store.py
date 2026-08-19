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

from .time_utils import IST


class QATask(BaseModel):
    task_id: str
    project_id: str
    status: str = "running"  # "running" | "completed" | "failed" | "cancelled"
    steps: list[str] = Field(default_factory=list)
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
    step or marking completion."""

    def __init__(self) -> None:
        self._tasks: dict[str, QATask] = {}
        self._counter = 0
        self._lock = threading.Lock()

    def create(self, project_id: str) -> QATask:
        with self._lock:
            self._counter += 1
            task = QATask(task_id=f"qa-task-{self._counter}", project_id=project_id)
            self._tasks[task.task_id] = task
            return task.model_copy(deep=True)

    def get(self, task_id: str) -> QATask:
        with self._lock:
            task = self._get_locked(task_id)
            return task.model_copy(deep=True)

    def append_step(self, task_id: str, message: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task.steps.append(message)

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
            raise QATaskNotFoundError(f"No QA task with id '{task_id}'")
        return task
