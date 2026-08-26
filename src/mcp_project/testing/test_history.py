"""Storage for past test runs.

Same registry pattern as ProjectRegistry (Step 1): an in-memory dict,
keyed by a generated id, with simple create/read operations. No
persistence across server restarts - identical tradeoff to
ProjectRegistry, for identical reasons (simplicity; nothing here needs to
survive a restart yet).

This is the honest part of "test history": we can only ever report runs
THIS server actually executed and stored. We never invent or backfill
history we don't have.
"""

from datetime import datetime

from pydantic import BaseModel, Field

from mcp_project.core.time_utils import IST


class TestCaseResult(BaseModel):
    """One individual test case's outcome within a run."""

    __test__ = False

    name: str
    classname: str | None = None
    status: str  # "passed" | "failed" | "skipped"
    duration: float = 0.0
    failure_message: str | None = None
    failure_text: str | None = None


class TestRun(BaseModel):
    """A single recorded execution of a test, a test file, or a whole suite."""

    __test__ = False  # tell pytest this isn't a test class to collect - it just starts with "Test"

    run_id: str
    project_id: str
    scope: str  # "test" | "file" | "suite"
    test_file: str | None = None
    test_name: str | None = None
    framework: str | None = None
    status: str  # "passed" | "failed" | "timeout" | "error"
    exit_code: int
    duration: float
    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    stdout: str = ""
    stderr: str = ""
    commit: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(IST))
    cases: list[TestCaseResult] = Field(default_factory=list)
    environment_setup: dict | None = Field(
        default=None,
        description="Set only when this run triggered an automatic dependency install (project_env.py); "
        "None on every ordinary run, including every run against an already-set-up project.",
    )
    coverage: dict | None = Field(
        default=None,
        description="Set only when the caller opted into coverage measurement (the QA report path); "
        "None for every ordinary run_test/run_test_file/run_test_suite call.",
    )


class TestRunNotFoundError(Exception):
    """Raised when a run_id doesn't correspond to any stored TestRun."""

    __test__ = False


class TestRunStore:
    """Owns the collection of recorded test runs: save/get/history."""

    __test__ = False

    def __init__(self) -> None:
        self._runs: dict[str, TestRun] = {}
        self._counter = 0

    def next_run_id(self) -> str:
        self._counter += 1
        return f"run-{self._counter}"

    def save(self, run: TestRun) -> TestRun:
        self._runs[run.run_id] = run
        return run

    def get(self, run_id: str) -> TestRun:
        try:
            return self._runs[run_id]
        except KeyError:
            raise TestRunNotFoundError(f"No test run with id '{run_id}'") from None

    def history_for(self, project_id: str, test_name: str) -> list[TestRun]:
        runs = [r for r in self._runs.values() if r.project_id == project_id and r.test_name == test_name]
        return sorted(runs, key=lambda r: r.timestamp)
