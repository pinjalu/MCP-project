"""Data shapes for bug investigation, and the in-memory store that gives an
investigation a lifecycle across multiple tool calls.

Same registry pattern as ProjectRegistry (Step 1) and TestRunStore
(Step 3): an in-memory dict keyed by a generated id, with simple
create/read operations. No persistence across restarts, no state-machine
framework - a plain `status` string, updated as each stage of the
investigation runs, is enough for what this needs.
"""

from datetime import datetime

from pydantic import BaseModel, Field

from mcp_project.core.time_utils import IST

# Investigation lifecycle, in order. Not enforced by a state machine -
# bug_service.py simply sets `status` to the right value as it completes
# each stage, and start_bug_investigation() runs them all in this order.
INVESTIGATION_STAGES = [
    "created",
    "context_identified",
    "code_found",
    "tests_found",
    "logs_collected",
    "git_changes_found",
    "timeline_built",
    "evidence_collected",
    "root_cause_assessed",
    "completed",
]


class BugEvidence(BaseModel):
    """One fact the bug investigation directly observed."""

    type: str  # "code" | "test" | "log" | "git_commit" | "git_diff" | "stack_trace" | "timeline_event"
    source: str  # which stage/tool produced this, e.g. "git", "test_run", "log_file"
    description: str
    confidence: str = "possible"  # "possible" | "likely" | "confirmed" - see investigate() docs
    timestamp: str | None = None
    file: str | None = None
    line: int | None = None
    commit: str | None = None


class RootCauseAssessment(BaseModel):
    candidate_cause: str | None = None
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    confidence: str = "low"  # "high" | "medium" | "low"
    status: str = "unknown"  # "confirmed" | "likely" | "possible" | "unknown"


class BugInvestigationReport(BaseModel):
    investigation_id: str
    project_id: str
    bug_description: str
    status: str

    context: dict
    affected_components: list[str] = Field(default_factory=list)
    related_code: list[dict] = Field(default_factory=list)
    related_tests: list[dict] = Field(default_factory=list)
    errors: list[dict] = Field(default_factory=list)
    recent_changes: list[dict] = Field(default_factory=list)
    timeline: list[dict] = Field(default_factory=list)
    evidence: list[BugEvidence] = Field(default_factory=list)
    root_cause_assessment: RootCauseAssessment
    limitations: list[str] = Field(default_factory=list)


class BugInvestigation(BaseModel):
    """The mutable record backing one investigation, held in BugInvestigationStore.

    Each field below is filled in by the matching stage in bug_service.py.
    A field being None means "this stage hasn't run yet" - never invented
    or defaulted to look like real data.
    """

    investigation_id: str
    project_id: str
    bug_description: str
    error_message: str | None = None
    endpoint: str | None = None
    timestamp: str | None = None
    environment: str | None = None
    status: str = "created"
    created_at: datetime = Field(default_factory=lambda: datetime.now(IST))

    context: dict | None = None
    related_code: list[dict] | None = None
    related_tests: list[dict] | None = None
    logs: list[dict] | None = None
    recent_changes: list[dict] | None = None
    timeline: list[dict] | None = None
    evidence: list[BugEvidence] | None = None
    root_cause: RootCauseAssessment | None = None


class BugInvestigationNotFoundError(Exception):
    """Raised when an investigation_id doesn't correspond to any stored investigation."""


class BugInvestigationStore:
    """Owns the collection of in-progress/completed bug investigations."""

    def __init__(self) -> None:
        self._investigations: dict[str, BugInvestigation] = {}
        self._counter = 0

    def next_investigation_id(self) -> str:
        self._counter += 1
        return f"bug-investigation-{self._counter}"

    def save(self, investigation: BugInvestigation) -> BugInvestigation:
        self._investigations[investigation.investigation_id] = investigation
        return investigation

    def get(self, investigation_id: str) -> BugInvestigation:
        try:
            return self._investigations[investigation_id]
        except KeyError:
            raise BugInvestigationNotFoundError(f"No investigation with id '{investigation_id}'") from None
