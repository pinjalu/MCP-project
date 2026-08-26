"""Shared models for the Step 6 Unified Investigation Engine, and the
store that gives a cross-domain investigation an id/lifecycle across
multiple tool calls - the same registry pattern as every store in this
project since ProjectRegistry (Step 1).

These sit ABOVE the existing domain services (bug_service.py,
test_service.py, ml_service.py). None of those were changed to build this
- every existing Step 3/4/5 MCP tool still calls exactly the code it
always did. Thin adapters (investigators.py) translate each domain's
already-correct output into these shared shapes; InvestigationEngine
(investigation_engine.py) orchestrates them for the new investigate()
tool.

type/status use plain `str`, not a Pydantic Literal/enum: both are always
assigned internally by the engine (never taken verbatim from user input),
so a hard schema-level restriction would be enforcing a rule nothing can
actually violate. The controlled vocabulary is documented here and
enforced by what the engine actually assigns (see investigation_engine.py)
plus tests asserting only these values appear - the same "don't validate
scenarios that can't happen" judgment call this project has made
consistently since Step 1.
"""

from datetime import datetime

from pydantic import BaseModel, Field

from mcp_project.core.time_utils import IST

from mcp_project.bug_investigation.evidence import Evidence
from mcp_project.bug_investigation.investigation_graph import InvestigationGraph

INVESTIGATION_TYPES = ("bug", "test", "ml", "cross_domain")
INVESTIGATION_STATUSES = ("created", "running", "collecting_evidence", "analyzing", "completed", "failed")


class TimelineEvent(BaseModel):
    id: str | None = None
    timestamp: str | None = None
    type: str  # "git_commit" | "test_run" | "test_failure" | "log" | "log_error" | "deployment" | "ml_run" | "metric_change"
    description: str
    source: str
    evidence_ids: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class Finding(BaseModel):
    id: str
    title: str
    description: str
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: str = "low"
    status: str = "unconfirmed"  # "unconfirmed" | "supported" | "contradicted"
    category: str = "unknown"  # root_cause_candidate | regression | code_change | test_failure | data_change | configuration_change | unknown


class Unknown(BaseModel):
    """Something the investigation explicitly could NOT determine. This is
    not an error - not knowing something and saying so plainly is a
    correct, honest outcome, not a failure of the investigation."""

    question: str
    reason: str
    impact: str


class Conclusion(BaseModel):
    summary: str
    root_cause: str | None = None
    confidence: str = "unknown"  # "high" | "medium" | "low" | "unknown"
    evidence_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class Investigation(BaseModel):
    id: str
    project_id: str
    question: str
    type: str  # one of INVESTIGATION_TYPES
    domains: list[str] = Field(default_factory=list)  # which investigators actually ran
    status: str = "created"  # one of INVESTIGATION_STATUSES
    evidence: list[Evidence] = Field(default_factory=list)
    timeline: list[TimelineEvent] = Field(default_factory=list)
    graph: InvestigationGraph = Field(default_factory=InvestigationGraph)
    findings: list[Finding] = Field(default_factory=list)
    confidence: str = "unknown"
    unknowns: list[Unknown] = Field(default_factory=list)
    conclusion: Conclusion | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(IST))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(IST))


class InvestigationNotFoundError(Exception):
    pass


class InvestigationStore:
    def __init__(self) -> None:
        self._investigations: dict[str, Investigation] = {}
        self._counter = 0

    def next_investigation_id(self) -> str:
        self._counter += 1
        return f"investigation-{self._counter}"

    def save(self, investigation: Investigation) -> Investigation:
        self._investigations[investigation.id] = investigation
        return investigation

    def get(self, investigation_id: str) -> Investigation:
        try:
            return self._investigations[investigation_id]
        except KeyError:
            raise InvestigationNotFoundError(f"No investigation with id '{investigation_id}'") from None
