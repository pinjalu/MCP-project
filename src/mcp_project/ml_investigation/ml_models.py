"""Data shapes for ML experiment investigation. Uses the shared Evidence
model from evidence.py rather than inventing a third per-domain evidence
class - see evidence.py's docstring for why."""

from pydantic import BaseModel, Field

from mcp_project.bug_investigation.evidence import Evidence


class RootCauseCandidate(BaseModel):
    """One possible explanation for a performance difference, with the
    specific facts that support it. Never presented alone as THE cause -
    always part of a ranked list, so a reader sees the alternatives too."""

    cause: str
    supporting_evidence: list[str] = Field(default_factory=list)
    confidence: str = "low"  # "high" | "medium" | "low" | "unknown"


class MLInvestigationReport(BaseModel):
    question: str | None = None
    project_id: str
    run_a: str
    run_b: str

    primary_metric: str | None = None
    metric_differences: dict = Field(default_factory=dict)
    regressed_metrics: list[str] = Field(default_factory=list)
    regression_detected: bool = False

    parameter_differences: dict = Field(default_factory=dict)
    dataset_differences: list[str] = Field(default_factory=list)
    model_differences: list[str] = Field(default_factory=list)
    feature_schema_differences: dict = Field(default_factory=dict)
    git_changes: dict = Field(default_factory=dict)

    evidence: list[Evidence] = Field(default_factory=list)
    candidate_causes: list[RootCauseCandidate] = Field(default_factory=list)
    confidence: str = "unknown"
    limitations: list[str] = Field(default_factory=list)
