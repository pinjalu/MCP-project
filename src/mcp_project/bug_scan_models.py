"""Data shapes for the project-wide static bug scan (code_review_scan.py).

Pydantic v2, matching every other models file in this project (see
qa_models.py, bug_models.py). CodeFinding.source records where a finding
came from ("pattern:<pattern_id>" or "llm_review", or both joined with
"+" when a pattern hit and an LLM finding land on the exact same line) -
never blurred into one generic "static analysis" label, so a reader can
always tell whether a given finding is a deterministic regex match or an
LLM's judgment call.
"""

from pydantic import BaseModel, Field


class CodeFinding(BaseModel):
    file: str
    line: int | None = None
    severity: str  # "critical" | "high" | "medium" | "low"
    category: str  # "bug" | "security" | "reliability"
    title: str
    description: str
    # The smallest concrete scenario (input, call sequence, or config value)
    # that exposes the gap between what the code does and what it should do.
    # Required for every LLM-sourced finding (code_review_scan.parse_findings
    # drops a finding that can't state one, per the reviewer prompt's own
    # rule) - a deterministic pattern:<id> finding gets a fixed explanatory
    # default instead, since a regex hit isn't a claim about a specific
    # exploit path the way an LLM finding is.
    reproduction: str = ""
    confidence: str = "possible"  # "possible" | "likely" - never "confirmed", this is a heuristic scan
    source: str  # "pattern:<pattern_id>" | "llm_review" | both joined with "+"


class CodeScanReport(BaseModel):
    project_id: str
    model_used: str | None = None
    provider_used: str | None = None
    files_scanned: int = 0
    files_skipped: list[dict] = Field(default_factory=list)  # {"file": ..., "reason": ...}
    findings: list[CodeFinding] = Field(default_factory=list)
    pattern_finding_count: int = 0
    llm_finding_count: int = 0
    verdict: str = "COMPLETED"  # "COMPLETED" | "CANCELLED"
    duration: float = 0.0
    limitations: list[str] = Field(default_factory=list)
