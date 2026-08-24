"""Phase 1: data shapes for real static-analysis tool integration
(static_analyzers.py runs the tools, static_analysis_service.py
orchestrates them).

StaticAnalysisFinding is a RAW, tool-native parse result - the exact same
role BugEvidence (bug_service.py) and CodeFinding (code_review_scan.py)
already play in this project: a pipeline's own intermediate shape, never
returned to an MCP caller directly, always adapted into the shared
UnifiedFinding (unified_models.py) by finding_adapters.py before it
leaves this layer. It is NOT a second finding model competing with
UnifiedFinding - it's the thing UnifiedFinding gets built FROM, kept
deliberately close to what each tool's own JSON actually reports (ruff:
code/location/message; bandit: test_id/test_name/issue_severity/
issue_confidence/issue_text) so finding_adapters.py has real data to map,
not a lossy pre-summary.
"""

from pydantic import BaseModel, Field

ANALYZER_STATUS_COMPLETED = "COMPLETED"
ANALYZER_STATUS_UNAVAILABLE = "UNAVAILABLE"
ANALYZER_STATUS_FAILED = "FAILED"
ANALYZER_STATUS_TIMEOUT = "TIMEOUT"
ANALYZER_STATUSES = (
    ANALYZER_STATUS_COMPLETED,
    ANALYZER_STATUS_UNAVAILABLE,
    ANALYZER_STATUS_FAILED,
    ANALYZER_STATUS_TIMEOUT,
)


class StaticAnalysisFinding(BaseModel):
    """One raw finding as a specific tool reported it, before category/
    severity/status mapping (see finding_adapters.py). `severity` and
    `confidence` are the TOOL's own values where the tool provides them
    (bandit does; ruff does not, so both stay None for ruff findings -
    never invented). `raw` keeps a small trimmed slice of the original
    tool output for traceability, not the full JSON object (avoids
    unbounded nesting)."""

    tool: str  # "ruff" | "bandit"
    file: str | None = None
    line: int | None = None
    column: int | None = None
    rule: str | None = None  # ruff's "code" (e.g. "F821") or bandit's "test_id" (e.g. "B105")
    test_name: str | None = None  # bandit's human-readable test name; always None for ruff
    message: str = ""
    severity: str | None = None  # bandit: "high" | "medium" | "low", lowercased from issue_severity; ruff: always None
    confidence: str | None = None  # bandit: "high" | "medium" | "low", lowercased from issue_confidence; ruff: always None
    raw: dict = Field(default_factory=dict)


class StaticAnalysisResult(BaseModel):
    """One analyzer's full run result. `errors` are analyzer-level
    problems (unavailable, timed out, crashed, output unparseable) that
    make the WHOLE run untrustworthy; `warnings` are degraded-but-still-
    useful conditions (a tool's own per-file skip, findings truncated at
    the output cap) - the same errors-vs-limitations distinction
    code_review_scan.py already draws between files_skipped and
    limitations."""

    tool: str
    status: str = ANALYZER_STATUS_COMPLETED  # one of ANALYZER_STATUSES
    duration: float = 0.0
    findings: list[StaticAnalysisFinding] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
