"""Phase 4: data shapes for the project-wide investigation orchestrator
(project_investigation_orchestrator.py).

Every per-finding entry COMPOSES models that already exist rather than
re-describing them: UnifiedFinding (Phase 0/1), FindingPriority (this
phase's finding_prioritizer.py), AIInvestigationResult (Phase 2),
ReproductionResult/Verification (Phase 3). Nothing here duplicates a
field those models already own.
"""

from datetime import datetime

from pydantic import BaseModel, Field

from mcp_project.bug_investigation.ai_investigator import AIInvestigationResult
from mcp_project.bug_investigation.finding_prioritizer import FindingPriority
from mcp_project.bug_investigation.investigation_graph import InvestigationGraph
from mcp_project.bug_investigation.reproduction_models import ReproductionResult
from mcp_project.core.time_utils import IST
from mcp_project.bug_investigation.unified_models import UnifiedFinding, Verification

PROJECT_STATUS_COMPLETED = "COMPLETED"
PROJECT_STATUS_PARTIAL = "PARTIAL"
PROJECT_STATUS_FAILED = "FAILED"
PROJECT_STATUSES = (PROJECT_STATUS_COMPLETED, PROJECT_STATUS_PARTIAL, PROJECT_STATUS_FAILED)

# Phase 6 (item 10): the PERSISTED investigation ROW's own lifecycle -
# a distinct concept from PROJECT_STATUSES above (which is this report's
# OUTCOME, only ever set once, at the end) and from Verification/
# FixVerificationResult/UnifiedFinding status (different questions
# entirely - see those models' own docstrings for why they stay separate).
# CREATED/RUNNING exist because the DB row is written BEFORE investigate()
# finishes (so get_investigation() can observe an in-flight run, and a
# process crash mid-run leaves a row that is honestly RUNNING, not
# silently absent); COMPLETED/PARTIAL/FAILED are PROJECT_STATUSES' own
# three values, reused verbatim once the run actually finishes - not
# redefined under a second name.
INVESTIGATION_STATUS_CREATED = "CREATED"
INVESTIGATION_STATUS_RUNNING = "RUNNING"
INVESTIGATION_STATUSES = (INVESTIGATION_STATUS_CREATED, INVESTIGATION_STATUS_RUNNING, *PROJECT_STATUSES)

# Per finding-level entry (item 12) - VERIFIED_BUG/NOT_REPRODUCED/
# INCONCLUSIVE/VERIFICATION_FAILED are Verification's own existing status
# values (Phase 3), reused verbatim, never re-derived under a new name.
# AI_ONLY and UNINVESTIGATED are new, added HERE because they describe a
# state Verification never represents (no reproduction was even
# attempted) - Verification only exists once reproduction runs.
RESULT_CATEGORY_VERIFIED_BUG = "VERIFIED_BUG"
RESULT_CATEGORY_NOT_REPRODUCED = "NOT_REPRODUCED"
RESULT_CATEGORY_INCONCLUSIVE = "INCONCLUSIVE"
RESULT_CATEGORY_VERIFICATION_FAILED = "VERIFICATION_FAILED"
RESULT_CATEGORY_AI_ONLY = "AI_ONLY"
RESULT_CATEGORY_UNINVESTIGATED = "UNINVESTIGATED"
RESULT_CATEGORIES = (
    RESULT_CATEGORY_VERIFIED_BUG,
    RESULT_CATEGORY_NOT_REPRODUCED,
    RESULT_CATEGORY_INCONCLUSIVE,
    RESULT_CATEGORY_VERIFICATION_FAILED,
    RESULT_CATEGORY_AI_ONLY,
    RESULT_CATEGORY_UNINVESTIGATED,
)


class ProjectFindingEntry(BaseModel):
    finding: UnifiedFinding
    priority: FindingPriority
    ai_investigation: AIInvestigationResult | None = None
    reproduction: ReproductionResult | None = None
    verification: Verification | None = None
    result_category: str = RESULT_CATEGORY_UNINVESTIGATED  # one of RESULT_CATEGORIES
    decision_reason: str = ""  # investigation_policy.InvestigationDecision.reason, kept for traceability
    reused_from_investigation_id: str | None = None  # Phase 6 item 9: set when this entry's ai_investigation/reproduction/verification were carried over from a prior investigation instead of re-run - see project_investigation_orchestrator._resolve_reuse


class ProjectInvestigationReport(BaseModel):
    project_id: str
    investigation_id: str = ""  # Phase 6 item 5: stable "INV-<id>" - set by the orchestrator, persisted, and what list_investigations/get_investigation/get_finding_history key off of
    previous_investigation_id: str | None = None  # Phase 6 item 9: set when this run was requested as a re-investigation
    status: str = PROJECT_STATUS_COMPLETED  # one of PROJECT_STATUSES
    started_at: datetime = Field(default_factory=lambda: datetime.now(IST))
    completed_at: datetime | None = None
    duration: float = 0.0

    files_scanned: int = 0
    findings_detected: int = 0
    findings_after_deduplication: int = 0
    findings_selected: int = 0
    ai_investigated: int = 0
    reproduction_attempted: int = 0
    verified_bugs: int = 0
    not_reproduced: int = 0
    inconclusive: int = 0
    verification_failed: int = 0

    unavailable_components: list[str] = Field(default_factory=list)
    findings: list[ProjectFindingEntry] = Field(default_factory=list)
    summary: str = ""

    stage_durations: dict[str, float] = Field(default_factory=dict)  # item 18: per-stage timing
    graph: InvestigationGraph = Field(default_factory=InvestigationGraph)  # item 11: reused graph model, not a second implementation
    limitations: list[str] = Field(default_factory=list)
