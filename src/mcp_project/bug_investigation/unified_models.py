"""Phase 0: shared domain shapes that the three existing bug-finding
pipelines (bug_service.py, code_review_scan.py, investigation_engine.py)
can all be adapted INTO, without changing any of them.

This module does not replace BugInvestigationReport, CodeScanReport,
Investigation, or evidence.Evidence - those keep shipping exactly as they
do today, and every existing MCP tool keeps returning exactly what it
always did (see finding_adapters.py's module docstring). UnifiedFinding is
an additional, internal-only representation that BugInvestigationCoordinator
builds FROM those existing reports, the same "adapter over stable code"
approach investigation_engine.py already used for Steps 3/4/5 in
investigators.py.

Evidence itself is NOT redefined here. evidence.Evidence (id/type/source/
title/description/project_id/confidence/evidence_kind/timestamp/file/line/
commit/metadata) already covers every evidence shape this phase needs -
source code, test result/failure, stack trace, git diff/commit, static
analyzer result, log, ML evidence, configuration - via its generic `type`/
`metadata` fields, the same way it already covers Step 5's ML evidence
today. Introducing a second Evidence class would just be two shapes for
the same fact; this module imports and reuses the existing one.

Two DIFFERENT confidence scales are in play, and this module keeps them
distinct on purpose (see evidence.py's own docstring, which already makes
this exact distinction for Evidence vs. Finding/Conclusion):
  - Evidence.confidence:      "possible" | "likely"      - how sure we are
    a single observed fact is meaningful.
  - UnifiedFinding.confidence: "high" | "medium" | "low" | "unknown" - how
    sure we are in the finding's conclusion, the same scale
    investigation_models.Finding and bug_models.RootCauseAssessment
    already use.

Bug STATUS and VERIFICATION status are also kept separate fields, per
Phase 0's explicit instruction not to conflate them: status is this
pipeline's own claim about whether something is a bug; verification_status
is whether that claim was independently checked (re-running a test,
applying a fix, etc.) - nothing in Phase 0 sets verification_status to
anything other than NOT_VERIFIED, since no verification step exists yet.
No adapter in this phase is ever allowed to emit CONFIRMED_BUG: every
pipeline that exists today is correlation/heuristic-based (keyword
matching, regex patterns, an LLM's read of source text) - none of them
independently PROVE a bug by re-executing anything. Reserving
CONFIRMED_BUG for a future verification step (or an explicit human/manual
finding) keeps this model from silently overstating what today's
pipelines can actually establish.
"""

from datetime import datetime

from pydantic import BaseModel, Field

from mcp_project.bug_investigation.evidence import Evidence
from mcp_project.core.time_utils import IST

# --- Finding status: this pipeline's own claim, never independently proven yet ---
FINDING_STATUS_POTENTIAL_ISSUE = "POTENTIAL_ISSUE"
FINDING_STATUS_PROBABLE_BUG = "PROBABLE_BUG"
FINDING_STATUS_CONFIRMED_BUG = "CONFIRMED_BUG"
FINDING_STATUS_NOT_A_BUG = "NOT_A_BUG"
FINDING_STATUS_UNCERTAIN = "UNCERTAIN"
FINDING_STATUSES = (
    FINDING_STATUS_POTENTIAL_ISSUE,
    FINDING_STATUS_PROBABLE_BUG,
    FINDING_STATUS_CONFIRMED_BUG,
    FINDING_STATUS_NOT_A_BUG,
    FINDING_STATUS_UNCERTAIN,
)

# --- Verification status: whether the status claim above was independently checked ---
VERIFICATION_STATUS_NOT_VERIFIED = "NOT_VERIFIED"
VERIFICATION_STATUS_REPRODUCED = "REPRODUCED"
VERIFICATION_STATUS_NOT_REPRODUCED = "NOT_REPRODUCED"
VERIFICATION_STATUS_VERIFIED_FIXED = "VERIFIED_FIXED"
VERIFICATION_STATUS_VERIFICATION_FAILED = "VERIFICATION_FAILED"
VERIFICATION_STATUS_NOT_APPLICABLE = "NOT_APPLICABLE"
# Added in Phase 3 (bug_reproduction/reproduction_engine.py): the two
# verdicts an actual reproduction attempt can reach that none of the
# original six values already covered - a real execution either confirms
# the hypothesis (VERIFIED_BUG) or something happened but doesn't clearly
# settle the question either way (INCONCLUSIVE, e.g. the test failed with
# an unrelated error, or reproduced a failure that doesn't correspond to
# the finding's own file/function). Purely additive: every existing value
# above is unchanged and still means exactly what it always did.
VERIFICATION_STATUS_VERIFIED_BUG = "VERIFIED_BUG"
VERIFICATION_STATUS_INCONCLUSIVE = "INCONCLUSIVE"
VERIFICATION_STATUSES = (
    VERIFICATION_STATUS_NOT_VERIFIED,
    VERIFICATION_STATUS_REPRODUCED,
    VERIFICATION_STATUS_NOT_REPRODUCED,
    VERIFICATION_STATUS_VERIFIED_FIXED,
    VERIFICATION_STATUS_VERIFICATION_FAILED,
    VERIFICATION_STATUS_NOT_APPLICABLE,
    VERIFICATION_STATUS_VERIFIED_BUG,
    VERIFICATION_STATUS_INCONCLUSIVE,
)

# --- Finding source: which pipeline produced it. The six the brief asked
# for, plus "symptom_investigation" for bug_service.py's free-text-symptom
# pipeline - the brief's own target architecture diagram lists "Symptom
# Investigation" as its own distinct box alongside "Bug Scanner", so
# collapsing it into "bug_scan" or "test_failure" (the closest of the six)
# would misrepresent it, since bug_service.investigate() itself already
# blends code/test/git/log evidence into ONE assessment.  The brief's list
# of six was stated as a minimum ("should support at minimum"), so adding
# this 7th value is additive, not a deviation.
FINDING_SOURCE_BUG_SCAN = "bug_scan"
FINDING_SOURCE_STATIC_ANALYSIS = "static_analysis"
FINDING_SOURCE_TEST_FAILURE = "test_failure"
FINDING_SOURCE_GIT_ANALYSIS = "git_analysis"
FINDING_SOURCE_MANUAL = "manual"
FINDING_SOURCE_ML_ANALYSIS = "ml_analysis"
FINDING_SOURCE_SYMPTOM_INVESTIGATION = "symptom_investigation"
FINDING_SOURCES = (
    FINDING_SOURCE_BUG_SCAN,
    FINDING_SOURCE_STATIC_ANALYSIS,
    FINDING_SOURCE_TEST_FAILURE,
    FINDING_SOURCE_GIT_ANALYSIS,
    FINDING_SOURCE_MANUAL,
    FINDING_SOURCE_ML_ANALYSIS,
    FINDING_SOURCE_SYMPTOM_INVESTIGATION,
)

# --- Finding-level confidence: a CONCLUSION's confidence, distinct from
# Evidence.confidence (possible/likely) - see module docstring.
FINDING_CONFIDENCE_LEVELS = ("high", "medium", "low", "unknown")

# --- Category taxonomy (Phase 1): a small, deterministic vocabulary for
# `UnifiedFinding.category`, established for real static-analysis findings
# (see finding_adapters.py's ruff/bandit rule-to-category mapping tables).
# Phase 0's three existing pipelines (bug_service/code_review_scan/
# investigation_engine) each still use their OWN category values
# ("root_cause_candidate", "bug"/"security"/"reliability", "code_change",
# etc.) - deliberately untouched here per "do not modify the existing bug
# investigation pipeline unnecessarily". Reconciling every pipeline onto
# ONE taxonomy is future work; this is the vocabulary new static-analysis
# adapters use starting now.
CATEGORY_SECURITY = "security"
CATEGORY_BUG = "bug"
CATEGORY_RELIABILITY = "reliability"
CATEGORY_PERFORMANCE = "performance"
CATEGORY_STYLE = "style"
CATEGORY_MAINTAINABILITY = "maintainability"
CATEGORY_TYPE = "type"
CATEGORY_DEPENDENCY = "dependency"
CATEGORY_CONFIGURATION = "configuration"
CATEGORIES = (
    CATEGORY_SECURITY,
    CATEGORY_BUG,
    CATEGORY_RELIABILITY,
    CATEGORY_PERFORMANCE,
    CATEGORY_STYLE,
    CATEGORY_MAINTAINABILITY,
    CATEGORY_TYPE,
    CATEGORY_DEPENDENCY,
    CATEGORY_CONFIGURATION,
)

# str fields below are deliberately plain `str`, not Pydantic Literal, for
# the exact reason investigation_models.py already documents: every value
# is assigned internally by adapters/coordinators, never taken verbatim
# from external/user input, so a schema-level enum would enforce a rule
# nothing can actually violate. The controlled vocabulary above plus tests
# asserting only these values appear is this project's established
# alternative (see investigation_models.py's own docstring).


class Location(BaseModel):
    """Where a finding was observed. Every field is optional - a finding
    with no located line (e.g. a whole-file dependency issue, or a
    bug_service assessment with no stack-trace evidence) still needs a
    Location, just an empty one, never a guessed line."""

    file: str | None = None
    line: int | None = None
    column: int | None = None
    function: str | None = None
    class_name: str | None = None  # "class" in the brief; reserved word in Python


class UnifiedFinding(BaseModel):
    """The shared finding representation every pipeline's output gets
    adapted into (see finding_adapters.py). `related_*` are flat lists
    (not a nested sub-object) to match this project's established model
    style - see BugInvestigationReport/CodeScanReport/QAReport, all flat
    pydantic models with descriptive field names rather than nested
    "groups" of fields."""

    finding_id: str
    category: str
    title: str
    description: str
    severity: str = "low"  # "critical" | "high" | "medium" | "low" - matches bug_scan_models.CodeFinding's scale
    status: str = FINDING_STATUS_UNCERTAIN  # one of FINDING_STATUSES
    confidence: str = "unknown"  # one of FINDING_CONFIDENCE_LEVELS

    location: Location = Field(default_factory=Location)
    evidence: list[Evidence] = Field(default_factory=list)

    related_files: list[str] = Field(default_factory=list)
    related_tests: list[str] = Field(default_factory=list)
    related_commits: list[str] = Field(default_factory=list)

    source: str = FINDING_SOURCE_MANUAL  # one of FINDING_SOURCES
    verification_status: str = VERIFICATION_STATUS_NOT_VERIFIED  # one of VERIFICATION_STATUSES

    metadata: dict = Field(default_factory=dict)  # e.g. {"merged_from": [...]} after dedup


class Hypothesis(BaseModel):
    """Reserved for a future AI-investigation phase: an LLM-synthesized
    narrative explanation spanning one or more UnifiedFindings' evidence.
    Defined now so the shape exists and later phases don't need to change
    UnifiedBugReport again - NOT populated by anything in Phase 0."""

    hypothesis_id: str
    finding_ids: list[str] = Field(default_factory=list)
    statement: str
    confidence: str = "unknown"  # one of FINDING_CONFIDENCE_LEVELS
    supporting_evidence: list[Evidence] = Field(default_factory=list)
    generated_by: str = "ai"


class Verification(BaseModel):
    """Reserved in Phase 0 for a future verification phase; populated
    starting in Phase 3 by reproduction_engine.py, which re-runs a
    generated reproduction test in an isolated workspace (method=
    "reproduction_test") and sets status based on ACTUAL execution -
    never from AI confidence alone (see reproduction_engine.py's module
    docstring). UnifiedFinding.verification_status itself is still never
    written back to by anything - a Verification is a separate report
    referencing finding_id, not a mutation of the finding."""

    verification_id: str
    finding_id: str
    status: str = VERIFICATION_STATUS_NOT_VERIFIED  # one of VERIFICATION_STATUSES
    method: str | None = None  # e.g. "test_rerun" | "sandbox_patch" | "manual" - not implemented yet
    result_description: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    verified_at: datetime | None = None


class UnifiedBugReport(BaseModel):
    """The eventual single report shape findings/hypotheses/verifications
    compose into (see Phase 0 brief, section 13). Internal-only in Phase 0:
    no MCP tool returns this yet - see finding_adapters.py and
    bug_investigation_coordinator.py for why that's deliberate."""

    report_id: str
    project_id: str
    findings: list[UnifiedFinding] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    verifications: list[Verification] = Field(default_factory=list)
    summary: str = ""
    limitations: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(IST))
