"""Phase 4: deterministic finding prioritization for
project_investigation_orchestrator.py.

Point-based scoring, no LLM anywhere - the same "deterministic, no AI"
discipline this project has used for every scoring decision since
failure_classification.classify_failure() and evidence.score_confidence().
A project can contain hundreds of findings; deciding which ones are worth
spending the AI-investigation/reproduction budget on must be reproducible
and auditable, not a model's mood on a given run.

Factors considered (each contributes independently, then summed):
  - severity (finding.severity: critical/high/medium/low)
  - status (finding.status: the FINDING_STATUS_* vocabulary)
  - confidence (finding.confidence: high/medium/low/unknown)
  - security category (finding.category == CATEGORY_SECURITY)
  - test failure (finding.source == FINDING_SOURCE_TEST_FAILURE)
  - recent Git change (finding.related_commits is non-empty)
  - source code vs test code (finding.location.file matches a test-file
    naming convention - reuses test_discovery.py's own regexes, not a
    second definition of "looks like a test file")
  - duplicate count (finding.metadata["merged_from"] from finding_dedup.py -
    more independent pipelines agreeing on the same finding is itself a
    corroborating signal, capped so one heavily-duplicated low-severity
    finding can't out-rank a single high-severity one)
"""

from pydantic import BaseModel, Field

from mcp_project.testing.test_discovery import JS_TEST_FILE_RE, PY_TEST_FILE_RE
from mcp_project.bug_investigation.unified_models import CATEGORY_SECURITY, FINDING_SOURCE_TEST_FAILURE, UnifiedFinding

PRIORITY_CRITICAL = "CRITICAL"
PRIORITY_HIGH = "HIGH"
PRIORITY_MEDIUM = "MEDIUM"
PRIORITY_LOW = "LOW"
PRIORITY_INFO = "INFO"
PRIORITIES = (PRIORITY_CRITICAL, PRIORITY_HIGH, PRIORITY_MEDIUM, PRIORITY_LOW, PRIORITY_INFO)

# --- scoring table (documented, per the brief's own instruction) ---
_SEVERITY_POINTS = {"critical": 40, "high": 30, "medium": 15, "low": 5}
_STATUS_POINTS = {"CONFIRMED_BUG": 30, "PROBABLE_BUG": 20, "POTENTIAL_ISSUE": 10, "UNCERTAIN": 0, "NOT_A_BUG": -50}
_CONFIDENCE_POINTS = {"high": 15, "medium": 8, "low": 3, "unknown": 0}
_SECURITY_CATEGORY_BONUS = 20
_TEST_FAILURE_BONUS = 25
_RECENT_GIT_CHANGE_BONUS = 10
_SOURCE_CODE_BONUS = 5  # non-test-file location; test-code findings get 0 here, never a penalty
_DUPLICATE_POINTS_PER_EXTRA_SOURCE = 5
_MAX_DUPLICATE_BONUS = 15

# --- tier thresholds ---
_CRITICAL_THRESHOLD = 80
_HIGH_THRESHOLD = 50
_MEDIUM_THRESHOLD = 25
_LOW_THRESHOLD = 5


class FindingPriority(BaseModel):
    finding_id: str
    priority: str  # one of PRIORITIES
    score: int
    reasons: list[str] = Field(default_factory=list)


def _looks_like_test_file(file: str | None) -> bool:
    if not file:
        return False
    name = file.rsplit("/", 1)[-1]
    return bool(PY_TEST_FILE_RE.match(name) or JS_TEST_FILE_RE.match(name))


def prioritize(finding: UnifiedFinding) -> FindingPriority:
    """Pure function: same finding in, same FindingPriority out, always -
    no randomness, no wall-clock dependence, no LLM call."""
    score = 0
    reasons: list[str] = []

    severity_points = _SEVERITY_POINTS.get(finding.severity, 0)
    if severity_points:
        score += severity_points
        reasons.append(f"severity={finding.severity} (+{severity_points})")

    status_points = _STATUS_POINTS.get(finding.status, 0)
    if status_points:
        score += status_points
        reasons.append(f"status={finding.status} ({'+' if status_points >= 0 else ''}{status_points})")

    confidence_points = _CONFIDENCE_POINTS.get(finding.confidence, 0)
    if confidence_points:
        score += confidence_points
        reasons.append(f"confidence={finding.confidence} (+{confidence_points})")

    if finding.category == CATEGORY_SECURITY:
        score += _SECURITY_CATEGORY_BONUS
        reasons.append(f"security category (+{_SECURITY_CATEGORY_BONUS})")

    if finding.source == FINDING_SOURCE_TEST_FAILURE:
        score += _TEST_FAILURE_BONUS
        reasons.append(f"test failure (+{_TEST_FAILURE_BONUS})")

    if finding.related_commits:
        score += _RECENT_GIT_CHANGE_BONUS
        reasons.append(f"recently changed in git (+{_RECENT_GIT_CHANGE_BONUS})")

    if not _looks_like_test_file(finding.location.file):
        score += _SOURCE_CODE_BONUS
        reasons.append(f"application source code, not a test file (+{_SOURCE_CODE_BONUS})")

    merged_from = finding.metadata.get("merged_from")
    if isinstance(merged_from, list) and len(merged_from) > 1:
        extra_sources = len(merged_from) - 1
        duplicate_bonus = min(extra_sources * _DUPLICATE_POINTS_PER_EXTRA_SOURCE, _MAX_DUPLICATE_BONUS)
        score += duplicate_bonus
        reasons.append(f"corroborated by {extra_sources} additional source(s) (+{duplicate_bonus})")

    return FindingPriority(finding_id=finding.finding_id, priority=_tier_for(score), score=score, reasons=reasons)


def _tier_for(score: int) -> str:
    if score >= _CRITICAL_THRESHOLD:
        return PRIORITY_CRITICAL
    if score >= _HIGH_THRESHOLD:
        return PRIORITY_HIGH
    if score >= _MEDIUM_THRESHOLD:
        return PRIORITY_MEDIUM
    if score >= _LOW_THRESHOLD:
        return PRIORITY_LOW
    return PRIORITY_INFO


def prioritize_all(findings: list[UnifiedFinding]) -> list[FindingPriority]:
    """Same order as the input list - callers that want a ranked order
    sort the (finding, priority) pairs themselves; this stays a pure
    scoring pass, no ordering opinion of its own."""
    return [prioritize(f) for f in findings]
