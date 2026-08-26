"""Phase 4: deterministic policy for whether a finding is worth spending
the AI-investigation/reproduction budget on.

No LLM decides this - project_investigation_orchestrator.py's whole
budget (MAX_AI_INVESTIGATIONS/MAX_REPRODUCTIONS) exists precisely because
a real project can have far more findings than can be sent to an LLM or
reproduced for real; which ones consume that budget must be a fixed,
auditable rule table, the same "deterministic gate in front of an
expensive resource" pattern qa_orchestrator.py already uses for test-gap
priority (test_gap_analysis.py) before ever calling an LLM to generate a
test.

Reproduction is gated on investigation (you cannot reproduce a hypothesis
that was never formed), but NOT on finding.location.file being set - that
check already exists in reproduction_engine.py's own reproducibility gate
(_reproduction_unavailable_reason), so this module doesn't duplicate it;
a finding with no location still gets reproduce=True from HERE, and
reproduction_engine.py itself reports UNAVAILABLE for it, exactly the
same as when it's called directly via verify_finding().
"""

from pydantic import BaseModel

from mcp_project.bug_investigation.finding_prioritizer import PRIORITY_CRITICAL, PRIORITY_HIGH, PRIORITY_MEDIUM
from mcp_project.bug_investigation.unified_models import CATEGORY_SECURITY, CATEGORY_STYLE, FINDING_SOURCE_TEST_FAILURE, UnifiedFinding


class InvestigationDecision(BaseModel):
    investigate: bool
    reproduce: bool
    reason: str


def decide(finding: UnifiedFinding, priority_tier: str) -> InvestigationDecision:
    """priority_tier is a FindingPriority.priority value (one of
    finding_prioritizer.PRIORITIES) - the caller has already scored the
    finding; this only decides what that score/category combination means
    for budget consumption. Rule order matters (first match wins), most
    specific/highest-signal rules first:

      1. CRITICAL/HIGH priority            -> investigate + reproduce
      2. security category                 -> investigate + reproduce
         (even if priority scoring alone didn't reach HIGH)
      3. test failure                      -> investigate + reproduce
      4. MEDIUM priority                    -> investigate + reproduce
      5. style category, severity ABOVE low -> investigate only (no
         reproduction - a style issue has no "expected exception" to
         verify by execution). This is the brief's "style warning:
         maybe" - turned into a concrete rule (severity threshold)
         rather than left fuzzy.
      6. style category, severity == low    -> skip (the brief's
         "formatting: no" - pure formatting/docstring/line-length rules
         are always mapped to severity="low" by finding_adapters.py's
         ruff table, so this deterministically separates "formatting
         noise" from a genuine style-ish code smell without needing a
         second category).
      7. everything else (LOW/INFO, no overriding category) -> skip
    """
    if priority_tier in (PRIORITY_CRITICAL, PRIORITY_HIGH):
        return InvestigationDecision(investigate=True, reproduce=True, reason=f"{priority_tier} priority")

    if finding.category == CATEGORY_SECURITY:
        return InvestigationDecision(investigate=True, reproduce=True, reason="security category")

    if finding.source == FINDING_SOURCE_TEST_FAILURE:
        return InvestigationDecision(investigate=True, reproduce=True, reason="test failure")

    if priority_tier == PRIORITY_MEDIUM:
        return InvestigationDecision(investigate=True, reproduce=True, reason="medium priority")

    if finding.category == CATEGORY_STYLE:
        if finding.severity == "low":
            return InvestigationDecision(investigate=False, reproduce=False, reason="low-severity style/formatting issue - not investigated")
        return InvestigationDecision(investigate=True, reproduce=False, reason="style issue above low severity - investigate only, not worth reproducing")

    return InvestigationDecision(investigate=False, reproduce=False, reason=f"{priority_tier} priority, no overriding category - skipped")


def decide_all(findings_with_priority: list[tuple[UnifiedFinding, str]]) -> list[InvestigationDecision]:
    return [decide(finding, tier) for finding, tier in findings_with_priority]
