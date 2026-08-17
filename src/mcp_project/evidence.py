"""Shared evidence and confidence-scoring model, used by ML experiment
investigation (Step 5) and available for future investigation domains.

Step 3's investigation.py (Evidence/score_confidence) and Step 4's
bug_models.py (BugEvidence) each grew their own evidence shape while their
own domain was being built - a reasonable, standard bit of scope
discipline at the time (avoid designing for hypothetical future domains).
Looking at all three side by side now that a third domain (ML) needs the
same thing, the shape is genuinely identical: a typed fact, a source, a
description, a confidence label, optional file/line/commit/timestamp. This
module is where that gets generalized.

Deliberately NOT retrofitted onto Steps 3/4: their existing Evidence/
BugEvidence models are already shipped, tested, and working. Migrating
them for the sake of DRY purity would touch stable code for no functional
gain and risk regressions in two already-working investigation engines.
Step 5 uses this shared model going forward; a future cleanup pass could
migrate Steps 3/4 onto it, but that's a deliberate choice to make later,
not a side effect of building Step 5.

Step 6 extends this same class (not a new one) with id/title/project_id/
metadata/evidence_kind - every new field defaults to something safe, so
every existing `Evidence(type=..., source=..., description=...)` call in
ml_service.py from Step 5 keeps working completely unchanged.
"""

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """One fact an investigation directly observed - never a guess.

    evidence_kind is the machine-checkable version of that promise:
    "observed" (the default - a raw fact) vs. "inferred" (something derived
    from other evidence, e.g. a Finding that itself got turned into
    Evidence for a higher-level conclusion). Confidence here answers "how
    sure are we this observation is meaningful" (possible/likely) - a
    DIFFERENT question from a Finding's or Conclusion's confidence
    (high/medium/low), which answers "how sure are we in the conclusion."
    Don't conflate the two scales.
    """

    id: str | None = None
    type: str
    source: str
    title: str | None = None
    description: str
    project_id: str | None = None
    confidence: str = "possible"
    evidence_kind: str = "observed"  # "observed" | "inferred"
    timestamp: str | None = None
    file: str | None = None
    line: int | None = None
    commit: str | None = None
    metadata: dict = Field(default_factory=dict)


def score_confidence(strong_signals: int, supporting_signals: int) -> str:
    """Deterministic, domain-agnostic confidence scoring - no LLM.

      HIGH:    2 or more independent strong signals agree.
      MEDIUM:  1 strong signal, corroborated by at least 1 supporting signal.
      LOW:     exactly one signal total (strong or supporting) and nothing else.
      UNKNOWN: no signals at all.

    What counts as "strong" vs. "supporting" is decided by the caller for
    its own domain (e.g. for ML: "a metric regressed AND traces to a
    specific changed file" is strong; "a parameter merely differs" is
    supporting) - this function only does the counting and thresholding.
    """
    if strong_signals >= 2:
        return "high"
    if strong_signals >= 1 and supporting_signals >= 1:
        return "medium"
    if strong_signals >= 1 or supporting_signals >= 1:
        return "low"
    return "unknown"
