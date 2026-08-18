"""The final output shape of an investigation, and the deterministic rule
that scores how confident we are in it.

Two Pydantic models here deliberately keep two things separate:
  - Evidence: something OBSERVED (a stack frame, a git change, a history
    comparison). Never a guess.
  - TestInvestigationResult.likely_cause: the ONE inference we allow
    ourselves to make, and only ever built by naming specific Evidence
    entries that support it - never invented from nothing.

score_confidence() is a plain, deterministic function - no LLM, no
guessing. Given the same evidence, it always returns the same answer,
which is what makes it possible to explain, trust, and unit-test.
"""

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """One fact the investigation directly observed."""

    type: str  # "stack_trace" | "git_change" | "history" | "source"
    description: str
    file: str | None = None
    line: int | None = None
    commit: str | None = None


class TestInvestigationResult(BaseModel):
    __test__ = False

    test: str
    test_file: str
    status: str
    failure: dict | None = None
    likely_cause: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    confidence: str  # "high" | "medium" | "low"
    classification: dict | None = None  # failure_classification.classify_failure()'s result, or None if not failed


def score_confidence(
    previous_passed: bool,
    commit_changed: bool,
    failure_file_in_changed_files: bool,
    failure_file_has_recent_changes: bool,
) -> str:
    """Deterministic confidence rule - see module docstring.

    HIGH:   we have a PRIOR PASSING run, the commit changed since then, AND
            the file the failure points to is one of the files that changed
            between that passing run and this failing one. This is the only
            case where we're comparing an observed before/after, not just a
            single snapshot.
    MEDIUM: the failure points to a source file that git shows was recently
            changed, but we don't have a clean prior-passing-run comparison
            to confirm the connection (e.g. no earlier run stored, or no
            commit info available).
    LOW:    everything else - e.g. only the stack trace is available, or
            the file the failure points to has no correlated git evidence
            at all. This is also the default when a test simply has no
            failure (nothing to have confidence about).
    """
    if previous_passed and commit_changed and failure_file_in_changed_files:
        return "high"
    if failure_file_has_recent_changes:
        return "medium"
    return "low"
