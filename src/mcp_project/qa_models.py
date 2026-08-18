"""The QAReport model: test_project()'s final output shape.

Pydantic v2, matching every other models file in this project. Deliberately
plain dicts for the more free-form nested pieces (gaps, generated_tests) -
the same mix test_history.py (TestRun.failure) and investigation.py already
use, rather than over-modeling data that's already validated at its source
(test_gap_analysis.py, failure_classification.py).
"""

from pydantic import BaseModel, Field


class QAReport(BaseModel):
    project_id: str
    framework: str | None
    framework_confidence: str | None
    framework_evidence: list[str] = Field(default_factory=list)
    tests_detected: bool
    existing_test_files: int
    existing_run: dict | None = None
    tested_function_count: int
    untested_function_count: int
    gaps: list[dict] = Field(default_factory=list)
    generated_tests: list[dict] = Field(default_factory=list)
    coverage: dict | None = None
    regression_changed_files: list[str] = Field(default_factory=list)
    verdict: str
    recommendations: list[str] = Field(default_factory=list)
    duration: float
    notes: list[str] = Field(default_factory=list)
