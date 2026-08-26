"""test_project(): the AI QA/Test Engineer entry point.

Deliberately thin - every stage below is a call into an already
independently-tested module (test_service, source_analysis,
test_gap_analysis, test_generation). This module's only job is sequencing
them in the right order and assembling the final QAReport.

Per Part 34 of the original spec: never claim a project is "fully tested".
Report what was discovered, tested, generated, passed, failed, and what
remains unknown - every field here traces back to a real tool result,
nothing is asserted without evidence behind it.
"""

import time
from pathlib import Path
from typing import Callable

from mcp_project.core import llm_client
from mcp_project.testing import test_discovery, test_gap_analysis, test_generation, test_service
from mcp_project.testing.qa_models import QAReport
from mcp_project.testing.test_history import TestRunStore

DEFAULT_MAX_GENERATED_TESTS = 10

_NO_OP_PROGRESS: Callable[[str], None] = lambda msg: None  # noqa: E731
_NEVER_CANCEL: Callable[[], bool] = lambda: False  # noqa: E731


def run_qa_workflow(
    root: Path,
    project_id: str,
    store: TestRunStore,
    generate_missing_tests: bool = True,
    max_generated_tests: int = DEFAULT_MAX_GENERATED_TESTS,
    dry_run: bool = False,
    timeout: int = 60,
    model: str = llm_client.DEFAULT_MODEL,
    provider: str = llm_client.PROVIDER_OLLAMA,
    progress: Callable[[str], None] = _NO_OP_PROGRESS,
    should_cancel: Callable[[], bool] = _NEVER_CANCEL,
) -> QAReport:
    """progress(message) is called at each meaningful step - built for the
    "Run Tests" web panel to show live status instead of one opaque wait.
    should_cancel() is checked between steps (never mid-subprocess-call -
    an in-flight pytest run or LLM call can't be interrupted cleanly, only
    the NEXT one can be skipped) - a cancelled run still returns a real
    QAReport (verdict="CANCELLED") reflecting whatever completed, never a
    bare exception."""
    start = time.monotonic()
    notes: list[str] = []
    framework = None
    discovery = {"confidence": None, "evidence": [], "tests_detected": False, "test_files": []}
    existing_run = None
    gap_report = {"tested_count": 0, "untested_count": 0, "gaps": []}
    generated_tests: list[dict] = []
    coverage = None

    def _report(verdict_override: str | None = None) -> QAReport:
        regression_changed_files = sorted({g["file"] for g in gap_report["gaps"] if g.get("regression_risk")})
        verdict = verdict_override or _verdict(existing_run, generated_tests, gap_report)
        return QAReport(
            project_id=project_id, framework=framework, framework_confidence=discovery.get("confidence"),
            framework_evidence=discovery.get("evidence", []), tests_detected=discovery["tests_detected"],
            existing_test_files=len(discovery["test_files"]), existing_run=existing_run,
            tested_function_count=gap_report["tested_count"], untested_function_count=gap_report["untested_count"],
            gaps=gap_report["gaps"], generated_tests=generated_tests, coverage=coverage,
            regression_changed_files=regression_changed_files, verdict=verdict,
            recommendations=_recommendations(gap_report, generated_tests, coverage),
            duration=round(time.monotonic() - start, 2), notes=notes,
        )

    progress("Detecting test framework...")
    discovery = test_discovery.discover_tests(root)
    framework = discovery["framework"]
    progress(f"Framework: {framework or 'none detected'} (confidence: {discovery.get('confidence') or 'n/a'})")

    if should_cancel():
        notes.append("cancelled after framework detection")
        return _report("CANCELLED")

    if discovery["tests_detected"]:
        progress("Running existing tests...")
        existing_run = test_service.run_suite(root, project_id, store, timeout=timeout)
        progress(f"Existing tests: {existing_run['passed']} passed, {existing_run['failed']} failed, {existing_run['skipped']} skipped")
    else:
        notes.append("no existing tests were found for this project")

    if should_cancel():
        notes.append("cancelled after running existing tests")
        return _report("CANCELLED")

    progress("Analyzing source code for test gaps...")
    if framework == "Jest":
        notes.append("gap analysis currently covers Python source only - JS/TS gap analysis is out of scope")
    else:
        gap_report = test_gap_analysis.analyze_gaps(root)
    progress(f"{gap_report['tested_count']} function(s) covered, {gap_report['untested_count']} untested")

    # discover_tests() only assigns a framework once test FILES already
    # exist by naming convention - a project with real source but ZERO
    # tests (the exact "no tests yet" scenario this whole workflow exists
    # for) would otherwise never get analyzed at all. Default to pytest
    # (the same "superset runner" default test_discovery.py itself uses
    # once real test-file conventions ARE present) whenever there's actual
    # Python source to generate tests for.
    generation_framework = framework or ("pytest" if gap_report["gaps"] or gap_report["tested_count"] else None)

    if generation_framework is None:
        return QAReport(
            project_id=project_id, framework=framework, framework_confidence=discovery.get("confidence"),
            framework_evidence=discovery.get("evidence", []), tests_detected=False, existing_test_files=0,
            existing_run=None, tested_function_count=0, untested_function_count=0, gaps=[], generated_tests=[],
            coverage=None, regression_changed_files=[], verdict="NO SUPPORTED FRAMEWORK DETECTED",
            recommendations=["add a requirements.txt/pyproject.toml/package.json declaring pytest, unittest, or Jest"],
            duration=round(time.monotonic() - start, 2), notes=notes,
        )
    if framework is None:
        notes.append("no test framework configuration found yet - defaulting to pytest for generated tests")

    if should_cancel():
        notes.append("cancelled after gap analysis")
        return _report("CANCELLED")

    if dry_run:
        notes.append("dry_run=True - analysis only, no tests were generated or executed")
    elif generate_missing_tests and gap_report["gaps"]:
        # gap_report["gaps"] is already priority-sorted (high, then medium,
        # then low) - taking the first N naturally spends the generation
        # budget on the most important gaps first, while still generating
        # SOMETHING when nothing happens to be "high" (e.g. no auth/payment/
        # route keyword matched, but it's still real, uncovered logic).
        # Only true LOW-priority gaps (Part 15's "simple getter" case) are
        # skipped outright - never worth an LLM call.
        candidates = [g for g in gap_report["gaps"] if g["priority"] != "low"][:max_generated_tests]
        skipped = len([g for g in gap_report["gaps"] if g["priority"] != "low"]) - len(candidates)
        if skipped > 0:
            notes.append(f"{skipped} additional gap(s) were not generated (max_generated_tests={max_generated_tests})")
        low_priority_count = sum(1 for g in gap_report["gaps"] if g["priority"] == "low")
        if low_priority_count:
            notes.append(f"{low_priority_count} low-priority gap(s) (e.g. trivial getters) were not generated - not worth an LLM call")

        for i, gap in enumerate(candidates, start=1):
            if should_cancel():
                notes.append(f"cancelled before generating test {i}/{len(candidates)}")
                return _report("CANCELLED")
            progress(f"Generating test {i}/{len(candidates)} for {gap['name']}...")
            try:
                outcome = test_generation.generate_validate_and_run(
                    root, project_id, store, gap, generation_framework, model=model, provider=provider, timeout=timeout
                )
                generated_tests.append({"gap_name": gap["name"], **outcome})
                progress(f"Test {i}/{len(candidates)} ({gap['name']}): {outcome.get('status')}")
            except Exception as e:  # an LLM/network failure shouldn't abort the whole report
                generated_tests.append({"gap_name": gap["name"], "status": "generation_failed", "error": str(e)})
                progress(f"Test {i}/{len(candidates)} ({gap['name']}): generation failed - {e}")

    if not dry_run and generation_framework in ("pytest", "unittest"):
        if should_cancel():
            notes.append("cancelled before coverage measurement")
            return _report("CANCELLED")
        progress("Measuring coverage...")
        try:
            coverage_run = test_service.run_suite(root, project_id, store, timeout=timeout, measure_coverage=True)
            coverage = coverage_run.get("coverage")
        except test_service.test_executor.TestExecutionError:
            pass
        if coverage is None:
            notes.append("coverage measurement was not available for this run (pytest-cov not installed, or nothing to install into)")

    report = _report()
    progress(f"Done. Verdict: {report.verdict}")
    return report


def _verdict(existing_run: dict | None, generated_tests: list[dict], gap_report: dict) -> str:
    existing_failed = existing_run["failed"] if existing_run else 0
    generated_failed = sum(1 for g in generated_tests if g.get("status") == "failed")

    if existing_run is None and not generated_tests:
        return "NO TESTS - ANALYSIS ONLY"
    if existing_failed or generated_failed:
        return "PARTIALLY PASSING"
    if gap_report["untested_count"] == 0:
        return "PASSING"
    return "PASSING WITH KNOWN GAPS"


def _recommendations(gap_report: dict, generated_tests: list[dict], coverage: dict | None) -> list[str]:
    recs = []
    generated_names = {t["gap_name"] for t in generated_tests}
    remaining_high = [g for g in gap_report["gaps"] if g["priority"] == "high" and g["name"] not in generated_names]
    if remaining_high:
        recs.append(f"{len(remaining_high)} high-priority function(s) still have no test coverage")

    app_bugs = [t for t in generated_tests if ((t.get("classification") or {}).get("classification")) == "APPLICATION_FAILURE"]
    if app_bugs:
        names = ", ".join(t["gap_name"] for t in app_bugs)
        recs.append(f"generated tests found a likely application bug in: {names} - review before relying on this code")

    if coverage and coverage.get("line_coverage_percent") is not None and coverage["line_coverage_percent"] < 60:
        recs.append(
            f"line coverage is {coverage['line_coverage_percent']}% - coverage is a floor, not a quality "
            "guarantee, but this is low"
        )
    return recs
