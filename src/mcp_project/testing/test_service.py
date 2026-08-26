"""The Test Investigation Service - the orchestrator every Step 3 MCP tool
delegates to.

This module is where Test Discovery, Test Execution, Failure Analysis,
Test History, and (via git_inspector/file_reader) Codebase + Git
Investigation all get called in the right order. It knows nothing about
MCP - it takes a plain `root: Path` (always obtained by the caller from
ProjectRegistry.get(), same isolation guarantee as every module before it)
plus a TestRunStore, and returns plain dicts / Pydantic models.

Nothing here duplicates Step 1/2 logic: discovery reuses test_discovery.py,
execution reuses test_executor.py, and every git/codebase question is
answered by calling git_inspector.py / file_reader.py directly.
"""

from pathlib import Path

from mcp_project.bug_investigation import failure_classification, failure_parser
from mcp_project.code_investigation import git_inspector
from mcp_project.testing import test_authoring, test_discovery, test_executor
from mcp_project.bug_investigation.investigation import Evidence, TestInvestigationResult, score_confidence
from mcp_project.code_investigation.security import PathSecurityError, resolve_within_project
from mcp_project.testing.test_history import TestCaseResult, TestRun, TestRunStore

DEFAULT_TIMEOUT_SECONDS = 60
MAX_TIMEOUT_SECONDS = 300
MAX_OUTPUT_RETURN_CHARS = 20_000
HISTORY_LOOKBACK_COMMITS = 5


# --- discovery (thin passthroughs + response shaping) ---


def discover(root: Path) -> dict:
    return test_discovery.discover_tests(root)


def list_files(root: Path) -> list[str]:
    return test_discovery.list_test_files(root)


def list_cases(root: Path, test_file: str) -> dict:
    return {"test_file": test_file, "test_cases": test_discovery.list_test_cases(root, test_file)}


def get_case(root: Path, test_file: str, test_name: str) -> dict:
    case = test_discovery.get_test_case(root, test_file, test_name)
    framework = test_discovery.discover_tests(root)["framework"]
    return {**case, "framework": framework}


# --- execution ---


def run_single(root: Path, project_id: str, store: TestRunStore, test_file: str, test_name: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> dict:
    run = _execute(root, project_id, store, "test", test_file, test_name, _clamp_timeout(timeout))
    result = {
        "run_id": run.run_id,
        "status": run.status,
        "exit_code": run.exit_code,
        "duration": run.duration,
        "stdout": run.stdout,
        "stderr": run.stderr,
        "timestamp": run.timestamp.isoformat(),
    }
    if run.environment_setup is not None:
        result["environment_setup"] = run.environment_setup
    return result


def run_file(root: Path, project_id: str, store: TestRunStore, test_file: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> dict:
    run = _execute(root, project_id, store, "file", test_file, None, _clamp_timeout(timeout))
    failures = [c.model_dump() for c in run.cases if c.status == "failed"]
    result = {
        "run_id": run.run_id,
        "status": run.status,
        "passed": run.passed,
        "failed": run.failed,
        "skipped": run.skipped,
        "duration": run.duration,
        "failures": failures,
    }
    if run.environment_setup is not None:
        result["environment_setup"] = run.environment_setup
    return result


def run_suite(
    root: Path, project_id: str, store: TestRunStore, timeout: int = DEFAULT_TIMEOUT_SECONDS, measure_coverage: bool = False
) -> dict:
    run = _execute(root, project_id, store, "suite", None, None, _clamp_timeout(timeout), measure_coverage=measure_coverage)
    result = {
        "run_id": run.run_id,
        "status": run.status,
        "total": run.total,
        "passed": run.passed,
        "failed": run.failed,
        "skipped": run.skipped,
        "duration": run.duration,
    }
    if run.environment_setup is not None:
        result["environment_setup"] = run.environment_setup
    if measure_coverage:
        result["coverage"] = run.coverage
    return result


# --- output ---


def get_output(store: TestRunStore, run_id: str, max_chars: int = MAX_OUTPUT_RETURN_CHARS) -> dict:
    run = store.get(run_id)
    max_chars = max(1, min(max_chars, MAX_OUTPUT_RETURN_CHARS))
    return {
        "run_id": run_id,
        "stdout": run.stdout[:max_chars],
        "stderr": run.stderr[:max_chars],
        "stdout_truncated": len(run.stdout) > max_chars,
        "stderr_truncated": len(run.stderr) > max_chars,
    }


# --- failure analysis ---


def get_failure(store: TestRunStore, run_id: str) -> dict:
    run = store.get(run_id)
    case = _primary_failing_case(run)
    if case is None:
        return {
            "test": run.test_name,
            "status": run.status,
            "exception": None,
            "message": None,
            "file": None,
            "line": None,
        }

    parsed = failure_parser.parse_failure(run.framework, case.failure_message, case.failure_text)
    last_frame = parsed["frames"][-1] if parsed["frames"] else None
    return {
        "test": case.name,
        "status": "failed",
        "exception": parsed["exception"],
        "message": parsed["message"],
        "file": last_frame["file"] if last_frame else None,
        "line": last_frame["line"] if last_frame else None,
    }


def get_stack_trace(store: TestRunStore, run_id: str) -> dict:
    run = store.get(run_id)
    case = _primary_failing_case(run)
    if case is None:
        return {"frames": []}
    parsed = failure_parser.parse_failure(run.framework, case.failure_message, case.failure_text)
    return {"frames": parsed["frames"]}


# --- history ---


def get_history(store: TestRunStore, project_id: str, test_name: str) -> dict:
    runs = store.history_for(project_id, test_name)
    return {
        "test": test_name,
        "runs": [
            {"run_id": r.run_id, "status": r.status, "commit": r.commit, "timestamp": r.timestamp.isoformat()}
            for r in runs
        ],
    }


def compare_runs(store: TestRunStore, root: Path, run_id_a: str, run_id_b: str) -> dict:
    run_a = store.get(run_id_a)
    run_b = store.get(run_id_b)

    status_changed = run_a.status != run_b.status
    commit_changed = bool(run_a.commit and run_b.commit and run_a.commit != run_b.commit)

    exception_a = _failure_exception(run_a)
    exception_b = _failure_exception(run_b)
    new_failure = exception_b if (run_b.status == "failed" and exception_b != exception_a) else None

    changed_files = []
    if commit_changed:
        try:
            changed_files = git_inspector.get_changed_files(root, run_a.commit, run_b.commit)["files"]
        except git_inspector.GitInspectorError:
            changed_files = []

    return {
        "run_id_a": run_id_a,
        "run_id_b": run_id_b,
        "status_changed": status_changed,
        "previous_status": run_a.status,
        "current_status": run_b.status,
        "commit_changed": commit_changed,
        "previous_commit": run_a.commit,
        "current_commit": run_b.commit,
        "new_failure": new_failure,
        "duration_delta": round(run_b.duration - run_a.duration, 3),
        "changed_files": changed_files,
    }


# --- the full investigation ---


def investigate(root: Path, project_id: str, store: TestRunStore, test_file: str, test_name: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> TestInvestigationResult:
    run = _execute(root, project_id, store, "test", test_file, test_name, _clamp_timeout(timeout))

    if run.status != "failed":
        return TestInvestigationResult(
            test=test_name, test_file=test_file, status=run.status,
            failure=None, likely_cause=None, evidence=[], confidence="low", classification=None,
        )

    failure_info = get_failure(store, run.run_id)
    failure = {"type": failure_info["exception"], "message": failure_info["message"]}
    failing_file, failing_line = failure_info["file"], failure_info["line"]

    evidence: list[Evidence] = []
    if failing_file:
        evidence.append(
            Evidence(
                type="stack_trace",
                description=f"Test failed at {failing_file}:{failing_line}",
                file=failing_file,
                line=failing_line,
            )
        )

    failure_file_has_recent_changes = False
    if failing_file and run.commit:
        try:
            recent = git_inspector.get_changed_files(root, f"{run.commit}~{HISTORY_LOOKBACK_COMMITS}", run.commit)
            failure_file_has_recent_changes = failing_file in {f["path"] for f in recent["files"]}
            if failure_file_has_recent_changes:
                evidence.append(
                    Evidence(
                        type="git_change",
                        description=f"{failing_file} changed within the last {HISTORY_LOOKBACK_COMMITS} commits",
                        file=failing_file,
                        commit=run.commit,
                    )
                )
        except git_inspector.GitInspectorError:
            pass

    history = store.history_for(project_id, test_name)
    previous_passing = next((r for r in reversed(history) if r.run_id != run.run_id and r.status == "passed"), None)

    commit_changed = False
    failure_file_in_changed = False
    if previous_passing:
        evidence.append(
            Evidence(
                type="history",
                description=f"Test previously passed in {previous_passing.run_id}"
                + (f" (commit {previous_passing.commit})" if previous_passing.commit else ""),
                commit=previous_passing.commit,
            )
        )
        if previous_passing.commit and run.commit and previous_passing.commit != run.commit:
            commit_changed = True
            try:
                changed = git_inspector.get_changed_files(root, previous_passing.commit, run.commit)
                failure_file_in_changed = bool(failing_file) and failing_file in {f["path"] for f in changed["files"]}
                if failure_file_in_changed:
                    evidence.append(
                        Evidence(
                            type="git_change",
                            description=f"{failing_file} changed between the last passing run and this one",
                            file=failing_file,
                            commit=run.commit,
                        )
                    )
            except git_inspector.GitInspectorError:
                pass

    confidence = score_confidence(
        previous_passed=previous_passing is not None,
        commit_changed=commit_changed,
        failure_file_in_changed_files=failure_file_in_changed,
        failure_file_has_recent_changes=failure_file_has_recent_changes,
    )

    likely_cause = None
    if confidence == "high":
        likely_cause = (
            f"{failing_file} was changed in commit {run.commit}, which correlates with this "
            "test going from passing to failing."
        )
    elif confidence == "medium":
        likely_cause = f"{failing_file} was recently modified; likely related, but no passing/failing comparison confirms it."

    case = _primary_failing_case(run)
    parsed = failure_parser.parse_failure(run.framework, case.failure_message, case.failure_text) if case else {"frames": []}
    classification = failure_classification.classify_failure(
        exception=failure_info["exception"],
        frames=parsed["frames"],
        test_file=test_file,
        # Single-test scope here has no sibling-run data (investigate() only
        # runs the one test) - test_generation.py's self-correction loop
        # supplies this signal, since it runs at whole-file granularity.
        sibling_passed=0,
        sibling_failed=0,
        app_file_recently_changed=failure_file_has_recent_changes,
        is_generated_test=_is_generated_test_path(test_file),
        has_prior_passing_run=previous_passing is not None,
    )

    return TestInvestigationResult(
        test=test_name,
        test_file=test_file,
        status=run.status,
        failure=failure,
        likely_cause=likely_cause,
        evidence=evidence,
        confidence=confidence,
        classification=classification,
    )


# --- internals ---


def _is_generated_test_path(test_file: str) -> bool:
    return test_authoring.GENERATED_SUBDIR in Path(test_file).parts


def _clamp_timeout(timeout: int) -> int:
    return max(1, min(timeout, MAX_TIMEOUT_SECONDS))


def _primary_failing_case(run: TestRun) -> TestCaseResult | None:
    return next((c for c in run.cases if c.status == "failed"), None)


def _failure_exception(run: TestRun) -> str | None:
    case = _primary_failing_case(run)
    if case is None:
        return None
    return failure_parser.parse_failure(run.framework, case.failure_message, case.failure_text)["exception"]


def _validate_test_file(root: Path, test_file: str) -> None:
    try:
        target = resolve_within_project(root, test_file)
    except PathSecurityError as e:
        raise test_executor.TestExecutionError(str(e)) from e
    if not target.exists() or not target.is_file():
        raise test_executor.TestExecutionError(f"Test file not found: {test_file}")


def _node_target(root: Path, test_file: str, test_name: str) -> str:
    """Also acts as validation: get_test_case() confirms the file exists,
    stays inside the project, and that this exact test name is really
    defined there - before we ever spawn a subprocess."""
    case = test_discovery.get_test_case(root, test_file, test_name)
    if case["class"]:
        return f"{test_file}::{case['class']}::{test_name}"
    return f"{test_file}::{test_name}"


def _execute(
    root: Path, project_id: str, store: TestRunStore, scope: str, test_file: str | None, test_name: str | None,
    timeout: int, measure_coverage: bool = False,
) -> TestRun:
    framework = test_discovery.discover_tests(root)["framework"]
    if framework is None:
        raise test_executor.TestExecutionError("No supported test framework (pytest/unittest/Jest) detected for this project")

    node_target = None
    if scope == "test":
        node_target = _node_target(root, test_file, test_name)
    elif scope == "file":
        _validate_test_file(root, test_file)
        node_target = test_file

    if framework == "Jest":
        result = test_executor.run_jest(root, test_file, test_name, timeout=timeout, measure_coverage=measure_coverage)
    else:
        result = test_executor.run_pytest(root, node_target, timeout=timeout, measure_coverage=measure_coverage)

    run = TestRun(
        run_id=store.next_run_id(),
        project_id=project_id,
        scope=scope,
        test_file=test_file,
        test_name=test_name,
        framework=framework,
        status=result["status"],
        exit_code=result["exit_code"],
        duration=result["duration"],
        total=result["total"],
        passed=result["passed"],
        failed=result["failed"],
        skipped=result["skipped"],
        stdout=result["stdout"],
        stderr=result["stderr"],
        commit=git_inspector.get_current_commit(root),
        cases=[TestCaseResult(**c) for c in result["cases"]],
        environment_setup=result.get("environment_setup"),
        coverage=result.get("coverage"),
    )
    store.save(run)
    return run
