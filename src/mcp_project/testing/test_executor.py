"""Executes a project's own tests as a real subprocess and captures a
structured result.

This is the highest-risk module in the whole server: it runs arbitrary
project code. It follows the strictest version of the safety rules
git_inspector.py established:
  - Argument-list subprocess calls only. Never a shell string, never
    shell=True - nothing here ever asks a shell to parse anything.
  - Every call is scoped with cwd=<the registered project's resolved
    path> - the same isolation guarantee as every other module.
  - Every call has a hard timeout, so a hung or infinite-looping test
    can't hang the server.
  - We never modify project SOURCE files - only invoke an existing test
    runner and read what it reports.
  - For Jest specifically: `npx <pkg>` normally auto-downloads a missing
    package from the npm registry and runs it - a real "execute unknown
    code from the internet" risk. We always pass --no-install on the
    jest invocation itself, which disables that silent behavior.

Dependency installation - a deliberate, discussed exception: if a project
declares dependencies (requirements.txt/pyproject.toml/package.json) but
has no environment set up yet, run_pytest/run_jest install them ONCE,
automatically, into a conventional .venv/ or node_modules/ inside the
registered project itself (see project_env.py for the full reasoning and
the bounds this stays within). Every later call for that project reuses
what was already installed rather than reinstalling.

Structured results come from each framework's own machine-readable output
format, not by scraping human-readable terminal text:
  - pytest: the --junitxml report (built into pytest core, no plugin
    needed), parsed with the standard library's xml.etree.
  - Jest: the --json report (built into Jest core), parsed with the
    standard library's json module.
"""

import json
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from mcp_project.core import project_env

DEFAULT_TIMEOUT_SECONDS = 60
MAX_OUTPUT_CHARS = 20_000

_EMPTY_TOTALS = {"total": 0, "passed": 0, "failed": 0, "skipped": 0}


class TestExecutionError(Exception):
    """Raised when a test run can't be carried out at all (distinct from a test that fails)."""

    __test__ = False


def run_pytest(
    root: Path, node_target: str | None, timeout: int = DEFAULT_TIMEOUT_SECONDS, measure_coverage: bool = False
) -> dict:
    """Run pytest (used for both 'pytest' and 'unittest'-style Python tests -
    pytest can natively execute unittest.TestCase classes, so we don't need
    a second Python execution path).

    measure_coverage is opt-in and best-effort: only requested by the QA
    report path, never the plain run_test/run_test_file/run_test_suite
    tools. If pytest-cov isn't installed, coverage is silently skipped
    (reported as unavailable, not an error) rather than breaking the run."""
    python_exe, environment_setup = project_env.resolve_python_interpreter(root)

    with tempfile.TemporaryDirectory() as tmp_dir:
        junit_path = Path(tmp_dir) / "junit.xml"
        cov_xml_path = Path(tmp_dir) / "coverage.xml"
        cmd = [python_exe, "-m", "pytest", "-v", "--tb=short", f"--junitxml={junit_path}"]

        coverage_requested = measure_coverage and project_env.venv_has_pytest_cov(root)
        if coverage_requested:
            cmd += [f"--cov={root}", f"--cov-report=xml:{cov_xml_path}"]
        if node_target:
            cmd.append(node_target)

        returncode, stdout, stderr, duration, timed_out = _run_subprocess(cmd, root, timeout)

        cases, totals = _parse_junit_xml(junit_path) if junit_path.exists() else ([], dict(_EMPTY_TOTALS))
        result = _build_result(returncode, stdout, stderr, duration, timed_out, cases, totals)
        if environment_setup is not None:
            result["environment_setup"] = environment_setup
        if measure_coverage:
            result["coverage"] = _parse_coverage_xml(cov_xml_path) if coverage_requested and cov_xml_path.exists() else None
        return result


def run_jest(
    root: Path, test_file: str | None, test_name: str | None, timeout: int = DEFAULT_TIMEOUT_SECONDS, measure_coverage: bool = False
) -> dict:
    environment_setup = project_env.resolve_js_environment(root)

    cmd = ["npx", "--no-install", "jest", "--json", "--silent"]
    if measure_coverage:
        cmd += ["--coverage", "--coverageReporters=json-summary"]
    if test_file:
        cmd.append(test_file)
    if test_name:
        cmd.extend(["-t", test_name])

    returncode, stdout, stderr, duration, timed_out = _run_subprocess(cmd, root, timeout)
    cases, totals = _parse_jest_json(stdout) if not timed_out else ([], dict(_EMPTY_TOTALS))
    result = _build_result(returncode, stdout, stderr, duration, timed_out, cases, totals)
    if environment_setup is not None:
        result["environment_setup"] = environment_setup
    if measure_coverage:
        result["coverage"] = _read_jest_coverage_summary(root) if not timed_out else None
    return result


def _parse_coverage_xml(path: Path) -> dict | None:
    try:
        root_el = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return None
    line_rate = root_el.get("line-rate")
    if line_rate is None:
        return None
    branch_rate = root_el.get("branch-rate")
    return {
        "line_coverage_percent": round(float(line_rate) * 100, 1),
        "branch_coverage_percent": round(float(branch_rate) * 100, 1) if branch_rate is not None else None,
    }


def _read_jest_coverage_summary(root: Path) -> dict | None:
    path = root / "coverage" / "coverage-summary.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    total = data.get("total")
    if not total:
        return None
    return {
        "line_coverage_percent": total.get("lines", {}).get("pct"),
        "branch_coverage_percent": total.get("branches", {}).get("pct"),
    }


def validate_pytest_collection(root: Path, node_target: str, timeout: int = 30) -> dict:
    """Collection-only pass: can pytest even IMPORT this file without
    executing any test body? Distinguishes a broken generated file
    (syntax/import error) from a real test result - the validation step a
    real tester does before trusting generated content."""
    python_exe, _ = project_env.resolve_python_interpreter(root)
    cmd = [python_exe, "-m", "pytest", "--collect-only", "-q", node_target]
    returncode, stdout, stderr, _duration, timed_out = _run_subprocess(cmd, root, timeout)
    return {"valid": not timed_out and returncode == 0, "output": _truncate(stdout + stderr)}


def validate_jest_collection(root: Path, test_file: str, timeout: int = 30) -> dict:
    cmd = ["npx", "--no-install", "jest", "--listTests", test_file]
    returncode, stdout, stderr, _duration, timed_out = _run_subprocess(cmd, root, timeout)
    return {"valid": not timed_out and returncode == 0, "output": _truncate(stdout + stderr)}


# --- internals ---


def _run_subprocess(cmd: list[str], root: Path, timeout: int):
    # shutil.which() is a pure PATH lookup (no shell involved) that resolves
    # platform-specific executable extensions - notably required on Windows,
    # where npx/npm ship as .CMD scripts that Python's subprocess can only
    # launch (without shell=True) when given the fully resolved path.
    resolved = shutil.which(cmd[0])
    if resolved is None:
        raise TestExecutionError(f"Could not find '{cmd[0]}' on PATH - is it installed?")
    cmd = [resolved, *cmd[1:]]

    start = time.monotonic()
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        duration = time.monotonic() - start
        return completed.returncode, completed.stdout, completed.stderr, duration, False
    except subprocess.TimeoutExpired as e:
        duration = time.monotonic() - start
        return None, e.stdout or "", e.stderr or "", duration, True
    except FileNotFoundError as e:
        raise TestExecutionError(f"Could not run '{cmd[0]}': is it installed and on PATH? ({e})") from e


def _build_result(returncode, stdout, stderr, duration, timed_out, cases, totals) -> dict:
    if timed_out:
        status = "timeout"
    elif totals["total"] == 0:
        status = "error" if returncode != 0 else "passed"
    elif totals["failed"] > 0:
        status = "failed"
    else:
        status = "passed"

    return {
        "status": status,
        "exit_code": returncode if returncode is not None else -1,
        "duration": round(duration, 3),
        "stdout": _truncate(stdout or ""),
        "stderr": _truncate(stderr or ""),
        "total": totals["total"],
        "passed": totals["passed"],
        "failed": totals["failed"],
        "skipped": totals["skipped"],
        "cases": cases,
    }


def _truncate(text: str) -> str:
    return text if len(text) <= MAX_OUTPUT_CHARS else text[:MAX_OUTPUT_CHARS]


def _parse_junit_xml(path: Path) -> tuple[list[dict], dict]:
    try:
        tree = ET.parse(path)
    except (ET.ParseError, OSError):
        return [], dict(_EMPTY_TOTALS)

    root_el = tree.getroot()
    suite = root_el.find("testsuite") if root_el.tag == "testsuites" else root_el
    if suite is None:
        return [], dict(_EMPTY_TOTALS)

    total = int(suite.get("tests", 0))
    failures = int(suite.get("failures", 0))
    errors = int(suite.get("errors", 0))
    skipped = int(suite.get("skipped", 0))
    totals = {
        "total": total,
        "failed": failures + errors,
        "skipped": skipped,
        "passed": total - failures - errors - skipped,
    }

    cases = []
    for case_el in suite.findall("testcase"):
        failure_el = case_el.find("failure")
        error_el = case_el.find("error")
        skipped_el = case_el.find("skipped")
        problem_el = failure_el if failure_el is not None else error_el

        if problem_el is not None:
            status, failure_message, failure_text = "failed", problem_el.get("message"), problem_el.text or ""
        elif skipped_el is not None:
            status, failure_message, failure_text = "skipped", None, None
        else:
            status, failure_message, failure_text = "passed", None, None

        cases.append(
            {
                "name": case_el.get("name"),
                "classname": case_el.get("classname"),
                "status": status,
                "duration": float(case_el.get("time", 0.0)),
                "failure_message": failure_message,
                "failure_text": failure_text,
            }
        )

    return cases, totals


def _parse_jest_json(stdout: str) -> tuple[list[dict], dict]:
    try:
        data = json.loads(stdout)
    except (json.JSONDecodeError, TypeError):
        return [], dict(_EMPTY_TOTALS)

    cases = []
    for suite in data.get("testResults", []):
        for assertion in suite.get("assertionResults", []):
            status_raw = assertion.get("status")
            if status_raw == "passed":
                status = "passed"
            elif status_raw in ("pending", "skipped", "todo"):
                status = "skipped"
            else:
                status = "failed"

            failure_messages = assertion.get("failureMessages") or []
            ancestors = assertion.get("ancestorTitles") or []
            cases.append(
                {
                    "name": assertion.get("title", ""),
                    "classname": ancestors[0] if ancestors else None,
                    "status": status,
                    "duration": (assertion.get("duration") or 0) / 1000.0,
                    "failure_message": failure_messages[0].splitlines()[0] if failure_messages else None,
                    "failure_text": "\n".join(failure_messages) if failure_messages else None,
                }
            )

    totals = {
        "total": data.get("numTotalTests", len(cases)),
        "passed": data.get("numPassedTests", 0),
        "failed": data.get("numFailedTests", 0),
        "skipped": data.get("numPendingTests", 0),
    }
    return cases, totals
