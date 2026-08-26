"""Real static-analysis tool providers: StaticAnalyzer (the abstraction),
RuffAnalyzer, BanditAnalyzer.

Follows the exact subprocess-safety discipline test_executor.py and
git_inspector.py already established in this project - there is no shared
"safe subprocess" utility module to import (each of those modules hand-
rolls the same pattern locally, by design; see their own docstrings), so
this module reproduces the SAME discipline rather than inventing a new
one:
  - Argument-list subprocess calls only. Never shell=True, never a shell
    string.
  - shutil.which() resolves the executable first (same reason
    test_executor.py does this: on Windows, some tools are .CMD/.exe
    shims that subprocess without shell=True can only launch via the
    fully-resolved path) - if that fails, the tool is UNAVAILABLE, not an
    error.
  - Every call is scoped with cwd=<the registered project's resolved
    path> and a hard timeout (subprocess.run(timeout=...) already kills
    and reaps the process on timeout - no manual cleanup needed, same as
    test_executor.py).
  - The only path ever given to a tool is "." (relative to cwd) - there
    is no caller-supplied path argument anywhere in this module for a
    tool to escape with, so there is nothing for security.
    resolve_within_project() to guard here (see static_analysis_service.py's
    module docstring for the full reasoning: the ONLY input is a
    project_id resolved through ProjectRegistry, exactly like every other
    project-wide tool in this server).
  - Output is capped before parsing (MAX_OUTPUT_CHARS) and findings are
    capped after parsing (MAX_FINDINGS_PER_TOOL) - a pathologically large
    project can't make one analyzer run consume unbounded memory.
  - --no-cache (ruff) avoids writing a .ruff_cache directory into the
    project - this is a read-only analysis, it should leave no trace.
"""

import json
import shutil
import subprocess
import time
from pathlib import Path

from mcp_project.code_investigation import scanner
from mcp_project.code_investigation.static_analysis_models import ANALYZER_STATUS_COMPLETED, ANALYZER_STATUS_FAILED, ANALYZER_STATUS_TIMEOUT, ANALYZER_STATUS_UNAVAILABLE, StaticAnalysisFinding, StaticAnalysisResult

DEFAULT_TIMEOUT_SECONDS = 60
MAX_TIMEOUT_SECONDS = 300
MAX_OUTPUT_CHARS = 5_000_000
MAX_FINDINGS_PER_TOOL = 500

# scanner.IGNORED_DIR_NAMES is reused, not re-implemented - the same
# directories the project scanner/scan-tools already skip. "coverage" is
# added on top since it's specific to test-tool output, not a general
# project marker scanner.py needs to know about.
STATIC_ANALYSIS_EXCLUDE_DIRS = sorted(scanner.IGNORED_DIR_NAMES | {"coverage"})


def is_tool_available(executable: str) -> bool:
    return shutil.which(executable) is not None


def _normalize_path(raw: str, root: Path) -> str:
    """Both ruff and bandit report absolute, platform-native paths
    regardless of how they were invoked (confirmed against real ruff
    0.12.7 output) - this makes that relative to the project root, the
    same convention every other file-reporting tool in this project uses
    (e.g. code_search.search_code's "file" field)."""
    if not raw:
        return raw
    try:
        return Path(raw).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(raw).as_posix()  # outside root - shouldn't happen since cwd=root, kept as a harmless fallback


class StaticAnalyzer:
    """Base class every provider implements. `name` is the tool's own
    identifier (used as StaticAnalysisResult.tool and recorded in
    UnifiedFinding.metadata["tool"] by finding_adapters.py)."""

    name: str

    def is_available(self) -> bool:
        raise NotImplementedError

    def run(self, root: Path, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> StaticAnalysisResult:
        raise NotImplementedError


def _run_and_parse(tool: str, cmd: list[str], root: Path, timeout: int, parser, ok_returncodes: tuple[int, ...]) -> StaticAnalysisResult:
    """Shared execution path for every provider below. `parser(stdout,
    root) -> (findings, warnings)` does the tool-specific JSON parsing;
    everything else (availability, timeout, output cap, returncode
    interpretation) is identical across tools."""
    resolved = shutil.which(cmd[0])
    if resolved is None:
        return StaticAnalysisResult(tool=tool, status=ANALYZER_STATUS_UNAVAILABLE, errors=[f"{tool} is not installed or not on PATH"])
    cmd = [resolved, *cmd[1:]]

    start = time.monotonic()
    try:
        completed = subprocess.run(
            cmd, cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return StaticAnalysisResult(tool=tool, status=ANALYZER_STATUS_TIMEOUT, duration=round(time.monotonic() - start, 3), errors=[f"{tool} did not finish within {timeout}s"])
    except OSError as e:
        return StaticAnalysisResult(tool=tool, status=ANALYZER_STATUS_FAILED, duration=round(time.monotonic() - start, 3), errors=[f"could not run {tool}: {e}"])

    duration = round(time.monotonic() - start, 3)
    stdout = completed.stdout or ""

    if len(stdout) > MAX_OUTPUT_CHARS:
        return StaticAnalysisResult(tool=tool, status=ANALYZER_STATUS_FAILED, duration=duration, errors=[f"{tool} output exceeded {MAX_OUTPUT_CHARS} characters - not parsed"])

    if completed.returncode not in ok_returncodes:
        return StaticAnalysisResult(
            tool=tool, status=ANALYZER_STATUS_FAILED, duration=duration,
            errors=[f"{tool} exited with code {completed.returncode}: {(completed.stderr or '').strip()[:500]}"],
        )

    try:
        findings, warnings = parser(stdout, root)
    except (json.JSONDecodeError, ValueError, KeyError, TypeError, AttributeError) as e:
        return StaticAnalysisResult(tool=tool, status=ANALYZER_STATUS_FAILED, duration=duration, errors=[f"could not parse {tool} output: {e}"])

    if len(findings) > MAX_FINDINGS_PER_TOOL:
        warnings = warnings + [f"{len(findings) - MAX_FINDINGS_PER_TOOL} additional finding(s) truncated (limit {MAX_FINDINGS_PER_TOOL})"]
        findings = findings[:MAX_FINDINGS_PER_TOOL]

    return StaticAnalysisResult(tool=tool, status=ANALYZER_STATUS_COMPLETED, duration=duration, findings=findings, warnings=warnings)


# --- ruff ---


def _parse_ruff_output(stdout: str, root: Path) -> tuple[list[StaticAnalysisFinding], list[str]]:
    stripped = stdout.strip()
    if not stripped:
        return [], []
    data = json.loads(stripped)
    if not isinstance(data, list):
        raise ValueError("expected a JSON array from ruff --output-format=json")

    findings = []
    for item in data:
        location = item.get("location") or {}
        findings.append(
            StaticAnalysisFinding(
                tool="ruff",
                file=_normalize_path(item.get("filename", ""), root),
                line=location.get("row"),
                column=location.get("column"),
                rule=item.get("code"),
                message=item.get("message", ""),
                raw={"url": item.get("url")} if item.get("url") else {},
            )
        )
    return findings, []


class RuffAnalyzer(StaticAnalyzer):
    name = "ruff"

    def is_available(self) -> bool:
        return is_tool_available("ruff")

    def run(self, root: Path, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> StaticAnalysisResult:
        cmd = ["ruff", "check", ".", "--output-format=json", "--no-cache", "--exclude", ",".join(STATIC_ANALYSIS_EXCLUDE_DIRS)]
        # ruff's own exit codes: 0 = no issues, 1 = issues found (both are
        # a successful run), 2 = a real invocation error (bad config, crash).
        return _run_and_parse(self.name, cmd, root, timeout, _parse_ruff_output, ok_returncodes=(0, 1))


# --- bandit ---


def _parse_bandit_output(stdout: str, root: Path) -> tuple[list[StaticAnalysisFinding], list[str]]:
    stripped = stdout.strip()
    if not stripped:
        return [], []
    data = json.loads(stripped)
    if not isinstance(data, dict) or "results" not in data:
        raise ValueError("expected a JSON object with a 'results' key from bandit -f json")

    findings = []
    for item in data.get("results", []):
        findings.append(
            StaticAnalysisFinding(
                tool="bandit",
                file=_normalize_path(item.get("filename", ""), root),
                line=item.get("line_number"),
                column=item.get("col_offset"),
                rule=item.get("test_id"),
                test_name=item.get("test_name"),
                message=item.get("issue_text", ""),
                severity=(item.get("issue_severity") or "").lower() or None,
                confidence=(item.get("issue_confidence") or "").lower() or None,
                raw={"cwe": (item.get("issue_cwe") or {}).get("id")},
            )
        )

    # bandit's own per-file problems (e.g. a file it couldn't parse) - a
    # real signal worth surfacing, but degraded, not a whole-run failure.
    warnings = [str(e) for e in data.get("errors", [])]
    return findings, warnings


class BanditAnalyzer(StaticAnalyzer):
    name = "bandit"

    def is_available(self) -> bool:
        return is_tool_available("bandit")

    def run(self, root: Path, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> StaticAnalysisResult:
        # --exit-zero makes 0 the ONLY "ran successfully" exit code (bandit
        # otherwise exits 1 whenever it finds anything, the same overload
        # ruff avoids by treating both 0 and 1 as success) - simpler,
        # unambiguous returncode handling for this one tool.
        cmd = ["bandit", "-r", ".", "-f", "json", "-q", "--exit-zero", "-x", ",".join(STATIC_ANALYSIS_EXCLUDE_DIRS)]
        return _run_and_parse(self.name, cmd, root, timeout, _parse_bandit_output, ok_returncodes=(0,))


ANALYZERS: list[StaticAnalyzer] = [RuffAnalyzer(), BanditAnalyzer()]
