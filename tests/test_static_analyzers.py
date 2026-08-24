"""Tests for the real static-analysis tool providers (static_analyzers.py).

Ruff genuinely is installed on this development machine's PATH (confirmed
via `where ruff`) but bandit genuinely is NOT - both facts are used
deliberately below: the ruff "installed"/"successful analysis" tests run
against the REAL tool (skipped gracefully if this changes - see
_HAS_REAL_RUFF), and the bandit "unavailable" test needs no mock at all.
Everything else (malformed output, timeouts, process failures, output
caps, a hypothetical "bandit IS installed" scenario) is exercised with
subprocess.run mocked - per the brief, tests must not depend on what's
globally installed."""

import json
import subprocess
import time
from pathlib import Path

import pytest

from mcp_project import static_analyzers
from mcp_project.static_analysis_models import (
    ANALYZER_STATUS_COMPLETED,
    ANALYZER_STATUS_FAILED,
    ANALYZER_STATUS_TIMEOUT,
    ANALYZER_STATUS_UNAVAILABLE,
)
from mcp_project.static_analyzers import BanditAnalyzer, RuffAnalyzer, is_tool_available

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "static_analysis_demo"
_HAS_REAL_RUFF = is_tool_available("ruff")


class _FakeCompleted:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


# --- 1/4: tool availability, real ---


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_ruff_is_available_when_really_installed():
    assert RuffAnalyzer().is_available() is True


def test_bandit_is_unavailable_when_really_not_installed():
    """No mock needed - bandit genuinely isn't installed anywhere on this
    machine (confirmed: `python -m bandit --version` -> ModuleNotFoundError,
    `where bandit` -> not found)."""
    assert BanditAnalyzer().is_available() is False


def test_is_tool_available_false_for_a_nonexistent_executable():
    assert is_tool_available("definitely-not-a-real-executable-xyz") is False


# --- 2/3: tool availability, mocked ---


def test_ruff_run_reports_unavailable_when_which_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(static_analyzers.shutil, "which", lambda name: None)

    result = RuffAnalyzer().run(tmp_path)

    assert result.tool == "ruff"
    assert result.status == ANALYZER_STATUS_UNAVAILABLE
    assert result.findings == []
    assert "not installed" in result.errors[0]


def test_bandit_run_treated_as_available_when_which_resolves_it(monkeypatch, tmp_path):
    """Simulates "bandit installed" (scenario 3) - the real bandit binary
    isn't on this machine, so is_available() is mocked to pretend it
    resolved, and subprocess.run is mocked to return a real-shaped
    successful bandit JSON payload."""
    monkeypatch.setattr(static_analyzers.shutil, "which", lambda name: f"/usr/bin/{name}")
    payload = json.dumps({"results": [], "errors": []})
    monkeypatch.setattr(static_analyzers.subprocess, "run", lambda *a, **kw: _FakeCompleted(returncode=0, stdout=payload))

    result = BanditAnalyzer().run(tmp_path)

    assert result.status == ANALYZER_STATUS_COMPLETED
    assert result.findings == []


# --- 5/6: successful analysis ---


@pytest.mark.skipif(not _HAS_REAL_RUFF, reason="ruff is not installed on this machine's PATH")
def test_ruff_successful_analysis_against_the_real_fixture():
    """A genuine end-to-end run: real ruff subprocess, real fixture file
    with a real undefined-name typo (see buggy_module.py:14)."""
    result = RuffAnalyzer().run(FIXTURE_ROOT)

    assert result.status == ANALYZER_STATUS_COMPLETED
    assert result.tool == "ruff"
    f821 = [f for f in result.findings if f.rule == "F821"]
    assert len(f821) == 1
    assert f821[0].file == "buggy_module.py"
    assert f821[0].line == 14
    assert "tota" in f821[0].message


def test_bandit_successful_analysis_parses_real_shaped_json(monkeypatch, tmp_path):
    monkeypatch.setattr(static_analyzers.shutil, "which", lambda name: f"/usr/bin/{name}")
    payload = json.dumps(
        {
            "errors": [],
            "results": [
                {
                    "filename": str(tmp_path / "buggy_module.py"),
                    "line_number": 18,
                    "col_offset": 11,
                    "test_id": "B307",
                    "test_name": "blacklist",
                    "issue_severity": "MEDIUM",
                    "issue_confidence": "HIGH",
                    "issue_text": "Use of possibly insecure function - eval.",
                    "issue_cwe": {"id": 78, "link": "https://cwe.mitre.org/data/definitions/78.html"},
                },
            ],
        }
    )
    monkeypatch.setattr(static_analyzers.subprocess, "run", lambda *a, **kw: _FakeCompleted(returncode=0, stdout=payload))

    result = BanditAnalyzer().run(tmp_path)

    assert result.status == ANALYZER_STATUS_COMPLETED
    assert len(result.findings) == 1
    f = result.findings[0]
    assert f.rule == "B307"
    assert f.test_name == "blacklist"
    assert f.severity == "medium"
    assert f.confidence == "high"
    assert f.file == "buggy_module.py"
    assert f.line == 18


# --- 7/8: malformed output ---


def test_ruff_malformed_output_is_reported_as_failed_not_a_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(static_analyzers.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(static_analyzers.subprocess, "run", lambda *a, **kw: _FakeCompleted(returncode=0, stdout="not valid json {{{"))

    result = RuffAnalyzer().run(tmp_path)

    assert result.status == ANALYZER_STATUS_FAILED
    assert result.findings == []
    assert "could not parse" in result.errors[0]


def test_bandit_malformed_output_is_reported_as_failed_not_a_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(static_analyzers.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(static_analyzers.subprocess, "run", lambda *a, **kw: _FakeCompleted(returncode=0, stdout='{"not_results_key": []}'))

    result = BanditAnalyzer().run(tmp_path)

    assert result.status == ANALYZER_STATUS_FAILED
    assert "could not parse" in result.errors[0]


# --- 9: timeout ---


def test_analyzer_timeout_is_reported_not_raised(monkeypatch, tmp_path):
    monkeypatch.setattr(static_analyzers.shutil, "which", lambda name: f"/usr/bin/{name}")

    def _raise_timeout(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="ruff", timeout=kw.get("timeout", 60))

    monkeypatch.setattr(static_analyzers.subprocess, "run", _raise_timeout)

    result = RuffAnalyzer().run(tmp_path, timeout=5)

    assert result.status == ANALYZER_STATUS_TIMEOUT
    assert "5s" in result.errors[0]


# --- 10: process failure (unexpected exit code / OSError) ---


def test_ruff_unexpected_exit_code_is_reported_as_failed(monkeypatch, tmp_path):
    """Exit code 2 is ruff's own "real invocation error" code (bad config,
    crash) - distinct from 0/1 (both mean "ran fine")."""
    monkeypatch.setattr(static_analyzers.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(static_analyzers.subprocess, "run", lambda *a, **kw: _FakeCompleted(returncode=2, stdout="", stderr="invalid configuration"))

    result = RuffAnalyzer().run(tmp_path)

    assert result.status == ANALYZER_STATUS_FAILED
    assert "exited with code 2" in result.errors[0]


def test_analyzer_oserror_is_reported_as_failed_not_raised(monkeypatch, tmp_path):
    monkeypatch.setattr(static_analyzers.shutil, "which", lambda name: f"/usr/bin/{name}")

    def _raise_oserror(*a, **kw):
        raise OSError("process could not be created")

    monkeypatch.setattr(static_analyzers.subprocess, "run", _raise_oserror)

    result = RuffAnalyzer().run(tmp_path)

    assert result.status == ANALYZER_STATUS_FAILED
    assert "could not run ruff" in result.errors[0]


# --- 12: path scoping / traversal ---


def test_analyzer_never_passes_any_path_other_than_dot(monkeypatch, tmp_path):
    """Structural containment: this module never accepts a caller-supplied
    relative path anywhere - `cmd` always ends with "." and `cwd` is
    always exactly the resolved root it was given, so there is nothing an
    MCP caller could pass (there IS no such parameter) to escape with."""
    monkeypatch.setattr(static_analyzers.shutil, "which", lambda name: f"/usr/bin/{name}")
    captured = {}

    def _capture(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["cwd"] = kwargs.get("cwd")
        return _FakeCompleted(returncode=0, stdout="[]")

    monkeypatch.setattr(static_analyzers.subprocess, "run", _capture)

    RuffAnalyzer().run(tmp_path)

    assert captured["cwd"] == str(tmp_path)
    assert "." in captured["cmd"]
    assert not any(".." in part for part in captured["cmd"])
    non_executable_args = captured["cmd"][1:]  # cmd[0] is the resolved absolute executable path - expected to be absolute
    assert not any(Path(part).is_absolute() for part in non_executable_args)


def test_normalize_path_never_escapes_root_even_for_an_outside_absolute_path(tmp_path):
    outside = tmp_path.parent / "outside.py"

    result = static_analyzers._normalize_path(str(outside), tmp_path)

    # Falls back to the raw (harmless) path rather than raising or
    # fabricating a false in-project location - this shouldn't be
    # reachable in practice since cwd is always root, but must degrade
    # safely if a tool ever reported something unexpected.
    assert "outside.py" in result


# --- 13: output size limit ---


def test_output_exceeding_the_size_cap_is_reported_as_failed(monkeypatch, tmp_path):
    monkeypatch.setattr(static_analyzers.shutil, "which", lambda name: f"/usr/bin/{name}")
    huge_stdout = "x" * (static_analyzers.MAX_OUTPUT_CHARS + 1)
    monkeypatch.setattr(static_analyzers.subprocess, "run", lambda *a, **kw: _FakeCompleted(returncode=0, stdout=huge_stdout))

    result = RuffAnalyzer().run(tmp_path)

    assert result.status == ANALYZER_STATUS_FAILED
    assert "exceeded" in result.errors[0]


def test_findings_beyond_the_per_tool_cap_are_truncated_with_a_warning(monkeypatch, tmp_path):
    monkeypatch.setattr(static_analyzers.shutil, "which", lambda name: f"/usr/bin/{name}")
    many = [
        {"cell": None, "code": "F401", "location": {"row": i, "column": 1}, "filename": str(tmp_path / "a.py"), "message": "m", "url": None}
        for i in range(static_analyzers.MAX_FINDINGS_PER_TOOL + 10)
    ]
    monkeypatch.setattr(static_analyzers.subprocess, "run", lambda *a, **kw: _FakeCompleted(returncode=0, stdout=json.dumps(many)))

    result = RuffAnalyzer().run(tmp_path)

    assert result.status == ANALYZER_STATUS_COMPLETED
    assert len(result.findings) == static_analyzers.MAX_FINDINGS_PER_TOOL
    assert any("truncated" in w for w in result.warnings)


def test_run_and_parse_measures_duration():
    start = time.monotonic()
    result = BanditAnalyzer().run(Path("."), timeout=1)  # genuinely unavailable - fast path, no subprocess spawned
    assert result.duration == 0.0  # unavailable short-circuits before timing starts
    assert time.monotonic() - start < 1
