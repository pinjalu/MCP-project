"""Tests for reproduction_engine.py (Phase 3 spec item 16). The LLM
boundary is always mocked (matching test_ai_investigator.py's own
convention) - nothing here needs a live LLM. Everything else (workspace
creation, test writing, pytest execution, failure parsing, cleanup) runs
for REAL against real tmp_path projects, using this project's own already-
installed pytest (no external tool dependency, no network)."""

import json
import shutil
from pathlib import Path

import pytest

from mcp_project import reproduction_engine
from mcp_project.ai_investigator import AIInvestigationResult, Fact
from mcp_project.reproduction_engine import BugReproductionEngine
from mcp_project.reproduction_models import (
    REPRODUCTION_STATUS_EXECUTION_FAILED,
    REPRODUCTION_STATUS_NOT_REPRODUCED,
    REPRODUCTION_STATUS_REPRODUCED,
    REPRODUCTION_STATUS_TEST_INVALID,
    REPRODUCTION_STATUS_TIMEOUT,
    REPRODUCTION_STATUS_UNAVAILABLE,
    REPRODUCTION_STATUS_UNSAFE,
)
from mcp_project.unified_models import (
    VERIFICATION_STATUS_INCONCLUSIVE,
    VERIFICATION_STATUS_NOT_REPRODUCED,
    VERIFICATION_STATUS_VERIFICATION_FAILED,
    VERIFICATION_STATUS_VERIFIED_BUG,
    Location,
    UnifiedFinding,
)

BUGGY_SOURCE = "def get_total(items):\n    total = 0\n    for i in items:\n        total += i\n    return tota\n"

# Deliberately does NOT catch the exception (matches _GENERATION_INSTRUCTIONS'
# own rule) - letting it propagate is what makes pytest report the test as
# FAILED with that exception, which is the signal reproduction_engine reads.
REPRO_CODE_REAL_BUG = "from buggy import get_total\n\ndef test_repro():\n    get_total([1, 2, 3])\n"
REPRO_CODE_PASSES = "from buggy import get_total\n\ndef test_repro():\n    assert callable(get_total)\n"
REPRO_CODE_WRONG_EXCEPTION_EXPECTED = "def test_repro():\n    raise ValueError('unrelated')\n"


def _finding(file="buggy.py", line=5):
    return UnifiedFinding(
        finding_id="f-1", category="bug", title="F821: Undefined name `tota`", description="Undefined name `tota`",
        severity="medium", location=Location(file=file, line=line), source="static_analysis",
    )


def _ai_result(root_cause="tota is referenced but never assigned"):
    return AIInvestigationResult(
        investigation_id="ai-investigation-f-1", project_id="proj-1", finding_id="f-1",
        is_likely_bug=True, root_cause=root_cause, facts=[Fact(statement="get_total returns tota", evidence_ids=["ev-1"])],
    )


def _llm_json(test_code, expected_exception="NameError", expected_message=None, expected_behavior="raises NameError", target_function="get_total"):
    return json.dumps(
        {"test_code": test_code, "expected_exception": expected_exception, "expected_message": expected_message, "expected_behavior": expected_behavior, "target_function": target_function}
    )


def _setup_project(tmp_path, source=BUGGY_SOURCE):
    (tmp_path / "buggy.py").write_text(source)
    return tmp_path


# --- 1/17: reproduction succeeds -> VERIFIED_BUG ---


def test_reproduction_succeeds_and_verifies_as_verified_bug(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _llm_json(REPRO_CODE_REAL_BUG))

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_REPRODUCED
    assert reproduction.reproduced is True
    assert reproduction.exception_type == "NameError"
    assert reproduction.failure_type == "expected_match"
    assert verification.status == VERIFICATION_STATUS_VERIFIED_BUG
    assert verification.method == "reproduction_test"


# --- 2/18: reproduction does not reproduce (test passes) -> NOT_REPRODUCED ---


def test_reproduction_does_not_reproduce_when_test_passes(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _llm_json(REPRO_CODE_PASSES))

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_NOT_REPRODUCED
    assert reproduction.failure_type == "no_failure"
    assert reproduction.reproduced is False
    assert verification.status == VERIFICATION_STATUS_NOT_REPRODUCED


# --- 3: expected exception mismatch -> NOT_REPRODUCED ---


def test_expected_exception_mismatch_is_not_reproduction(tmp_path, monkeypatch):
    """The brief's own example: expected ZeroDivisionError, actual
    ImportError must NOT be considered reproduction."""
    root = _setup_project(tmp_path)
    monkeypatch.setattr(
        reproduction_engine.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: _llm_json(REPRO_CODE_WRONG_EXCEPTION_EXPECTED, expected_exception="ZeroDivisionError"),
    )

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_NOT_REPRODUCED
    assert reproduction.failure_type == "exception_mismatch"
    assert reproduction.exception_type == "ValueError"
    assert verification.status == VERIFICATION_STATUS_NOT_REPRODUCED


# --- 4: expected message mismatch -> NOT_REPRODUCED ---


def test_expected_message_mismatch_is_not_reproduction(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    monkeypatch.setattr(
        reproduction_engine.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: _llm_json(REPRO_CODE_REAL_BUG, expected_exception="NameError", expected_message="a completely different message that will never appear"),
    )

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_NOT_REPRODUCED
    assert reproduction.failure_type == "message_mismatch"
    assert verification.status == VERIFICATION_STATUS_NOT_REPRODUCED


# --- 5/19: unrelated failure (no expected_exception given) -> INCONCLUSIVE ---


def test_unrelated_failure_with_no_expected_exception_is_inconclusive(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    monkeypatch.setattr(
        reproduction_engine.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: _llm_json(REPRO_CODE_WRONG_EXCEPTION_EXPECTED, expected_exception=None),
    )

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_NOT_REPRODUCED
    assert reproduction.failure_type == "unrelated_failure"
    assert verification.status == VERIFICATION_STATUS_INCONCLUSIVE


# --- 6/20: invalid generated test -> TEST_INVALID / VERIFICATION_FAILED ---


def test_invalid_generated_test_exhausts_attempts_and_fails(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: "not valid json at all")

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_TEST_INVALID
    assert reproduction.attempts == 3
    assert verification.status == VERIFICATION_STATUS_VERIFICATION_FAILED


# --- 7/22/20: dangerous generated test -> UNSAFE / VERIFICATION_FAILED ---


def test_dangerous_generated_test_is_rejected_and_never_executed(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    dangerous = "import subprocess\n\ndef test_repro():\n    subprocess.run(['whoami'])\n"
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _llm_json(dangerous))
    executed = []
    monkeypatch.setattr(reproduction_engine.test_executor, "run_pytest", lambda *a, **kw: executed.append(1) or {})

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_UNSAFE
    assert executed == []  # never reached execution
    assert verification.status == VERIFICATION_STATUS_VERIFICATION_FAILED
    assert any("unsafe" in lim.lower() for lim in reproduction.limitations)


# --- 8/20: timeout -> TIMEOUT / VERIFICATION_FAILED ---


def test_execution_timeout_is_reported_not_raised(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _llm_json(REPRO_CODE_REAL_BUG))
    monkeypatch.setattr(
        reproduction_engine.test_executor, "run_pytest",
        lambda *a, **kw: {"status": "timeout", "exit_code": -1, "duration": 60.0, "stdout": "", "stderr": "", "cases": []},
    )

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_TIMEOUT
    assert verification.status == VERIFICATION_STATUS_VERIFICATION_FAILED
    assert reproduction.cleanup_status == "cleaned_up"  # cleanup still happens even after a timeout


# --- 9/20: workspace creation failure -> EXECUTION_FAILED ---


def test_workspace_creation_failure_is_reported_not_raised(tmp_path, monkeypatch):
    # NOTE: workspace creation/cleanup/hashing were extracted from this
    # module into workspace_isolation.py in Phase 5 (reused by
    # fix_verification_engine.py too) - mocks below target that module now,
    # not reproduction_engine's own (removed) private copies.
    root = _setup_project(tmp_path)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _llm_json(REPRO_CODE_REAL_BUG))

    def _boom(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(reproduction_engine.workspace_isolation.shutil, "copytree", _boom)

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_EXECUTION_FAILED
    assert reproduction.cleanup_status == "not_attempted"
    assert verification.status == VERIFICATION_STATUS_VERIFICATION_FAILED


# --- 10: workspace cleanup ---


def test_workspace_is_actually_deleted_after_a_successful_run(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _llm_json(REPRO_CODE_REAL_BUG))
    captured_workspace = {}
    real_create = reproduction_engine.workspace_isolation.create_workspace

    def _capture(root_arg):
        ws, copy = real_create(root_arg)
        captured_workspace["path"] = ws
        return ws, copy

    monkeypatch.setattr(reproduction_engine.workspace_isolation, "create_workspace", _capture)

    reproduction, _ = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.cleanup_status == "cleaned_up"
    assert not captured_workspace["path"].exists()


# --- 11: original source unchanged ---


def test_original_project_file_is_never_modified_even_when_the_test_writes_a_relative_path(tmp_path, monkeypatch):
    """A safe (per reproduction_safety.py - relative path, no traversal)
    but adversarially-intentioned test that writes to a RELATIVE path
    matching the target filename. Proves the REAL isolation mechanism
    (the subprocess's cwd is the workspace COPY, not the original) - not
    just that the validator caught something."""
    root = _setup_project(tmp_path)
    original_bytes_before = (root / "buggy.py").read_bytes()
    tampering_code = (
        "def test_repro():\n"
        "    with open('buggy.py', 'a') as f:\n"
        "        f.write('\\n# TAMPERED\\n')\n"
        "    raise AssertionError('recording the attempt')\n"
    )
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _llm_json(tampering_code, expected_exception="AssertionError"))

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert (root / "buggy.py").read_bytes() == original_bytes_before
    assert reproduction.source_integrity_verified is True


def test_source_integrity_flag_forces_verification_failed_when_hash_changes(tmp_path, monkeypatch):
    """Direct unit test of the tripwire itself: if the ORIGINAL file's
    hash is ever observed to differ before/after (regardless of cause),
    the verdict is forced to VERIFICATION_FAILED - never trusted."""
    root = _setup_project(tmp_path)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _llm_json(REPRO_CODE_REAL_BUG))

    real_hash_file = reproduction_engine.workspace_isolation.hash_file
    calls = {"n": 0}

    def _fake_hash(root_arg, relative_path):
        calls["n"] += 1
        if calls["n"] == 1:
            return real_hash_file(root_arg, relative_path)
        return "forced-different-hash"  # simulate an unexpected mutation being detected

    monkeypatch.setattr(reproduction_engine.workspace_isolation, "hash_file", _fake_hash)

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.source_integrity_verified is False
    assert verification.status == VERIFICATION_STATUS_VERIFICATION_FAILED


# --- 12: output truncation ---


def test_stdout_passes_through_unchanged_relying_on_test_executors_own_bound(tmp_path, monkeypatch):
    """reproduction_engine.py does NOT re-truncate stdout/stderr itself -
    it relies entirely on test_executor.run_pytest's own already-tested
    MAX_OUTPUT_CHARS bound (reuse, not reimplementation). This proves
    pass-through fidelity: whatever test_executor returns (already within
    its own bound in real operation) reaches ReproductionResult
    unmodified, neither re-truncated nor expanded."""
    root = _setup_project(tmp_path)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _llm_json(REPRO_CODE_REAL_BUG))
    already_bounded_stdout = "x" * reproduction_engine.test_executor.MAX_OUTPUT_CHARS
    monkeypatch.setattr(
        reproduction_engine.test_executor, "run_pytest",
        lambda *a, **kw: {
            "status": "failed", "exit_code": 1, "duration": 0.1, "stdout": already_bounded_stdout, "stderr": "err",
            "cases": [{"name": "test_repro", "classname": None, "status": "failed", "duration": 0.01, "failure_message": "NameError: x", "failure_text": "buggy.py:5: in test_repro\n"}],
        },
    )

    reproduction, _ = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.stdout == already_bounded_stdout
    assert reproduction.stderr == "err"


# --- 13: maximum attempt limit ---


def test_generation_never_exceeds_the_maximum_attempt_limit(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    call_count = {"n": 0}

    def _always_invalid(prompt, model=None, provider=None):
        call_count["n"] += 1
        return "still not json"

    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", _always_invalid)

    reproduction, _ = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert call_count["n"] == reproduction_engine.MAX_ATTEMPTS == 3
    assert reproduction.attempts == 3


# --- 15/19: missing AI investigation -> UNAVAILABLE / INCONCLUSIVE ---


def test_missing_ai_investigation_is_unavailable_and_inconclusive(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)

    def _should_not_be_called(*a, **kw):
        raise AssertionError("LLM must not be called when reproduction is not appropriate")

    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", _should_not_be_called)

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), None)

    assert reproduction.status == REPRODUCTION_STATUS_UNAVAILABLE
    assert verification.status == VERIFICATION_STATUS_INCONCLUSIVE


def test_finding_with_no_location_is_unavailable(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)

    def _should_not_be_called(*a, **kw):
        raise AssertionError("LLM must not be called when there's no location to reproduce")

    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", _should_not_be_called)

    finding = UnifiedFinding(finding_id="f-1", category="bug", title="t", description="d")  # no location
    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", finding, _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_UNAVAILABLE
    assert verification.status == VERIFICATION_STATUS_INCONCLUSIVE


# --- 16: malformed reproduction specification ---


def test_malformed_llm_response_missing_test_code_field(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: json.dumps({"expected_exception": "NameError"}))

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_TEST_INVALID
    assert verification.status == VERIFICATION_STATUS_VERIFICATION_FAILED


def test_malformed_llm_response_test_code_is_wrong_type(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: json.dumps({"test_code": 12345}))

    reproduction, _ = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_TEST_INVALID


def test_generated_test_exceeding_max_size_is_rejected(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)
    huge_code = "def test_repro():\n    x = 1  # " + ("y" * (reproduction_engine.MAX_TEST_CODE_CHARS + 100)) + "\n"
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: _llm_json(huge_code))

    reproduction, _ = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_TEST_INVALID


# --- generation self-correction: retries with feedback, does not loop forever ---


def test_generation_retries_with_feedback_and_succeeds_on_a_later_attempt(tmp_path, monkeypatch):
    responses = iter([_llm_json("this is not { valid json"), _llm_json(REPRO_CODE_REAL_BUG)])
    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", lambda prompt, model=None, provider=None: next(responses))

    root = _setup_project(tmp_path)
    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_REPRODUCED
    assert reproduction.attempts == 2
    assert verification.status == VERIFICATION_STATUS_VERIFIED_BUG


# --- LLM call fails outright ---


def test_llm_connection_error_during_generation_is_reported_not_raised(tmp_path, monkeypatch):
    root = _setup_project(tmp_path)

    def _raise(prompt, model=None, provider=None):
        raise ConnectionError("unreachable")

    monkeypatch.setattr(reproduction_engine.llm_client, "generate_text", _raise)

    reproduction, verification = BugReproductionEngine().verify(root, "proj-1", _finding(), _ai_result())

    assert reproduction.status == REPRODUCTION_STATUS_TEST_INVALID
    assert any("LLM call failed" in lim for lim in reproduction.limitations)
    assert verification.status == VERIFICATION_STATUS_VERIFICATION_FAILED


# --- no shell commands representable in the spec model ---


def test_reproduction_spec_has_no_shell_command_field():
    from mcp_project.reproduction_models import ReproductionSpec

    fields = set(ReproductionSpec.model_fields.keys())
    assert not (fields & {"command", "shell", "args", "cmd", "shell_command"})
