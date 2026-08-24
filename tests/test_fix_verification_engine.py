"""Tests for fix_verification_engine.py (Phase 5 spec items 15-23, 25-29).
The LLM boundary is always mocked; everything else (workspace creation,
patch application, pytest execution) runs for REAL against real tmp_path
projects, using this project's own already-installed pytest (matching
test_reproduction_engine.py's own convention - no external tool
dependency, no network)."""

import json
from pathlib import Path

import pytest

from mcp_project import fix_verification_engine as fve
from mcp_project.ai_investigator import AIInvestigationResult
from mcp_project.reproduction_models import ReproductionResult
from mcp_project.unified_models import Location, UnifiedFinding, Verification

BUGGY_SOURCE = "def get_total(items):\n    total = 0\n    for i in items:\n        total += i\n    return tota\n\n\ndef helper():\n    return 42\n"
REPRO_TEST_CODE = "from buggy import get_total\n\ndef test_repro():\n    get_total([1, 2, 3])\n"


def _finding(file="buggy.py", line=5):
    return UnifiedFinding(finding_id="f-1", category="bug", title="F821: Undefined name `tota`", description="d", severity="medium", location=Location(file=file, line=line), source="static_analysis")


def _ai_result():
    return AIInvestigationResult(investigation_id="ai-1", project_id="proj-1", finding_id="f-1", is_likely_bug=True, root_cause="tota is a typo for total")


def _verification(status="VERIFIED_BUG"):
    return Verification(verification_id="v-1", finding_id="f-1", status=status, method="reproduction_test", result_description="d")


def _reproduction(test_code=REPRO_TEST_CODE, test_file="test_repro_f1.py"):
    return ReproductionResult(
        finding_id="f-1", status="REPRODUCED", reproduced=True, test_file=test_file, test_case="test_repro",
        exception_type="NameError", exception_message="name 'tota' is not defined",
        stack_trace=[{"file": "buggy.py", "line": 5, "function": "get_total"}], test_code=test_code,
        source_integrity_verified=True, cleanup_status="cleaned_up",
    )


def _setup(tmp_path, with_helper_test=False):
    (tmp_path / "buggy.py").write_text(BUGGY_SOURCE)
    if with_helper_test:
        (tmp_path / "test_other.py").write_text("from buggy import helper\n\ndef test_helper():\n    assert helper() == 42\n")
    return tmp_path


def _correct_fix_json():
    return json.dumps({
        "finding_id": "f-1", "root_cause": "typo", "explanation": "rename tota to total", "confidence": "high",
        "expected_effect": "fixes the NameError",
        "changes": [{"file": "buggy.py", "start_line": 5, "end_line": 5, "original_content": "    return tota\n", "replacement_content": "    return total\n"}],
    })


def _noop_fix_json():
    """A "fix" that validates fine (matches real content) but never
    touches the buggy line - the bug should still reproduce afterward."""
    return json.dumps({
        "finding_id": "f-1", "root_cause": "typo", "explanation": "add a docstring", "confidence": "low",
        "changes": [{"file": "buggy.py", "start_line": 1, "end_line": 1, "original_content": "def get_total(items):\n", "replacement_content": "def get_total(items):  # attempted fix\n"}],
    })


def _regression_causing_fix_json():
    """Correctly fixes get_total, but ALSO breaks helper() - a real
    fix_validator.py cannot know this is wrong (it only checks that
    original_content matches, not correctness) - this is exactly the
    scenario the regression-suite re-run exists to catch."""
    return json.dumps({
        "finding_id": "f-1", "root_cause": "typo", "explanation": "fix get_total, also touch helper", "confidence": "high",
        "changes": [
            {"file": "buggy.py", "start_line": 5, "end_line": 5, "original_content": "    return tota\n", "replacement_content": "    return total\n"},
            {"file": "buggy.py", "start_line": 9, "end_line": 9, "original_content": "    return 42\n", "replacement_content": "    return 43\n"},
        ],
    })


# --- 15/25: reproduction passes after fix -> FIX_VERIFIED ---


def test_fix_verified_when_bug_resolved_and_no_regressions(tmp_path, monkeypatch):
    root = _setup(tmp_path)
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _correct_fix_json())

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    assert result.status == "FIX_VERIFIED"
    assert result.reproduction_after == {"status": "passed", "reproduced": False}
    assert result.regression_run["status"] == "passed"
    assert result.proposal is not None


def test_fix_verified_with_an_existing_unrelated_passing_test(tmp_path, monkeypatch):
    root = _setup(tmp_path, with_helper_test=True)
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _correct_fix_json())

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    assert result.status == "FIX_VERIFIED"
    assert result.regression_run["total"] == 2  # the repro test + test_other.py's test_helper


# --- 16/26: reproduction still fails -> FIX_FAILED ---


def test_fix_failed_when_bug_still_reproduces(tmp_path, monkeypatch):
    root = _setup(tmp_path)
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _noop_fix_json())

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    assert result.status == "FIX_FAILED"
    assert result.reproduction_after["reproduced"] is True
    assert result.reproduction_after["exception_type"] == "NameError"


# --- 17/27: regression test fails -> REGRESSION_INTRODUCED ---


def test_regression_introduced_when_fix_breaks_another_test(tmp_path, monkeypatch):
    root = _setup(tmp_path, with_helper_test=True)
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _regression_causing_fix_json())

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    assert result.status == "REGRESSION_INTRODUCED"
    assert result.reproduction_after == {"status": "passed", "reproduced": False}  # the target bug WAS fixed...
    assert result.regression_run["status"] == "failed"  # ...but something else broke
    assert result.regression_run["failed"] >= 1


# --- 28: FIX_VALIDATION_FAILED ---


def test_fix_validation_failed_when_generation_is_exhausted(tmp_path, monkeypatch):
    root = _setup(tmp_path)
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: "not valid json")

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    assert result.status == "FIX_VALIDATION_FAILED"
    assert result.proposal is None
    assert result.attempts == fve.fix_generator.MAX_ATTEMPTS


def test_fix_validation_failed_when_original_content_is_stale(tmp_path, monkeypatch):
    """The generator produced a well-formed proposal, but its
    original_content no longer matches the real file - fix_validator.py
    rejects it, and it's never applied."""
    root = _setup(tmp_path)
    stale_fix = json.dumps({
        "finding_id": "f-1", "root_cause": "typo", "explanation": "e",
        "changes": [{"file": "buggy.py", "start_line": 5, "end_line": 5, "original_content": "    return SOMETHING_ELSE\n", "replacement_content": "    return total\n"}],
    })
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: stale_fix)

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    assert result.status == "FIX_VALIDATION_FAILED"
    assert result.validation_reasons
    assert (root / "buggy.py").read_text() == BUGGY_SOURCE  # never applied


# --- 29: FIX_VERIFICATION_FAILED ---


@pytest.mark.parametrize("status", ["NOT_REPRODUCED", "INCONCLUSIVE", "VERIFICATION_FAILED"])
def test_fix_verification_failed_when_not_actually_a_verified_bug(tmp_path, monkeypatch, status):
    root = _setup(tmp_path)

    def _should_not_be_called(*a, **kw):
        raise AssertionError("LLM must not be called when the finding was never VERIFIED_BUG")

    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", _should_not_be_called)

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(status=status), model="m", provider="ollama")

    assert result.status == "FIX_VERIFICATION_FAILED"
    assert "VERIFIED_BUG" in result.result_description


def test_fix_verification_failed_when_no_reproduction_test_code_available(tmp_path, monkeypatch):
    root = _setup(tmp_path)

    def _should_not_be_called(*a, **kw):
        raise AssertionError("LLM must not be called with nothing to re-run")

    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", _should_not_be_called)

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(test_code=None), _verification(), model="m", provider="ollama")

    assert result.status == "FIX_VERIFICATION_FAILED"


# --- 19: timeout ---


def test_reproduction_rerun_timeout_is_reported_not_raised(tmp_path, monkeypatch):
    root = _setup(tmp_path)
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _correct_fix_json())
    monkeypatch.setattr(
        fve.test_executor, "run_pytest",
        lambda *a, **kw: {"status": "timeout", "exit_code": -1, "duration": 60.0, "stdout": "", "stderr": "", "cases": []},
    )

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    assert result.status == "FIX_VERIFICATION_FAILED"
    assert result.reproduction_after["status"] == "timeout"
    assert result.cleanup_status == "cleaned_up"  # cleanup still happens after a timeout


# --- 20: cleanup ---


def test_workspace_is_deleted_after_a_successful_fix(tmp_path, monkeypatch):
    root = _setup(tmp_path)
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _correct_fix_json())
    captured = {}
    real_create = fve.workspace_isolation.create_workspace

    def _capture(root_arg, prefix="mcp-verify-"):
        ws, copy = real_create(root_arg, prefix=prefix)
        captured["path"] = ws
        return ws, copy

    monkeypatch.setattr(fve.workspace_isolation, "create_workspace", _capture)

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    assert result.cleanup_status == "cleaned_up"
    assert not captured["path"].exists()


def test_workspace_is_deleted_even_when_the_fix_fails(tmp_path, monkeypatch):
    root = _setup(tmp_path)
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _noop_fix_json())
    captured = {}
    real_create = fve.workspace_isolation.create_workspace

    def _capture(root_arg, prefix="mcp-verify-"):
        ws, copy = real_create(root_arg, prefix=prefix)
        captured["path"] = ws
        return ws, copy

    monkeypatch.setattr(fve.workspace_isolation, "create_workspace", _capture)

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    assert result.status == "FIX_FAILED"
    assert result.cleanup_status == "cleaned_up"
    assert not captured["path"].exists()


# --- 21: original project remains unchanged ---


@pytest.mark.parametrize("fix_json_fn", [_correct_fix_json, _noop_fix_json, _regression_causing_fix_json])
def test_original_project_is_never_modified_regardless_of_outcome(tmp_path, monkeypatch, fix_json_fn):
    root = _setup(tmp_path, with_helper_test=True)
    original_buggy = (root / "buggy.py").read_bytes()
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: fix_json_fn())

    fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    assert (root / "buggy.py").read_bytes() == original_buggy
    assert list(root.glob("test_repro_*.py")) == []  # the reproduction test never lands in the real project either


def test_source_integrity_check_forces_verification_failed_on_unexpected_mutation(tmp_path, monkeypatch):
    root = _setup(tmp_path)
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _correct_fix_json())

    real_hash = fve.workspace_isolation.hash_file
    calls = {"n": 0}

    def _fake_hash(root_arg, relative_path):
        calls["n"] += 1
        if calls["n"] == 1:
            return real_hash(root_arg, relative_path)
        return "forced-different-hash"

    monkeypatch.setattr(fve.workspace_isolation, "hash_file", _fake_hash)

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    assert result.source_integrity_verified is False
    assert result.status == "FIX_VERIFICATION_FAILED"


# --- 22/23: no Git commit / no Git push anywhere in Phase 5 ---


def test_no_phase_5_module_contains_a_git_commit_or_push_capability():
    """Static, not behavioral: there is genuinely no code path to
    exercise, because none exists. Confirms that by inspecting the actual
    source of every Phase 5 module for the absence of any git write
    operation."""
    import inspect

    from mcp_project import fix_generator, fix_validator
    from mcp_project import fix_verification_engine as engine_module

    forbidden = ["git commit", "git push", "git.commit", "git.push", "\"commit\"", "'commit'", "\"push\"", "'push'"]
    for module in (fix_generator, fix_validator, engine_module):
        source = inspect.getsource(module)
        for term in forbidden:
            assert term not in source, f"{module.__name__} unexpectedly contains {term!r}"


# --- MCP tool response shape sanity (model-level) ---


def test_result_is_json_serializable(tmp_path, monkeypatch):
    import json as json_module

    root = _setup(tmp_path)
    monkeypatch.setattr(fve.fix_generator.llm_client, "generate_text", lambda prompt, model=None, provider=None: _correct_fix_json())

    result = fve.FixVerificationEngine().verify_fix(root, "proj-1", _finding(), _ai_result(), _reproduction(), _verification(), model="m", provider="ollama")

    json_module.dumps(result.model_dump(mode="json"))  # must not raise
