import subprocess

from mcp_project.bug_models import BugInvestigationStore
from mcp_project.bug_service import (
    assess_root_cause,
    build_timeline,
    collect_evidence,
    find_related_code,
    find_related_tests,
    get_recent_code_changes,
    investigate,
)
from mcp_project.test_history import TestRunStore


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _init_repo(path):
    _run_git(["init", "-q", "-b", "main"], path)
    _run_git(["config", "user.email", "test@example.com"], path)
    _run_git(["config", "user.name", "Test User"], path)


def _commit_all(path, message):
    _run_git(["add", "-A"], path)
    _run_git(["commit", "-q", "-m", message], path)


def _head_hash(path):
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=True)
    return result.stdout.strip()


# --- find_related_code ---


def test_find_related_code_scores_filename_match_higher_than_content_match(tmp_path):
    (tmp_path / "checkout.py").write_text("def total():\n    return 1\n")
    (tmp_path / "unrelated.py").write_text("# mentions checkout in a comment\n")

    results = find_related_code(tmp_path, ["checkout"])

    by_file = {r["file"]: r for r in results}
    assert by_file["checkout.py"]["relevance"] == "high"
    assert "filename contains 'checkout'" in by_file["checkout.py"]["reason"]
    assert by_file["unrelated.py"]["relevance"] == "low"


def test_find_related_code_detects_symbol_definitions(tmp_path):
    (tmp_path / "logic.py").write_text("class Checkout:\n    pass\n")

    results = find_related_code(tmp_path, ["checkout"])

    logic = next(r for r in results if r["file"] == "logic.py")
    assert logic["relevance"] == "high"
    assert "defines class 'Checkout'" in logic["reason"]


def test_find_related_code_excludes_irrelevant_files(tmp_path):
    (tmp_path / "checkout.py").write_text("x = 1\n")
    (tmp_path / "totally_unrelated.py").write_text("y = 2\n")

    results = find_related_code(tmp_path, ["checkout"])

    assert "totally_unrelated.py" not in {r["file"] for r in results}


def test_find_related_code_returns_empty_for_no_keywords(tmp_path):
    (tmp_path / "checkout.py").write_text("x = 1\n")
    assert find_related_code(tmp_path, []) == []


# --- find_related_tests ---


def test_find_related_tests_matches_by_filename(tmp_path):
    (tmp_path / "test_checkout.py").write_text("def test_total():\n    assert True\n")
    (tmp_path / "test_unrelated.py").write_text("def test_other():\n    assert True\n")

    results = find_related_tests(tmp_path, ["checkout"], [])

    assert {r["file"] for r in results} == {"test_checkout.py"}
    assert results[0]["test"] == "test_total"


def test_find_related_tests_matches_by_related_code_stem(tmp_path):
    (tmp_path / "test_billing.py").write_text("def test_calc():\n    assert True\n")

    results = find_related_tests(tmp_path, ["nomatch"], ["src/billing.py"])

    assert {r["file"] for r in results} == {"test_billing.py"}


def test_find_related_tests_excludes_unrelated_tests(tmp_path):
    (tmp_path / "test_unrelated.py").write_text("def test_other():\n    assert True\n")

    results = find_related_tests(tmp_path, ["checkout"], [])

    assert results == []


def test_find_related_tests_returns_empty_when_no_framework_detected(tmp_path):
    (tmp_path / "README.md").write_text("hi")
    assert find_related_tests(tmp_path, ["checkout"], []) == []


# --- get_recent_code_changes ---


def test_get_recent_code_changes_filters_to_related_files(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "checkout.py").write_text("v1")
    (tmp_path / "unrelated.py").write_text("v1")
    _commit_all(tmp_path, "initial")

    (tmp_path / "checkout.py").write_text("v2")
    _commit_all(tmp_path, "Update checkout total calculation")

    (tmp_path / "unrelated.py").write_text("v2")
    _commit_all(tmp_path, "Unrelated tweak")

    changes = get_recent_code_changes(tmp_path, ["checkout.py"], ["checkout"])

    messages = [c["message"] for c in changes]
    assert "Update checkout total calculation" in messages
    assert "Unrelated tweak" not in messages


def test_get_recent_code_changes_returns_empty_for_non_git_project(tmp_path):
    assert get_recent_code_changes(tmp_path, ["checkout.py"], ["checkout"]) == []


# --- build_timeline ---


def test_build_timeline_sorts_dated_events_chronologically():
    recent_changes = [{"commit": "abcdef123456", "message": "fix", "date": "2026-08-17T10:00:00"}]
    logs = [{"timestamp": "2026-08-17T09:00:00", "message": "early log"}]
    test_runs = [{"test": "test_x", "status": "failed", "timestamp": "2026-08-17T11:00:00"}]

    timeline = build_timeline(recent_changes, logs, test_runs)

    assert [e["type"] for e in timeline] == ["log", "git_commit", "test_failure"]


def test_build_timeline_puts_undated_events_after_dated_ones():
    recent_changes = [{"commit": "abcdef123456", "message": "fix", "date": "2026-08-17T10:00:00"}]
    logs = [{"timestamp": None, "message": "no timestamp available"}]

    timeline = build_timeline(recent_changes, logs, [])

    assert timeline[0]["type"] == "git_commit"
    assert timeline[1]["type"] == "log"
    assert timeline[1]["timestamp"] is None


# --- collect_evidence ---


def test_collect_evidence_includes_high_relevance_code_only():
    related_code = [
        {"file": "checkout.py", "reason": "filename contains 'checkout'", "relevance": "high"},
        {"file": "other.py", "reason": "content mentions 'checkout'", "relevance": "low"},
    ]

    evidence = collect_evidence(related_code, [], [], [])

    assert len(evidence) == 1
    assert evidence[0].type == "code"
    assert evidence[0].file == "checkout.py"


def test_collect_evidence_adds_stack_trace_for_failed_test():
    test_runs = [{"test": "test_x", "status": "failed", "file": "test_x.py", "failure_file": "checkout.py", "timestamp": None}]

    evidence = collect_evidence([], test_runs, [], [])

    types = {e.type for e in evidence}
    assert "test" in types
    assert "stack_trace" in types


# --- assess_root_cause ---


def test_assess_root_cause_is_likely_high_when_test_fails_and_commit_matches():
    test_runs = [{"test": "test_x", "status": "failed", "file": "test_x.py", "failure_file": "checkout.py", "timestamp": None}]
    recent_changes = [{"commit": "abc123", "message": "change total calc", "date": None, "files": ["checkout.py"]}]

    result = assess_root_cause(test_runs, recent_changes, [])

    assert result.status == "likely"
    assert result.confidence == "high"
    assert "checkout.py" in result.candidate_cause


def test_assess_root_cause_is_confirmed_with_test_commit_and_log_evidence():
    test_runs = [{"test": "test_x", "status": "failed", "file": "test_x.py", "failure_file": "checkout.py", "timestamp": None}]
    recent_changes = [{"commit": "abc123", "message": "change total calc", "date": None, "files": ["checkout.py"]}]
    logs = [{"timestamp": None, "message": "checkout total calculation error", "level": "ERROR", "source": "app.log"}]

    result = assess_root_cause(test_runs, recent_changes, logs)

    assert result.status == "confirmed"
    assert result.confidence == "high"


def test_assess_root_cause_is_possible_medium_with_only_commit_evidence():
    recent_changes = [{"commit": "abc123", "message": "change total calc", "date": None, "files": ["checkout.py"]}]

    result = assess_root_cause([], recent_changes, [])

    assert result.status == "possible"
    assert result.confidence == "medium"


def test_assess_root_cause_is_unknown_with_no_evidence():
    result = assess_root_cause([], [], [])

    assert result.status == "unknown"
    assert result.confidence == "low"
    assert result.candidate_cause is None


def test_assess_root_cause_notes_contradicting_evidence_when_related_test_passes():
    test_runs = [{"test": "test_x", "status": "passed", "file": "test_x.py", "failure_file": None, "timestamp": None}]

    result = assess_root_cause(test_runs, [], [])

    assert result.status == "unknown"
    assert any("passed" in c for c in result.contradicting_evidence)


# --- investigate() self-flagging a symptom-free (likely misrouted) description ---


def test_investigate_flags_symptom_free_descriptions_and_points_at_the_scan_task(tmp_path):
    report = investigate(
        tmp_path, "proj-1", BugInvestigationStore(), TestRunStore(),
        "check my project for bugs",
    )

    assert any("start_bug_scan_task" in limitation for limitation in report.limitations)


def test_investigate_does_not_flag_when_an_error_message_is_given(tmp_path):
    report = investigate(
        tmp_path, "proj-1", BugInvestigationStore(), TestRunStore(),
        "check my project for bugs", error_message="TypeError: cannot read property of undefined",
    )

    assert not any("start_bug_scan_task" in limitation for limitation in report.limitations)


def test_investigate_does_not_flag_when_a_strong_code_match_is_found(tmp_path):
    (tmp_path / "checkout.py").write_text("class Checkout:\n    pass\n")

    report = investigate(
        tmp_path, "proj-1", BugInvestigationStore(), TestRunStore(),
        "the checkout module looks off, can you check my project?",
    )

    assert not any("start_bug_scan_task" in limitation for limitation in report.limitations)
