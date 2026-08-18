from mcp_project.failure_classification import (
    APPLICATION_FAILURE,
    DEPENDENCY_FAILURE,
    ENVIRONMENT_FAILURE,
    TEST_FAILURE,
    UNKNOWN,
    classify_failure,
)


def test_import_error_is_dependency_failure():
    result = classify_failure(exception="ModuleNotFoundError", frames=[], test_file="test_a.py")

    assert result["classification"] == DEPENDENCY_FAILURE
    assert result["confidence"] == "high"


def test_connection_error_is_environment_failure():
    result = classify_failure(exception="ConnectionError", frames=[], test_file="test_a.py")

    assert result["classification"] == ENVIRONMENT_FAILURE


def test_failure_inside_test_file_itself_is_test_failure():
    frames = [{"file": "test_a.py", "line": 5, "function": "test_add"}]

    result = classify_failure(exception="AssertionError", frames=frames, test_file="test_a.py")

    assert result["classification"] == TEST_FAILURE
    assert result["confidence"] == "high"


def test_failure_inside_app_file_is_application_failure():
    frames = [{"file": "app.py", "line": 10, "function": "add"}]

    result = classify_failure(exception="TypeError", frames=frames, test_file="test_a.py")

    assert result["classification"] == APPLICATION_FAILURE


def test_app_failure_confidence_increases_with_recent_git_change():
    frames = [{"file": "app.py", "line": 10, "function": "add"}]

    without_change = classify_failure(exception="TypeError", frames=frames, test_file="test_a.py", app_file_recently_changed=False)
    with_change = classify_failure(exception="TypeError", frames=frames, test_file="test_a.py", app_file_recently_changed=True)

    assert without_change["confidence"] == "medium"
    assert with_change["confidence"] == "high"
    assert any("changed within the recent commit history" in e for e in with_change["evidence"])


def test_passing_siblings_support_test_failure():
    frames = [{"file": "app.py", "line": 10, "function": "add"}]

    result = classify_failure(
        exception="TypeError", frames=frames, test_file="test_a.py", sibling_passed=3, sibling_failed=0
    )

    # app-file frame (1) is offset by the passing-siblings signal (1 for test) -> tie -> UNKNOWN
    assert result["classification"] == UNKNOWN


def test_failing_siblings_strengthen_application_failure():
    frames = [{"file": "app.py", "line": 10, "function": "add"}]

    result = classify_failure(
        exception="TypeError", frames=frames, test_file="test_a.py", sibling_passed=0, sibling_failed=2
    )

    assert result["classification"] == APPLICATION_FAILURE
    assert result["confidence"] == "high"


def test_generated_test_with_no_prior_passing_run_leans_test_failure():
    frames = [{"file": "test_generated.py", "line": 3, "function": "test_add"}]

    result = classify_failure(
        exception="AssertionError",
        frames=frames,
        test_file="test_generated.py",
        is_generated_test=True,
        has_prior_passing_run=False,
    )

    assert result["classification"] == TEST_FAILURE
    assert result["confidence"] == "high"


def test_no_frames_and_no_signals_is_unknown():
    result = classify_failure(exception="AssertionError", frames=[], test_file="test_a.py")

    assert result["classification"] == UNKNOWN
    assert result["confidence"] == "low"


def test_never_touches_or_mentions_modifying_application_code():
    frames = [{"file": "app.py", "line": 10, "function": "add"}]

    result = classify_failure(exception="TypeError", frames=frames, test_file="test_a.py", app_file_recently_changed=True)

    assert result["classification"] == APPLICATION_FAILURE
    assert "fix" not in " ".join(result["evidence"]).lower()
