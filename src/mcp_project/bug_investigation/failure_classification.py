"""Deterministic classification of WHY a test failed: is the fault in the
test itself, the application code it exercises, the environment, or a
missing dependency? No LLM - the same "count independent signals, let
evidence decide" discipline as bug_service.assess_root_cause() and
investigation.py's score_confidence(), extended with a second axis (WHICH
side - test or app - a signal implicates, not just how confident we are).

This module only ever classifies - it never decides what to DO about a
failure. That's test_generation.py's job: only a TEST_FAILURE on a
GENERATED test triggers an automatic rewrite-and-retry; APPLICATION_FAILURE
is always just reported, on generated or hand-written tests alike -
application source is never touched (Part 18).
"""

TEST_FAILURE = "TEST_FAILURE"
APPLICATION_FAILURE = "APPLICATION_FAILURE"
ENVIRONMENT_FAILURE = "ENVIRONMENT_FAILURE"
DEPENDENCY_FAILURE = "DEPENDENCY_FAILURE"
UNKNOWN = "UNKNOWN"

_DEPENDENCY_EXCEPTIONS = {"ImportError", "ModuleNotFoundError"}
_ENVIRONMENT_EXCEPTIONS = {"ConnectionError", "TimeoutError", "FileNotFoundError", "PermissionError"}


def classify_failure(
    exception: str | None,
    frames: list[dict],
    test_file: str,
    sibling_passed: int = 0,
    sibling_failed: int = 0,
    app_file_recently_changed: bool = False,
    is_generated_test: bool = False,
    has_prior_passing_run: bool = False,
) -> dict:
    """Returns {"classification", "confidence", "evidence"}. `frames` is
    failure_parser.parse_failure()'s "frames" list (deepest-last)."""
    if exception in _DEPENDENCY_EXCEPTIONS:
        return {
            "classification": DEPENDENCY_FAILURE,
            "confidence": "high",
            "evidence": [f"{exception} - a required package appears to be missing or not installed"],
        }
    if exception in _ENVIRONMENT_EXCEPTIONS:
        return {
            "classification": ENVIRONMENT_FAILURE,
            "confidence": "medium",
            "evidence": [f"{exception} - looks like an environment/infrastructure issue rather than a logic error"],
        }

    evidence: list[str] = []
    test_score = 0
    app_score = 0

    last_frame = frames[-1] if frames else None
    # pytest reports frame paths with OS-native separators on Windows
    # (backslashes); test_file is always posix-style everywhere else in
    # this codebase - normalize before comparing, or every Windows failure
    # miscompares as "not the test file" even when it plainly is.
    frame_file = last_frame.get("file", "").replace("\\", "/") if last_frame else None
    if last_frame and frame_file == test_file.replace("\\", "/"):
        test_score += 2
        evidence.append(
            f"the failure's deepest stack frame is inside the test file itself ({test_file}:{last_frame.get('line')})"
        )
    elif last_frame and last_frame.get("file"):
        app_score += 1
        evidence.append(
            f"the failure's deepest stack frame is inside application code ({last_frame['file']}:{last_frame.get('line')})"
        )
        if app_file_recently_changed:
            app_score += 1
            evidence.append(f"{last_frame['file']} was changed within the recent commit history")

    if sibling_failed == 0 and sibling_passed > 0:
        test_score += 1
        evidence.append(f"{sibling_passed} other related test(s) still pass - suggests an isolated failure, not a broad break")
    elif sibling_failed > 0:
        app_score += 1
        evidence.append(f"{sibling_failed} other related test(s) are also failing - suggests a broader break, not just this test")

    if is_generated_test and not has_prior_passing_run:
        test_score += 1
        evidence.append("this is a newly generated test with no prior passing run to confirm its assertions are correct")

    if test_score == 0 and app_score == 0:
        return {"classification": UNKNOWN, "confidence": "low", "evidence": ["no distinguishing signal available"]}
    if test_score > app_score:
        confidence = "high" if test_score - app_score >= 2 else "medium"
        return {"classification": TEST_FAILURE, "confidence": confidence, "evidence": evidence}
    if app_score > test_score:
        confidence = "high" if app_score - test_score >= 2 else "medium"
        return {"classification": APPLICATION_FAILURE, "confidence": confidence, "evidence": evidence}
    return {
        "classification": UNKNOWN,
        "confidence": "low",
        "evidence": evidence + ["signals for test-fault and app-fault are evenly balanced"],
    }
