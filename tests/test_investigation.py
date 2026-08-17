from mcp_project.investigation import score_confidence


def test_confidence_high_requires_all_three_signals():
    assert (
        score_confidence(
            previous_passed=True,
            commit_changed=True,
            failure_file_in_changed_files=True,
            failure_file_has_recent_changes=True,
        )
        == "high"
    )


def test_confidence_not_high_if_no_previous_passing_run():
    result = score_confidence(
        previous_passed=False,
        commit_changed=True,
        failure_file_in_changed_files=True,
        failure_file_has_recent_changes=True,
    )
    assert result != "high"


def test_confidence_not_high_if_commit_did_not_change():
    result = score_confidence(
        previous_passed=True,
        commit_changed=False,
        failure_file_in_changed_files=True,
        failure_file_has_recent_changes=True,
    )
    assert result != "high"


def test_confidence_not_high_if_failure_file_not_among_changed_files():
    result = score_confidence(
        previous_passed=True,
        commit_changed=True,
        failure_file_in_changed_files=False,
        failure_file_has_recent_changes=True,
    )
    assert result != "high"


def test_confidence_medium_when_only_recent_change_signal_present():
    result = score_confidence(
        previous_passed=False,
        commit_changed=False,
        failure_file_in_changed_files=False,
        failure_file_has_recent_changes=True,
    )
    assert result == "medium"


def test_confidence_low_when_no_signals_present():
    result = score_confidence(
        previous_passed=False,
        commit_changed=False,
        failure_file_in_changed_files=False,
        failure_file_has_recent_changes=False,
    )
    assert result == "low"
