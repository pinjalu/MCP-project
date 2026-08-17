from mcp_project.evidence import Evidence, score_confidence


def test_evidence_defaults_to_observed_kind_and_no_id():
    ev = Evidence(type="git_commit", source="git", description="commit abc123 changed x.py")

    assert ev.evidence_kind == "observed"
    assert ev.id is None
    assert ev.metadata == {}


def test_evidence_step5_style_construction_still_works_unchanged():
    # Exactly the call shape ml_service.py has used since Step 5 - proves
    # the Step 6 extension is fully backward compatible.
    ev = Evidence(type="metric", source="mlflow", description="f1 regressed (0.87 -> 0.74)", confidence="likely")

    assert ev.type == "metric"
    assert ev.confidence == "likely"


def test_confidence_high_with_two_strong_signals():
    assert score_confidence(strong_signals=2, supporting_signals=0) == "high"


def test_confidence_medium_with_one_strong_and_one_supporting():
    assert score_confidence(strong_signals=1, supporting_signals=1) == "medium"


def test_confidence_low_with_only_one_signal_total():
    assert score_confidence(strong_signals=1, supporting_signals=0) == "low"
    assert score_confidence(strong_signals=0, supporting_signals=1) == "low"


def test_confidence_unknown_with_no_signals():
    assert score_confidence(strong_signals=0, supporting_signals=0) == "unknown"
