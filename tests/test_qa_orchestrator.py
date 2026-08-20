from mcp_project import qa_orchestrator, test_generation
from mcp_project.test_history import TestRunStore


def _run(root, **kwargs):
    return qa_orchestrator.run_qa_workflow(root, "proj", TestRunStore(), **kwargs)


def test_no_framework_detected(tmp_path):
    (tmp_path / "README.md").write_text("hello")

    report = _run(tmp_path)

    assert report.framework is None
    assert report.verdict == "NO SUPPORTED FRAMEWORK DETECTED"
    assert report.gaps == []
    assert report.generated_tests == []


def test_existing_tests_only_no_generation(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")

    report = _run(tmp_path, generate_missing_tests=False)

    assert report.tests_detected is True
    assert report.existing_run["status"] == "passed"
    assert report.generated_tests == []
    assert report.verdict in ("PASSING", "PASSING WITH KNOWN GAPS")


def test_existing_failing_tests_reported_as_partially_passing(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_bad():\n    assert 1 == 2\n")

    report = _run(tmp_path, generate_missing_tests=False)

    assert report.existing_run["status"] == "failed"
    assert report.verdict == "PARTIALLY PASSING"


def test_dry_run_skips_generation_and_execution_of_generated_tests(tmp_path, monkeypatch):
    (tmp_path / "auth.py").write_text("def login(username, password):\n    pass\n")
    called = []
    monkeypatch.setattr(test_generation.llm_client, "generate_text", lambda *a, **k: called.append(1) or "def test_x(): pass\n")

    report = _run(tmp_path, dry_run=True)

    assert called == []
    assert report.generated_tests == []
    assert len(report.gaps) == 1
    assert "dry_run=True" in " ".join(report.notes)


def test_no_existing_tests_generates_for_high_priority_gaps(tmp_path, monkeypatch):
    (tmp_path / "auth.py").write_text("def login(username, password):\n    return True\n")
    monkeypatch.setattr(
        test_generation.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: "from auth import login\n\n\ndef test_login():\n    assert login('a', 'b') is True\n",
    )

    report = _run(tmp_path)

    assert report.tests_detected is False
    assert len(report.generated_tests) == 1
    assert report.generated_tests[0]["gap_name"] == "login"
    assert report.generated_tests[0]["status"] == "passed"
    assert report.verdict in ("PASSING", "PASSING WITH KNOWN GAPS")


def test_max_generated_tests_caps_and_notes_the_skip(tmp_path, monkeypatch):
    (tmp_path / "auth.py").write_text(
        "def login(a, b):\n    pass\n\n\ndef logout(a):\n    pass\n\n\ndef authorize(a):\n    pass\n"
    )
    monkeypatch.setattr(
        test_generation.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: "def test_x():\n    assert True\n",
    )

    report = _run(tmp_path, max_generated_tests=1)

    assert len(report.generated_tests) == 1
    assert any("not generated" in n for n in report.notes)


def test_generation_failure_is_recorded_not_raised(tmp_path, monkeypatch):
    (tmp_path / "auth.py").write_text("def login(a, b):\n    pass\n")

    def _raise(*a, **k):
        raise ConnectionError("Could not reach Ollama")

    monkeypatch.setattr(test_generation.llm_client, "generate_text", _raise)

    report = _run(tmp_path)

    assert report.generated_tests[0]["status"] == "generation_failed"
    assert "Ollama" in report.generated_tests[0]["error"]


def test_medium_priority_gaps_are_still_generated_when_no_high_priority_gap_exists(tmp_path, monkeypatch):
    """Regression test: a real live run against a plain, non-auth/payment/
    route function (a discount calculator) generated nothing at all, because
    generation used to be filtered to priority == 'high' only. Gaps are
    already priority-sorted, so taking the first N should generate for
    medium-priority gaps too when nothing higher-priority is competing."""
    (tmp_path / "inventory.py").write_text(
        "def apply_discount(price, percent):\n    \"\"\"Apply a percentage discount.\"\"\"\n    return price - percent\n"
    )
    monkeypatch.setattr(
        test_generation.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: "from inventory import apply_discount\n\n\ndef test_apply_discount():\n    assert apply_discount(100, 10) == 90\n",
    )

    report = _run(tmp_path)

    assert report.gaps[0]["priority"] == "medium"
    assert len(report.generated_tests) == 1
    assert report.generated_tests[0]["gap_name"] == "apply_discount"


def test_low_priority_gaps_are_never_generated(tmp_path, monkeypatch):
    (tmp_path / "constants.py").write_text("def get_version():\n    return 1\n")
    called = []
    monkeypatch.setattr(test_generation.llm_client, "generate_text", lambda *a, **k: called.append(1) or "def test_x(): pass\n")

    report = _run(tmp_path)

    assert report.gaps[0]["priority"] == "low"
    assert called == []
    assert report.generated_tests == []
    assert any("low-priority" in n for n in report.notes)


def test_model_parameter_is_passed_through_to_generation(tmp_path, monkeypatch):
    (tmp_path / "auth.py").write_text("def login(a, b):\n    pass\n")
    captured_models = []

    def _fake_generate_text(prompt, model=None, provider=None):
        captured_models.append(model)
        return "def test_x():\n    assert True\n"

    monkeypatch.setattr(test_generation.llm_client, "generate_text", _fake_generate_text)

    _run(tmp_path, model="qwen2.5:3b")

    assert captured_models == ["qwen2.5:3b"]


def test_provider_parameter_is_passed_through_to_generation(tmp_path, monkeypatch):
    (tmp_path / "auth.py").write_text("def login(a, b):\n    pass\n")
    captured_providers = []

    def _fake_generate_text(prompt, model=None, provider=None):
        captured_providers.append(provider)
        return "def test_x():\n    assert True\n"

    monkeypatch.setattr(test_generation.llm_client, "generate_text", _fake_generate_text)

    _run(tmp_path, model="gpt-4o-mini", provider="openai")

    assert captured_providers == ["openai"]


def test_recommendations_flag_remaining_high_priority_gaps(tmp_path):
    (tmp_path / "auth.py").write_text("def login(a, b):\n    pass\n")

    report = _run(tmp_path, generate_missing_tests=False)

    assert any("high-priority" in r for r in report.recommendations)


# --- progress reporting and cancellation ---


def test_progress_callback_reports_each_stage(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")
    messages = []

    _run(tmp_path, generate_missing_tests=False, progress=messages.append)

    joined = " | ".join(messages)
    assert "Detecting test framework" in joined
    assert "Running existing tests" in joined
    assert "Analyzing source code for test gaps" in joined
    assert "Done. Verdict:" in joined


def test_progress_callback_reports_generation_step_count(tmp_path, monkeypatch):
    (tmp_path / "auth.py").write_text("def login(a, b):\n    pass\n")
    monkeypatch.setattr(test_generation.llm_client, "generate_text", lambda *a, **k: "def test_login():\n    assert True\n")
    messages = []

    _run(tmp_path, progress=messages.append)

    assert any("Generating test 1/1 for login" in m for m in messages)


def test_cancel_before_running_existing_tests_returns_cancelled_verdict(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")

    report = _run(tmp_path, should_cancel=lambda: True)

    assert report.verdict == "CANCELLED"
    assert report.existing_run is None
    assert any("cancelled" in n for n in report.notes)


def test_cancel_stops_before_generating_further_tests(tmp_path, monkeypatch):
    (tmp_path / "auth.py").write_text("def login(a, b):\n    pass\n\n\ndef logout(a):\n    pass\n")
    monkeypatch.setattr(test_generation.llm_client, "generate_text", lambda *a, **k: "def test_x():\n    assert True\n")

    calls = {"n": 0}

    def _cancel_after_first_check():
        calls["n"] += 1
        return calls["n"] > 3  # let framework detection/existing-tests/gap-analysis checks pass, then cancel

    report = _run(tmp_path, should_cancel=_cancel_after_first_check)

    assert report.verdict == "CANCELLED"
    assert report.generated_tests == []
    assert any("cancelled before generating test" in n for n in report.notes)


def test_not_cancelled_run_never_reports_cancelled_verdict(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")

    report = _run(tmp_path, generate_missing_tests=False, should_cancel=lambda: False)

    assert report.verdict != "CANCELLED"
