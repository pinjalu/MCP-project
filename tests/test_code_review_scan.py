import json
import threading
import time

from mcp_project import code_review_scan


# --- select_files ---


def test_select_files_includes_python_and_js_source(tmp_path):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    (tmp_path / "widget.js").write_text("function run() {}\n")

    selected, skipped = code_review_scan.select_files(tmp_path)

    assert set(selected) == {"app.py", "widget.js"}
    assert skipped == []


def test_select_files_excludes_test_files(tmp_path):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    (tmp_path / "test_app.py").write_text("def test_handler():\n    assert True\n")

    selected, skipped = code_review_scan.select_files(tmp_path)

    assert selected == ["app.py"]
    assert skipped == [{"file": "test_app.py", "reason": "test file, not application code"}]


def test_select_files_ignores_non_source_files_silently(tmp_path):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    (tmp_path / "README.md").write_text("# hello\n")

    selected, skipped = code_review_scan.select_files(tmp_path)

    assert selected == ["app.py"]
    assert skipped == []  # README isn't a candidate at all - not worth reporting as "skipped"


def test_select_files_excludes_ignored_directories(tmp_path):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    nested = tmp_path / "node_modules" / "pkg"
    nested.mkdir(parents=True)
    (nested / "index.js").write_text("module.exports = {};\n")

    selected, _ = code_review_scan.select_files(tmp_path)

    assert selected == ["app.py"]


def test_select_files_respects_max_files_and_records_overflow(tmp_path):
    for i in range(5):
        (tmp_path / f"mod_{i}.py").write_text("x = 1\n")

    selected, skipped = code_review_scan.select_files(tmp_path, max_files=3)

    assert len(selected) == 3
    assert skipped == [{"file": "2 additional file(s)", "reason": "max_files limit (3) reached"}]


# --- build_batches ---


def test_build_batches_keeps_small_files_in_one_batch():
    contents = {"a.py": "x = 1\n", "b.py": "y = 2\n"}

    batches = code_review_scan.build_batches(["a.py", "b.py"], contents, char_budget=1000)

    assert batches == [["a.py", "b.py"]]


def test_build_batches_splits_across_the_char_budget():
    contents = {"a.py": "x" * 50, "b.py": "y" * 50}

    batches = code_review_scan.build_batches(["a.py", "b.py"], contents, char_budget=60)

    assert batches == [["a.py"], ["b.py"]]


# --- build_review_prompt ---


def test_build_review_prompt_includes_file_markers_and_json_rules():
    prompt = code_review_scan.build_review_prompt(["a.py"], {"a.py": "def f():\n    pass\n"})

    assert "--- FILE: a.py ---" in prompt
    assert "def f():" in prompt
    assert "JSON array" in prompt


# --- parse_findings ---


def _raw_finding(**overrides):
    finding = {
        "file": "a.py", "line": 2, "severity": "high", "category": "bug",
        "title": "Inverted condition", "description": "The check is backwards.", "confidence": "likely",
    }
    finding.update(overrides)
    return finding


def test_parse_findings_happy_path():
    raw = json.dumps([_raw_finding()])

    findings, error = code_review_scan.parse_findings(raw, ["a.py"], {"a.py": "x\ny\nz\n"})

    assert error is None
    assert findings == [
        {"file": "a.py", "line": 2, "severity": "high", "category": "bug", "title": "Inverted condition",
         "description": "The check is backwards.", "confidence": "likely"}
    ]


def test_parse_findings_strips_markdown_fences():
    raw = f"```json\n{json.dumps([_raw_finding()])}\n```"

    findings, error = code_review_scan.parse_findings(raw, ["a.py"], {"a.py": "x\ny\nz\n"})

    assert error is None
    assert len(findings) == 1


def test_parse_findings_extracts_array_from_surrounding_prose():
    raw = f"Here are the findings:\n{json.dumps([_raw_finding()])}\nLet me know if you want more."

    findings, error = code_review_scan.parse_findings(raw, ["a.py"], {"a.py": "x\ny\nz\n"})

    assert error is None
    assert len(findings) == 1


def test_parse_findings_drops_hallucinated_file():
    raw = json.dumps([_raw_finding(file="not_in_batch.py")])

    findings, error = code_review_scan.parse_findings(raw, ["a.py"], {"a.py": "x\ny\nz\n"})

    assert error is None
    assert findings == []


def test_parse_findings_drops_out_of_range_line_but_keeps_finding():
    raw = json.dumps([_raw_finding(line=999)])

    findings, error = code_review_scan.parse_findings(raw, ["a.py"], {"a.py": "x\ny\nz\n"})

    assert error is None
    assert len(findings) == 1
    assert findings[0]["line"] is None
    assert findings[0]["confidence"] == "possible"


def test_parse_findings_coerces_stringified_line_number():
    raw = json.dumps([_raw_finding(line="2")])

    findings, error = code_review_scan.parse_findings(raw, ["a.py"], {"a.py": "x\ny\nz\n"})

    assert findings[0]["line"] == 2


def test_parse_findings_empty_array_is_not_an_error():
    findings, error = code_review_scan.parse_findings("[]", ["a.py"], {"a.py": "x\n"})

    assert error is None
    assert findings == []


def test_parse_findings_returns_error_on_unparseable_response():
    findings, error = code_review_scan.parse_findings("I couldn't find any issues, sorry!", ["a.py"], {"a.py": "x\n"})

    assert findings == []
    assert error is not None


# --- run_bug_scan: real filesystem, only the LLM boundary mocked ---


def test_run_bug_scan_merges_pattern_and_llm_findings(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text('ADMIN_PASSWORD = "hunter2-real-value"\n\ndef handler():\n    pass\n')
    monkeypatch.setattr(
        code_review_scan.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: json.dumps([_raw_finding(file="app.py", line=3, title="handler does nothing")]),
    )

    report = code_review_scan.run_bug_scan(tmp_path, "proj")

    assert report.verdict == "COMPLETED"
    assert report.pattern_finding_count == 1
    assert report.llm_finding_count == 1
    assert len(report.findings) == 2
    sources = {f.source for f in report.findings}
    assert "pattern:hardcoded_secret" in sources
    assert "llm_review" in sources


def test_run_bug_scan_merges_collision_on_same_file_and_line(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text('ADMIN_PASSWORD = "hunter2-real-value"\n')
    monkeypatch.setattr(
        code_review_scan.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: json.dumps([_raw_finding(file="app.py", line=1, title="Hardcoded credential")]),
    )

    report = code_review_scan.run_bug_scan(tmp_path, "proj")

    assert len(report.findings) == 1
    assert report.findings[0].source == "pattern:hardcoded_secret+llm_review"
    assert report.findings[0].title == "Hardcoded credential"


def test_run_bug_scan_dry_run_never_calls_the_llm(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text('ADMIN_PASSWORD = "hunter2-real-value"\n')

    def _boom(prompt, model=None, provider=None):
        raise AssertionError("LLM should not be called in dry_run mode")

    monkeypatch.setattr(code_review_scan.llm_client, "generate_text", _boom)

    report = code_review_scan.run_bug_scan(tmp_path, "proj", dry_run=True)

    assert report.model_used is None
    assert report.llm_finding_count == 0
    assert report.pattern_finding_count == 1
    assert any("dry_run" in note for note in report.limitations)


def test_run_bug_scan_records_llm_failure_as_a_limitation_without_crashing(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    monkeypatch.setattr(
        code_review_scan.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: (_ for _ in ()).throw(ConnectionError("ollama unreachable")),
    )

    report = code_review_scan.run_bug_scan(tmp_path, "proj")

    assert report.verdict == "COMPLETED"
    assert any("ollama unreachable" in note for note in report.limitations)


def test_run_bug_scan_cancels_before_llm_review(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text('ADMIN_PASSWORD = "hunter2-real-value"\n')

    def _boom(prompt, model=None, provider=None):
        raise AssertionError("LLM should not be called once cancellation is requested")

    monkeypatch.setattr(code_review_scan.llm_client, "generate_text", _boom)

    report = code_review_scan.run_bug_scan(tmp_path, "proj", should_cancel=lambda: True)

    assert report.verdict == "CANCELLED"
    assert report.pattern_finding_count == 1  # the fast, free pass still ran before the cancel check


def test_run_bug_scan_always_includes_the_standing_limitation(tmp_path):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")

    report = code_review_scan.run_bug_scan(tmp_path, "proj", dry_run=True)

    assert code_review_scan.STANDING_LIMITATION in report.limitations


def test_run_bug_scan_passes_provider_through_to_generate_text(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    captured = {}

    def _fake_generate_text(prompt, model=None, provider=None):
        captured["model"] = model
        captured["provider"] = provider
        return "[]"

    monkeypatch.setattr(code_review_scan.llm_client, "generate_text", _fake_generate_text)

    report = code_review_scan.run_bug_scan(tmp_path, "proj", model="gpt-4o-mini", provider="openai")

    assert captured == {"model": "gpt-4o-mini", "provider": "openai"}
    assert report.provider_used == "openai"
    assert report.model_used == "gpt-4o-mini"


def test_run_bug_scan_dry_run_leaves_provider_used_none(tmp_path):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")

    report = code_review_scan.run_bug_scan(tmp_path, "proj", dry_run=True)

    assert report.provider_used is None


# --- _review_one_batch: the concurrent worker, unit-tested directly ---


def test_review_one_batch_skips_when_should_cancel_is_true():
    result = code_review_scan._review_one_batch(1, ["a.py"], {"a.py": "x\n"}, "model", "provider", lambda: True)

    assert result["findings"] == []
    assert result["note"].startswith("skipped")


def test_review_one_batch_reviews_normally_when_not_cancelled(monkeypatch):
    monkeypatch.setattr(code_review_scan.llm_client, "generate_text", lambda prompt, model=None, provider=None: json.dumps([_raw_finding()]))

    result = code_review_scan._review_one_batch(1, ["a.py"], {"a.py": "x\ny\nz\n"}, "model", "provider", lambda: False)

    assert len(result["findings"]) == 1
    assert result["note"] is None


# --- concurrency: batches must run in parallel, not one-at-a-time ---


def test_run_bug_scan_processes_batches_concurrently_not_sequentially(tmp_path, monkeypatch):
    """Confirmed real bottleneck: strictly sequential batches meant total
    time was batch_count * per_batch_latency, with no way to speed up a
    slow model's ~100s+/batch cost. 4 files sized to force 4 separate
    batches. Measures actual concurrent-call overlap (max simultaneously
    in-flight calls) rather than absolute wall-clock time, which is
    unreliable under system load - a strictly sequential implementation
    could never show more than 1 call in flight at once, no matter how
    loaded the machine is."""
    for i in range(4):
        (tmp_path / f"mod_{i}.py").write_text("x" * 25_000 + f"\n# file {i}\n")

    lock = threading.Lock()
    active = {"count": 0, "max_seen": 0}

    def _slow_generate_text(prompt, model=None, provider=None):
        with lock:
            active["count"] += 1
            active["max_seen"] = max(active["max_seen"], active["count"])
        time.sleep(0.3)
        with lock:
            active["count"] -= 1
        return "[]"

    monkeypatch.setattr(code_review_scan.llm_client, "generate_text", _slow_generate_text)

    report = code_review_scan.run_bug_scan(tmp_path, "proj")

    assert report.files_scanned == 4
    assert active["max_seen"] > 1  # proves at least 2 batches were genuinely in flight at once


# --- on_partial_result: real findings surfaced while the scan is still running ---


def test_run_bug_scan_calls_on_partial_result_with_running_verdict(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    monkeypatch.setattr(code_review_scan.llm_client, "generate_text", lambda prompt, model=None, provider=None: "[]")
    partials = []

    code_review_scan.run_bug_scan(tmp_path, "proj", on_partial_result=partials.append)

    assert len(partials) >= 2  # at least: right after the pattern scan, and after the one batch
    assert all(p["verdict"] == "RUNNING" for p in partials)


def test_run_bug_scan_on_partial_result_has_pattern_findings_before_any_batch_completes(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text('ADMIN_PASSWORD = "hunter2-real-value"\n')
    monkeypatch.setattr(code_review_scan.llm_client, "generate_text", lambda prompt, model=None, provider=None: "[]")
    partials = []

    code_review_scan.run_bug_scan(tmp_path, "proj", on_partial_result=partials.append)

    assert partials[0]["pattern_finding_count"] == 1


def test_run_bug_scan_dry_run_does_not_call_on_partial_result(tmp_path):
    (tmp_path / "app.py").write_text("def handler():\n    pass\n")
    partials = []

    code_review_scan.run_bug_scan(tmp_path, "proj", dry_run=True, on_partial_result=partials.append)

    assert partials == []
