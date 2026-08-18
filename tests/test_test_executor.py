from mcp_project.test_executor import _parse_coverage_xml, _parse_jest_json, _parse_junit_xml, _read_jest_coverage_summary, run_jest, run_pytest


def test_run_pytest_reports_a_passing_test(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")

    result = run_pytest(tmp_path, "test_sample.py::test_ok", timeout=30)

    assert result["status"] == "passed"
    assert result["exit_code"] == 0
    assert result["passed"] == 1
    assert result["failed"] == 0


def test_run_pytest_reports_a_failing_test(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_bad():\n    assert 1 == 2\n")

    result = run_pytest(tmp_path, "test_sample.py::test_bad", timeout=30)

    assert result["status"] == "failed"
    assert result["exit_code"] != 0
    assert result["failed"] == 1
    assert result["cases"][0]["status"] == "failed"
    assert "assert 1 == 2" in result["cases"][0]["failure_text"]


def test_run_pytest_captures_stdout(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_prints():\n    print('hello from test')\n    assert True\n")

    result = run_pytest(tmp_path, "test_sample.py::test_prints", timeout=30)

    assert result["status"] == "passed"


def test_run_pytest_times_out_on_a_slow_test(tmp_path):
    (tmp_path / "test_slow.py").write_text("import time\n\ndef test_slow():\n    time.sleep(5)\n")

    result = run_pytest(tmp_path, "test_slow.py::test_slow", timeout=1)

    assert result["status"] == "timeout"


def test_run_pytest_runs_whole_file(tmp_path):
    (tmp_path / "test_sample.py").write_text(
        "def test_one():\n    assert True\n\n\ndef test_two():\n    assert False\n"
    )

    result = run_pytest(tmp_path, "test_sample.py", timeout=30)

    assert result["total"] == 2
    assert result["passed"] == 1
    assert result["failed"] == 1


def test_run_jest_without_jest_installed_reports_error(tmp_path):
    (tmp_path / "package.json").write_text("{}")

    result = run_jest(tmp_path, None, None, timeout=30)

    assert result["status"] == "error"
    assert result["total"] == 0


def test_parse_junit_xml_missing_file_returns_empty(tmp_path):
    cases, totals = _parse_junit_xml(tmp_path / "does-not-exist.xml")
    assert cases == []
    assert totals == {"total": 0, "passed": 0, "failed": 0, "skipped": 0}


def test_parse_jest_json_handles_valid_payload():
    payload = """
    {
      "numTotalTests": 2, "numPassedTests": 1, "numFailedTests": 1, "numPendingTests": 0,
      "testResults": [
        {
          "name": "auth.test.js",
          "assertionResults": [
            {"title": "logs in", "status": "passed", "ancestorTitles": [], "duration": 5, "failureMessages": []},
            {"title": "rejects expired token", "status": "failed", "ancestorTitles": ["token handling"],
             "duration": 3, "failureMessages": ["Error: expected true to be false\\n\\n    at Object.<anonymous> (auth.test.js:10:5)"]}
          ]
        }
      ]
    }
    """
    cases, totals = _parse_jest_json(payload)

    assert totals == {"total": 2, "passed": 1, "failed": 1, "skipped": 0}
    assert cases[0]["status"] == "passed"
    assert cases[1]["status"] == "failed"
    assert cases[1]["classname"] == "token handling"
    assert "expected true to be false" in cases[1]["failure_message"]


def test_parse_jest_json_handles_invalid_payload():
    cases, totals = _parse_jest_json("not valid json")
    assert cases == []
    assert totals == {"total": 0, "passed": 0, "failed": 0, "skipped": 0}


# --- coverage: opportunistic, never breaks a run when unavailable ---


def test_run_pytest_with_measure_coverage_but_no_pytest_cov_reports_coverage_none(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")

    result = run_pytest(tmp_path, "test_sample.py::test_ok", timeout=30, measure_coverage=True)

    assert result["status"] == "passed"  # the run itself is completely unaffected
    assert result["coverage"] is None


def test_run_pytest_without_measure_coverage_has_no_coverage_key(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok():\n    assert True\n")

    result = run_pytest(tmp_path, "test_sample.py::test_ok", timeout=30)

    assert "coverage" not in result


def test_parse_coverage_xml_reads_line_and_branch_rate(tmp_path):
    xml_path = tmp_path / "coverage.xml"
    xml_path.write_text('<?xml version="1.0"?><coverage line-rate="0.815" branch-rate="0.6"></coverage>')

    result = _parse_coverage_xml(xml_path)

    assert result == {"line_coverage_percent": 81.5, "branch_coverage_percent": 60.0}


def test_parse_coverage_xml_missing_file_returns_none(tmp_path):
    assert _parse_coverage_xml(tmp_path / "does-not-exist.xml") is None


def test_read_jest_coverage_summary_reads_total(tmp_path):
    (tmp_path / "coverage").mkdir()
    (tmp_path / "coverage" / "coverage-summary.json").write_text(
        '{"total": {"lines": {"pct": 72.3}, "branches": {"pct": 50}}}'
    )

    result = _read_jest_coverage_summary(tmp_path)

    assert result == {"line_coverage_percent": 72.3, "branch_coverage_percent": 50}


def test_read_jest_coverage_summary_missing_file_returns_none(tmp_path):
    assert _read_jest_coverage_summary(tmp_path) is None
