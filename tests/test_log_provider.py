from mcp_project.log_provider import MAX_LOG_FILE_BYTES, get_error_logs


def test_get_error_logs_returns_empty_list_when_no_logs_exist(tmp_path):
    assert get_error_logs(tmp_path) == []


def test_get_error_logs_finds_error_level_lines(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "application.log").write_text(
        "2026-08-17T10:00:00 INFO Server started\n"
        "2026-08-17T10:42:31 ERROR Payment service returned 500\n"
        "2026-08-17T10:43:00 INFO Request completed\n"
    )

    entries = get_error_logs(tmp_path)

    assert len(entries) == 1
    assert entries[0]["level"] == "ERROR"
    assert entries[0]["message"] == "Payment service returned 500"
    assert entries[0]["timestamp"] == "2026-08-17T10:42:31"
    assert entries[0]["source"] == "logs/application.log"


def test_get_error_logs_filters_by_keyword_even_at_info_level(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "application.log").write_text(
        "2026-08-17T10:00:00 INFO checkout request received\n"
        "2026-08-17T10:00:01 INFO unrelated background job ran\n"
    )

    entries = get_error_logs(tmp_path, keywords=["checkout"])

    assert len(entries) == 1
    assert "checkout" in entries[0]["message"]


def test_get_error_logs_respects_limit(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    lines = "\n".join(f"2026-08-17T10:00:{i:02d} ERROR failure {i}" for i in range(10))
    (logs_dir / "application.log").write_text(lines)

    entries = get_error_logs(tmp_path, limit=3)

    assert len(entries) == 3


def test_get_error_logs_handles_unparseable_lines_gracefully(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "application.log").write_text("this is not a structured log line at all\n")

    # Should not raise, and an unparseable line has no level/keyword match by default
    assert get_error_logs(tmp_path) == []


def test_get_error_logs_redacts_tokens_and_passwords(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "application.log").write_text(
        '2026-08-17T10:00:00 ERROR auth failed token="abcdef1234567890" password="hunter2222"\n'
    )

    entries = get_error_logs(tmp_path)

    assert "abcdef1234567890" not in entries[0]["message"]
    assert "hunter2222" not in entries[0]["message"]
    assert "[REDACTED]" in entries[0]["message"]


def test_get_error_logs_only_reads_the_tail_of_a_huge_log_file(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    log_path = logs_dir / "application.log"

    filler = "2026-08-17T09:00:00 INFO padding line\n" * 60_000  # comfortably over MAX_LOG_FILE_BYTES
    marker = "2026-08-17T10:00:00 ERROR the real recent failure\n"
    log_path.write_text(filler + marker)
    assert log_path.stat().st_size > MAX_LOG_FILE_BYTES

    entries = get_error_logs(tmp_path)

    assert any("the real recent failure" in e["message"] for e in entries)
