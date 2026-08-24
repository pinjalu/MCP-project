import logging

import pytest
import requests

from mcp_project import chat_bridge, llm_client


def test_mcp_server_env_forwards_the_openai_key_when_set(monkeypatch):
    """The MCP SDK's stdio_client deliberately does NOT inherit the parent
    process's full environment for the spawned mcp_project.server
    subprocess (see mcp.client.stdio.get_default_environment) - so
    OPENAI_API_KEY being set in the parent shell has no effect on that
    subprocess unless explicitly forwarded here. Confirmed as the real
    cause of "OPENAI_API_KEY is not set" errors from MCP-tool-routed calls
    even with the key correctly set and visible in the same terminal."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    assert chat_bridge.mcp_server_env() == {"OPENAI_API_KEY": "sk-test-123"}


def test_mcp_server_env_forwards_the_grok_key_when_set(monkeypatch):
    """Same gap, same fix, for Grok: XAI_API_KEY being set in the parent
    shell previously had no effect on the spawned subprocess either -
    mcp_server_env() only forwarded OPENAI_API_KEY until Grok support was
    added here too."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("XAI_API_KEY", "xai-test-456")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    assert chat_bridge.mcp_server_env() == {"XAI_API_KEY": "xai-test-456"}


def test_mcp_server_env_forwards_the_groq_key_when_set(monkeypatch):
    """Same gap, same fix, a third time, for Groq (a different service from
    Grok/xAI despite the similar name) - GROQ_API_KEY being set in the
    parent shell previously had no effect on the spawned subprocess either,
    until Groq support was added here too."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test789")

    assert chat_bridge.mcp_server_env() == {"GROQ_API_KEY": "gsk_test789"}


def test_mcp_server_env_forwards_all_keys_when_all_are_set(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    monkeypatch.setenv("XAI_API_KEY", "xai-test-456")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test789")

    assert chat_bridge.mcp_server_env() == {
        "OPENAI_API_KEY": "sk-test-123", "XAI_API_KEY": "xai-test-456", "GROQ_API_KEY": "gsk_test789",
    }


def test_mcp_server_env_is_empty_when_no_keys_are_set(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    assert chat_bridge.mcp_server_env() == {}


def test_chat_model_matches_llm_client_chat_model():
    """chat_bridge.DEFAULT_MODEL is always llm_client.CHAT_MODEL, whatever
    that's currently set to - the two are meant to move together (this
    project has swapped it between qwen2.5:3b and various :cloud models
    several times; a hardcoded name here would need updating every time).
    NOTE: CHAT_MODEL and DEFAULT_MODEL (generation) can currently be the
    SAME model (qwen2.5:3b), by explicit user request, WITHOUT the
    reliability mitigations (tool filtering/sticky context/low temperature)
    that were previously built for and then removed alongside qwen2.5:3b in
    the chat loop - the wrong-tool/empty-reply problems those mitigated are
    expected to resurface unmitigated. That's a known, accepted trade-off,
    not a bug this test should catch."""
    assert chat_bridge.DEFAULT_MODEL == llm_client.CHAT_MODEL


def test_system_prompt_routes_generic_bug_asks_to_the_scan_task():
    """A generic 'find bugs in this project' ask (no described symptom) must
    route to start_bug_scan_task, not start_bug_investigation (which needs a
    described symptom to correlate against tests/git/logs) and not manual
    read_project_file calls (the exact behavior this tool replaced - see
    code_review_scan.py's module docstring)."""
    assert "start_bug_scan_task" in chat_bridge.SYSTEM_PROMPT
    assert "start_bug_investigation" in chat_bridge.SYSTEM_PROMPT
    assert "read_project_file file-by-file" in chat_bridge.SYSTEM_PROMPT


class _FakeResponse:
    def __init__(self, status_code, json_data=None, headers=None, text=""):
        self.status_code = status_code
        self._json_data = json_data
        self.headers = headers or {}
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} error")

    def json(self):
        if self._json_data is None:
            raise ValueError("no JSON body")
        return self._json_data


@pytest.fixture(autouse=True)
def _no_real_sleeping(monkeypatch):
    # retries really do call time.sleep() between attempts - replace it so
    # tests run instantly instead of actually waiting out the backoff.
    monkeypatch.setattr(chat_bridge.time, "sleep", lambda seconds: None)


@pytest.fixture(autouse=True)
def _reset_chat_logger_handlers():
    """configure_logging() attaches handlers to module-level (singleton)
    loggers - without this, handlers from one test's tmp_path would leak
    into the next test, and their open file handles could block Windows
    from cleaning up that tmp_path afterward."""
    original_handlers = list(chat_bridge.logger.handlers)
    original_activity_handlers = list(chat_bridge.activity_logger.handlers)
    yield
    for handler in list(chat_bridge.logger.handlers):
        if handler not in original_handlers:
            chat_bridge.logger.removeHandler(handler)
            handler.close()
    for handler in list(chat_bridge.activity_logger.handlers):
        if handler not in original_activity_handlers:
            chat_bridge.activity_logger.removeHandler(handler)
            handler.close()


def test_ask_ollama_succeeds_on_first_try(monkeypatch):
    monkeypatch.setattr(
        chat_bridge.requests, "post", lambda *a, **k: _FakeResponse(200, {"message": {"role": "assistant", "content": "hi"}})
    )

    result = chat_bridge.asyncio.run(chat_bridge.ask_ollama([], [], provider=llm_client.PROVIDER_OLLAMA))

    assert result == {"role": "assistant", "content": "hi"}


def test_ask_ollama_retries_on_429_then_succeeds(monkeypatch):
    responses = [_FakeResponse(429), _FakeResponse(429), _FakeResponse(200, {"message": {"role": "assistant", "content": "ok"}})]
    calls = []

    def _fake_post(*a, **k):
        calls.append(1)
        return responses.pop(0)

    monkeypatch.setattr(chat_bridge.requests, "post", _fake_post)

    result = chat_bridge.asyncio.run(chat_bridge.ask_ollama([], [], provider=llm_client.PROVIDER_OLLAMA))

    assert result == {"role": "assistant", "content": "ok"}
    assert len(calls) == 3


def test_ask_ollama_raises_clear_error_after_exhausting_retries_for_local_model(monkeypatch):
    """A 429 for a local (non-':cloud') model must NOT be blamed on "the
    cloud service" (see llm_client._rate_limit_message) - that was a real,
    actively misleading bug once qwen2.5:3b became a default anywhere."""
    monkeypatch.setattr(chat_bridge.requests, "post", lambda *a, **k: _FakeResponse(429))

    with pytest.raises(ConnectionError, match="overloaded") as exc_info:
        chat_bridge.asyncio.run(chat_bridge.ask_ollama([], [], model="qwen2.5:3b", provider=llm_client.PROVIDER_OLLAMA))
    assert "local model" in str(exc_info.value)
    assert not str(exc_info.value).startswith("Ollama's cloud service")


def test_ask_ollama_raises_clear_error_after_exhausting_retries_for_cloud_model(monkeypatch):
    """minimax-m3:cloud is an Ollama-hosted cloud-proxied model - passing
    provider='ollama' explicitly here (the chat loop's default is OpenAI
    now, see llm_client.CHAT_PROVIDER) since this test is specifically
    about Ollama's own cloud-rate-limit message, not whatever the current
    default provider happens to be."""
    monkeypatch.setattr(chat_bridge.requests, "post", lambda *a, **k: _FakeResponse(429))

    with pytest.raises(ConnectionError, match="rate-limiting"):
        chat_bridge.asyncio.run(chat_bridge.ask_ollama([], [], model="minimax-m3:cloud", provider=llm_client.PROVIDER_OLLAMA))


def test_ask_ollama_does_not_retry_on_non_429_errors(monkeypatch):
    """A 500 (or any non-429/404 error) raises an explained ConnectionError
    now, not a raw requests.exceptions.HTTPError - same class of fix as the
    confirmed glm-5.2:cloud 403 case (llm_client._http_error_message)."""
    calls = []

    def _fake_post(*a, **k):
        calls.append(1)
        return _FakeResponse(500)

    monkeypatch.setattr(chat_bridge.requests, "post", _fake_post)

    with pytest.raises(ConnectionError, match="HTTP 500"):
        chat_bridge.asyncio.run(chat_bridge.ask_ollama([], [], provider=llm_client.PROVIDER_OLLAMA))

    assert len(calls) == 1


def test_ask_ollama_raises_lookup_error_for_unknown_model(monkeypatch):
    monkeypatch.setattr(chat_bridge.requests, "post", lambda *a, **k: _FakeResponse(404))

    with pytest.raises(LookupError, match="ollama pull"):
        chat_bridge.asyncio.run(chat_bridge.ask_ollama([], [], model="nonexistent-model", provider=llm_client.PROVIDER_OLLAMA))


def test_ask_ollama_raises_connection_error_when_ollama_unreachable(monkeypatch):
    def _fake_post(*a, **k):
        raise requests.exceptions.ConnectionError("refused")

    monkeypatch.setattr(chat_bridge.requests, "post", _fake_post)

    with pytest.raises(ConnectionError, match="ollama serve"):
        chat_bridge.asyncio.run(chat_bridge.ask_ollama([], [], provider=llm_client.PROVIDER_OLLAMA))


def test_retry_delay_honors_retry_after_header():
    response = _FakeResponse(429, headers={"Retry-After": "5"})
    assert chat_bridge._retry_delay_seconds(response, attempt=0) == 5.0


def test_retry_delay_caps_retry_after_header():
    response = _FakeResponse(429, headers={"Retry-After": "9999"})
    assert chat_bridge._retry_delay_seconds(response, attempt=0) == chat_bridge.MAX_RETRY_DELAY_SECONDS


def test_retry_delay_falls_back_to_exponential_backoff_without_header():
    response = _FakeResponse(429)
    assert chat_bridge._retry_delay_seconds(response, attempt=0) == chat_bridge.BASE_RETRY_DELAY_SECONDS
    assert chat_bridge._retry_delay_seconds(response, attempt=1) == chat_bridge.BASE_RETRY_DELAY_SECONDS * 2
    assert chat_bridge._retry_delay_seconds(response, attempt=2) == chat_bridge.BASE_RETRY_DELAY_SECONDS * 4


def test_retry_delay_ignores_unparseable_retry_after_header():
    response = _FakeResponse(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})
    assert chat_bridge._retry_delay_seconds(response, attempt=0) == chat_bridge.BASE_RETRY_DELAY_SECONDS


# --- debug logging ---


def test_configure_logging_creates_the_file_and_directory(tmp_path):
    log_path = tmp_path / "sub" / "chat.log"
    activity_log_path = tmp_path / "sub" / "activity.log"

    result = chat_bridge.configure_logging(log_path, activity_log_path)

    assert result == log_path
    assert log_path.is_file()
    assert activity_log_path.is_file()


def test_configure_logging_is_idempotent(tmp_path):
    log_path = tmp_path / "chat.log"
    activity_log_path = tmp_path / "activity.log"

    chat_bridge.configure_logging(log_path, activity_log_path)
    handlers_after_first_call = len(chat_bridge.logger.handlers)
    activity_handlers_after_first_call = len(chat_bridge.activity_logger.handlers)
    chat_bridge.configure_logging(log_path, activity_log_path)

    assert len(chat_bridge.logger.handlers) == handlers_after_first_call
    assert len(chat_bridge.activity_logger.handlers) == activity_handlers_after_first_call


def test_configure_logging_actually_writes_log_lines(tmp_path):
    log_path = tmp_path / "chat.log"
    activity_log_path = tmp_path / "activity.log"
    chat_bridge.configure_logging(log_path, activity_log_path)

    chat_bridge.logger.info("a distinctive test message")
    chat_bridge.activity_logger.info("a distinctive activity message")

    assert "a distinctive test message" in log_path.read_text(encoding="utf-8")
    assert "a distinctive activity message" in activity_log_path.read_text(encoding="utf-8")


def test_log_field_truncates_long_values():
    long_text = "x" * 1000

    result = chat_bridge._log_field(long_text)

    assert len(result) <= chat_bridge.MAX_LOG_FIELD_CHARS + len("...(truncated)")
    assert result.endswith("...(truncated)")


def test_log_field_renders_dicts_as_compact_json():
    result = chat_bridge._log_field({"path": "/x", "n": 1})

    assert result == '{"path": "/x", "n": 1}'


def test_run_chat_turn_logs_turn_start_hops_tool_calls_and_turn_end(monkeypatch, caplog):
    call_count = {"n": 0}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "register_project", "arguments": {"path": "/x"}}}],
            }
        return {"role": "assistant", "content": "Registered."}

    async def _fake_call_mcp_tool(session, name, arguments):
        return '{"project_id": "x"}'

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    with caplog.at_level(logging.INFO, logger="mcp_project.chat_bridge"):
        reply, tool_events = chat_bridge.asyncio.run(
            chat_bridge.run_chat_turn(None, [], [], "register /x")
        )

    assert reply == "Registered."
    assert [e["name"] for e in tool_events] == ["register_project"]
    assert "TURN START" in caplog.text
    assert "user_input=register /x" in caplog.text
    assert f"HOP 1/{chat_bridge.MAX_TOOL_HOPS}" in caplog.text
    assert "TOOL name=register_project status=OK" in caplog.text
    assert "TURN END" in caplog.text
    assert "tools_called=1" in caplog.text
    assert "tool_sequence=['register_project']" in caplog.text


def test_run_chat_turn_writes_a_plain_english_summary_to_the_activity_log(monkeypatch, caplog):
    call_count = {"n": 0}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "register_project", "arguments": {"path": "/x"}}}],
            }
        return {"role": "assistant", "content": "Registered."}

    async def _fake_call_mcp_tool(session, name, arguments):
        return '{"project_id": "x"}'

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    with caplog.at_level(logging.INFO, logger="mcp_project.chat_bridge.activity"):
        chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], [], "register /x"))

    assert 'You asked: "register /x"' in caplog.text
    assert 'used tool "register_project" (took' in caplog.text
    assert "succeeded" in caplog.text
    assert '{"project_id": "x"}' in caplog.text
    assert "Replied after using 1 tool(s) across 2 request(s) to the model" in caplog.text


# --- progress: structured events for live UI updates (web/app.py's background chat task) ---


def test_run_chat_turn_emits_thinking_then_tool_call_events_in_order(monkeypatch):
    call_count = {"n": 0}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "register_project", "arguments": {"path": "/x"}}}],
            }
        return {"role": "assistant", "content": "Registered."}

    async def _fake_call_mcp_tool(session, name, arguments):
        return '{"project_id": "x"}'

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)
    events = []

    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], [], "register /x", progress=events.append))

    assert [e["type"] for e in events] == ["thinking", "tool_call", "thinking"]
    tool_call_event = events[1]
    assert tool_call_event["name"] == "register_project"
    assert tool_call_event["arguments"] == {"path": "/x"}
    assert tool_call_event["result"] == '{"project_id": "x"}'


def test_run_chat_turn_without_progress_argument_still_works(monkeypatch):
    """The default is a no-op - every existing caller (scripts/chat_with_mcp.py,
    every other test) needs zero changes."""
    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        return {"role": "assistant", "content": "hi"}

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)

    reply, tool_events = chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], [], "hello"))

    assert reply == "hi"
    assert tool_events == []


def test_run_chat_turn_emits_one_thinking_event_per_hop_with_no_tool_calls(monkeypatch):
    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        return {"role": "assistant", "content": "done"}

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    events = []

    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], [], "hi", progress=events.append))

    assert events == [{"type": "thinking"}]


def test_run_chat_turn_logs_error_status_for_a_failed_tool_call(monkeypatch, caplog):
    call_count = {"n": 0}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {"role": "assistant", "tool_calls": [{"function": {"name": "run_test", "arguments": {}}}]}
        return {"role": "assistant", "content": "It failed."}

    async def _fake_call_mcp_tool(session, name, arguments):
        return "ERROR: something went wrong"

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    with caplog.at_level(logging.INFO, logger="mcp_project.chat_bridge"):
        chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], [], "run the tests"))

    assert "TOOL name=run_test status=ERROR" in caplog.text


def test_run_chat_turn_stops_early_when_the_same_tool_call_fails_twice_in_a_row(monkeypatch, caplog):
    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        return {
            "role": "assistant",
            "tool_calls": [{"function": {"name": "register_project", "arguments": {"project_path": "/x"}}}],
        }

    async def _fake_call_mcp_tool(session, name, arguments):
        return "ERROR: Field required: path"

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    with caplog.at_level(logging.INFO, logger="mcp_project.chat_bridge"):
        reply, tool_events = chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], [], "register my project"))

    assert "register_project" in reply
    assert "ERROR: Field required: path" in reply
    assert len(tool_events) == 2
    assert "TURN STOPPED (repeated identical failing tool call)" in caplog.text


def test_run_chat_turn_does_not_stop_early_when_a_failing_call_changes_arguments(monkeypatch):
    call_count = {"n": 0}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        call_count["n"] += 1
        if call_count["n"] <= 2:
            return {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "register_project", "arguments": {"path": f"/x{call_count['n']}"}}}
                ],
            }
        return {"role": "assistant", "content": "gave up"}

    async def _fake_call_mcp_tool(session, name, arguments):
        return "ERROR: not found"

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    reply, tool_events = chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], [], "register my project"))

    assert reply == "gave up"
    assert len(tool_events) == 2


# --- auto-repoll: status-poll tools ("still running?") shouldn't cost a model request each time ---


def test_auto_repoll_status_tool_keeps_polling_directly_until_a_terminal_status(monkeypatch):
    responses = ['{"status": "running"}', '{"status": "completed", "result": "done"}']

    async def _fake_call_mcp_tool(session, name, arguments):
        return responses.pop(0)

    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    tool_events = []
    result = chat_bridge.asyncio.run(
        chat_bridge._auto_repoll_status_tool(
            None, "get_bug_scan_task_status", {"task_id": "t1"}, '{"status": "running"}', tool_events, lambda e: None
        )
    )

    assert result == '{"status": "completed", "result": "done"}'
    assert len(tool_events) == 2  # both repolls recorded, even with zero model requests spent on them
    assert responses == []


def test_auto_repoll_status_tool_returns_immediately_for_an_already_terminal_result(monkeypatch):
    async def _fake_call_mcp_tool(session, name, arguments):
        raise AssertionError("should never call the tool again - the first result was already terminal")

    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    result = chat_bridge.asyncio.run(
        chat_bridge._auto_repoll_status_tool(
            None, "get_bug_scan_task_status", {"task_id": "t1"}, '{"status": "completed"}', [], lambda e: None
        )
    )

    assert result == '{"status": "completed"}'


def test_auto_repoll_status_tool_stops_on_an_error_mid_poll(monkeypatch):
    responses = ['{"status": "running"}', "ERROR: task store lost the task"]

    async def _fake_call_mcp_tool(session, name, arguments):
        return responses.pop(0)

    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    result = chat_bridge.asyncio.run(
        chat_bridge._auto_repoll_status_tool(
            None, "get_bug_scan_task_status", {"task_id": "t1"}, '{"status": "running"}', [], lambda e: None
        )
    )

    assert result == "ERROR: task store lost the task"


def test_auto_repoll_status_tool_gives_up_once_the_time_cap_is_reached(monkeypatch):
    monkeypatch.setattr(chat_bridge, "MAX_AUTO_REPOLL_SECONDS", 3)
    clock = {"t": -1}

    def _fake_monotonic():
        clock["t"] += 1
        return float(clock["t"])

    monkeypatch.setattr(chat_bridge.time, "monotonic", _fake_monotonic)

    calls = []

    async def _fake_call_mcp_tool(session, name, arguments):
        calls.append(1)
        return '{"status": "running"}'

    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    result = chat_bridge.asyncio.run(
        chat_bridge._auto_repoll_status_tool(
            None, "get_bug_scan_task_status", {"task_id": "t1"}, '{"status": "running"}', [], lambda e: None
        )
    )

    assert result == '{"status": "running"}'
    assert len(calls) == 2  # polled twice within the time cap, then gave up instead of looping forever


def test_run_chat_turn_does_not_spend_a_model_request_per_status_poll(monkeypatch):
    """The actual bug this fixes: a long-running bug scan used to cost one
    full ask_ollama request PER POLL just to re-decide "still running, check
    again" - a purely mechanical call - which both wasted real time (100s+
    per poll against a slow cloud model) and put long scans at risk of
    exhausting MAX_TOOL_HOPS on legitimate waiting alone. Confirmed against
    logs/tool_activity.log for a real 30-batch scan that was still only
    3/30 done after 3 polls."""
    ask_calls = {"n": 0}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        ask_calls["n"] += 1
        if ask_calls["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "get_bug_scan_task_status", "arguments": {"task_id": "t1"}}}],
            }
        return {"role": "assistant", "content": "Scan finished."}

    poll_results = ['{"status": "running"}', '{"status": "running"}', '{"status": "completed"}']

    async def _fake_call_mcp_tool(session, name, arguments):
        return poll_results.pop(0)

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    reply, tool_events = chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], [], "check the scan"))

    assert reply == "Scan finished."
    assert ask_calls["n"] == 2  # 1 to trigger the poll, 1 to react to the final result - NOT one per poll
    assert len(tool_events) == 3  # all three polls still recorded despite costing only 2 model requests total


def test_run_chat_turn_logs_when_it_stops_after_too_many_hops(monkeypatch, caplog):
    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        return {"role": "assistant", "tool_calls": [{"function": {"name": "loop_forever", "arguments": {}}}]}

    async def _fake_call_mcp_tool(session, name, arguments):
        return "ok"

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    with caplog.at_level(logging.INFO, logger="mcp_project.chat_bridge"):
        reply, tool_events = chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], [], "do something"))

    assert reply == "(stopped after too many chained tool calls)"
    assert len(tool_events) == chat_bridge.MAX_TOOL_HOPS
    assert "TURN STOPPED" in caplog.text
    assert f"hops_used={chat_bridge.MAX_TOOL_HOPS}/{chat_bridge.MAX_TOOL_HOPS}" in caplog.text


# --- per-turn tool filtering (_select_tools_for_turn, wired into run_chat_turn) ---
#
# Every turn used to send ALL 77 of this project's MCP tools' full schemas
# to the model regardless of what was asked - measured at ~12,101 tokens,
# enough alone to exceed free-tier providers' tokens-per-minute caps
# before the user's own message is even counted. These tests replace
# test_run_chat_turn_passes_the_full_tool_list_through_unfiltered, which
# asserted the exact opposite of the new, intended behavior.


def _sample_tools():
    """A small set spanning several categories - enough to prove selection/
    exclusion without needing all 77 real tool names."""
    names = [
        "register_project", "list_projects",  # core - always included
        "start_bug_scan_task", "get_bug_scan_task_status",  # bug
        "investigate",  # unified_investigation
        "run_test_suite", "start_qa_task",  # testing_qa
        "list_experiments",  # ml_investigation
        "send_slack_message",  # slack
        "github_write_file",  # github
    ]
    return [{"type": "function", "function": {"name": n}} for n in names]


def _tool_names(tools):
    return {t["function"]["name"] for t in tools}


def test_run_chat_turn_filters_to_the_bug_category_for_a_bug_message(monkeypatch):
    captured_tools = []

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        captured_tools.append(tools)
        return {"role": "assistant", "content": "done"}

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)

    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, _sample_tools(), [], "check my project for bugs"))

    names = _tool_names(captured_tools[0])
    assert {"register_project", "list_projects", "start_bug_scan_task", "get_bug_scan_task_status", "investigate"} <= names
    assert "send_slack_message" not in names
    assert "github_write_file" not in names
    assert "list_experiments" not in names


def test_run_chat_turn_filters_to_the_testing_category_for_a_test_message(monkeypatch):
    captured_tools = []

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        captured_tools.append(tools)
        return {"role": "assistant", "content": "done"}

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)

    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, _sample_tools(), [], "run the test suite"))

    names = _tool_names(captured_tools[0])
    assert {"register_project", "run_test_suite", "start_qa_task"} <= names
    assert "start_bug_scan_task" not in names
    assert "send_slack_message" not in names
    assert "github_write_file" not in names


def test_run_chat_turn_falls_back_to_bug_and_unified_for_a_generic_message(monkeypatch):
    """No category's keywords match at all ("hello there") - falls back to
    bug + unified_investigation (this project's own most common use case),
    not the full tool list."""
    captured_tools = []

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        captured_tools.append(tools)
        return {"role": "assistant", "content": "hi"}

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)

    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, _sample_tools(), [], "hello there"))

    names = _tool_names(captured_tools[0])
    assert {"register_project", "list_projects", "start_bug_scan_task", "investigate"} <= names
    assert "run_test_suite" not in names
    assert "send_slack_message" not in names


def test_run_chat_turn_includes_ml_investigation_tools_for_an_ml_message(monkeypatch):
    captured_tools = []

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        captured_tools.append(tools)
        return {"role": "assistant", "content": "done"}

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)

    chat_bridge.asyncio.run(
        chat_bridge.run_chat_turn(None, _sample_tools(), [], "compare my last two mlflow experiment runs")
    )

    names = _tool_names(captured_tools[0])
    assert "list_experiments" in names
    assert "investigate" in names  # unified_investigation rides along with ml_investigation
    assert "send_slack_message" not in names


def test_run_chat_turn_keeps_a_category_available_across_turns_for_follow_up_polling(monkeypatch):
    """The critical correctness case this design exists to handle: turn 1
    triggers the bug category and returns a task_id; turn 2's message alone
    ("what's the status?") shares no keywords with "bug" at all - but
    matching is sticky against the WHOLE conversation, so
    get_bug_scan_task_status must still be reachable to poll it. Matching
    only the current message would silently break this."""
    captured_tools = []

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        captured_tools.append(tools)
        return {"role": "assistant", "content": "ok"}

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    messages = []

    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, _sample_tools(), messages, "check my project for bugs"))
    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, _sample_tools(), messages, "what's the status?"))

    assert "get_bug_scan_task_status" in _tool_names(captured_tools[1])


def test_run_chat_turn_always_includes_core_tools_regardless_of_category(monkeypatch):
    captured_tools = []

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        captured_tools.append(tools)
        return {"role": "assistant", "content": "done"}

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)

    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, _sample_tools(), [], "send a message on slack"))

    names = _tool_names(captured_tools[0])
    assert {"register_project", "list_projects"} <= names
    assert "send_slack_message" in names


# --- provider option (Ollama vs OpenAI) ---


def test_ask_ollama_dispatches_to_openai_when_provider_is_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    monkeypatch.setattr(
        chat_bridge.requests, "post",
        lambda *a, **k: _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "hi from openai"}}]}),
    )

    result = chat_bridge.asyncio.run(chat_bridge.ask_ollama([], [], model="gpt-4o-mini", provider="openai"))

    assert result == {"role": "assistant", "content": "hi from openai"}


def test_run_chat_turn_passes_provider_through_to_ask_ollama(monkeypatch):
    captured = {}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        captured["provider"] = provider
        return {"role": "assistant", "content": "done"}

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)

    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], [], "hi", provider="openai"))

    assert captured["provider"] == "openai"


def test_run_chat_turn_defaults_to_the_configured_chat_provider_when_omitted(monkeypatch):
    """Whatever llm_client.CHAT_PROVIDER is currently set to (see its
    comment for the history/why) - not hardcoded to either provider, so
    this doesn't need updating every time that default changes again."""
    captured = {}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        captured["provider"] = provider
        return {"role": "assistant", "content": "done"}

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)

    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], [], "hi"))

    assert captured["provider"] == llm_client.CHAT_PROVIDER


# --- large tool results: capped for the model's own context, not for the UI ---


def test_run_chat_turn_truncates_a_large_tool_result_before_feeding_it_back_to_the_model(monkeypatch):
    huge_result = "x" * (chat_bridge.MAX_TOOL_RESULT_CHARS_FOR_MODEL + 500)
    call_count = {"n": 0}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "get_bug_scan_task_status", "arguments": {"task_id": "x"}}}],
            }
        return {"role": "assistant", "content": "Done."}

    async def _fake_call_mcp_tool(session, name, arguments):
        return huge_result

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    msgs = []
    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], msgs, "check status"))

    tool_message = next(m for m in msgs if m["role"] == "tool")
    assert len(tool_message["content"]) < len(huge_result)
    assert "truncated" in tool_message["content"]


def test_run_chat_turn_keeps_the_full_tool_result_in_tool_events_and_progress(monkeypatch):
    """Truncation only applies to what the MODEL sees on the next hop -
    the UI (tool_events, progress callback) always gets the real, complete
    result regardless of size."""
    huge_result = "x" * (chat_bridge.MAX_TOOL_RESULT_CHARS_FOR_MODEL + 500)
    call_count = {"n": 0}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "get_bug_scan_task_status", "arguments": {"task_id": "x"}}}],
            }
        return {"role": "assistant", "content": "Done."}

    async def _fake_call_mcp_tool(session, name, arguments):
        return huge_result

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)
    events = []

    reply, tool_events = chat_bridge.asyncio.run(
        chat_bridge.run_chat_turn(None, [], [], "check status", progress=events.append)
    )

    assert tool_events[0]["result"] == huge_result
    tool_call_event = next(e for e in events if e["type"] == "tool_call")
    assert tool_call_event["result"] == huge_result


def test_run_chat_turn_does_not_truncate_a_small_tool_result():
    assert chat_bridge._truncate_tool_result_for_model("short result") == "short result"


# --- tool_call_id (required by OpenAI's API, harmless extra field for Ollama) ---


def test_run_chat_turn_includes_tool_call_id_when_the_call_carries_one(monkeypatch):
    call_count = {"n": 0}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [{"id": "call_abc123", "function": {"name": "register_project", "arguments": {"path": "/x"}}}],
            }
        return {"role": "assistant", "content": "Registered."}

    async def _fake_call_mcp_tool(session, name, arguments):
        return '{"project_id": "x"}'

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    msgs = []
    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], msgs, "register /x"))

    tool_message = next(m for m in msgs if m["role"] == "tool")
    assert tool_message["tool_call_id"] == "call_abc123"


def test_run_chat_turn_omits_tool_call_id_when_the_call_has_none(monkeypatch):
    """Ollama tool_calls in this codebase don't carry an "id" - must not
    inject a literal None/missing key that could confuse a downstream
    provider expecting the field to be absent entirely, not null."""
    call_count = {"n": 0}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {"role": "assistant", "tool_calls": [{"function": {"name": "register_project", "arguments": {"path": "/x"}}}]}
        return {"role": "assistant", "content": "Registered."}

    async def _fake_call_mcp_tool(session, name, arguments):
        return '{"project_id": "x"}'

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)

    msgs = []
    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, [], msgs, "register /x"))

    tool_message = next(m for m in msgs if m["role"] == "tool")
    assert "tool_call_id" not in tool_message
