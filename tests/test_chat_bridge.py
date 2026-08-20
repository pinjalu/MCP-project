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

    assert chat_bridge.mcp_server_env() == {"OPENAI_API_KEY": "sk-test-123"}


def test_mcp_server_env_is_empty_when_key_not_set(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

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
    """configure_logging() attaches handlers to a module-level (singleton)
    logger - without this, handlers from one test's tmp_path would leak
    into the next test, and their open file handles could block Windows
    from cleaning up that tmp_path afterward."""
    original_handlers = list(chat_bridge.logger.handlers)
    yield
    for handler in list(chat_bridge.logger.handlers):
        if handler not in original_handlers:
            chat_bridge.logger.removeHandler(handler)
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

    result = chat_bridge.configure_logging(log_path)

    assert result == log_path
    assert log_path.is_file()


def test_configure_logging_is_idempotent(tmp_path):
    log_path = tmp_path / "chat.log"

    chat_bridge.configure_logging(log_path)
    handlers_after_first_call = len(chat_bridge.logger.handlers)
    chat_bridge.configure_logging(log_path)

    assert len(chat_bridge.logger.handlers) == handlers_after_first_call


def test_configure_logging_actually_writes_log_lines(tmp_path):
    log_path = tmp_path / "chat.log"
    chat_bridge.configure_logging(log_path)

    chat_bridge.logger.info("a distinctive test message")

    assert "a distinctive test message" in log_path.read_text(encoding="utf-8")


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


def test_run_chat_turn_passes_the_full_tool_list_through_unfiltered(monkeypatch):
    """No tool-filtering happens here (removed - it was scaffolding built
    specifically for qwen2.5:3b's unreliability; the cloud model driving
    this loop now doesn't need it): whatever tool list the caller passes in
    is exactly what ask_ollama receives, every hop."""
    all_tools = [
        {"type": "function", "function": {"name": "register_project"}},
        {"type": "function", "function": {"name": "github_write_file"}},
        {"type": "function", "function": {"name": "run_test_suite"}},
    ]
    captured_tools = []

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        captured_tools.append(tools)
        return {"role": "assistant", "content": "done"}

    monkeypatch.setattr(chat_bridge, "ask_ollama", _fake_ask_ollama)

    chat_bridge.asyncio.run(chat_bridge.run_chat_turn(None, all_tools, [], "register this project"))

    assert captured_tools[0] == all_tools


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
