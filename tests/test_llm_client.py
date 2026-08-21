import pytest
import requests

from mcp_project import llm_client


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
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: None)


def test_chat_completion_returns_message(monkeypatch):
    monkeypatch.setattr(
        llm_client.requests, "post", lambda *a, **k: _FakeResponse(200, {"message": {"role": "assistant", "content": "hi"}})
    )

    assert llm_client.chat_completion([], []) == {"role": "assistant", "content": "hi"}


def test_chat_completion_never_overrides_temperature(monkeypatch):
    """No temperature/options override (removed - it was a mitigation built
    specifically for qwen2.5:3b's tool-selection unreliability; the cloud
    model driving the chat loop now doesn't need it) - Ollama's own default
    applies, with or without tools offered."""
    captured = {}

    def _fake_post(url, json, timeout):
        captured.update(json)
        return _FakeResponse(200, {"message": {"role": "assistant", "content": "hi"}})

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    llm_client.chat_completion([], [{"type": "function", "function": {"name": "register_project"}}])

    assert "options" not in captured


def test_generate_text_sends_a_single_user_message_and_no_tools(monkeypatch):
    captured = {}

    def _fake_post(url, json, timeout):
        captured.update(json)
        return _FakeResponse(200, {"message": {"role": "assistant", "content": "def test_x(): pass"}})

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    result = llm_client.generate_text("write a test")

    assert result == "def test_x(): pass"
    assert captured["messages"] == [{"role": "user", "content": "write a test"}]
    assert captured["tools"] == []


def test_generate_text_returns_empty_string_for_missing_content(monkeypatch):
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _FakeResponse(200, {"message": {"role": "assistant"}}))

    assert llm_client.generate_text("write a test") == ""


def test_chat_completion_raises_clear_error_on_read_timeout(monkeypatch):
    """Real bug, not hypothetical: requests.exceptions.ReadTimeout is NOT a
    ConnectionError subclass, so this used to propagate unhandled all the
    way to the web UI and show up as a silent "(no reply)" with no
    explanation - confirmed against a real CPU-only qwen2.5:3b instance
    that took over 180s to respond to a 71-tool request."""

    def _fake_post(*a, **k):
        raise requests.exceptions.ReadTimeout("timed out")

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    with pytest.raises(ConnectionError, match="didn't respond within"):
        llm_client.chat_completion([], [{"a": 1}, {"b": 2}], model="qwen2.5:3b")


def test_chat_completion_raises_connection_error_when_unreachable(monkeypatch):
    def _fake_post(*a, **k):
        raise requests.exceptions.ConnectionError("refused")

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    with pytest.raises(ConnectionError, match="ollama serve"):
        llm_client.chat_completion([], [])


def test_rate_limit_message_for_cloud_model_blames_the_cloud_service():
    message = llm_client._rate_limit_message("minimax-m3:cloud")

    assert "cloud service is rate-limiting" in message


def test_rate_limit_message_for_local_model_does_not_blame_the_cloud_service():
    message = llm_client._rate_limit_message("qwen2.5:3b")

    assert "overloaded" in message
    assert not message.startswith("Ollama's cloud service")


def test_chat_completion_429_uses_the_model_specific_message(monkeypatch):
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _FakeResponse(429))

    with pytest.raises(ConnectionError, match="overloaded"):
        llm_client.chat_completion([], [], model="qwen2.5:3b")


def test_chat_completion_429_surfaces_ollamas_real_error_detail(monkeypatch):
    """Confirmed real body from a genuine weekly-limited account:
    {"error": "you (empirictest65) have reached your weekly usage limit,
    upgrade for higher limits: https://ollama.com/upgrade"} - the message
    used to be fully generic ("wait a bit and try again"), actively wrong
    advice for a weekly cap that waiting a few seconds can't fix."""
    monkeypatch.setattr(
        llm_client.requests, "post",
        lambda *a, **k: _FakeResponse(429, {"error": "you (empirictest65) have reached your weekly usage limit, upgrade for higher limits: https://ollama.com/upgrade"}),
    )

    with pytest.raises(ConnectionError, match="hard usage cap") as exc_info:
        llm_client.chat_completion([], [], model="minimax-m3:cloud")
    assert "weekly usage limit" in str(exc_info.value)
    assert "ollama.com/upgrade" in str(exc_info.value)


def test_chat_completion_429_quota_exhausted_skips_wasted_retries(monkeypatch):
    calls = []

    def _fake_post(*a, **k):
        calls.append(1)
        return _FakeResponse(429, {"error": "you (x) have reached your weekly usage limit, upgrade for higher limits: https://ollama.com/upgrade"})

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    with pytest.raises(ConnectionError, match="hard usage cap"):
        llm_client.chat_completion([], [], model="minimax-m3:cloud")

    assert len(calls) == 1


def test_chat_completion_429_transient_overload_still_retries(monkeypatch):
    """A plain 429 with no quota-specific wording is still treated as
    transient and retried, unlike the quota-exhausted case above."""
    calls = []

    def _fake_post(*a, **k):
        calls.append(1)
        return _FakeResponse(429)

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    with pytest.raises(ConnectionError):
        llm_client.chat_completion([], [], model="minimax-m3:cloud")

    assert len(calls) == llm_client.MAX_429_RETRIES + 1


def test_chat_completion_403_surfaces_ollamas_actual_error_message(monkeypatch):
    """Real, confirmed case: glm-5.2:cloud returned HTTP 403 with body
    {"error": "this model requires a subscription, upgrade for access:
    ..."}. This used to propagate as a raw, uninformative
    requests.exceptions.HTTPError (a 500 in the web UI, no explanation) -
    same class of bug as the ReadTimeout one. Now it's an honest
    ConnectionError carrying Ollama's own message."""
    monkeypatch.setattr(
        llm_client.requests, "post",
        lambda *a, **k: _FakeResponse(403, {"error": "this model requires a subscription, upgrade for access: https://ollama.com/upgrade"}),
    )

    with pytest.raises(ConnectionError, match="requires a subscription"):
        llm_client.chat_completion([], [], model="glm-5.2:cloud")


def test_chat_completion_arbitrary_error_falls_back_to_response_text(monkeypatch):
    """If Ollama's error body isn't the expected {"error": ...} JSON shape,
    fall back to the raw response text rather than silently losing the
    detail (or crashing while trying to explain the crash)."""
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _FakeResponse(500, text="internal server error"))

    with pytest.raises(ConnectionError, match="internal server error"):
        llm_client.chat_completion([], [], model="qwen2.5:3b")


def test_chat_completion_rejects_an_unknown_provider():
    with pytest.raises(ValueError, match="Unknown provider"):
        llm_client.chat_completion([], [], provider="anthropic")


# --- OpenAI provider ---


def test_openai_chat_completion_raises_a_clear_error_when_api_key_missing(monkeypatch):
    monkeypatch.delenv(llm_client.OPENAI_API_KEY_ENV_VAR, raising=False)

    with pytest.raises(ConnectionError, match="OPENAI_API_KEY"):
        llm_client.chat_completion([], [], model="gpt-4o-mini", provider="openai")


def test_openai_chat_completion_sends_bearer_auth_and_no_tools_key_when_empty(monkeypatch):
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    captured = {}

    def _fake_post(url, json, headers, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "hi"}}]})

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    result = llm_client.chat_completion([{"role": "user", "content": "hi"}], [], model="gpt-4o-mini", provider="openai")

    assert result == {"role": "assistant", "content": "hi"}
    assert captured["url"] == llm_client.OPENAI_CHAT_URL
    assert captured["headers"]["Authorization"] == "Bearer sk-test-123"
    assert "tools" not in captured["json"]


def test_openai_chat_completion_includes_tools_key_when_non_empty(monkeypatch):
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    captured = {}
    tools = [{"type": "function", "function": {"name": "register_project"}}]

    def _fake_post(url, json, headers, timeout):
        captured.update(json)
        return _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "hi"}}]})

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    llm_client.chat_completion([], tools, model="gpt-4o-mini", provider="openai")

    assert captured["tools"] == tools


def test_openai_chat_completion_parses_message_from_choices(monkeypatch):
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    monkeypatch.setattr(
        llm_client.requests, "post",
        lambda *a, **k: _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]}}]}),
    )

    result = llm_client.chat_completion([], [], model="gpt-4o-mini", provider="openai")

    assert result == {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]}


def test_openai_chat_completion_retries_on_429_then_succeeds(monkeypatch):
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    responses = iter([_FakeResponse(429), _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]})])
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: next(responses))

    result = llm_client.chat_completion([], [], model="gpt-4o-mini", provider="openai")

    assert result["content"] == "ok"


def test_openai_chat_completion_429_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _FakeResponse(429))

    with pytest.raises(ConnectionError, match="rate-limiting"):
        llm_client.chat_completion([], [], model="gpt-4o-mini", provider="openai")


def test_openai_chat_completion_429_with_insufficient_quota_reports_a_billing_issue(monkeypatch):
    """A 429 with error.type "insufficient_quota" means no credits/payment
    method on the account - waiting and retrying can never fix that, so the
    message must say so distinctly from a genuine rate limit (confirmed
    real-world case: a fresh OpenAI account with no billing set up)."""
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    monkeypatch.setattr(
        llm_client.requests, "post",
        lambda *a, **k: _FakeResponse(
            429, {"error": {"message": "You exceeded your current quota, please check your plan and billing details.", "type": "insufficient_quota"}}
        ),
    )

    with pytest.raises(ConnectionError, match="BILLING issue") as exc_info:
        llm_client.chat_completion([], [], model="gpt-4o-mini", provider="openai")
    assert "platform.openai.com/account/billing" in str(exc_info.value)


def test_openai_chat_completion_429_without_quota_type_reports_a_plain_rate_limit(monkeypatch):
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    monkeypatch.setattr(
        llm_client.requests, "post",
        lambda *a, **k: _FakeResponse(429, {"error": {"message": "Rate limit reached for requests", "type": "requests"}}),
    )

    with pytest.raises(ConnectionError) as exc_info:
        llm_client.chat_completion([], [], model="gpt-4o-mini", provider="openai")
    assert "BILLING issue" not in str(exc_info.value)
    assert "account/limits" in str(exc_info.value)


def test_openai_chat_completion_429_insufficient_quota_skips_wasted_retries(monkeypatch):
    """Retrying a billing problem can never succeed - the call should fail
    on the FIRST attempt instead of burning all MAX_429_RETRIES (and their
    backoff delays) on something no amount of waiting fixes."""
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    calls = []

    def _fake_post(*a, **k):
        calls.append(1)
        return _FakeResponse(429, {"error": {"message": "no credits", "type": "insufficient_quota"}})

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    with pytest.raises(ConnectionError, match="BILLING issue"):
        llm_client.chat_completion([], [], model="gpt-4o-mini", provider="openai")

    assert len(calls) == 1


def test_openai_chat_completion_401_reports_a_bad_api_key(monkeypatch):
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _FakeResponse(401))

    with pytest.raises(ConnectionError, match="rejected the OPENAI_API_KEY"):
        llm_client.chat_completion([], [], model="gpt-4o-mini", provider="openai")


def test_openai_chat_completion_404_reports_unknown_model(monkeypatch):
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _FakeResponse(404))

    with pytest.raises(LookupError, match="doesn't recognize model"):
        llm_client.chat_completion([], [], model="bogus-model", provider="openai")


def test_openai_chat_completion_arbitrary_error_surfaces_the_nested_message(monkeypatch):
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    monkeypatch.setattr(
        llm_client.requests, "post",
        lambda *a, **k: _FakeResponse(500, {"error": {"message": "server had an error", "type": "server_error"}}),
    )

    with pytest.raises(ConnectionError, match="server had an error"):
        llm_client.chat_completion([], [], model="gpt-4o-mini", provider="openai")


def test_openai_chat_completion_falls_back_to_response_text_for_malformed_error_body(monkeypatch):
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _FakeResponse(500, text="upstream failure"))

    with pytest.raises(ConnectionError, match="upstream failure"):
        llm_client.chat_completion([], [], model="gpt-4o-mini", provider="openai")


def test_generate_text_passes_provider_through_to_openai(monkeypatch):
    monkeypatch.setenv(llm_client.OPENAI_API_KEY_ENV_VAR, "sk-test-123")
    captured = {}

    def _fake_post(url, json, headers, timeout):
        captured["url"] = url
        return _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "generated"}}]})

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    result = llm_client.generate_text("write a test", model="gpt-4o-mini", provider="openai")

    assert result == "generated"
    assert captured["url"] == llm_client.OPENAI_CHAT_URL


# --- Grok (xAI) provider - shares _openai_compatible_chat_completion with OpenAI ---


def test_grok_chat_completion_raises_a_clear_error_when_api_key_missing(monkeypatch):
    monkeypatch.delenv(llm_client.GROK_API_KEY_ENV_VAR, raising=False)

    with pytest.raises(ConnectionError, match="XAI_API_KEY") as exc_info:
        llm_client.chat_completion([], [], model="grok-2-latest", provider="grok")
    assert "provider='grok'" in str(exc_info.value)


def test_grok_chat_completion_sends_bearer_auth_to_the_grok_url(monkeypatch):
    monkeypatch.setenv(llm_client.GROK_API_KEY_ENV_VAR, "xai-test-123")
    captured = {}

    def _fake_post(url, json, headers, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "hi"}}]})

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    result = llm_client.chat_completion([{"role": "user", "content": "hi"}], [], model="grok-2-latest", provider="grok")

    assert result == {"role": "assistant", "content": "hi"}
    assert captured["url"] == llm_client.GROK_CHAT_URL
    assert captured["headers"]["Authorization"] == "Bearer xai-test-123"
    assert "tools" not in captured["json"]


def test_grok_chat_completion_retries_on_429_then_succeeds(monkeypatch):
    monkeypatch.setenv(llm_client.GROK_API_KEY_ENV_VAR, "xai-test-123")
    responses = iter([_FakeResponse(429), _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]})])
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: next(responses))

    result = llm_client.chat_completion([], [], model="grok-2-latest", provider="grok")

    assert result["content"] == "ok"


def test_grok_chat_completion_429_with_insufficient_quota_reports_a_billing_issue(monkeypatch):
    monkeypatch.setenv(llm_client.GROK_API_KEY_ENV_VAR, "xai-test-123")
    monkeypatch.setattr(
        llm_client.requests, "post",
        lambda *a, **k: _FakeResponse(429, {"error": {"message": "You exceeded your current quota", "type": "insufficient_quota"}}),
    )

    with pytest.raises(ConnectionError, match="BILLING issue") as exc_info:
        llm_client.chat_completion([], [], model="grok-2-latest", provider="grok")
    assert "Grok account" in str(exc_info.value)


def test_grok_chat_completion_401_reports_a_bad_api_key(monkeypatch):
    monkeypatch.setenv(llm_client.GROK_API_KEY_ENV_VAR, "xai-test-123")
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _FakeResponse(401))

    with pytest.raises(ConnectionError, match="rejected the XAI_API_KEY"):
        llm_client.chat_completion([], [], model="grok-2-latest", provider="grok")


def test_grok_chat_completion_404_reports_unknown_model(monkeypatch):
    monkeypatch.setenv(llm_client.GROK_API_KEY_ENV_VAR, "xai-test-123")
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _FakeResponse(404))

    with pytest.raises(LookupError, match="Grok doesn't recognize model"):
        llm_client.chat_completion([], [], model="bogus-model", provider="grok")


def test_grok_chat_completion_arbitrary_error_surfaces_the_nested_message(monkeypatch):
    monkeypatch.setenv(llm_client.GROK_API_KEY_ENV_VAR, "xai-test-123")
    monkeypatch.setattr(
        llm_client.requests, "post",
        lambda *a, **k: _FakeResponse(500, {"error": {"message": "server had an error", "type": "server_error"}}),
    )

    with pytest.raises(ConnectionError, match="server had an error"):
        llm_client.chat_completion([], [], model="grok-2-latest", provider="grok")


def test_generate_text_passes_provider_through_to_grok(monkeypatch):
    monkeypatch.setenv(llm_client.GROK_API_KEY_ENV_VAR, "xai-test-123")
    captured = {}

    def _fake_post(url, json, headers, timeout):
        captured["url"] = url
        return _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "generated"}}]})

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    result = llm_client.generate_text("write a test", model="grok-2-latest", provider="grok")

    assert result == "generated"
    assert captured["url"] == llm_client.GROK_CHAT_URL


def test_openai_and_grok_are_independent_providers(monkeypatch):
    """Setting only the Grok key must not accidentally satisfy an OpenAI
    call, or vice versa - each provider's own env var gate is independent."""
    monkeypatch.delenv(llm_client.OPENAI_API_KEY_ENV_VAR, raising=False)
    monkeypatch.setenv(llm_client.GROK_API_KEY_ENV_VAR, "xai-test-123")

    with pytest.raises(ConnectionError, match="OPENAI_API_KEY"):
        llm_client.chat_completion([], [], model="gpt-4o-mini", provider="openai")


def test_chat_completion_rejects_a_genuine_unknown_provider():
    with pytest.raises(ValueError, match="Unknown provider"):
        llm_client.chat_completion([], [], provider="anthropic")


# --- Groq provider - a DIFFERENT service from Grok/xAI above, despite the
# similar name; shares _openai_compatible_chat_completion the same way ---


def test_groq_chat_completion_raises_a_clear_error_when_api_key_missing(monkeypatch):
    monkeypatch.delenv(llm_client.GROQ_API_KEY_ENV_VAR, raising=False)

    with pytest.raises(ConnectionError, match="GROQ_API_KEY") as exc_info:
        llm_client.chat_completion([], [], model="openai/gpt-oss-120b", provider="groq")
    assert "provider='groq'" in str(exc_info.value)


def test_groq_chat_completion_sends_bearer_auth_to_the_groq_url(monkeypatch):
    monkeypatch.setenv(llm_client.GROQ_API_KEY_ENV_VAR, "gsk_test123")
    captured = {}

    def _fake_post(url, json, headers, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "hi"}}]})

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    result = llm_client.chat_completion([{"role": "user", "content": "hi"}], [], model="openai/gpt-oss-120b", provider="groq")

    assert result == {"role": "assistant", "content": "hi"}
    assert captured["url"] == llm_client.GROQ_CHAT_URL
    assert captured["headers"]["Authorization"] == "Bearer gsk_test123"
    assert "tools" not in captured["json"]


def test_groq_chat_completion_retries_on_429_then_succeeds(monkeypatch):
    monkeypatch.setenv(llm_client.GROQ_API_KEY_ENV_VAR, "gsk_test123")
    responses = iter([_FakeResponse(429), _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]})])
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: next(responses))

    result = llm_client.chat_completion([], [], model="openai/gpt-oss-120b", provider="groq")

    assert result["content"] == "ok"


def test_groq_chat_completion_429_with_insufficient_quota_reports_a_billing_issue(monkeypatch):
    monkeypatch.setenv(llm_client.GROQ_API_KEY_ENV_VAR, "gsk_test123")
    monkeypatch.setattr(
        llm_client.requests, "post",
        lambda *a, **k: _FakeResponse(429, {"error": {"message": "You exceeded your current quota", "type": "insufficient_quota"}}),
    )

    with pytest.raises(ConnectionError, match="BILLING issue") as exc_info:
        llm_client.chat_completion([], [], model="openai/gpt-oss-120b", provider="groq")
    assert "Groq account" in str(exc_info.value)


def test_groq_chat_completion_401_reports_a_bad_api_key(monkeypatch):
    monkeypatch.setenv(llm_client.GROQ_API_KEY_ENV_VAR, "gsk_test123")
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _FakeResponse(401))

    with pytest.raises(ConnectionError, match="rejected the GROQ_API_KEY"):
        llm_client.chat_completion([], [], model="openai/gpt-oss-120b", provider="groq")


def test_groq_chat_completion_404_reports_unknown_model(monkeypatch):
    monkeypatch.setenv(llm_client.GROQ_API_KEY_ENV_VAR, "gsk_test123")
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _FakeResponse(404))

    with pytest.raises(LookupError, match="Groq doesn't recognize model"):
        llm_client.chat_completion([], [], model="bogus-model", provider="groq")


def test_groq_chat_completion_arbitrary_error_surfaces_the_nested_message(monkeypatch):
    monkeypatch.setenv(llm_client.GROQ_API_KEY_ENV_VAR, "gsk_test123")
    monkeypatch.setattr(
        llm_client.requests, "post",
        lambda *a, **k: _FakeResponse(500, {"error": {"message": "server had an error", "type": "server_error"}}),
    )

    with pytest.raises(ConnectionError, match="server had an error"):
        llm_client.chat_completion([], [], model="openai/gpt-oss-120b", provider="groq")


def test_generate_text_passes_provider_through_to_groq(monkeypatch):
    monkeypatch.setenv(llm_client.GROQ_API_KEY_ENV_VAR, "gsk_test123")
    captured = {}

    def _fake_post(url, json, headers, timeout):
        captured["url"] = url
        return _FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "generated"}}]})

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    result = llm_client.generate_text("write a test", model="openai/gpt-oss-120b", provider="groq")

    assert result == "generated"
    assert captured["url"] == llm_client.GROQ_CHAT_URL


def test_grok_and_groq_are_independent_providers(monkeypatch):
    """The whole point of keeping these separate: a real Groq key
    (gsk_... prefix) must not satisfy a Grok/xAI call, or vice versa -
    confirmed real-world confusion between the two similarly-named
    services, not a hypothetical edge case."""
    monkeypatch.delenv(llm_client.GROK_API_KEY_ENV_VAR, raising=False)
    monkeypatch.setenv(llm_client.GROQ_API_KEY_ENV_VAR, "gsk_test123")

    with pytest.raises(ConnectionError, match="XAI_API_KEY"):
        llm_client.chat_completion([], [], model="grok-4.6", provider="grok")
