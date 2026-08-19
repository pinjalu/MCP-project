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
