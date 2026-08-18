import pytest
import requests

from mcp_project import llm_client


class _FakeResponse:
    def __init__(self, status_code, json_data=None, headers=None):
        self.status_code = status_code
        self._json_data = json_data
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} error")

    def json(self):
        return self._json_data


@pytest.fixture(autouse=True)
def _no_real_sleeping(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: None)


def test_chat_completion_returns_message(monkeypatch):
    monkeypatch.setattr(
        llm_client.requests, "post", lambda *a, **k: _FakeResponse(200, {"message": {"role": "assistant", "content": "hi"}})
    )

    assert llm_client.chat_completion([], []) == {"role": "assistant", "content": "hi"}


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


def test_chat_completion_raises_connection_error_when_unreachable(monkeypatch):
    def _fake_post(*a, **k):
        raise requests.exceptions.ConnectionError("refused")

    monkeypatch.setattr(llm_client.requests, "post", _fake_post)

    with pytest.raises(ConnectionError, match="ollama serve"):
        llm_client.chat_completion([], [])
