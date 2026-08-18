import pytest
import requests

from mcp_project import chat_bridge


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
    # retries really do call time.sleep() between attempts - replace it so
    # tests run instantly instead of actually waiting out the backoff.
    monkeypatch.setattr(chat_bridge.time, "sleep", lambda seconds: None)


def test_ask_ollama_succeeds_on_first_try(monkeypatch):
    monkeypatch.setattr(
        chat_bridge.requests, "post", lambda *a, **k: _FakeResponse(200, {"message": {"role": "assistant", "content": "hi"}})
    )

    result = chat_bridge.asyncio.run(chat_bridge.ask_ollama([], []))

    assert result == {"role": "assistant", "content": "hi"}


def test_ask_ollama_retries_on_429_then_succeeds(monkeypatch):
    responses = [_FakeResponse(429), _FakeResponse(429), _FakeResponse(200, {"message": {"role": "assistant", "content": "ok"}})]
    calls = []

    def _fake_post(*a, **k):
        calls.append(1)
        return responses.pop(0)

    monkeypatch.setattr(chat_bridge.requests, "post", _fake_post)

    result = chat_bridge.asyncio.run(chat_bridge.ask_ollama([], []))

    assert result == {"role": "assistant", "content": "ok"}
    assert len(calls) == 3


def test_ask_ollama_raises_clear_error_after_exhausting_retries(monkeypatch):
    monkeypatch.setattr(chat_bridge.requests, "post", lambda *a, **k: _FakeResponse(429))

    with pytest.raises(ConnectionError, match="rate-limiting"):
        chat_bridge.asyncio.run(chat_bridge.ask_ollama([], []))


def test_ask_ollama_does_not_retry_on_non_429_errors(monkeypatch):
    calls = []

    def _fake_post(*a, **k):
        calls.append(1)
        return _FakeResponse(500)

    monkeypatch.setattr(chat_bridge.requests, "post", _fake_post)

    with pytest.raises(requests.exceptions.HTTPError):
        chat_bridge.asyncio.run(chat_bridge.ask_ollama([], []))

    assert len(calls) == 1


def test_ask_ollama_raises_lookup_error_for_unknown_model(monkeypatch):
    monkeypatch.setattr(chat_bridge.requests, "post", lambda *a, **k: _FakeResponse(404))

    with pytest.raises(LookupError, match="ollama pull"):
        chat_bridge.asyncio.run(chat_bridge.ask_ollama([], [], model="nonexistent-model"))


def test_ask_ollama_raises_connection_error_when_ollama_unreachable(monkeypatch):
    def _fake_post(*a, **k):
        raise requests.exceptions.ConnectionError("refused")

    monkeypatch.setattr(chat_bridge.requests, "post", _fake_post)

    with pytest.raises(ConnectionError, match="ollama serve"):
        chat_bridge.asyncio.run(chat_bridge.ask_ollama([], []))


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
