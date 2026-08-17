import pytest

from mcp_project import slack_connector
from mcp_project.connector_models import SlackAccount
from mcp_project.slack_connector import SlackConnectorError


class _FakeResponse:
    def __init__(self, json_data, status_code=200):
        self._json_data = json_data
        self.status_code = status_code
        self.text = str(json_data)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._json_data


@pytest.fixture(autouse=True)
def _slack_app_credentials(monkeypatch):
    monkeypatch.setenv("SLACK_CLIENT_ID", "client-123")
    monkeypatch.setenv("SLACK_CLIENT_SECRET", "secret-abc")


def test_build_authorize_url_requires_credentials(monkeypatch):
    monkeypatch.delenv("SLACK_CLIENT_ID", raising=False)
    monkeypatch.delenv("SLACK_CLIENT_SECRET", raising=False)

    with pytest.raises(SlackConnectorError):
        slack_connector.build_authorize_url(lambda account: None)


def test_build_authorize_url_registers_callback_and_embeds_client_id(monkeypatch):
    captured = {}

    def _fake_register_callback(path, handler, port=8766):
        captured["path"] = path
        captured["handler"] = handler
        return "http://127.0.0.1:8766" + path

    monkeypatch.setattr(slack_connector, "register_callback", _fake_register_callback)

    url = slack_connector.build_authorize_url(lambda account: None)

    assert "client_id=client-123" in url
    assert captured["path"] == slack_connector.CALLBACK_PATH
    assert "state=" in url


def test_exchange_code_success(monkeypatch):
    def _fake_post(url, data=None, timeout=None):
        assert url.endswith("/oauth.v2.access")
        return _FakeResponse({"ok": True, "access_token": "xoxb-1", "team": {"id": "T1", "name": "Acme"}, "bot_user_id": "B1"})

    monkeypatch.setattr(slack_connector.requests, "post", _fake_post)

    account = slack_connector.exchange_code("code-1", "http://127.0.0.1:8766/callback/slack")

    assert account == SlackAccount(access_token="xoxb-1", team_id="T1", team_name="Acme", bot_user_id="B1")


def test_exchange_code_failure_raises(monkeypatch):
    monkeypatch.setattr(slack_connector.requests, "post", lambda *a, **k: _FakeResponse({"ok": False, "error": "invalid_code"}))

    with pytest.raises(SlackConnectorError, match="invalid_code"):
        slack_connector.exchange_code("bad-code", "http://127.0.0.1:8766/callback/slack")


def test_send_message_to_channel(monkeypatch):
    def _fake_get(url, headers=None, params=None, timeout=None):
        assert "conversations.list" in url
        return _FakeResponse({"ok": True, "channels": [{"id": "C1", "name": "general"}], "response_metadata": {}})

    def _fake_post(url, headers=None, json=None, timeout=None):
        assert "chat.postMessage" in url
        assert json == {"channel": "C1", "text": "hello"}
        return _FakeResponse({"ok": True, "channel": "C1", "ts": "123.456"})

    monkeypatch.setattr(slack_connector.requests, "get", _fake_get)
    monkeypatch.setattr(slack_connector.requests, "post", _fake_post)

    result = slack_connector.send_message("xoxb-1", "#general", "hello")

    assert result == {"channel": "C1", "ts": "123.456"}


def test_send_message_channel_not_found_raises(monkeypatch):
    monkeypatch.setattr(
        slack_connector.requests, "get", lambda *a, **k: _FakeResponse({"ok": True, "channels": [], "response_metadata": {}})
    )

    with pytest.raises(SlackConnectorError, match="No Slack channel"):
        slack_connector.send_message("xoxb-1", "#nowhere", "hello")


def test_send_message_to_person_dms_them(monkeypatch):
    def _fake_get(url, headers=None, params=None, timeout=None):
        assert "users.list" in url
        return _FakeResponse(
            {
                "ok": True,
                "members": [{"id": "U1", "real_name": "Parth Patel", "name": "parth", "profile": {"display_name": "Parth"}}],
                "response_metadata": {},
            }
        )

    posts = []

    def _fake_post(url, headers=None, json=None, timeout=None):
        posts.append((url, json))
        if "conversations.open" in url:
            return _FakeResponse({"ok": True, "channel": {"id": "D1"}})
        return _FakeResponse({"ok": True, "channel": "D1", "ts": "999"})

    monkeypatch.setattr(slack_connector.requests, "get", _fake_get)
    monkeypatch.setattr(slack_connector.requests, "post", _fake_post)

    result = slack_connector.send_message("xoxb-1", "Parth Patel", "hey")

    assert result == {"channel": "D1", "ts": "999"}
    assert posts[0][1] == {"users": "U1"}


def test_send_message_person_not_found_raises(monkeypatch):
    monkeypatch.setattr(
        slack_connector.requests, "get", lambda *a, **k: _FakeResponse({"ok": True, "members": [], "response_metadata": {}})
    )

    with pytest.raises(SlackConnectorError, match="No Slack user"):
        slack_connector.send_message("xoxb-1", "Nobody", "hi")
