import pytest

from mcp_project import teams_connector
from mcp_project.connector_models import TeamsAccount
from mcp_project.teams_connector import TeamsConnectorError


class _FakeResponse:
    def __init__(self, json_data, status_code=200, text=None):
        self._json_data = json_data
        self.status_code = status_code
        self.text = text if text is not None else str(json_data)

    def json(self):
        return self._json_data


@pytest.fixture(autouse=True)
def _teams_app_credentials(monkeypatch):
    monkeypatch.setenv("TEAMS_CLIENT_ID", "client-abc")
    monkeypatch.setenv("TEAMS_TENANT_ID", "tenant-1")


def test_build_authorize_url_requires_client_id(monkeypatch):
    monkeypatch.delenv("TEAMS_CLIENT_ID", raising=False)

    with pytest.raises(TeamsConnectorError):
        teams_connector.build_authorize_url(lambda account: None)


def test_build_authorize_url_uses_pkce_and_tenant(monkeypatch):
    monkeypatch.setattr(teams_connector, "register_callback", lambda path, handler, port=8766: "http://127.0.0.1:8766" + path)

    url = teams_connector.build_authorize_url(lambda account: None)

    assert "login.microsoftonline.com/tenant-1" in url
    assert "client_id=client-abc" in url
    assert "code_challenge=" in url
    assert "code_challenge_method=S256" in url


def test_exchange_code_success(monkeypatch):
    def _fake_post(url, data=None, timeout=None):
        assert "oauth2/v2.0/token" in url
        return _FakeResponse({"access_token": "graph-token", "refresh_token": "refresh-1"})

    def _fake_get(url, headers=None, params=None, timeout=None):
        assert url.endswith("/me")
        return _FakeResponse({"displayName": "Jane Doe", "id": "U1"})

    monkeypatch.setattr(teams_connector.requests, "post", _fake_post)
    monkeypatch.setattr(teams_connector.requests, "get", _fake_get)

    account = teams_connector.exchange_code("code-1", "http://127.0.0.1:8766/callback/teams", "verifier-1")

    assert account == TeamsAccount(access_token="graph-token", refresh_token="refresh-1", display_name="Jane Doe", user_id="U1")


def test_exchange_code_failure_raises(monkeypatch):
    monkeypatch.setattr(teams_connector.requests, "post", lambda *a, **k: _FakeResponse({}, status_code=400, text="bad request"))

    with pytest.raises(TeamsConnectorError, match="bad request"):
        teams_connector.exchange_code("bad", "http://127.0.0.1:8766/callback/teams", "verifier-1")


def test_send_message_to_channel(monkeypatch):
    def _fake_get(url, headers=None, params=None, timeout=None):
        if url.endswith("/me/joinedTeams"):
            return _FakeResponse({"value": [{"id": "T1", "displayName": "Engineering"}]})
        if "/channels" in url:
            return _FakeResponse({"value": [{"id": "C1", "displayName": "general"}]})
        raise AssertionError(f"unexpected GET {url}")

    posts = []

    def _fake_post(url, headers=None, json=None, timeout=None):
        posts.append((url, json))
        return _FakeResponse({"id": "msg-1"})

    monkeypatch.setattr(teams_connector.requests, "get", _fake_get)
    monkeypatch.setattr(teams_connector.requests, "post", _fake_post)

    result = teams_connector.send_message("token", "me-id", "Engineering/general", "hello")

    assert result == {"team_id": "T1", "channel_id": "C1", "message_id": "msg-1"}
    assert posts[0][0].endswith("/teams/T1/channels/C1/messages")


def test_send_message_channel_not_found_raises(monkeypatch):
    monkeypatch.setattr(teams_connector.requests, "get", lambda *a, **k: _FakeResponse({"value": []}))

    with pytest.raises(TeamsConnectorError, match="No joined Team"):
        teams_connector.send_message("token", "me-id", "Nowhere/general", "hi")


def test_send_message_requires_team_slash_channel_format():
    with pytest.raises(TeamsConnectorError, match="Team Name/Channel Name"):
        teams_connector._resolve_channel("token", "general")


def test_send_message_to_person_creates_chat(monkeypatch):
    def _fake_get(url, headers=None, params=None, timeout=None):
        assert url.endswith("/users")
        return _FakeResponse({"value": [{"id": "U2", "displayName": "Parth Patel"}]})

    posts = []

    def _fake_post(url, headers=None, json=None, timeout=None):
        posts.append((url, json))
        if url.endswith("/chats"):
            return _FakeResponse({"id": "chat-1"})
        return _FakeResponse({"id": "msg-1"})

    monkeypatch.setattr(teams_connector.requests, "get", _fake_get)
    monkeypatch.setattr(teams_connector.requests, "post", _fake_post)

    result = teams_connector.send_message("token", "me-id", "Parth Patel", "hey")

    assert result == {"chat_id": "chat-1", "message_id": "msg-1"}


def test_send_message_person_not_found_raises(monkeypatch):
    monkeypatch.setattr(teams_connector.requests, "get", lambda *a, **k: _FakeResponse({"value": []}))

    with pytest.raises(TeamsConnectorError, match="No Microsoft 365 user"):
        teams_connector.send_message("token", "me-id", "Nobody", "hi")


def test_send_message_multiple_person_matches_raises(monkeypatch):
    monkeypatch.setattr(
        teams_connector.requests,
        "get",
        lambda *a, **k: _FakeResponse(
            {"value": [{"id": "U2", "displayName": "Parth Patel"}, {"id": "U3", "displayName": "Parth Shah"}]}
        ),
    )

    with pytest.raises(TeamsConnectorError, match="Multiple users match"):
        teams_connector.send_message("token", "me-id", "Parth", "hi")
