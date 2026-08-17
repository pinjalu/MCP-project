import pytest

from mcp_project import messaging_service, slack_connector, teams_connector
from mcp_project.connector_models import SlackAccount, TeamsAccount
from mcp_project.connector_store import ConnectorStore
from mcp_project.messaging_service import MessagingServiceError


# --- Slack ---


def test_get_slack_status_not_connected():
    store = ConnectorStore()
    assert messaging_service.get_slack_status(store) == {"connected": False}


def test_get_slack_status_connected():
    store = ConnectorStore()
    store.slack = SlackAccount(access_token="t", team_id="T1", team_name="Acme", bot_user_id="B1")
    assert messaging_service.get_slack_status(store) == {"connected": True, "team": "Acme"}


def test_send_slack_without_connection_raises():
    store = ConnectorStore()
    with pytest.raises(MessagingServiceError, match="connect_slack_account"):
        messaging_service.send_slack(store, "#general", "hi")


def test_send_slack_delegates_to_connector(monkeypatch):
    store = ConnectorStore()
    store.slack = SlackAccount(access_token="t", team_id="T1", team_name="Acme", bot_user_id="B1")
    monkeypatch.setattr(slack_connector, "send_message", lambda token, target, text: {"channel": "C1", "ts": "1"})

    assert messaging_service.send_slack(store, "#general", "hi") == {"channel": "C1", "ts": "1"}


def test_send_slack_wraps_connector_error(monkeypatch):
    store = ConnectorStore()
    store.slack = SlackAccount(access_token="t", team_id="T1", team_name="Acme", bot_user_id="B1")

    def _raise(*args, **kwargs):
        raise slack_connector.SlackConnectorError("boom")

    monkeypatch.setattr(slack_connector, "send_message", _raise)

    with pytest.raises(MessagingServiceError, match="boom"):
        messaging_service.send_slack(store, "#general", "hi")


def test_start_slack_connect_returns_instructions(monkeypatch):
    store = ConnectorStore()
    monkeypatch.setattr(slack_connector, "build_authorize_url", lambda on_connected: "http://example.com/authorize")

    result = messaging_service.start_slack_connect(store)

    assert result["authorize_url"] == "http://example.com/authorize"
    assert "instructions" in result


def test_start_slack_connect_wraps_error(monkeypatch):
    store = ConnectorStore()

    def _raise(on_connected):
        raise slack_connector.SlackConnectorError("no credentials")

    monkeypatch.setattr(slack_connector, "build_authorize_url", _raise)

    with pytest.raises(MessagingServiceError, match="no credentials"):
        messaging_service.start_slack_connect(store)


def test_start_slack_connect_on_connected_updates_store(monkeypatch):
    store = ConnectorStore()
    account = SlackAccount(access_token="t", team_id="T1", team_name="Acme", bot_user_id="B1")

    def _fake_build(on_connected):
        on_connected(account)
        return "http://example.com/authorize"

    monkeypatch.setattr(slack_connector, "build_authorize_url", _fake_build)

    messaging_service.start_slack_connect(store)

    assert store.slack == account


# --- Teams ---


def test_get_teams_status_not_connected():
    store = ConnectorStore()
    assert messaging_service.get_teams_status(store) == {"connected": False}


def test_get_teams_status_connected():
    store = ConnectorStore()
    store.teams = TeamsAccount(access_token="t", refresh_token="r", display_name="Jane", user_id="U1")
    assert messaging_service.get_teams_status(store) == {"connected": True, "user": "Jane"}


def test_send_teams_without_connection_raises():
    store = ConnectorStore()
    with pytest.raises(MessagingServiceError, match="connect_teams_account"):
        messaging_service.send_teams(store, "Team/Channel", "hi")


def test_send_teams_delegates_to_connector(monkeypatch):
    store = ConnectorStore()
    store.teams = TeamsAccount(access_token="t", refresh_token="r", display_name="Jane", user_id="U1")
    monkeypatch.setattr(
        teams_connector, "send_message", lambda token, my_id, target, text: {"chat_id": "c1", "message_id": "m1"}
    )

    assert messaging_service.send_teams(store, "Parth Patel", "hi") == {"chat_id": "c1", "message_id": "m1"}


def test_send_teams_wraps_connector_error(monkeypatch):
    store = ConnectorStore()
    store.teams = TeamsAccount(access_token="t", refresh_token="r", display_name="Jane", user_id="U1")

    def _raise(*args, **kwargs):
        raise teams_connector.TeamsConnectorError("boom")

    monkeypatch.setattr(teams_connector, "send_message", _raise)

    with pytest.raises(MessagingServiceError, match="boom"):
        messaging_service.send_teams(store, "Team/Channel", "hi")


def test_start_teams_connect_on_connected_updates_store(monkeypatch):
    store = ConnectorStore()
    account = TeamsAccount(access_token="t", refresh_token="r", display_name="Jane", user_id="U1")

    def _fake_build(on_connected):
        on_connected(account)
        return "http://example.com/authorize"

    monkeypatch.setattr(teams_connector, "build_authorize_url", _fake_build)

    messaging_service.start_teams_connect(store)

    assert store.teams == account
