import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project import slack_connector, teams_connector
from mcp_project.connector_models import SlackAccount, TeamsAccount
from mcp_project.connector_store import ConnectorStore
from mcp_project.server import create_server


def _call(mcp, name, arguments):
    """Call an MCP tool the same way a real MCP client would, synchronously."""
    return asyncio.run(mcp.call_tool(name, arguments))


def test_slack_status_reports_not_connected():
    mcp = create_server(connector_store=ConnectorStore())

    result = _call(mcp, "get_slack_connection_status", {})

    assert json.loads(result.content[0].text) == {"connected": False}


def test_send_slack_message_without_connection_raises():
    mcp = create_server(connector_store=ConnectorStore())

    with pytest.raises(ToolError):
        _call(mcp, "send_slack_message", {"target": "#general", "text": "hi"})


def test_send_slack_message_uses_its_own_injected_store(monkeypatch):
    store = ConnectorStore()
    store.slack = SlackAccount(access_token="xoxb-1", team_id="T1", team_name="Acme", bot_user_id="B1")
    monkeypatch.setattr(slack_connector, "send_message", lambda token, target, text: {"channel": "C1", "ts": "1"})
    mcp = create_server(connector_store=store)

    result = _call(mcp, "send_slack_message", {"target": "#general", "text": "hi"})

    assert json.loads(result.content[0].text) == {"channel": "C1", "ts": "1"}


def test_teams_status_reports_not_connected():
    mcp = create_server(connector_store=ConnectorStore())

    result = _call(mcp, "get_teams_connection_status", {})

    assert json.loads(result.content[0].text) == {"connected": False}


def test_send_teams_message_without_connection_raises():
    mcp = create_server(connector_store=ConnectorStore())

    with pytest.raises(ToolError):
        _call(mcp, "send_teams_message", {"target": "Team/Channel", "text": "hi"})


def test_send_teams_message_uses_its_own_injected_store(monkeypatch):
    store = ConnectorStore()
    store.teams = TeamsAccount(access_token="t", refresh_token="r", display_name="Jane", user_id="U1")
    monkeypatch.setattr(
        teams_connector, "send_message", lambda token, my_id, target, text: {"chat_id": "c1", "message_id": "m1"}
    )
    mcp = create_server(connector_store=store)

    result = _call(mcp, "send_teams_message", {"target": "Parth Patel", "text": "hi"})

    assert json.loads(result.content[0].text) == {"chat_id": "c1", "message_id": "m1"}
