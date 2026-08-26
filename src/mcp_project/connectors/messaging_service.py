"""Thin orchestration layer between server.py's connect_*/send_*_message
tools and the slack_connector/teams_connector modules - checks connection
state and delegates. Mirrors test_service.py/ml_service.py's role for
their respective domains.
"""

from mcp_project.connectors import slack_connector, teams_connector
from mcp_project.connectors.connector_store import ConnectorStore


class MessagingServiceError(Exception):
    """Raised when a messaging operation can't proceed: not connected yet,
    or a connector-level failure (translated here so server.py tools only
    ever need to catch one error type per platform)."""


def start_slack_connect(store: ConnectorStore) -> dict:
    def _on_connected(account) -> None:
        store.slack = account

    try:
        url = slack_connector.build_authorize_url(_on_connected)
    except slack_connector.SlackConnectorError as e:
        raise MessagingServiceError(str(e)) from e
    return {
        "authorize_url": url,
        "instructions": (
            "Open this link in a browser, log into the Slack workspace, and approve access. "
            "Then call get_slack_connection_status to confirm the connection completed."
        ),
    }


def get_slack_status(store: ConnectorStore) -> dict:
    if store.slack is None:
        return {"connected": False}
    return {"connected": True, "team": store.slack.team_name}


def send_slack(store: ConnectorStore, target: str, text: str) -> dict:
    if store.slack is None:
        raise MessagingServiceError("No Slack workspace connected yet - call connect_slack_account first.")
    try:
        return slack_connector.send_message(store.slack.access_token, target, text)
    except slack_connector.SlackConnectorError as e:
        raise MessagingServiceError(str(e)) from e


def start_teams_connect(store: ConnectorStore) -> dict:
    def _on_connected(account) -> None:
        store.teams = account

    try:
        url = teams_connector.build_authorize_url(_on_connected)
    except teams_connector.TeamsConnectorError as e:
        raise MessagingServiceError(str(e)) from e
    return {
        "authorize_url": url,
        "instructions": (
            "Open this link in a browser, log into your Microsoft 365 account, and approve access. "
            "Then call get_teams_connection_status to confirm the connection completed."
        ),
    }


def get_teams_status(store: ConnectorStore) -> dict:
    if store.teams is None:
        return {"connected": False}
    return {"connected": True, "user": store.teams.display_name}


def send_teams(store: ConnectorStore, target: str, text: str) -> dict:
    if store.teams is None:
        raise MessagingServiceError("No Teams account connected yet - call connect_teams_account first.")
    try:
        return teams_connector.send_message(store.teams.access_token, store.teams.user_id, target, text)
    except teams_connector.TeamsConnectorError as e:
        raise MessagingServiceError(str(e)) from e
