"""In-memory store for connected Slack/Teams accounts - one account per
platform, mirroring this project's other in-memory stores (ProjectRegistry,
TestRunStore). Lost on server restart, same tradeoff every in-memory store
here has made: re-run connect_slack_account/connect_teams_account after a
restart."""

from mcp_project.connectors.connector_models import SlackAccount, TeamsAccount


class ConnectorStore:
    def __init__(self) -> None:
        self.slack: SlackAccount | None = None
        self.teams: TeamsAccount | None = None
