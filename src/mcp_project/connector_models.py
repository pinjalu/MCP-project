"""Data models for connected third-party messaging accounts (Slack,
Teams) - the "connect once, then message by name" feature."""

from dataclasses import dataclass


@dataclass
class SlackAccount:
    access_token: str
    team_id: str
    team_name: str
    bot_user_id: str


@dataclass
class TeamsAccount:
    access_token: str
    refresh_token: str
    display_name: str
    user_id: str
