"""Slack OAuth (v2) + Web API integration - the Slack half of the
"connect an account, then message it by name" feature.

OAuth v2 needs a client_id + client_secret from a one-time Slack App
registration (api.slack.com/apps) - unavoidable on Slack's side, done
ONCE by whoever owns the workspace. Everything after that is a normal
"click a link, log in, authorize" flow; this module never asks the user
for a bot token directly - the token comes back from the OAuth exchange.
"""

import os
import secrets
from typing import Callable

import requests

from mcp_project.connectors.connector_models import SlackAccount
from mcp_project.connectors.oauth_callback_server import register_callback

AUTHORIZE_URL = "https://slack.com/oauth/v2/authorize"
API_BASE = "https://slack.com/api"
SCOPES = "chat:write,users:read,im:write"
CALLBACK_PATH = "/callback/slack"
MAX_LIST_PAGES = 10  # a bounded pagination cap, same spirit as this project's other max_results caps


class SlackConnectorError(Exception):
    """Raised for anything that stops a Slack operation from completing -
    missing app credentials, a failed API call, an unresolved target."""


def _client_credentials() -> tuple[str, str]:
    client_id = os.environ.get("SLACK_CLIENT_ID")
    client_secret = os.environ.get("SLACK_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise SlackConnectorError(
            "SLACK_CLIENT_ID / SLACK_CLIENT_SECRET are not set. Create a Slack app at "
            "https://api.slack.com/apps (one-time, per workspace) and set these "
            "environment variables before calling connect_slack_account."
        )
    return client_id, client_secret


def build_authorize_url(on_connected: Callable[[SlackAccount], None]) -> str:
    """Registers the local OAuth callback and returns the URL the user
    should open in a browser to connect their Slack workspace.
    `on_connected(account)` runs once the callback arrives and the token
    exchange succeeds."""
    client_id, _ = _client_credentials()
    state = secrets.token_urlsafe(16)
    redirect_uri = register_callback(CALLBACK_PATH, lambda query: _handle_callback(query, state, on_connected))
    return f"{AUTHORIZE_URL}?client_id={client_id}&scope={SCOPES}&redirect_uri={redirect_uri}&state={state}"


def _handle_callback(query: dict, expected_state: str, on_connected: Callable[[SlackAccount], None]) -> None:
    if query.get("state") != expected_state:
        return  # a stray/forged callback hitting this path - ignored, not fatal to the server
    code = query.get("code")
    if not code:
        return
    try:
        # redirect_uri must exactly match what was sent to /authorize - re-derive it
        # the same way build_authorize_url did, rather than threading it through.
        redirect_uri = f"http://127.0.0.1:{os.environ.get('MCP_OAUTH_CALLBACK_PORT', '8766')}{CALLBACK_PATH}"
        account = exchange_code(code, redirect_uri)
    except SlackConnectorError:
        return
    on_connected(account)


def exchange_code(code: str, redirect_uri: str) -> SlackAccount:
    client_id, client_secret = _client_credentials()
    response = requests.post(
        f"{API_BASE}/oauth.v2.access",
        data={"client_id": client_id, "client_secret": client_secret, "code": code, "redirect_uri": redirect_uri},
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    if not data.get("ok"):
        raise SlackConnectorError(f"Slack rejected the OAuth exchange: {data.get('error', 'unknown error')}")
    return SlackAccount(
        access_token=data["access_token"],
        team_id=data["team"]["id"],
        team_name=data["team"]["name"],
        bot_user_id=data.get("bot_user_id", ""),
    )


def _api_get(access_token: str, method: str, params: dict) -> dict:
    response = requests.get(f"{API_BASE}/{method}", headers={"Authorization": f"Bearer {access_token}"}, params=params, timeout=15)
    response.raise_for_status()
    data = response.json()
    if not data.get("ok"):
        raise SlackConnectorError(f"Slack API '{method}' failed: {data.get('error', 'unknown error')}")
    return data


def _api_post(access_token: str, method: str, payload: dict) -> dict:
    response = requests.post(f"{API_BASE}/{method}", headers={"Authorization": f"Bearer {access_token}"}, json=payload, timeout=15)
    response.raise_for_status()
    data = response.json()
    if not data.get("ok"):
        raise SlackConnectorError(f"Slack API '{method}' failed: {data.get('error', 'unknown error')}")
    return data


def _resolve_channel(access_token: str, name: str) -> str:
    name = name.lstrip("#")
    cursor = None
    for _ in range(MAX_LIST_PAGES):
        params = {"limit": 200, "types": "public_channel,private_channel"}
        if cursor:
            params["cursor"] = cursor
        data = _api_get(access_token, "conversations.list", params)
        for channel in data.get("channels", []):
            if channel.get("name") == name:
                return channel["id"]
        cursor = data.get("response_metadata", {}).get("next_cursor")
        if not cursor:
            break
    raise SlackConnectorError(f"No Slack channel named '#{name}' was found (or this app isn't a member of it).")


def _resolve_user_dm_channel(access_token: str, person_name: str) -> str:
    person_name_lower = person_name.lower()
    match_id = None
    cursor = None
    for _ in range(MAX_LIST_PAGES):
        params = {"limit": 200}
        if cursor:
            params["cursor"] = cursor
        data = _api_get(access_token, "users.list", params)
        for member in data.get("members", []):
            if member.get("is_bot") or member.get("deleted"):
                continue
            profile = member.get("profile", {})
            candidates = {member.get("real_name", "").lower(), member.get("name", "").lower(), profile.get("display_name", "").lower()}
            if person_name_lower in candidates:
                match_id = member["id"]
                break
        if match_id:
            break
        cursor = data.get("response_metadata", {}).get("next_cursor")
        if not cursor:
            break
    if match_id is None:
        raise SlackConnectorError(f"No Slack user matching '{person_name}' was found.")
    open_data = _api_post(access_token, "conversations.open", {"users": match_id})
    return open_data["channel"]["id"]


def send_message(access_token: str, target: str, text: str) -> dict:
    """target is a channel name starting with '#' (posted to directly) or a
    person's Slack display/real name (DMed)."""
    channel_id = _resolve_channel(access_token, target) if target.startswith("#") else _resolve_user_dm_channel(access_token, target)
    data = _api_post(access_token, "chat.postMessage", {"channel": channel_id, "text": text})
    return {"channel": data["channel"], "ts": data["ts"]}
