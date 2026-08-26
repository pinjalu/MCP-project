"""Microsoft Teams (via Microsoft Graph) OAuth + messaging - the Teams
half of the "connect an account, then message it by name" feature.

Uses the OAuth 2.0 Authorization Code flow with PKCE, which lets the
Azure AD app registration be a "public client" - no client secret to
protect on this machine, only a Client ID from a one-time app
registration (portal.azure.com). Same one-time-setup shape as Slack's
app registration, just without a secret to keep safe afterward.
"""

import base64
import hashlib
import os
import secrets
from typing import Callable

import requests

from mcp_project.connectors.connector_models import TeamsAccount
from mcp_project.connectors.oauth_callback_server import register_callback

CALLBACK_PATH = "/callback/teams"
GRAPH_BASE = "https://graph.microsoft.com/v1.0"
SCOPES = "Chat.ReadWrite ChannelMessage.Send User.ReadBasic.All Team.ReadBasic.All Channel.ReadBasic.All offline_access"

# PKCE verifiers are single-use and short-lived (one connect attempt at a
# time), so keeping the in-flight one here - keyed by state - is simpler
# than threading it through the callback closure by value.
_pending_verifiers: dict[str, str] = {}


class TeamsConnectorError(Exception):
    """Raised for anything that stops a Teams operation from completing -
    missing app credentials, a failed Graph call, an unresolved target."""


def _client_id_and_tenant() -> tuple[str, str]:
    client_id = os.environ.get("TEAMS_CLIENT_ID")
    tenant = os.environ.get("TEAMS_TENANT_ID", "common")
    if not client_id:
        raise TeamsConnectorError(
            "TEAMS_CLIENT_ID is not set. Register a public-client Azure AD app at "
            "https://portal.azure.com (one-time) and set this environment variable "
            "before calling connect_teams_account."
        )
    return client_id, tenant


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def build_authorize_url(on_connected: Callable[[TeamsAccount], None]) -> str:
    client_id, tenant = _client_id_and_tenant()
    state = secrets.token_urlsafe(16)
    verifier, challenge = _pkce_pair()
    _pending_verifiers[state] = verifier

    redirect_uri = register_callback(CALLBACK_PATH, lambda query: _handle_callback(query, state, on_connected))
    scope_encoded = SCOPES.replace(" ", "%20")
    return (
        f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/authorize"
        f"?client_id={client_id}&response_type=code&redirect_uri={redirect_uri}"
        f"&response_mode=query&scope={scope_encoded}"
        f"&state={state}&code_challenge={challenge}&code_challenge_method=S256"
    )


def _handle_callback(query: dict, expected_state: str, on_connected: Callable[[TeamsAccount], None]) -> None:
    verifier = _pending_verifiers.pop(expected_state, None)
    if query.get("state") != expected_state or verifier is None:
        return  # a stray/forged callback, or one for an attempt we're no longer tracking
    code = query.get("code")
    if not code:
        return
    try:
        port = os.environ.get("MCP_OAUTH_CALLBACK_PORT", "8766")
        redirect_uri = f"http://127.0.0.1:{port}{CALLBACK_PATH}"
        account = exchange_code(code, redirect_uri, verifier)
    except TeamsConnectorError:
        return
    on_connected(account)


def exchange_code(code: str, redirect_uri: str, code_verifier: str) -> TeamsAccount:
    client_id, tenant = _client_id_and_tenant()
    response = requests.post(
        f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token",
        data={
            "client_id": client_id,
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier,
            "scope": SCOPES,
        },
        timeout=15,
    )
    if response.status_code != 200:
        raise TeamsConnectorError(f"Microsoft rejected the OAuth exchange: {response.text[:500]}")
    data = response.json()
    access_token = data["access_token"]
    profile = _graph_get(access_token, "/me")
    return TeamsAccount(
        access_token=access_token,
        refresh_token=data.get("refresh_token", ""),
        display_name=profile.get("displayName", ""),
        user_id=profile.get("id", ""),
    )


def _graph_get(access_token: str, path: str, params: dict | None = None) -> dict:
    response = requests.get(f"{GRAPH_BASE}{path}", headers={"Authorization": f"Bearer {access_token}"}, params=params or {}, timeout=15)
    if response.status_code >= 400:
        raise TeamsConnectorError(f"Microsoft Graph GET {path} failed ({response.status_code}): {response.text[:500]}")
    return response.json()


def _graph_post(access_token: str, path: str, payload: dict) -> dict:
    response = requests.post(f"{GRAPH_BASE}{path}", headers={"Authorization": f"Bearer {access_token}"}, json=payload, timeout=15)
    if response.status_code >= 400:
        raise TeamsConnectorError(f"Microsoft Graph POST {path} failed ({response.status_code}): {response.text[:500]}")
    return response.json() if response.text else {}


def _resolve_channel(access_token: str, target: str) -> tuple[str, str]:
    if "/" not in target:
        raise TeamsConnectorError("Channel targets must be in the form 'Team Name/Channel Name'.")
    team_name, channel_name = (part.strip() for part in target.split("/", 1))

    teams_data = _graph_get(access_token, "/me/joinedTeams")
    team = next((t for t in teams_data.get("value", []) if t.get("displayName", "").lower() == team_name.lower()), None)
    if team is None:
        raise TeamsConnectorError(f"No joined Team named '{team_name}' was found.")

    channels_data = _graph_get(access_token, f"/teams/{team['id']}/channels")
    channel = next((c for c in channels_data.get("value", []) if c.get("displayName", "").lower() == channel_name.lower()), None)
    if channel is None:
        raise TeamsConnectorError(f"No channel named '{channel_name}' was found in team '{team_name}'.")
    return team["id"], channel["id"]


def _resolve_person(access_token: str, person_name: str) -> str:
    data = _graph_get(
        access_token, "/users", params={"$filter": f"startswith(displayName,'{person_name}')", "$select": "id,displayName"}
    )
    matches = data.get("value", [])
    if not matches:
        raise TeamsConnectorError(f"No Microsoft 365 user matching '{person_name}' was found.")
    if len(matches) > 1:
        names = ", ".join(m["displayName"] for m in matches)
        raise TeamsConnectorError(f"Multiple users match '{person_name}': {names}. Use a more specific name.")
    return matches[0]["id"]


def send_message(access_token: str, my_user_id: str, target: str, text: str) -> dict:
    """target is either 'Team Name/Channel Name' (posted to that channel) or
    a person's display name (sent as a 1:1 chat message)."""
    if "/" in target:
        team_id, channel_id = _resolve_channel(access_token, target)
        result = _graph_post(access_token, f"/teams/{team_id}/channels/{channel_id}/messages", {"body": {"content": text}})
        return {"team_id": team_id, "channel_id": channel_id, "message_id": result.get("id")}

    person_id = _resolve_person(access_token, target)
    chat = _graph_post(
        access_token,
        "/chats",
        {
            "chatType": "oneOnOne",
            "members": [
                {
                    "@odata.type": "#microsoft.graph.aadUserConversationMember",
                    "roles": ["owner"],
                    "user@odata.bind": f"https://graph.microsoft.com/v1.0/users('{my_user_id}')",
                },
                {
                    "@odata.type": "#microsoft.graph.aadUserConversationMember",
                    "roles": ["owner"],
                    "user@odata.bind": f"https://graph.microsoft.com/v1.0/users('{person_id}')",
                },
            ],
        },
    )
    result = _graph_post(access_token, f"/chats/{chat['id']}/messages", {"body": {"content": text}})
    return {"chat_id": chat["id"], "message_id": result.get("id")}
