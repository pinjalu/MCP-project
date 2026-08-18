"""Shared bridge logic between an Ollama model and this project's MCP
server.

Used by BOTH scripts/chat_with_mcp.py (terminal) and web/app.py (browser
chat UI) - one tested implementation of "how a tool-call round trip
works," not two copies that could drift apart. See scripts/chat_with_mcp.py
for the fuller explanation of what this bridge does and why it's needed
(Ollama doesn't speak MCP natively).
"""

import asyncio
import json

import requests
from mcp import ClientSession

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "minimax-m3:cloud"
MAX_TOOL_HOPS = 6  # a safety cap on chained tool calls per user turn

SYSTEM_PROMPT = (
    "You are a coding assistant with access to tools for investigating software "
    "projects: registering projects, searching code, inspecting git history, "
    "running tests, investigating bugs, investigating ML experiments (MLflow), "
    "and a unified cross-domain investigate() tool. If the user hasn't registered "
    "a project yet, call register_project first with whatever they give you - a "
    "local folder path or a GitHub/GitLab/Bitbucket repository URL both work "
    "directly, a URL is cloned automatically before anything else runs. "
    "You can also send messages on Slack and Microsoft Teams: use "
    "send_slack_message/send_teams_message directly (target is a channel name "
    "like '#general', a 'Team/Channel' pair for Teams, or a person's name to "
    "DM/chat with them directly). If a send fails because no account is "
    "connected yet, call connect_slack_account or connect_teams_account, give "
    "the user the returned login link, and ask them to open it and approve "
    "access before retrying. "
    "You also have direct GitHub tools (github_get_repo, github_read_file, "
    "github_write_file, github_list_issues/create_issue/comment_on_issue, "
    "github_list_pull_requests/create_pull_request/comment_on_pull_request) - "
    "these talk to GitHub directly via 'owner/repo', no cloning needed, and "
    "use the GitHub CLI's existing login. "
    "Prefer calling a tool over guessing whenever a tool could answer the question."
)


def mcp_tools_to_ollama_format(tools) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description or "", "parameters": t.input_schema},
        }
        for t in tools
    ]


async def call_mcp_tool(session: ClientSession, name: str, arguments: dict) -> str:
    try:
        result = await session.call_tool(name, arguments)
    except Exception as e:  # a transport-level hiccup, not a normal tool failure (those come back as is_error)
        return f"ERROR: tool call to '{name}' failed unexpectedly: {e}"
    text = "\n".join(block.text for block in result.content if hasattr(block, "text"))
    return f"ERROR: {text}" if result.is_error else text


async def ask_ollama(messages: list[dict], tools: list[dict], model: str = DEFAULT_MODEL) -> dict:
    """Runs the (blocking) HTTP call in a worker thread so it never blocks
    the asyncio event loop - avoids adding httpx as a new dependency just
    for this."""

    def _post() -> dict:
        try:
            response = requests.post(
                OLLAMA_URL, json={"model": model, "messages": messages, "tools": tools, "stream": False}, timeout=180
            )
        except requests.exceptions.ConnectionError as e:
            raise ConnectionError(f"Could not reach Ollama at {OLLAMA_URL}. Is it running? (ollama serve). {e}") from e
        if response.status_code == 404:
            raise LookupError(f"Ollama doesn't recognize model '{model}'. Pull it with: ollama pull {model}")
        response.raise_for_status()
        return response.json()["message"]

    return await asyncio.to_thread(_post)


async def run_chat_turn(
    session: ClientSession, ollama_tools: list[dict], messages: list[dict], user_input: str, model: str = DEFAULT_MODEL
) -> tuple[str, list[dict]]:
    """Runs one full user turn - possibly several chained tool calls - and
    returns (final_reply_text, tool_call_events). Mutates `messages` in
    place (appends the whole exchange), so the caller owns persisting
    conversation history across turns."""
    messages.append({"role": "user", "content": user_input})
    tool_events: list[dict] = []

    for _ in range(MAX_TOOL_HOPS):
        assistant_message = await ask_ollama(messages, ollama_tools, model=model)
        messages.append(assistant_message)

        tool_calls = assistant_message.get("tool_calls") or []
        if not tool_calls:
            return assistant_message.get("content", ""), tool_events

        for call in tool_calls:
            fn = call["function"]
            name = fn["name"]
            arguments = fn.get("arguments") or {}
            if isinstance(arguments, str):  # some models emit a JSON string instead of an object
                arguments = json.loads(arguments)
            result_text = await call_mcp_tool(session, name, arguments)
            tool_events.append({"name": name, "arguments": arguments, "result": result_text})
            messages.append({"role": "tool", "content": result_text, "name": name})

    return "(stopped after too many chained tool calls)", tool_events
