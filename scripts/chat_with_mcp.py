"""Interactive terminal chat: an LLM (Ollama or OpenAI - see
chat_bridge.DEFAULT_PROVIDER) <-> this project's real MCP server.

Neither Ollama nor OpenAI speaks MCP natively, so mcp_project.chat_bridge
is the bridge:
  1. Launches the MCP server as a real subprocess over stdio, using the
     official `mcp` client SDK (mcp.ClientSession) - the exact same
     protocol a real MCP client (Claude Desktop, Claude Code, etc.) uses.
  2. Converts every MCP tool's JSON Schema into the (identical, for both
     providers) tool-calling format.
  3. Runs a chat loop: your message goes to the model along with the tool
     list; any tool_calls in its response are executed for real against
     the MCP server (this script has no special access beyond what any
     MCP client has), results are fed back, and the model's final answer
     is printed.

This terminal script and web/app.py (the browser chat UI) share the exact
same bridge logic (chat_bridge.py) - one tested implementation, not two.

Run it yourself in a real terminal (needs a live terminal - will not work
run through a non-interactive tool call):

    .venv\\Scripts\\python.exe scripts\\chat_with_mcp.py

Type 'exit' or press Ctrl+C to quit. First thing to try:
    "Register the project at <some path> and tell me what kind of project it is."
"""

import asyncio
import os
import sys

import requests

if sys.platform == "win32":
    # Windows consoles default to a legacy codepage that can't print
    # emoji/most unicode, and Ollama's responses often contain both -
    # confirmed to crash the chat otherwise, not a hypothetical.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_project.core import chat_bridge, llm_client

MODEL = chat_bridge.DEFAULT_MODEL
PROVIDER = chat_bridge.DEFAULT_PROVIDER


def _preflight_check_ollama() -> None:
    """Fail fast with a clear message instead of a stack trace mid-chat."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise SystemExit(
            f"\nCould not reach Ollama at http://localhost:11434.\n"
            "Is it installed and running? Start it with:  ollama serve\n"
            f"(underlying error: {e})"
        ) from e

    available = {m["name"] for m in response.json().get("models", [])}
    if MODEL not in available:
        raise SystemExit(
            f"\nModel '{MODEL}' is not pulled in your local Ollama.\n"
            f"Pull it with:  ollama pull {MODEL}\n"
            f"Or change MODEL at the top of this script to one of: {sorted(available) or '(none installed)'}"
        )


def _preflight_check_openai() -> None:
    """OpenAI needs no reachability check (it's a plain HTTPS API, not a
    local service to start) - just confirm the API key exists, so a missing
    key fails immediately here instead of mid-conversation."""
    if not os.environ.get(llm_client.OPENAI_API_KEY_ENV_VAR):
        raise SystemExit(
            f"\nThe {llm_client.OPENAI_API_KEY_ENV_VAR} environment variable is not set.\n"
            f"Get an API key from https://platform.openai.com/api-keys and set "
            f"{llm_client.OPENAI_API_KEY_ENV_VAR} before running this script."
        )


async def main() -> None:
    if PROVIDER == llm_client.PROVIDER_OPENAI:
        _preflight_check_openai()
    else:
        _preflight_check_ollama()

    log_path = chat_bridge.configure_logging()
    print(f"Chat debug log: {log_path}")
    print(f"Tool activity log: {chat_bridge.DEFAULT_ACTIVITY_LOG_PATH}")

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    python_exe = os.path.join(project_root, ".venv", "Scripts", "python.exe")
    if not os.path.isfile(python_exe):
        raise SystemExit(
            f"\nExpected a virtualenv Python at:\n  {python_exe}\n"
            "Run this script from the project's own .venv, or edit python_exe below to point at your interpreter."
        )
    params = StdioServerParameters(
        command=python_exe, args=["-m", "mcp_project.core.server"], cwd=project_root, env=chat_bridge.mcp_server_env()
    )

    print(f"Connecting to the MCP server (provider: {PROVIDER}, model: {MODEL})...")
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            ollama_tools = chat_bridge.mcp_tools_to_ollama_format(mcp_tools)
            print(f"Connected - {len(mcp_tools)} tools available. Type 'exit' to quit.\n")

            messages = [{"role": "system", "content": chat_bridge.SYSTEM_PROMPT}]

            while True:
                try:
                    user_input = input("You: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nBye.")
                    return
                if user_input.lower() in ("exit", "quit"):
                    return
                if not user_input:
                    continue

                try:
                    reply, tool_events = await chat_bridge.run_chat_turn(
                        session, ollama_tools, messages, user_input, model=MODEL, provider=PROVIDER
                    )
                except (ConnectionError, LookupError) as e:
                    print(f"\n{e}\n")
                    continue

                for event in tool_events:
                    print(f"  [calling tool: {event['name']}({event['arguments']})]")
                print(f"\nAssistant: {reply}\n")


if __name__ == "__main__":
    asyncio.run(main())
