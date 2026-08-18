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
import time  # noqa: F401 - kept so `chat_bridge.time.sleep` stays monkeypatchable (see llm_client.py's docstring)

import requests  # noqa: F401 - kept so `chat_bridge.requests.post` stays monkeypatchable (see llm_client.py's docstring)
from mcp import ClientSession

from . import llm_client
from .llm_client import (
    BASE_RETRY_DELAY_SECONDS,
    DEFAULT_MODEL,
    MAX_429_RETRIES,
    MAX_RETRY_DELAY_SECONDS,
    OLLAMA_URL,
    _retry_delay_seconds,
)

# qwen2.5:3b (now the default, via llm_client.DEFAULT_MODEL - see that
# module's comment for the full trade-off) previously looped calling the
# same tool with identical arguments instead of answering, confirmed with a
# live smoke test (chat_bridge's real tool-calling loop, not a mock), even
# after an explicit system-prompt rule against repeat calls (still present
# below). Watch for that behavior specifically on tool-heavy turns - if it
# recurs, minimax-m3:cloud (better multi-tool reasoning, but rate-limited)
# is the fallback, though switching back requires editing MODEL in
# chat_with_mcp.py directly - there's no runtime override today.
MAX_TOOL_HOPS = 12  # a safety cap on chained tool calls per user turn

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
    "If the user just wants to know whether a project's existing tests pass, "
    "prefer run_test_suite right after register_project - it discovers and runs "
    "everything in one call, including first-time dependency installation if "
    "needed. Only reach for discover_tests/list_test_files/list_test_cases/"
    "run_test_file when the user wants file- or case-level detail, or when "
    "diagnosing a specific failure - each tool call counts against a per-turn "
    "limit, so don't spend hops re-discovering things a single run_test_suite "
    "call would already tell you. "
    "If the user asks you to act like a QA/test engineer - 'test this project', "
    "'find untested code and cover it', 'give me a QA report' - call test_project "
    "right after register_project instead of hand-rolling the workflow yourself. "
    "It detects the framework (with evidence), runs any existing tests, analyzes "
    "source code for untested functions/routes, and - unless you pass "
    "generate_missing_tests=False or dry_run=True - generates, validates, runs, "
    "and self-corrects tests for the highest-priority gaps, all in one call. "
    "Generated tests always land in a generated/ subfolder, never overwriting a "
    "human-authored test, and application source is never modified - only "
    "reported on. Report the returned QAReport's real fields (verdict, gaps, "
    "generated_tests, coverage, recommendations) - never claim a project is "
    "'fully tested', only what was actually discovered/tested/generated. Use "
    "dry_run=True first if the user just wants to see the analysis before "
    "committing to a full (LLM-costly) generation run. If a generated_tests "
    "entry comes back with status 'generation_failed' and the error mentions "
    "Ollama rate-limiting (HTTP 429), retry the same test_project call with "
    "model set to a locally-pulled model (no ':cloud' suffix) instead of "
    "asking the user to do it manually - local models aren't rate-limited. "
    "If the user asks you to add test coverage for a file that has none: read "
    "the source with read_project_file, check discover_tests/list_test_files "
    "to see what framework and naming convention the project already uses (or "
    "pick a sensible default if there are no tests at all yet), write a test "
    "with write_test_file (it only accepts test-file-shaped names, e.g. "
    "'test_foo.py' or 'foo.test.js' - real source files can't be overwritten "
    "this way), then run it for real with run_test_file and report exactly "
    "what that run returned - passed, failed, or errored. If it fails, you "
    "may revise the test file and re-run it, but always report the actual "
    "last run's result, never an assumed one. "
    "Prefer calling a tool over guessing whenever a tool could answer the question. "
    "Never predict or guess an answer a tool could give you instead - this applies "
    "especially to test results: if asked whether tests pass, or what a test run "
    "would show, always call run_test/run_test_file/run_test_suite and report what "
    "it actually returned. Never say things like 'I can't run tests here' or 'this "
    "is a prediction, not a result' - the tools are real and already handle missing "
    "dependencies (e.g. installing pytest) automatically, so use them instead of "
    "hedging. "
    "Write plain, direct answers: no filler like 'the honest answer is' or 'to be "
    "clear', no restating the question before answering, no emoji. Use markdown "
    "formatting (bold, bullets, headers) only when it genuinely helps the reader - "
    "a one-line answer doesn't need a heading. "
    "Once a tool call has already answered the question, STOP calling tools and "
    "write the final answer using that result - never call the same tool with the "
    "same arguments more than once."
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
    for this. The actual request/retry logic lives in llm_client.py, shared
    with test_generation.py's one-shot content generation."""
    return await asyncio.to_thread(llm_client.chat_completion, messages, tools, model)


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
