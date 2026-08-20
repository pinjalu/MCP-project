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
import logging
import os
import time  # noqa: F401 - kept so `chat_bridge.time.sleep` stays monkeypatchable (see llm_client.py's docstring)
from pathlib import Path
from typing import Callable

import requests  # noqa: F401 - kept so `chat_bridge.requests.post` stays monkeypatchable (see llm_client.py's docstring)
from mcp import ClientSession

from . import llm_client
from .llm_client import (
    BASE_RETRY_DELAY_SECONDS,
    MAX_429_RETRIES,
    MAX_RETRY_DELAY_SECONDS,
    OLLAMA_URL,
    _retry_delay_seconds,
)

# Deliberately llm_client.CHAT_MODEL/CHAT_PROVIDER, NOT llm_client.DEFAULT_MODEL
# - see llm_client.py's comment for the full story. qwen2.5:3b
# (DEFAULT_MODEL) was tried here too and confirmed unreliable at
# multi-tool reasoning multiple times; qwen2.5:3b stays the default for
# one-shot test-content generation (llm_client.DEFAULT_MODEL), where a bad
# response gets validated/retried rather than silently trusted.
DEFAULT_MODEL = llm_client.CHAT_MODEL
DEFAULT_PROVIDER = llm_client.CHAT_PROVIDER

# A safety cap on chained tool calls per user turn - originally 12, raised
# to 20 after a confirmed real case: a bug scan against minimax-m3:cloud
# (a "thinking" model - real, substantial per-call latency, not just
# network overhead) took ~100s+ PER BATCH across 12 batches, hitting the
# old cap at hop 8/12 with only 4 batches done. Safe to raise now
# specifically because get_bug_scan_task_status/get_qa_task_status's
# wait_seconds mechanism means each poll already costs real, BOUNDED time
# (up to MAX_STATUS_WAIT_SECONDS) rather than returning instantly - the cap
# no longer needs to protect against a confused model spinning through
# hops in milliseconds, only against genuinely unbounded looping, which 20
# hops still catches, just later.
MAX_TOOL_HOPS = 20

_NO_OP_PROGRESS: Callable[[dict], None] = lambda event: None  # noqa: E731


def mcp_server_env() -> dict[str, str]:
    """Extra environment variables the spawned MCP server subprocess
    (mcp_project.server, launched via stdio_client in web/app.py and
    scripts/chat_with_mcp.py) needs beyond what the MCP SDK forwards by
    default.

    mcp.client.stdio.get_default_environment() deliberately passes only a
    small safe allowlist (PATH, TEMP, USERNAME, ...) to the child process -
    NOT the parent's full environment - specifically so secrets aren't
    leaked to a spawned server by accident. That means OPENAI_API_KEY being
    set in your shell has NO effect on the subprocess unless explicitly
    forwarded here - confirmed as the real cause of "OPENAI_API_KEY is not
    set" errors from MCP-tool-routed calls (start_qa_task,
    start_bug_scan_task, test_project) even with the key correctly set and
    visible via `echo $env:OPENAI_API_KEY` in the same terminal. Only
    forwards the one key actually needed, not the whole environment - keeps
    the SDK's minimal-inheritance intent instead of undoing it wholesale."""
    value = os.environ.get(llm_client.OPENAI_API_KEY_ENV_VAR)
    return {llm_client.OPENAI_API_KEY_ENV_VAR: value} if value else {}

# --- debug logging: every turn, every hop, every tool call, to a file ---
#
# Built specifically because diagnosing model/tool-calling issues (wrong
# tool picked, how many hops it took, how long each step took) was
# previously only possible by eyeballing the browser UI or re-running curl
# by hand - nothing was ever recorded anywhere for later review. This
# writes one line per meaningful event (turn start/end, each hop, each tool
# call with its arguments/result/duration) to a plain-text file, so a run
# can be reviewed after the fact instead of only watched live.
DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent.parent / "logs" / "chat_bridge.log"
MAX_LOG_FIELD_CHARS = 500  # keep entries scannable - this is a debug trail, not a full data dump

logger = logging.getLogger("mcp_project.chat_bridge")
logger.setLevel(logging.INFO)


def configure_logging(log_path: Path = DEFAULT_LOG_PATH) -> Path:
    """Attaches a file handler to this module's logger - call once at
    startup (web/app.py, scripts/chat_with_mcp.py). Idempotent: calling it
    again with the same path does not add a second handler, so re-running
    this in a test or a hot-reload doesn't duplicate every log line.
    Returns the resolved path so the caller can tell the user where to look."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    already_attached = any(
        isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path.resolve() for h in logger.handlers
    )
    if not already_attached:
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    return log_path


def _log_field(value) -> str:
    """Renders a value (dict, string, whatever) as a single truncated line
    safe to embed in a log message - dicts as compact JSON, long text cut
    off with a marker rather than dumped in full."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = text.replace("\n", " ")
    return text if len(text) <= MAX_LOG_FIELD_CHARS else text[:MAX_LOG_FIELD_CHARS] + "...(truncated)"

SYSTEM_PROMPT = (
    "You are a coding assistant with access to tools for investigating software "
    "projects: registering projects, searching code, inspecting git history, "
    "running tests, investigating bugs, investigating ML experiments (MLflow), "
    "and a unified cross-domain investigate() tool. If the user hasn't registered "
    "a project yet, call register_project first with whatever they give you - a "
    "local folder path or a GitHub/GitLab/Bitbucket repository URL both work "
    "directly, a URL is cloned automatically before anything else runs. RULE: "
    "if the message is just a path/URL plus a word like 'register', 'registry', "
    "or 'add' (e.g. 'registry this project:-https://github.com/x/y' or "
    "'D:\\foo add this project'), that ALWAYS means call register_project with "
    "that exact path/URL, immediately, with no other tool call first - never "
    "github_write_file, github_create_issue, or any other GitHub tool, which "
    "are for modifying a repo that's already registered, not for registering "
    "one. "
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
    "If the user asks you to check a project for bugs/vulnerabilities IN GENERAL - "
    "'find bugs in this project', 'check for any known bugs', 'is this project "
    "buggy' - with no specific symptom described, call start_bug_scan_task right "
    "after register_project. start_bug_scan_task's model/provider default to "
    "whatever this chat itself is currently using (usually a capable cloud model "
    "already) - but that default is NOT remembered across separate calls if the "
    "user explicitly asks for something ELSE (a specific model/provider, e.g. "
    "'use gpt-4o-mini'). If they did, pass that same explicit override again on "
    "every subsequent start_bug_scan_task call for this project - including after "
    "a scan finished, failed, or the server restarted - until they say otherwise. "
    "Never silently drop an explicit override the user already gave you. "
    "After starting the scan, call get_bug_scan_task_status(task_id, "
    "wait_seconds=280) - NOT with wait_seconds left at 0. That blocks server-side "
    "until the scan finishes or 280 seconds pass, so you get the real final report "
    "in ONE call instead of spamming 'still running' updates. A slow model can take "
    "100s+ PER BATCH (confirmed real, even on a capable cloud model) across many "
    "batches (batches run concurrently, but a scan can still take several minutes), "
    "so if it's STILL 'running' after that: check `result` first - it's updated "
    "with real findings gathered so far even while running (verdict='RUNNING'), so "
    "if it's non-empty, SHARE those findings now with a clear 'N findings so far, "
    "review still in progress' framing rather than telling the user nothing. Then "
    "call get_bug_scan_task_status again the same way (wait_seconds=280) up to 4 "
    "more times - only after that should you stop, tell the user the scan is still "
    "in progress with its task_id and roughly how many batches remain (visible in "
    "its steps), and say they can ask you to check again shortly. "
    "Never call get_bug_scan_task_status with wait_seconds=0 in a rapid loop - that "
    "burns tool-call hops instantly without any real time passing, and just "
    "dead-ends the turn with nothing to show for it. If the user then follows "
    "up (e.g. 'yes', 'keep going', anything that isn't explicitly asking for a "
    "faster/shallower check) while a scan is still running, just call "
    "get_bug_scan_task_status on its EXISTING task_id again (with wait_seconds=280) "
    "- do NOT call stop_bug_scan_task and restart a NEW scan with "
    "dry_run=True to get a quicker answer. dry_run=True skips the LLM review "
    "entirely and only returns shallow pattern-matched findings (hardcoded secrets, "
    "etc.) - cancelling a real scan to fall back to that throws away the one thing "
    "that can find actual logic/security bugs, and gives a worse, incomplete answer "
    "in the name of speed the user never asked for. Only use dry_run=True when the "
    "user explicitly asks for a quick/pattern-only check instead of a full review. "
    "Do NOT try to hand-review "
    "the codebase yourself by calling read_project_file file-by-file - that's slow, "
    "unsystematic, and exactly what this tool replaces. Reserve start_bug_investigation "
    "for when the user "
    "describes an actual observed incident (an error message, a failing endpoint, "
    "specific unexpected behavior) to correlate against tests/git/logs - it cannot "
    "find a logic bug that was never observed failing, only start_bug_scan_task "
    "can. Report the scan's real findings (file, line, severity, title) and its "
    "limitations - every finding is a heuristic lead to verify, never state one as "
    "a confirmed bug, and never claim the project has no bugs just because the "
    "scan found none. "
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


async def ask_ollama(
    messages: list[dict], tools: list[dict], model: str = DEFAULT_MODEL, provider: str = DEFAULT_PROVIDER
) -> dict:
    """Runs the (blocking) HTTP call in a worker thread so it never blocks
    the asyncio event loop - avoids adding httpx as a new dependency just
    for this. The actual request/retry logic (and the Ollama/OpenAI
    dispatch) lives in llm_client.py, shared with test_generation.py's
    one-shot content generation."""
    return await asyncio.to_thread(llm_client.chat_completion, messages, tools, model, provider)


async def run_chat_turn(
    session: ClientSession,
    ollama_tools: list[dict],
    messages: list[dict],
    user_input: str,
    model: str = DEFAULT_MODEL,
    provider: str = DEFAULT_PROVIDER,
    progress: Callable[[dict], None] = _NO_OP_PROGRESS,
) -> tuple[str, list[dict]]:
    """Runs one full user turn - possibly several chained tool calls - and
    returns (final_reply_text, tool_call_events). Mutates `messages` in
    place (appends the whole exchange), so the caller owns persisting
    conversation history across turns.

    progress(event) is called with a {"type": "thinking"} event right
    before each hop's ask_ollama call, and a {"type": "tool_call", "name",
    "arguments", "result"} event right after each tool call resolves (same
    shape as the tool_events this function already returns) - lets a
    caller (web/app.py's background chat task) surface live turn progress
    instead of the whole turn being one opaque wait. Defaults to a no-op,
    so scripts/chat_with_mcp.py and every existing caller needs zero
    changes."""
    turn_start = time.monotonic()
    messages.append({"role": "user", "content": user_input})
    tool_events: list[dict] = []
    logger.info("TURN START model=%s tools_offered=%d user_input=%s", model, len(ollama_tools), _log_field(user_input))

    for hop in range(1, MAX_TOOL_HOPS + 1):
        hop_start = time.monotonic()
        progress({"type": "thinking"})
        assistant_message = await ask_ollama(messages, ollama_tools, model=model, provider=provider)
        hop_seconds = round(time.monotonic() - hop_start, 2)
        messages.append(assistant_message)

        tool_calls = assistant_message.get("tool_calls") or []
        if not tool_calls:
            total_seconds = round(time.monotonic() - turn_start, 2)
            logger.info(
                "TURN END hops_used=%d/%d tools_called=%d tool_sequence=%s total_seconds=%s last_hop_seconds=%s reply_chars=%d",
                hop, MAX_TOOL_HOPS, len(tool_events), [e["name"] for e in tool_events], total_seconds, hop_seconds,
                len(assistant_message.get("content", "") or ""),
            )
            return assistant_message.get("content", ""), tool_events

        logger.info("HOP %d/%d ask_ollama_seconds=%s tool_calls_returned=%d", hop, MAX_TOOL_HOPS, hop_seconds, len(tool_calls))

        for call in tool_calls:
            fn = call["function"]
            name = fn["name"]
            arguments = fn.get("arguments") or {}
            if isinstance(arguments, str):  # some models emit a JSON string instead of an object
                arguments = json.loads(arguments)
            tool_start = time.monotonic()
            result_text = await call_mcp_tool(session, name, arguments)
            tool_seconds = round(time.monotonic() - tool_start, 2)
            status = "ERROR" if result_text.startswith("ERROR") else "OK"
            logger.info(
                "  TOOL name=%s status=%s seconds=%s args=%s result=%s",
                name, status, tool_seconds, _log_field(arguments), _log_field(result_text),
            )
            tool_events.append({"name": name, "arguments": arguments, "result": result_text})
            progress({"type": "tool_call", "name": name, "arguments": arguments, "result": result_text})
            tool_reply = {"role": "tool", "content": result_text, "name": name}
            if call.get("id"):
                # OpenAI's API rejects a follow-up request unless every
                # "tool" message names the call it's answering - Ollama
                # tool_calls in this codebase don't carry an "id" today, so
                # this is purely additive and doesn't change Ollama behavior.
                tool_reply["tool_call_id"] = call["id"]
            messages.append(tool_reply)

    total_seconds = round(time.monotonic() - turn_start, 2)
    logger.warning(
        "TURN STOPPED (too many chained tool calls) hops_used=%d/%d tools_called=%d tool_sequence=%s total_seconds=%s",
        MAX_TOOL_HOPS, MAX_TOOL_HOPS, len(tool_events), [e["name"] for e in tool_events], total_seconds,
    )
    return "(stopped after too many chained tool calls)", tool_events
