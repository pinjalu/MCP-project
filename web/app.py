"""Local web chat UI for the MCP server, backed by Ollama.

This is a REAL local server, not a hosted page - it spawns the MCP server
as a subprocess and talks to your local Ollama instance, so both have to
be reachable from wherever this runs. Same bridge logic as the terminal
script (scripts/chat_with_mcp.py), via mcp_project.chat_bridge - just a
browser UI in front of it instead of a terminal loop.

The MCP connection is opened ONCE, at server startup (see `lifespan`
below), and reused for every chat request - not reconnected per request,
which would be slow (spawning a fresh subprocess and handshake every
time). Conversation history is kept in memory, per browser session (a
session_id issued on first chat and stored in the browser via
localStorage) - lost on server restart, same tradeoff every in-memory
store in this project has made since Step 1's ProjectRegistry.

Run:
    .venv\\Scripts\\python.exe -m uvicorn web.app:app --port 8765 --app-dir .

Then open http://localhost:8765 in a browser.
"""

import json
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel

from mcp_project import chat_bridge

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PYTHON_EXE = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")
STATIC_DIR = Path(__file__).parent / "static"

_state: dict = {}
_conversations: dict[str, list[dict]] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    log_path = chat_bridge.configure_logging()
    print(f"Chat debug log: {log_path}")
    params = StdioServerParameters(command=PYTHON_EXE, args=["-m", "mcp_project.server"], cwd=PROJECT_ROOT)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            _state["session"] = session
            _state["ollama_tools"] = chat_bridge.mcp_tools_to_ollama_format(tools)
            _state["tool_count"] = len(tools)
            yield
    _state.clear()


app = FastAPI(title="MCP Project Chat", lifespan=lifespan)


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    tool_calls: list[dict]


class RunTestsRequest(BaseModel):
    project_id: str
    generate_missing_tests: bool = True
    max_generated_tests: int = 10
    dry_run: bool = False
    model: str | None = None


async def _call_tool(name: str, arguments: dict) -> list:
    """Calls an MCP tool directly (bypassing the chat/LLM loop entirely) -
    used by the Run Tests panel, which triggers test_project's background
    variant from a button, not a chat message, precisely to avoid depending
    on the chat model correctly choosing to call it.

    Always returns a LIST of parsed JSON content blocks: MCP encodes a
    dict-returning tool's result as exactly one block (callers take [0]),
    but a list[dict]-returning tool like list_projects as one block PER
    ITEM (confirmed against tests/test_integration.py's own parsing
    convention) - joining blocks with '\\n' and parsing once, as an earlier
    version of this function did, happened to work for a single registered
    project but would raise on zero projects (empty string is invalid
    JSON) or silently mis-parse two or more."""
    if "session" not in _state:
        raise HTTPException(503, "The MCP server isn't connected yet - try again in a moment.")
    result = await _state["session"].call_tool(name, arguments)
    if result.is_error:
        text = "\n".join(block.text for block in result.content if hasattr(block, "text"))
        raise HTTPException(502, text)
    return [json.loads(block.text) for block in result.content if hasattr(block, "text")]


@app.get("/")
async def index():
    # This file gets edited often during development (most recently a full
    # visual redesign) - without an explicit no-store, FileResponse's default
    # Last-Modified/ETag headers still let browsers show a stale cached copy
    # on an ordinary reload, which is exactly what happened once already.
    # Local dev tool, single user - there's no caching benefit worth that
    # confusion.
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/status")
async def status():
    return {
        "connected": "session" in _state,
        "tool_count": _state.get("tool_count", 0),
        "model": chat_bridge.DEFAULT_MODEL,
        "log_path": str(chat_bridge.DEFAULT_LOG_PATH),
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if "session" not in _state:
        raise HTTPException(503, "The MCP server isn't connected yet - try again in a moment.")

    session_id = req.session_id or str(uuid.uuid4())
    messages = _conversations.setdefault(session_id, [{"role": "system", "content": chat_bridge.SYSTEM_PROMPT}])

    try:
        reply, tool_events = await chat_bridge.run_chat_turn(_state["session"], _state["ollama_tools"], messages, req.message)
    except (ConnectionError, LookupError) as e:
        raise HTTPException(502, str(e)) from e

    return ChatResponse(session_id=session_id, reply=reply, tool_calls=tool_events)


@app.post("/api/reset")
async def reset(session_id: str):
    _conversations.pop(session_id, None)
    return {"ok": True}


@app.get("/api/projects")
async def list_projects():
    """For the Run Tests panel's project picker - a direct tool call, no
    chat/LLM involved."""
    return await _call_tool("list_projects", {})


@app.post("/api/qa/start")
async def start_qa(req: RunTestsRequest):
    arguments = {
        "project_id": req.project_id,
        "generate_missing_tests": req.generate_missing_tests,
        "max_generated_tests": req.max_generated_tests,
        "dry_run": req.dry_run,
    }
    if req.model:
        arguments["model"] = req.model
    results = await _call_tool("start_qa_task", arguments)
    return results[0]


@app.get("/api/qa/{task_id}")
async def get_qa_status(task_id: str):
    results = await _call_tool("get_qa_task_status", {"task_id": task_id})
    return results[0]


@app.post("/api/qa/{task_id}/stop")
async def stop_qa(task_id: str):
    results = await _call_tool("stop_qa_task", {"task_id": task_id})
    return results[0]
