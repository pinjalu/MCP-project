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


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def status():
    return {
        "connected": "session" in _state,
        "tool_count": _state.get("tool_count", 0),
        "model": chat_bridge.DEFAULT_MODEL,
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
