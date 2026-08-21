"""Tests for web/app.py's MCP tool-call bridging - specifically
_call_tool()'s block-parsing, where a real bug was found live: MCP encodes
a dict-returning tool's result as ONE content block, but a list[dict]-
returning tool (like list_projects) as ONE block PER ITEM. A naive
'\\n'.join() + single json.loads() happened to work by accident for exactly
one item, but raised on zero items (empty string is invalid JSON) and
would silently mis-parse two or more.

No real MCP server/subprocess/Ollama needed - _state["session"].call_tool
is monkeypatched with a fake that returns the exact block shapes MCP
actually produces, confirmed against tests/test_integration.py's own
list_projects parsing convention (one json.loads() per content block)."""

import asyncio

import pytest
from fastapi import HTTPException

from mcp_project.qa_task_store import QATaskStore
from web import app as web_app


class _FakeBlock:
    def __init__(self, text):
        self.text = text


class _FakeResult:
    def __init__(self, blocks, is_error=False):
        self.content = blocks
        self.is_error = is_error


class _FakeSession:
    def __init__(self, result):
        self._result = result

    async def call_tool(self, name, arguments):
        return self._result


@pytest.fixture(autouse=True)
def _clear_state():
    web_app._state.clear()
    yield
    web_app._state.clear()


def test_call_tool_raises_503_when_no_session_connected():
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(web_app._call_tool("list_projects", {}))
    assert exc_info.value.status_code == 503


def test_call_tool_returns_empty_list_for_zero_content_blocks():
    """The list_projects/no-projects-registered case - must NOT raise a
    JSONDecodeError the way '\\n'.join([]) -> json.loads('') would."""
    web_app._state["session"] = _FakeSession(_FakeResult([]))

    result = asyncio.run(web_app._call_tool("list_projects", {}))

    assert result == []


def test_call_tool_parses_one_block_per_list_item():
    web_app._state["session"] = _FakeSession(
        _FakeResult([_FakeBlock('{"project_id": "a"}'), _FakeBlock('{"project_id": "b"}')])
    )

    result = asyncio.run(web_app._call_tool("list_projects", {}))

    assert result == [{"project_id": "a"}, {"project_id": "b"}]


def test_call_tool_parses_a_single_dict_returning_tool():
    web_app._state["session"] = _FakeSession(_FakeResult([_FakeBlock('{"task_id": "qa-task-1"}')]))

    result = asyncio.run(web_app._call_tool("start_qa_task", {}))

    assert result == [{"task_id": "qa-task-1"}]


def test_call_tool_raises_502_with_error_text_when_tool_call_fails():
    web_app._state["session"] = _FakeSession(_FakeResult([_FakeBlock("boom: project not found")], is_error=True))

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(web_app._call_tool("get_project", {"project_id": "ghost"}))

    assert exc_info.value.status_code == 502
    assert "boom" in exc_info.value.detail


def test_list_projects_endpoint_returns_the_raw_list():
    web_app._state["session"] = _FakeSession(
        _FakeResult([_FakeBlock('{"project_id": "a"}'), _FakeBlock('{"project_id": "b"}')])
    )

    result = asyncio.run(web_app.list_projects())

    assert result == [{"project_id": "a"}, {"project_id": "b"}]


def test_start_qa_endpoint_unwraps_the_single_dict_result():
    web_app._state["session"] = _FakeSession(_FakeResult([_FakeBlock('{"task_id": "qa-task-1"}')]))

    result = asyncio.run(web_app.start_qa(web_app.RunTestsRequest(project_id="proj-1")))

    assert result == {"task_id": "qa-task-1"}


def test_start_qa_endpoint_includes_provider_and_model_only_when_set():
    captured = {}

    class _CapturingSession:
        async def call_tool(self, name, arguments):
            captured["name"] = name
            captured["arguments"] = arguments
            return _FakeResult([_FakeBlock('{"task_id": "qa-task-1"}')])

    web_app._state["session"] = _CapturingSession()

    asyncio.run(web_app.start_qa(web_app.RunTestsRequest(project_id="proj-1", model="gpt-4o-mini", provider="openai")))

    assert captured["arguments"]["model"] == "gpt-4o-mini"
    assert captured["arguments"]["provider"] == "openai"


def test_start_qa_endpoint_omits_provider_and_model_when_not_set():
    captured = {}

    class _CapturingSession:
        async def call_tool(self, name, arguments):
            captured["arguments"] = arguments
            return _FakeResult([_FakeBlock('{"task_id": "qa-task-1"}')])

    web_app._state["session"] = _CapturingSession()

    asyncio.run(web_app.start_qa(web_app.RunTestsRequest(project_id="proj-1")))

    assert "model" not in captured["arguments"]
    assert "provider" not in captured["arguments"]


def test_get_qa_status_endpoint_unwraps_the_single_dict_result():
    web_app._state["session"] = _FakeSession(_FakeResult([_FakeBlock('{"status": "running", "steps": []}')]))

    result = asyncio.run(web_app.get_qa_status("qa-task-1"))

    assert result == {"status": "running", "steps": []}


def test_stop_qa_endpoint_unwraps_the_single_dict_result():
    web_app._state["session"] = _FakeSession(_FakeResult([_FakeBlock('{"cancel_requested": true}')]))

    result = asyncio.run(web_app.stop_qa("qa-task-1"))

    assert result == {"cancel_requested": True}


# --- /api/chat/start + /api/chat/{task_id}: background chat turns, polled
# for live progress (chat_bridge.run_chat_turn's progress callback) instead
# of one opaque multi-minute request. A background asyncio.create_task()
# only actually runs while ITS event loop keeps spinning, so every test
# below drives start + poll inside ONE async scenario function passed to a
# single asyncio.run() call - two SEPARATE asyncio.run() calls (as the QA
# endpoint tests above use) would tear down the loop, and the task with it,
# before the background work ever got a chance to execute. ---


def test_start_chat_endpoint_raises_503_when_no_session_connected():
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(web_app.start_chat(web_app.ChatStartRequest(message="hi")))
    assert exc_info.value.status_code == 503


def test_get_chat_status_endpoint_raises_503_when_no_session_connected():
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(web_app.get_chat_status("chat-task-1"))
    assert exc_info.value.status_code == 503


def test_get_chat_status_endpoint_raises_404_for_unknown_task_id():
    web_app._state["chat_task_store"] = QATaskStore(id_prefix="chat-task")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(web_app.get_chat_status("ghost"))
    assert exc_info.value.status_code == 404


async def _run_chat_to_completion(message="hi", max_polls=200, model=None, provider=None):
    start_result = await web_app.start_chat(web_app.ChatStartRequest(message=message, model=model, provider=provider))
    task_id = start_result["task_id"]
    for _ in range(max_polls):
        status = await web_app.get_chat_status(task_id)
        if status["status"] != "running":
            return status
        await asyncio.sleep(0.01)
    raise AssertionError(f"chat task {task_id} did not reach a terminal status in time")


def test_start_chat_then_poll_reaches_completed_with_reply(monkeypatch):
    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        return {"role": "assistant", "content": "hello there"}

    monkeypatch.setattr(web_app.chat_bridge, "ask_ollama", _fake_ask_ollama)
    web_app._state["session"] = _FakeSession(_FakeResult([]))
    web_app._state["ollama_tools"] = []
    web_app._state["chat_task_store"] = QATaskStore(id_prefix="chat-task")

    final = asyncio.run(_run_chat_to_completion())

    assert final["status"] == "completed"
    assert final["result"] == {"reply": "hello there", "tool_calls": []}


def test_start_chat_endpoint_passes_model_and_provider_overrides_through(monkeypatch):
    """The header's Model picker (persisted in localStorage) resends its
    choice on every message - overrides the server's own DEFAULT_MODEL/
    DEFAULT_PROVIDER for just that turn, so switching providers (e.g. away
    from a rate-limited one) never needs a server restart."""
    captured = {}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        captured["model"] = model
        captured["provider"] = provider
        return {"role": "assistant", "content": "hi from grok"}

    monkeypatch.setattr(web_app.chat_bridge, "ask_ollama", _fake_ask_ollama)
    web_app._state["session"] = _FakeSession(_FakeResult([]))
    web_app._state["ollama_tools"] = []
    web_app._state["chat_task_store"] = QATaskStore(id_prefix="chat-task")

    final = asyncio.run(_run_chat_to_completion(model="grok-2-latest", provider="grok"))

    assert final["status"] == "completed"
    assert captured == {"model": "grok-2-latest", "provider": "grok"}


def test_start_chat_endpoint_omits_overrides_falls_back_to_server_defaults(monkeypatch):
    captured = {}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        captured["model"] = model
        captured["provider"] = provider
        return {"role": "assistant", "content": "hi"}

    monkeypatch.setattr(web_app.chat_bridge, "ask_ollama", _fake_ask_ollama)
    web_app._state["session"] = _FakeSession(_FakeResult([]))
    web_app._state["ollama_tools"] = []
    web_app._state["chat_task_store"] = QATaskStore(id_prefix="chat-task")

    asyncio.run(_run_chat_to_completion())

    assert captured == {"model": web_app.chat_bridge.DEFAULT_MODEL, "provider": web_app.chat_bridge.DEFAULT_PROVIDER}


def test_chat_task_steps_grow_across_polls_before_completion(monkeypatch):
    """Proves progress events actually accumulate incrementally (visible
    across multiple polls), not all dumped at once only once "completed" -
    the entire point of moving off the old single-shot /api/chat."""
    hop_count = {"n": 0}

    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        hop_count["n"] += 1
        await asyncio.sleep(0.05)
        if hop_count["n"] == 1:
            return {"role": "assistant", "tool_calls": [{"function": {"name": "register_project", "arguments": {"path": "/x"}}}]}
        return {"role": "assistant", "content": "done"}

    async def _fake_call_mcp_tool(session, name, arguments):
        return '{"project_id": "x"}'

    monkeypatch.setattr(web_app.chat_bridge, "ask_ollama", _fake_ask_ollama)
    monkeypatch.setattr(web_app.chat_bridge, "call_mcp_tool", _fake_call_mcp_tool)
    web_app._state["session"] = _FakeSession(_FakeResult([]))
    web_app._state["ollama_tools"] = []
    web_app._state["chat_task_store"] = QATaskStore(id_prefix="chat-task")

    async def _scenario():
        start_result = await web_app.start_chat(web_app.ChatStartRequest(message="register /x"))
        task_id = start_result["task_id"]
        seen_step_counts = set()
        final = None
        for _ in range(300):
            status = await web_app.get_chat_status(task_id)
            seen_step_counts.add(len(status["steps"]))
            if status["status"] != "running":
                final = status
                break
            await asyncio.sleep(0.01)
        return seen_step_counts, final

    seen_step_counts, final = asyncio.run(_scenario())

    assert final is not None and final["status"] == "completed"
    assert len(seen_step_counts) > 1  # observed a growing step count across multiple polls
    assert final["steps"][0] == {"type": "thinking"}
    assert final["result"]["tool_calls"][0]["name"] == "register_project"


def test_start_chat_marks_the_task_failed_on_a_connection_error(monkeypatch):
    async def _fake_ask_ollama(messages, tools, model=None, provider=None):
        raise ConnectionError("ollama unreachable")

    monkeypatch.setattr(web_app.chat_bridge, "ask_ollama", _fake_ask_ollama)
    web_app._state["session"] = _FakeSession(_FakeResult([]))
    web_app._state["ollama_tools"] = []
    web_app._state["chat_task_store"] = QATaskStore(id_prefix="chat-task")

    final = asyncio.run(_run_chat_to_completion())

    assert final["status"] == "failed"
    assert "ollama unreachable" in final["error"]


def test_index_route_disables_caching():
    """A real, confirmed bug: index.html is edited often during development
    (most recently a full visual redesign), and without an explicit
    no-store, the browser showed a stale cached copy on an ordinary reload
    even though the server was serving the new file correctly."""
    response = asyncio.run(web_app.index())

    assert response.headers["cache-control"] == "no-store"
