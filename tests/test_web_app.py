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


def test_get_qa_status_endpoint_unwraps_the_single_dict_result():
    web_app._state["session"] = _FakeSession(_FakeResult([_FakeBlock('{"status": "running", "steps": []}')]))

    result = asyncio.run(web_app.get_qa_status("qa-task-1"))

    assert result == {"status": "running", "steps": []}


def test_stop_qa_endpoint_unwraps_the_single_dict_result():
    web_app._state["session"] = _FakeSession(_FakeResult([_FakeBlock('{"cancel_requested": true}')]))

    result = asyncio.run(web_app.stop_qa("qa-task-1"))

    assert result == {"cancel_requested": True}


def test_index_route_disables_caching():
    """A real, confirmed bug: index.html is edited often during development
    (most recently a full visual redesign), and without an explicit
    no-store, the browser showed a stale cached copy on an ordinary reload
    even though the server was serving the new file correctly."""
    response = asyncio.run(web_app.index())

    assert response.headers["cache-control"] == "no-store"
