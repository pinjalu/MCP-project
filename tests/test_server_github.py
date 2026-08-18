import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project import github_connector
from mcp_project.server import create_server


def _call(mcp, name, arguments):
    """Call an MCP tool the same way a real MCP client would, synchronously."""
    return asyncio.run(mcp.call_tool(name, arguments))


def test_github_get_repo_delegates_to_connector(monkeypatch):
    monkeypatch.setattr(github_connector, "get_repo", lambda owner_repo: {"full_name": owner_repo})
    mcp = create_server()

    result = _call(mcp, "github_get_repo", {"owner_repo": "octocat/Hello-World"})

    assert json.loads(result.content[0].text) == {"full_name": "octocat/Hello-World"}


def test_github_list_repos_rejects_out_of_range_max_results():
    mcp = create_server()

    with pytest.raises(ToolError):
        _call(mcp, "github_list_repos", {"owner": "octocat", "max_results": 0})


def test_github_read_file_delegates_to_connector(monkeypatch):
    monkeypatch.setattr(
        github_connector, "read_file", lambda owner_repo, path, ref=None: {"path": path, "sha": "s", "size": 1, "content": "hi"}
    )
    mcp = create_server()

    result = _call(mcp, "github_read_file", {"owner_repo": "octocat/Hello-World", "path": "README.md"})

    assert json.loads(result.content[0].text)["content"] == "hi"


def test_github_write_file_delegates_to_connector(monkeypatch):
    captured = {}

    def _fake_write_file(owner_repo, path, content, commit_message, branch=None):
        captured.update(owner_repo=owner_repo, path=path, content=content, commit_message=commit_message, branch=branch)
        return {"path": path, "created": True, "commit_sha": "c1", "content_sha": "f1"}

    monkeypatch.setattr(github_connector, "write_file", _fake_write_file)
    mcp = create_server()

    result = _call(
        mcp,
        "github_write_file",
        {"owner_repo": "octocat/Hello-World", "path": "new.txt", "content": "hi", "commit_message": "add file"},
    )

    assert json.loads(result.content[0].text) == {"path": "new.txt", "created": True, "commit_sha": "c1", "content_sha": "f1"}
    assert captured["branch"] is None


def test_github_create_issue_delegates_to_connector(monkeypatch):
    monkeypatch.setattr(github_connector, "create_issue", lambda owner_repo, title, body="": {"number": 1, "url": "u"})
    mcp = create_server()

    result = _call(mcp, "github_create_issue", {"owner_repo": "octocat/Hello-World", "title": "Bug"})

    assert json.loads(result.content[0].text) == {"number": 1, "url": "u"}


def test_github_create_pull_request_delegates_to_connector(monkeypatch):
    monkeypatch.setattr(
        github_connector, "create_pull_request", lambda owner_repo, title, head, base, body="": {"number": 2, "url": "u"}
    )
    mcp = create_server()

    result = _call(
        mcp,
        "github_create_pull_request",
        {"owner_repo": "octocat/Hello-World", "title": "Add feature", "head": "feature", "base": "main"},
    )

    assert json.loads(result.content[0].text) == {"number": 2, "url": "u"}


def test_github_connector_error_surfaces_as_tool_error(monkeypatch):
    def _raise(owner_repo):
        raise github_connector.GitHubConnectorError("not authenticated")

    monkeypatch.setattr(github_connector, "get_repo", _raise)
    mcp = create_server()

    with pytest.raises(ToolError):
        _call(mcp, "github_get_repo", {"owner_repo": "octocat/Hello-World"})
