"""Tool-level tests for the Step 2 investigation tools (search, read, symbols,
git). Mirrors the style of test_server.py: call through the real MCP
call_tool() path, and prove isolation for every tool that touches a
project's files."""

import asyncio
import json
import subprocess

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _init_repo(path):
    _run_git(["init", "-q", "-b", "main"], path)
    _run_git(["config", "user.email", "test@example.com"], path)
    _run_git(["config", "user.name", "Test User"], path)


def _commit_all(path, message):
    _run_git(["add", "-A"], path)
    _run_git(["commit", "-q", "-m", message], path)


def _head_hash(path):
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _register(mcp, path):
    return _payload(_call(mcp, "register_project", {"path": str(path)}))["project_id"]


# --- search_code ---


def test_search_code_tool_finds_matches_in_registered_project(tmp_path):
    (tmp_path / "a.py").write_text("class ProjectRegistry:\n    pass\n")
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "search_code", {"project_id": project_id, "query": "ProjectRegistry"}))

    assert payload["matches"][0]["file"] == "a.py"


def test_search_code_tool_only_sees_its_own_registered_folder(tmp_path):
    project_a_dir = tmp_path / "project-a"
    project_b_dir = tmp_path / "project-b"
    project_a_dir.mkdir()
    project_b_dir.mkdir()
    (project_a_dir / "a.py").write_text("shared_term = 1")
    (project_b_dir / "b.py").write_text("shared_term = 2")

    mcp = create_server(ProjectRegistry())
    project_a_id = _register(mcp, project_a_dir)
    _register(mcp, project_b_dir)

    payload = _payload(_call(mcp, "search_code", {"project_id": project_a_id, "query": "shared_term"}))

    assert [m["file"] for m in payload["matches"]] == ["a.py"]


def test_search_code_tool_rejects_invalid_max_results(tmp_path):
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "search_code", {"project_id": project_id, "query": "x", "max_results": 0})


def test_search_code_tool_rejects_unknown_project_id():
    mcp = create_server(ProjectRegistry())
    with pytest.raises(ToolError):
        _call(mcp, "search_code", {"project_id": "ghost", "query": "x"})


# --- read_project_file ---


def test_read_project_file_tool_reads_file(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')\n", newline="")
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "read_project_file", {"project_id": project_id, "file_path": "app.py"}))

    assert payload["content"] == "print('hi')\n"


def test_read_project_file_tool_rejects_path_traversal(tmp_path):
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "read_project_file", {"project_id": project_id, "file_path": "../../.env"})


def test_read_project_file_tool_rejects_unknown_project_id():
    mcp = create_server(ProjectRegistry())
    with pytest.raises(ToolError):
        _call(mcp, "read_project_file", {"project_id": "ghost", "file_path": "app.py"})


# --- find_symbol ---


def test_find_symbol_tool_finds_class(tmp_path):
    (tmp_path / "a.py").write_text("class ProjectRegistry:\n    pass\n")
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "find_symbol", {"project_id": project_id, "symbol": "ProjectRegistry"}))

    assert payload["matches"] == [{"file": "a.py", "type": "class", "line": 1}]


def test_find_symbol_tool_only_sees_its_own_registered_folder(tmp_path):
    project_a_dir = tmp_path / "project-a"
    project_b_dir = tmp_path / "project-b"
    project_a_dir.mkdir()
    project_b_dir.mkdir()
    (project_a_dir / "a.py").write_text("class OnlyInA:\n    pass\n")
    (project_b_dir / "b.py").write_text("class OnlyInA:\n    pass\n")

    mcp = create_server(ProjectRegistry())
    project_a_id = _register(mcp, project_a_dir)
    _register(mcp, project_b_dir)

    payload = _payload(_call(mcp, "find_symbol", {"project_id": project_a_id, "symbol": "OnlyInA"}))

    assert payload["matches"] == [{"file": "a.py", "type": "class", "line": 1}]


def test_find_symbol_tool_rejects_unknown_project_id():
    mcp = create_server(ProjectRegistry())
    with pytest.raises(ToolError):
        _call(mcp, "find_symbol", {"project_id": "ghost", "symbol": "Foo"})


# --- find_references ---


def test_find_references_tool_finds_usage(tmp_path):
    (tmp_path / "a.py").write_text("class Foo:\n    pass\n")
    (tmp_path / "b.py").write_text("x = Foo()\n")
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "find_references", {"project_id": project_id, "symbol": "Foo"}))

    assert payload["references"] == [{"file": "b.py", "line": 1, "text": "x = Foo()"}]


def test_find_references_tool_rejects_unknown_project_id():
    mcp = create_server(ProjectRegistry())
    with pytest.raises(ToolError):
        _call(mcp, "find_references", {"project_id": "ghost", "symbol": "Foo"})


# --- get_git_status ---


def test_get_git_status_tool_reports_branch_and_clean_state(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "app.py").write_text("print('hi')\n")
    _commit_all(tmp_path, "initial commit")

    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "get_git_status", {"project_id": project_id}))

    assert payload["branch"] == "main"
    assert payload["modified"] == []


def test_get_git_status_tool_raises_for_non_git_project(tmp_path):
    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "get_git_status", {"project_id": project_id})


def test_get_git_status_tool_rejects_unknown_project_id():
    mcp = create_server(ProjectRegistry())
    with pytest.raises(ToolError):
        _call(mcp, "get_git_status", {"project_id": "ghost"})


# --- get_git_log ---


def test_get_git_log_tool_returns_commits(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.txt").write_text("1")
    _commit_all(tmp_path, "only commit")

    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "get_git_log", {"project_id": project_id, "limit": 10}))

    assert payload["commits"][0]["message"] == "only commit"


def test_get_git_log_tool_rejects_invalid_limit(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.txt").write_text("1")
    _commit_all(tmp_path, "only commit")

    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "get_git_log", {"project_id": project_id, "limit": 0})


def test_get_git_log_tool_only_sees_its_own_registered_repo(tmp_path):
    project_a_dir = tmp_path / "project-a"
    project_b_dir = tmp_path / "project-b"
    project_a_dir.mkdir()
    project_b_dir.mkdir()
    _init_repo(project_a_dir)
    _init_repo(project_b_dir)
    (project_a_dir / "a.txt").write_text("1")
    _commit_all(project_a_dir, "commit in A")
    (project_b_dir / "b.txt").write_text("1")
    _commit_all(project_b_dir, "commit in B")

    mcp = create_server(ProjectRegistry())
    project_a_id = _register(mcp, project_a_dir)
    _register(mcp, project_b_dir)

    payload = _payload(_call(mcp, "get_git_log", {"project_id": project_a_id, "limit": 10}))

    messages = [c["message"] for c in payload["commits"]]
    assert messages == ["commit in A"]


# --- get_git_commit / get_git_diff / get_changed_files ---


def test_get_git_commit_tool_returns_metadata(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "app.py").write_text("print('hi')\n")
    _commit_all(tmp_path, "add app.py")
    commit_hash = _head_hash(tmp_path)

    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "get_git_commit", {"project_id": project_id, "commit_hash": commit_hash}))

    assert payload["message"] == "add app.py"
    assert "app.py" in payload["files_changed"]


def test_get_git_commit_tool_rejects_invalid_hash(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "app.py").write_text("print('hi')\n")
    _commit_all(tmp_path, "add app.py")

    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    with pytest.raises(ToolError):
        _call(mcp, "get_git_commit", {"project_id": project_id, "commit_hash": "not-a-real-hash"})


def test_get_git_diff_tool_returns_diff(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "app.py").write_text("print('hello world')\n")
    _commit_all(tmp_path, "add app.py")
    commit_hash = _head_hash(tmp_path)

    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(_call(mcp, "get_git_diff", {"project_id": project_id, "commit_hash": commit_hash}))

    assert "hello world" in payload["diff"]


def test_get_changed_files_tool_lists_changes(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.py").write_text("v1")
    _commit_all(tmp_path, "commit 1")
    first = _head_hash(tmp_path)
    (tmp_path / "a.py").write_text("v2")
    _commit_all(tmp_path, "commit 2")
    second = _head_hash(tmp_path)

    mcp = create_server(ProjectRegistry())
    project_id = _register(mcp, tmp_path)

    payload = _payload(
        _call(mcp, "get_changed_files", {"project_id": project_id, "from_commit": first, "to_commit": second})
    )

    assert payload["files"] == [{"path": "a.py", "status": "modified"}]
