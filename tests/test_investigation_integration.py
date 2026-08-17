"""End-to-end test of a realistic Step 2 investigation session: register a
real Python project with a real git history, then search it, read a file,
find a symbol's definition, find its references, and inspect its git
history - all in one continuous session, the way a real MCP client would.
"""

import asyncio
import json
import subprocess

from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def test_full_investigation_session(tmp_path):
    # --- Set up a small, real Python project with git history ---
    _run_git(["init", "-q", "-b", "main"], tmp_path)
    _run_git(["config", "user.email", "test@example.com"], tmp_path)
    _run_git(["config", "user.name", "Test User"], tmp_path)

    (tmp_path / "registry.py").write_text(
        "class ProjectRegistry:\n"
        "    def register(self, path):\n"
        "        pass\n"
    )
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Add ProjectRegistry"], tmp_path)
    first_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout.strip()

    (tmp_path / "server.py").write_text("from registry import ProjectRegistry\n\nregistry = ProjectRegistry()\n")
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Wire up registry in server"], tmp_path)
    second_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout.strip()

    registry = ProjectRegistry()
    mcp = create_server(registry)

    # --- Register the project ---
    project_id = _payload(_call(mcp, "register_project", {"path": str(tmp_path)}))["project_id"]

    # --- search_code: find every mention of ProjectRegistry ---
    search_result = _payload(_call(mcp, "search_code", {"project_id": project_id, "query": "ProjectRegistry"}))
    files_with_matches = {m["file"] for m in search_result["matches"]}
    assert files_with_matches == {"registry.py", "server.py"}

    # --- read_project_file: read the file search pointed us at ---
    file_result = _payload(_call(mcp, "read_project_file", {"project_id": project_id, "file_path": "registry.py"}))
    assert "class ProjectRegistry:" in file_result["content"]

    # --- find_symbol: where is ProjectRegistry actually DEFINED? ---
    symbol_result = _payload(_call(mcp, "find_symbol", {"project_id": project_id, "symbol": "ProjectRegistry"}))
    assert symbol_result["matches"] == [{"file": "registry.py", "type": "class", "line": 1}]

    # --- find_references: where is it USED (not counting the definition)? ---
    references_result = _payload(_call(mcp, "find_references", {"project_id": project_id, "symbol": "ProjectRegistry"}))
    assert references_result["references"] == [
        {"file": "server.py", "line": 3, "text": "registry = ProjectRegistry()"}
    ]

    # --- get_git_log: what's the commit history? ---
    log_result = _payload(_call(mcp, "get_git_log", {"project_id": project_id, "limit": 10}))
    assert [c["message"] for c in log_result["commits"]] == [
        "Wire up registry in server",
        "Add ProjectRegistry",
    ]

    # --- get_git_commit: details of the first commit ---
    commit_result = _payload(_call(mcp, "get_git_commit", {"project_id": project_id, "commit_hash": first_commit}))
    assert commit_result["message"] == "Add ProjectRegistry"
    assert "registry.py" in commit_result["files_changed"]

    # --- get_git_diff: what did the second commit actually change? ---
    diff_result = _payload(_call(mcp, "get_git_diff", {"project_id": project_id, "commit_hash": second_commit}))
    assert "ProjectRegistry()" in diff_result["diff"]

    # --- get_changed_files: what changed between the two commits? ---
    changed_result = _payload(
        _call(
            mcp,
            "get_changed_files",
            {"project_id": project_id, "from_commit": first_commit, "to_commit": second_commit},
        )
    )
    assert changed_result["files"] == [{"path": "server.py", "status": "added"}]

    # --- get_git_status: working tree is still clean ---
    status_result = _payload(_call(mcp, "get_git_status", {"project_id": project_id}))
    assert status_result["modified"] == []
    assert status_result["untracked"] == []
