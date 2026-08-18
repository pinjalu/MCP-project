import base64
import json
import subprocess

import pytest

from mcp_project import github_connector
from mcp_project.github_connector import GitHubConnectorError


@pytest.fixture(autouse=True)
def _fake_gh_installed(monkeypatch):
    monkeypatch.setattr(github_connector.shutil, "which", lambda name: "/usr/bin/gh")


def _completed(stdout, returncode=0, stderr=""):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def test_ensure_gh_available_raises_when_missing(monkeypatch):
    monkeypatch.setattr(github_connector.shutil, "which", lambda name: None)
    with pytest.raises(GitHubConnectorError, match="not installed"):
        github_connector._ensure_gh_available()


def test_gh_api_raises_clear_error_on_auth_failure(monkeypatch):
    monkeypatch.setattr(
        github_connector.subprocess, "run", lambda *a, **k: _completed("", returncode=1, stderr="To authenticate, run gh auth login")
    )
    with pytest.raises(GitHubConnectorError, match="Not authenticated"):
        github_connector._gh_api("GET", "repos/octocat/Hello-World")


def test_gh_api_raises_on_generic_failure(monkeypatch):
    monkeypatch.setattr(github_connector.subprocess, "run", lambda *a, **k: _completed("", returncode=1, stderr="HTTP 404: Not Found"))
    with pytest.raises(GitHubConnectorError, match="Not Found"):
        github_connector._gh_api("GET", "repos/octocat/does-not-exist")


def test_gh_api_timeout_raises_clear_error(monkeypatch):
    def _raise(*a, **k):
        raise subprocess.TimeoutExpired(cmd=["gh"], timeout=1)

    monkeypatch.setattr(github_connector.subprocess, "run", _raise)
    with pytest.raises(GitHubConnectorError, match="timed out"):
        github_connector._gh_api("GET", "repos/octocat/Hello-World")


def test_get_repo_shapes_response(monkeypatch):
    payload = {
        "full_name": "octocat/Hello-World",
        "description": "My first repo",
        "default_branch": "main",
        "private": False,
        "stargazers_count": 42,
        "open_issues_count": 3,
        "html_url": "https://github.com/octocat/Hello-World",
        "updated_at": "2024-01-01T00:00:00Z",
    }
    monkeypatch.setattr(github_connector.subprocess, "run", lambda *a, **k: _completed(json.dumps(payload)))

    result = github_connector.get_repo("octocat/Hello-World")

    assert result == {
        "full_name": "octocat/Hello-World",
        "description": "My first repo",
        "default_branch": "main",
        "private": False,
        "stars": 42,
        "open_issues": 3,
        "url": "https://github.com/octocat/Hello-World",
        "updated_at": "2024-01-01T00:00:00Z",
    }


def test_get_repo_accepts_full_github_url(monkeypatch):
    captured = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return _completed(json.dumps({"full_name": "octocat/Hello-World"}))

    monkeypatch.setattr(github_connector.subprocess, "run", _fake_run)

    github_connector.get_repo("https://github.com/octocat/Hello-World.git")

    assert captured["cmd"][2] == "repos/octocat/Hello-World"


def test_list_repos_shapes_and_caps_results(monkeypatch):
    payload = [
        {"full_name": f"octocat/repo-{i}", "description": None, "private": False, "html_url": f"https://github.com/octocat/repo-{i}"}
        for i in range(5)
    ]
    monkeypatch.setattr(github_connector.subprocess, "run", lambda *a, **k: _completed(json.dumps(payload)))

    result = github_connector.list_repos("octocat", max_results=3)

    assert len(result) == 3
    assert result[0]["full_name"] == "octocat/repo-0"


def test_read_file_decodes_base64_content(monkeypatch):
    payload = {"path": "README.md", "sha": "abc123", "size": 11, "content": base64.b64encode(b"hello world").decode(), "encoding": "base64"}
    monkeypatch.setattr(github_connector.subprocess, "run", lambda *a, **k: _completed(json.dumps(payload)))

    result = github_connector.read_file("octocat/Hello-World", "README.md")

    assert result == {"path": "README.md", "sha": "abc123", "size": 11, "content": "hello world"}


def test_read_file_rejects_directory(monkeypatch):
    monkeypatch.setattr(github_connector.subprocess, "run", lambda *a, **k: _completed(json.dumps([{"name": "a"}, {"name": "b"}])))

    with pytest.raises(GitHubConnectorError, match="directory"):
        github_connector.read_file("octocat/Hello-World", "src")


def test_write_file_creates_when_no_existing_file(monkeypatch):
    calls = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[cmd.index("-X") + 1] == "GET":
            return _completed("", returncode=1, stderr="HTTP 404: Not Found")
        return _completed(json.dumps({"commit": {"sha": "commit-sha"}, "content": {"sha": "content-sha"}}))

    monkeypatch.setattr(github_connector.subprocess, "run", _fake_run)

    result = github_connector.write_file("octocat/Hello-World", "new.txt", "hi", "add new.txt")

    assert result == {"path": "new.txt", "created": True, "commit_sha": "commit-sha", "content_sha": "content-sha"}
    assert calls[0][calls[0].index("-X") + 1] == "GET"
    assert calls[1][calls[1].index("-X") + 1] == "PUT"


def test_write_file_updates_when_file_exists(monkeypatch):
    existing_payload = {"path": "a.txt", "sha": "old-sha", "size": 2, "content": base64.b64encode(b"hi").decode(), "encoding": "base64"}
    write_payload = {"commit": {"sha": "commit-2"}, "content": {"sha": "new-sha"}}
    responses = [json.dumps(existing_payload), json.dumps(write_payload)]

    monkeypatch.setattr(github_connector.subprocess, "run", lambda *a, **k: _completed(responses.pop(0)))

    result = github_connector.write_file("octocat/Hello-World", "a.txt", "bye", "update a.txt")

    assert result == {"path": "a.txt", "created": False, "commit_sha": "commit-2", "content_sha": "new-sha"}


def test_list_issues_excludes_pull_requests(monkeypatch):
    payload = [
        {"number": 1, "title": "Bug", "state": "open", "user": {"login": "octocat"}, "comments": 2, "created_at": "t", "html_url": "u1"},
        {
            "number": 2,
            "title": "A PR",
            "state": "open",
            "user": {"login": "octocat"},
            "comments": 0,
            "created_at": "t",
            "html_url": "u2",
            "pull_request": {},
        },
    ]
    monkeypatch.setattr(github_connector.subprocess, "run", lambda *a, **k: _completed(json.dumps(payload)))

    result = github_connector.list_issues("octocat/Hello-World")

    assert len(result) == 1
    assert result[0]["number"] == 1


def test_create_issue_returns_number_and_url(monkeypatch):
    monkeypatch.setattr(
        github_connector.subprocess,
        "run",
        lambda *a, **k: _completed(json.dumps({"number": 7, "html_url": "https://github.com/octocat/Hello-World/issues/7"})),
    )

    result = github_connector.create_issue("octocat/Hello-World", "Bug found", body="details")

    assert result == {"number": 7, "url": "https://github.com/octocat/Hello-World/issues/7"}


def test_comment_on_issue_returns_id_and_url(monkeypatch):
    monkeypatch.setattr(github_connector.subprocess, "run", lambda *a, **k: _completed(json.dumps({"id": 99, "html_url": "u"})))

    result = github_connector.comment_on_issue("octocat/Hello-World", 7, "thanks")

    assert result == {"id": 99, "url": "u"}


def test_list_pull_requests_shapes_response(monkeypatch):
    payload = [
        {
            "number": 5,
            "title": "Fix",
            "state": "open",
            "user": {"login": "octocat"},
            "head": {"ref": "fix-branch"},
            "base": {"ref": "main"},
            "created_at": "t",
            "html_url": "u",
        }
    ]
    monkeypatch.setattr(github_connector.subprocess, "run", lambda *a, **k: _completed(json.dumps(payload)))

    result = github_connector.list_pull_requests("octocat/Hello-World")

    assert result == [
        {"number": 5, "title": "Fix", "state": "open", "author": "octocat", "head": "fix-branch", "base": "main", "created_at": "t", "url": "u"}
    ]


def test_get_pull_request_includes_files_changed(monkeypatch):
    pr_payload = {
        "number": 5,
        "title": "Fix",
        "state": "open",
        "body": "desc",
        "user": {"login": "octocat"},
        "head": {"ref": "fix"},
        "base": {"ref": "main"},
        "mergeable": True,
        "additions": 3,
        "deletions": 1,
        "html_url": "u",
    }
    files_payload = [{"filename": "a.py", "status": "modified", "additions": 3, "deletions": 1}]
    responses = [json.dumps(pr_payload), json.dumps(files_payload)]

    monkeypatch.setattr(github_connector.subprocess, "run", lambda *a, **k: _completed(responses.pop(0)))

    result = github_connector.get_pull_request("octocat/Hello-World", 5)

    assert result["number"] == 5
    assert result["files_changed"] == [{"filename": "a.py", "status": "modified", "additions": 3, "deletions": 1}]


def test_create_pull_request_returns_number_and_url(monkeypatch):
    monkeypatch.setattr(github_connector.subprocess, "run", lambda *a, **k: _completed(json.dumps({"number": 9, "html_url": "u"})))

    result = github_connector.create_pull_request("octocat/Hello-World", "Add feature", "feature-branch", "main")

    assert result == {"number": 9, "url": "u"}


def test_comment_on_pull_request_uses_issues_endpoint(monkeypatch):
    captured = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return _completed(json.dumps({"id": 1, "html_url": "u"}))

    monkeypatch.setattr(github_connector.subprocess, "run", _fake_run)

    github_connector.comment_on_pull_request("octocat/Hello-World", 5, "lgtm")

    assert captured["cmd"][2] == "repos/octocat/Hello-World/issues/5/comments"
