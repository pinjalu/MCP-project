"""Tests use real, throwaway git repos created under pytest's tmp_path -
never the developer's actual repositories."""

import subprocess

import pytest

from mcp_project.git_inspector import (
    GitInspectorError,
    NotAGitRepositoryError,
    get_changed_files,
    get_current_commit,
    get_git_commit,
    get_git_diff,
    get_git_log,
    get_git_status,
)


def _run(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _init_repo(path):
    _run(["init", "-q", "-b", "main"], path)
    _run(["config", "user.email", "test@example.com"], path)
    _run(["config", "user.name", "Test User"], path)


def _commit_all(path, message):
    _run(["add", "-A"], path)
    _run(["commit", "-q", "-m", message], path)


def _head_hash(path):
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=True)
    return result.stdout.strip()


# --- get_git_status ---


def test_get_git_status_reports_clean_repo(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "app.py").write_text("print('hi')\n")
    _commit_all(tmp_path, "initial commit")

    status = get_git_status(tmp_path)

    assert status["branch"] == "main"
    assert status["modified"] == []
    assert status["untracked"] == []
    assert status["staged"] == []


def test_get_git_status_reports_modified_and_untracked(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "app.py").write_text("print('hi')\n")
    _commit_all(tmp_path, "initial commit")

    (tmp_path / "app.py").write_text("print('changed')\n")
    (tmp_path / "new_file.py").write_text("print('new')\n")

    status = get_git_status(tmp_path)

    assert "app.py" in status["modified"]
    assert "new_file.py" in status["untracked"]


def test_get_git_status_raises_for_non_git_project(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')\n")

    with pytest.raises(NotAGitRepositoryError):
        get_git_status(tmp_path)


# --- get_git_log ---


def test_get_git_log_returns_commits_newest_first(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.txt").write_text("1")
    _commit_all(tmp_path, "first commit")
    (tmp_path / "a.txt").write_text("2")
    _commit_all(tmp_path, "second commit")

    log = get_git_log(tmp_path, limit=10)

    assert [c["message"] for c in log["commits"]] == ["second commit", "first commit"]


def test_get_git_log_respects_limit(tmp_path):
    _init_repo(tmp_path)
    for i in range(5):
        (tmp_path / "a.txt").write_text(str(i))
        _commit_all(tmp_path, f"commit {i}")

    log = get_git_log(tmp_path, limit=2)

    assert len(log["commits"]) == 2
    assert log["commits"][0]["message"] == "commit 4"


def test_get_git_log_empty_repo_returns_no_commits(tmp_path):
    _init_repo(tmp_path)

    assert get_git_log(tmp_path, limit=10) == {"commits": []}


# --- get_git_commit ---


def test_get_git_commit_returns_metadata_for_valid_hash(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "app.py").write_text("line1\nline2\n")
    _commit_all(tmp_path, "add app.py")
    commit_hash = _head_hash(tmp_path)

    commit = get_git_commit(tmp_path, commit_hash)

    assert commit["message"] == "add app.py"
    assert "app.py" in commit["files_changed"]
    assert commit["insertions"] >= 2


def test_get_git_commit_raises_for_invalid_hash(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.txt").write_text("1")
    _commit_all(tmp_path, "initial")

    with pytest.raises(GitInspectorError):
        get_git_commit(tmp_path, "deadbeefdeadbeef")


def test_get_git_commit_rejects_unsafe_ref(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.txt").write_text("1")
    _commit_all(tmp_path, "initial")

    with pytest.raises(GitInspectorError):
        get_git_commit(tmp_path, "--upload-pack=evil")


# --- get_git_diff ---


def test_get_git_diff_returns_diff_text(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "app.py").write_text("print('hello')\n")
    _commit_all(tmp_path, "add app.py")
    commit_hash = _head_hash(tmp_path)

    diff = get_git_diff(tmp_path, commit_hash)

    assert "print('hello')" in diff["diff"]
    assert diff["truncated"] is False


def test_get_git_diff_truncates_large_diff(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "big.py").write_text("\n".join(f"line {i}" for i in range(5000)))
    _commit_all(tmp_path, "add huge file")
    commit_hash = _head_hash(tmp_path)

    diff = get_git_diff(tmp_path, commit_hash)

    assert diff["truncated"] is True
    assert len(diff["diff"]) <= 20_000


# --- get_changed_files ---


def test_get_changed_files_between_two_commits(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.py").write_text("v1")
    _commit_all(tmp_path, "commit 1")
    first = _head_hash(tmp_path)

    (tmp_path / "a.py").write_text("v2")
    (tmp_path / "b.py").write_text("new")
    _commit_all(tmp_path, "commit 2")
    second = _head_hash(tmp_path)

    result = get_changed_files(tmp_path, first, second)

    files_by_path = {f["path"]: f["status"] for f in result["files"]}
    assert files_by_path["a.py"] == "modified"
    assert files_by_path["b.py"] == "added"


# --- get_current_commit ---


def test_get_current_commit_returns_head_hash(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.txt").write_text("1")
    _commit_all(tmp_path, "initial")

    assert get_current_commit(tmp_path) == _head_hash(tmp_path)


def test_get_current_commit_returns_none_for_non_git_project(tmp_path):
    assert get_current_commit(tmp_path) is None


def test_get_current_commit_returns_none_for_empty_repo(tmp_path):
    _init_repo(tmp_path)
    assert get_current_commit(tmp_path) is None


def test_get_changed_files_rejects_unsafe_ref(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.py").write_text("v1")
    _commit_all(tmp_path, "commit 1")
    good = _head_hash(tmp_path)

    with pytest.raises(GitInspectorError):
        get_changed_files(tmp_path, good, "--upload-pack=evil")
