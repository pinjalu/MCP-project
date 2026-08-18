import subprocess

import pytest

from mcp_project import git_clone
from mcp_project.git_clone import GitCloneError


@pytest.fixture(autouse=True)
def _cache_in_tmp_path(tmp_path, monkeypatch):
    # Never let a test's clone cache land in the real user home directory -
    # same discipline conftest.py's _run_tests_from_tmp_path documents for
    # MLflow's mlruns/ leak.
    monkeypatch.setattr(git_clone, "CLONE_CACHE_DIR", tmp_path / "clones")


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/octocat/Hello-World",
        "https://github.com/octocat/Hello-World.git",
        "https://gitlab.com/group/project/",
        "https://git.example.com/team/project.git",
    ],
)
def test_is_git_url_accepts_https_repo_urls(url):
    assert git_clone.is_git_url(url)


@pytest.mark.parametrize(
    "value",
    [
        "C:/Users/dev/my-project",
        "/home/dev/my-project",
        "relative/path",
        "git@github.com:octocat/Hello-World.git",  # ssh form - deliberately not supported
        "file:///etc/passwd",
        "ftp://example.com/repo",
    ],
)
def test_is_git_url_rejects_non_https_or_local_paths(value):
    assert not git_clone.is_git_url(value)


def test_repo_name_from_url_strips_dot_git_and_trailing_slash():
    assert git_clone.repo_name_from_url("https://github.com/octocat/Hello-World.git") == "Hello-World"
    assert git_clone.repo_name_from_url("https://github.com/octocat/Hello-World/") == "Hello-World"


def test_slug_for_is_stable_and_unique_per_url():
    slug_a = git_clone._slug_for("https://github.com/octocat/Hello-World")
    slug_b = git_clone._slug_for("https://github.com/octocat/Hello-World")
    slug_c = git_clone._slug_for("https://github.com/octocat/Other-Repo")

    assert slug_a == slug_b
    assert slug_a != slug_c


def test_ensure_local_clone_rejects_unsupported_url():
    with pytest.raises(GitCloneError, match="doesn't look like a supported"):
        git_clone.ensure_local_clone("not-a-url")


def test_ensure_local_clone_runs_git_clone_for_a_new_repo(monkeypatch):
    calls = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(git_clone.subprocess, "run", _fake_run)

    result = git_clone.ensure_local_clone("https://github.com/octocat/Hello-World")

    assert calls[0][:2] == ["git", "clone"]
    assert calls[0][2] == "https://github.com/octocat/Hello-World"
    assert result == git_clone.CLONE_CACHE_DIR / git_clone._slug_for("https://github.com/octocat/Hello-World")


def test_ensure_local_clone_raises_on_git_failure(monkeypatch):
    def _fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode=128, stdout="", stderr="fatal: repository not found")

    monkeypatch.setattr(git_clone.subprocess, "run", _fake_run)

    with pytest.raises(GitCloneError, match="repository not found"):
        git_clone.ensure_local_clone("https://github.com/octocat/does-not-exist")


def test_ensure_local_clone_pulls_instead_of_recloning_when_already_present(monkeypatch, tmp_path):
    url = "https://github.com/octocat/Hello-World"
    existing = git_clone.CLONE_CACHE_DIR / git_clone._slug_for(url)
    (existing / ".git").mkdir(parents=True)

    calls = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(git_clone.subprocess, "run", _fake_run)

    result = git_clone.ensure_local_clone(url)

    assert result == existing
    assert calls == [["git", "pull", "--ff-only"]]


def test_ensure_local_clone_timeout_raises_clear_error(monkeypatch):
    def _fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 1))

    monkeypatch.setattr(git_clone.subprocess, "run", _fake_run)

    with pytest.raises(GitCloneError, match="timed out"):
        git_clone.ensure_local_clone("https://github.com/octocat/Hello-World", timeout=1)
