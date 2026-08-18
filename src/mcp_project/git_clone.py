"""Turns a remote git repository URL (GitHub, GitLab, Bitbucket, or any
https git host) into a local checkout, so it can be registered and used
exactly like a project already on disk.

This is the one seam that makes "register a GitHub link" work: every
existing tool (search_code, run_test, git_inspector, ...) only ever cares
about a resolved local Path, obtained from ProjectRegistry. Point that at
a real local clone instead of a URL, and nothing downstream needs to
change.

Clones a FULL history (no --depth), not a shallow one - this project's
git tools (get_git_log, get_git_diff, get_changed_files, bug/timeline
investigation) all walk commit history, which a shallow clone would
silently truncate.

Cached under CLONE_CACHE_DIR, one folder per repo URL, keyed by a slug
derived from the URL - never from user-controlled path segments, which
rules out path traversal via a crafted URL. Re-registering the same URL
later reuses the existing clone and just `git pull`s it rather than
re-cloning from scratch - the same "do it once, reuse after" tradeoff
project_env.py makes for per-project virtualenvs.
"""

import hashlib
import re
import subprocess
from pathlib import Path

CLONE_CACHE_DIR = Path.home() / ".mcp_project" / "clones"
CLONE_TIMEOUT_SECONDS = 300

# https only - rules out file:// (arbitrary local path disclosure via
# "clone") and ext::/other transport helpers, while still covering every
# normal hosted-or-self-hosted git-over-https URL, with or without a
# trailing .git.
_GIT_URL_RE = re.compile(r"^https://[\w.\-]+(?:/[\w.\-]+)+?(?:\.git)?/?$")


class GitCloneError(Exception):
    """Raised when a remote repository can't be cloned or updated."""


def is_git_url(path_or_url: str) -> bool:
    return bool(_GIT_URL_RE.match(path_or_url.strip()))


def repo_name_from_url(url: str) -> str:
    normalized = url.strip().rstrip("/")
    if normalized.endswith(".git"):
        normalized = normalized[: -len(".git")]
    return normalized.rsplit("/", 1)[-1] or "repository"


def _slug_for(url: str) -> str:
    normalized = url.strip().rstrip("/")
    if normalized.endswith(".git"):
        normalized = normalized[: -len(".git")]
    readable = re.sub(r"[^a-zA-Z0-9]+", "-", normalized.split("://", 1)[-1]).strip("-").lower()
    digest = hashlib.sha256(normalized.encode()).hexdigest()[:8]
    return f"{readable}-{digest}"


def ensure_local_clone(url: str, timeout: int = CLONE_TIMEOUT_SECONDS) -> Path:
    """Returns a local directory containing a checkout of `url`: clones it
    on first use, and does a fast-forward-only pull on every later call so
    the checkout stays current. Raises GitCloneError if the URL isn't a
    supported https git URL, or if git itself fails."""
    if not is_git_url(url):
        raise GitCloneError(f"'{url}' doesn't look like a supported git repository URL (expected an https:// git link).")

    CLONE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = CLONE_CACHE_DIR / _slug_for(url)

    if (target / ".git").is_dir():
        _run_git(target, ["pull", "--ff-only"], timeout=timeout)
        return target

    try:
        result = subprocess.run(
            ["git", "clone", url, str(target)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as e:
        raise GitCloneError("git is not installed or not on PATH") from e
    except subprocess.TimeoutExpired as e:
        raise GitCloneError(f"Cloning {url} timed out after {timeout}s") from e
    if result.returncode != 0:
        raise GitCloneError(f"git clone failed: {result.stderr.strip()}")

    return target


def _run_git(root: Path, args: list[str], timeout: int) -> None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
        )
    except FileNotFoundError as e:
        raise GitCloneError("git is not installed or not on PATH") from e
    except subprocess.TimeoutExpired as e:
        raise GitCloneError(f"git {' '.join(args)} timed out after {timeout}s") from e
    if result.returncode != 0:
        raise GitCloneError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
