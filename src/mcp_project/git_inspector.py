"""Safe, read-only Git history/status inspection for a registered project.

Security rules this module follows throughout:
  - git is always invoked as an argument LIST (["git", "log", ...]), never
    as a shell string, and never with shell=True. This makes shell injection
    structurally impossible - there is no shell parsing user input at all.
  - Every git subprocess call is scoped with cwd=<the registered project's
    resolved path>, exactly the same isolation guarantee every other
    investigation module follows: the caller passes in one validated path,
    obtained from ProjectRegistry, and nothing else is ever touched.
  - Any ref/commit hash coming from the caller is validated with
    _validate_ref() before being passed to git, rejecting anything starting
    with "-" (which git could otherwise misinterpret as a flag).
  - Every call has a timeout, so a hung git process can't hang the server.
"""

import re
import subprocess
from pathlib import Path

_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9._/\-~^]+$")
_GIT_TIMEOUT_SECONDS = 15
_LOG_FIELD_SEP = "\x1f"  # ASCII unit separator - won't collide with real commit text
_LOG_RECORD_SEP = "\x1e"  # ASCII record separator
_LOG_FORMAT = f"%H{_LOG_FIELD_SEP}%an{_LOG_FIELD_SEP}%ad{_LOG_FIELD_SEP}%s{_LOG_RECORD_SEP}"

MAX_LOG_LIMIT = 100
MAX_DIFF_CHARS = 20_000

_STATUS_LABELS = {"A": "added", "M": "modified", "D": "deleted", "R": "renamed", "C": "copied"}


class GitInspectorError(Exception):
    """Raised when a git operation can't be completed."""


class NotAGitRepositoryError(GitInspectorError):
    """Raised when the registered project is not (or is not yet) a git repository."""


def get_current_commit(root: Path) -> str | None:
    """Best-effort: the current HEAD commit hash, or None if this isn't a
    git repo, or it is but has no commits yet. Deliberately never raises -
    callers use this to *optionally* stamp other records (like a TestRun)
    with commit context, so "no git available" should degrade gracefully,
    not blow up an unrelated operation."""
    result = _run_git(root, ["rev-parse", "HEAD"])
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def get_git_status(root: Path) -> dict:
    _ensure_git_repo(root)

    branch = _run_git(root, ["branch", "--show-current"]).stdout.strip() or None

    result = _run_git(root, ["status", "--porcelain=v1", "--untracked-files=all"])
    if result.returncode != 0:
        raise GitInspectorError(f"git status failed: {result.stderr.strip()}")

    modified, untracked, staged, deleted = [], [], [], []
    for line in result.stdout.splitlines():
        if not line:
            continue
        index_state, worktree_state, path = line[0], line[1], line[3:]
        if " -> " in path:  # renames show as "old -> new"
            path = path.split(" -> ", 1)[1]

        if index_state == "?" and worktree_state == "?":
            untracked.append(path)
            continue
        if worktree_state == "M":
            modified.append(path)
        if worktree_state == "D" or index_state == "D":
            deleted.append(path)
        if index_state not in (" ", "?"):
            staged.append(path)

    return {
        "branch": branch,
        "modified": sorted(set(modified)),
        "untracked": sorted(set(untracked)),
        "staged": sorted(set(staged)),
        "deleted": sorted(set(deleted)),
    }


def get_git_log(root: Path, limit: int = 10) -> dict:
    _ensure_git_repo(root)
    limit = max(1, min(limit, MAX_LOG_LIMIT))

    result = _run_git(root, ["log", f"-n{limit}", f"--pretty=format:{_LOG_FORMAT}", "--date=iso-strict"])
    if result.returncode != 0:
        if "does not have any commits yet" in result.stderr:
            return {"commits": []}
        raise GitInspectorError(f"git log failed: {result.stderr.strip()}")

    commits = []
    for record in result.stdout.split(_LOG_RECORD_SEP):
        record = record.strip()
        if not record:
            continue
        parts = record.split(_LOG_FIELD_SEP)
        if len(parts) != 4:
            continue
        commit_hash, author, date, message = parts
        commits.append({"hash": commit_hash, "author": author, "date": date, "message": message})

    return {"commits": commits}


def get_git_commit(root: Path, commit_hash: str) -> dict:
    _ensure_git_repo(root)
    _validate_ref(commit_hash)

    meta_result = _run_git(root, ["show", "--quiet", f"--pretty=format:{_LOG_FORMAT}", commit_hash, "--"])
    if meta_result.returncode != 0:
        raise GitInspectorError(f"Unknown commit: {commit_hash}")

    parts = meta_result.stdout.strip().rstrip(_LOG_RECORD_SEP).split(_LOG_FIELD_SEP)
    if len(parts) != 4:
        raise GitInspectorError(f"Could not parse commit: {commit_hash}")
    full_hash, author, date, message = parts

    stat_result = _run_git(root, ["show", "--numstat", "--pretty=format:", commit_hash, "--"])
    files_changed: list[str] = []
    insertions = deletions = 0
    for line in stat_result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        cols = line.split("\t")
        if len(cols) != 3:
            continue
        added, removed, path = cols
        insertions += int(added) if added.isdigit() else 0
        deletions += int(removed) if removed.isdigit() else 0
        files_changed.append(path)

    return {
        "hash": full_hash,
        "author": author,
        "date": date,
        "message": message,
        "files_changed": files_changed,
        "insertions": insertions,
        "deletions": deletions,
    }


def get_git_diff(root: Path, commit_hash: str) -> dict:
    _ensure_git_repo(root)
    _validate_ref(commit_hash)

    result = _run_git(root, ["show", commit_hash, "--"])
    if result.returncode != 0:
        raise GitInspectorError(f"Unknown commit: {commit_hash}")

    diff_text = result.stdout
    truncated = len(diff_text) > MAX_DIFF_CHARS
    if truncated:
        diff_text = diff_text[:MAX_DIFF_CHARS]

    return {"hash": commit_hash, "diff": diff_text, "truncated": truncated}


def get_changed_files(root: Path, from_commit: str, to_commit: str) -> dict:
    _ensure_git_repo(root)
    _validate_ref(from_commit)
    _validate_ref(to_commit)

    result = _run_git(root, ["diff", "--name-status", f"{from_commit}..{to_commit}", "--"])
    if result.returncode != 0:
        raise GitInspectorError(f"Could not diff {from_commit}..{to_commit}: {result.stderr.strip()}")

    files = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        cols = line.split("\t")
        status_code, path = cols[0], cols[-1]
        files.append({"path": path, "status": _STATUS_LABELS.get(status_code[0], status_code)})

    return {"files": files}


def _validate_ref(ref: str) -> None:
    """Reject refs that could be misread as a git flag or that use unexpected characters."""
    if not ref or ref.startswith("-") or not _SAFE_REF_RE.match(ref):
        raise GitInspectorError(f"Invalid git reference: {ref!r}")


def _ensure_git_repo(root: Path) -> None:
    result = _run_git(root, ["rev-parse", "--is-inside-work-tree"])
    if result.returncode != 0 or result.stdout.strip() != "true":
        raise NotAGitRepositoryError(f"{root} is not a git repository")


def _run_git(root: Path, args: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as e:
        raise GitInspectorError("git is not installed or not on PATH") from e
    except subprocess.TimeoutExpired as e:
        raise GitInspectorError("git command timed out") from e
