"""GitHub read/write integration - repos, files/commits, issues, and pull
requests.

Unlike Slack/Teams, this doesn't run its own OAuth flow: it shells out to
the GitHub CLI (`gh`), which the user authenticates once themselves
(`gh auth login`) outside this process. Every call here is `gh api
<endpoint>`, the same thin wrapper around GitHub's REST API that `gh`
itself uses - real GitHub JSON responses and real GitHub error messages,
not guessed-at parsing of `gh`'s human-formatted CLI output.

Same subprocess safety discipline as git_inspector.py: gh is always
invoked as an argument list, never a shell string, always with a timeout.
Responses are curated to the fields tools actually need, not returned as
raw GitHub payloads - consistent with how every other integration in this
project (git_inspector, mlflow_provider, ...) shapes external data before
handing it back.
"""

import base64
import json
import shutil
import subprocess

TIMEOUT_SECONDS = 30
MAX_LIST_RESULTS = 100


class GitHubConnectorError(Exception):
    """Raised when a GitHub operation can't be completed - gh not
    installed/authenticated, or the GitHub API itself returned an error."""


def _ensure_gh_available() -> str:
    gh_path = shutil.which("gh")
    if gh_path is None:
        raise GitHubConnectorError(
            "The GitHub CLI ('gh') is not installed or not on PATH. Install it from "
            "https://cli.github.com and run 'gh auth login' once before using GitHub tools."
        )
    return gh_path


def _parse_owner_repo(owner_repo: str) -> str:
    normalized = owner_repo.strip()
    if normalized.startswith("https://github.com/"):
        normalized = normalized[len("https://github.com/") :]
    normalized = normalized.rstrip("/")
    if normalized.endswith(".git"):
        normalized = normalized[: -len(".git")]
    return normalized


def _gh_api(method: str, endpoint: str, fields: dict | None = None) -> dict | list:
    gh_path = _ensure_gh_available()
    args = [gh_path, "api", endpoint, "-X", method]
    for key, value in (fields or {}).items():
        if value is None:
            continue
        args += ["-f", f"{key}={value}"]

    try:
        result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT_SECONDS)
    except FileNotFoundError as e:
        raise GitHubConnectorError("The GitHub CLI ('gh') is not installed or not on PATH.") from e
    except subprocess.TimeoutExpired as e:
        raise GitHubConnectorError(f"GitHub API call to '{endpoint}' timed out.") from e

    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip() or "unknown error"
        if "gh auth login" in message.lower() or "authentication" in message.lower():
            raise GitHubConnectorError("Not authenticated with the GitHub CLI. Run 'gh auth login' once, then retry.")
        raise GitHubConnectorError(f"GitHub API call to '{endpoint}' failed: {message}")

    if not result.stdout.strip():
        return {}
    return json.loads(result.stdout)


def _clamp(max_results: int) -> int:
    return max(1, min(max_results, MAX_LIST_RESULTS))


# --- Repo metadata ---


def get_repo(owner_repo: str) -> dict:
    data = _gh_api("GET", f"repos/{_parse_owner_repo(owner_repo)}")
    return {
        "full_name": data["full_name"],
        "description": data.get("description"),
        "default_branch": data.get("default_branch"),
        "private": data.get("private", False),
        "stars": data.get("stargazers_count", 0),
        "open_issues": data.get("open_issues_count", 0),
        "url": data.get("html_url"),
        "updated_at": data.get("updated_at"),
    }


def list_repos(owner: str, max_results: int = 30) -> list:
    max_results = _clamp(max_results)
    data = _gh_api("GET", f"users/{owner}/repos", fields={"per_page": max_results, "sort": "updated"})
    repos = data if isinstance(data, list) else []
    return [
        {"full_name": r["full_name"], "description": r.get("description"), "private": r.get("private", False), "url": r.get("html_url")}
        for r in repos[:max_results]
    ]


# --- Files & commits ---


def read_file(owner_repo: str, path: str, ref: str | None = None) -> dict:
    endpoint = f"repos/{_parse_owner_repo(owner_repo)}/contents/{path}"
    data = _gh_api("GET", endpoint, fields={"ref": ref} if ref else None)
    if isinstance(data, list):
        raise GitHubConnectorError(f"'{path}' is a directory, not a file.")
    content = base64.b64decode(data["content"]).decode("utf-8", errors="replace") if data.get("encoding") == "base64" else data.get(
        "content", ""
    )
    return {"path": data["path"], "sha": data["sha"], "size": data["size"], "content": content}


def write_file(owner_repo: str, path: str, content: str, commit_message: str, branch: str | None = None) -> dict:
    existing_sha = None
    try:
        existing_sha = read_file(owner_repo, path, ref=branch)["sha"]
    except GitHubConnectorError:
        pass  # file doesn't exist yet at this path/ref - creating, not updating

    fields = {"message": commit_message, "content": base64.b64encode(content.encode("utf-8")).decode("ascii")}
    if branch:
        fields["branch"] = branch
    if existing_sha:
        fields["sha"] = existing_sha

    result = _gh_api("PUT", f"repos/{_parse_owner_repo(owner_repo)}/contents/{path}", fields=fields)
    return {
        "path": path,
        "created": existing_sha is None,
        "commit_sha": result.get("commit", {}).get("sha"),
        "content_sha": result.get("content", {}).get("sha"),
    }


# --- Issues ---


def list_issues(owner_repo: str, state: str = "open", max_results: int = 30) -> list:
    max_results = _clamp(max_results)
    data = _gh_api("GET", f"repos/{_parse_owner_repo(owner_repo)}/issues", fields={"state": state, "per_page": max_results})
    issues = data if isinstance(data, list) else []
    # the issues endpoint also returns pull requests (GitHub models a PR as an issue underneath) - excluded here,
    # list_pull_requests is the tool for those
    return [
        {
            "number": i["number"],
            "title": i["title"],
            "state": i["state"],
            "author": i.get("user", {}).get("login"),
            "comments": i.get("comments", 0),
            "created_at": i.get("created_at"),
            "url": i.get("html_url"),
        }
        for i in issues
        if "pull_request" not in i
    ][:max_results]


def create_issue(owner_repo: str, title: str, body: str = "") -> dict:
    data = _gh_api("POST", f"repos/{_parse_owner_repo(owner_repo)}/issues", fields={"title": title, "body": body})
    return {"number": data["number"], "url": data.get("html_url")}


def comment_on_issue(owner_repo: str, issue_number: int, body: str) -> dict:
    data = _gh_api("POST", f"repos/{_parse_owner_repo(owner_repo)}/issues/{issue_number}/comments", fields={"body": body})
    return {"id": data["id"], "url": data.get("html_url")}


# --- Pull requests ---


def list_pull_requests(owner_repo: str, state: str = "open", max_results: int = 30) -> list:
    max_results = _clamp(max_results)
    data = _gh_api("GET", f"repos/{_parse_owner_repo(owner_repo)}/pulls", fields={"state": state, "per_page": max_results})
    prs = data if isinstance(data, list) else []
    return [
        {
            "number": pr["number"],
            "title": pr["title"],
            "state": pr["state"],
            "author": pr.get("user", {}).get("login"),
            "head": pr.get("head", {}).get("ref"),
            "base": pr.get("base", {}).get("ref"),
            "created_at": pr.get("created_at"),
            "url": pr.get("html_url"),
        }
        for pr in prs[:max_results]
    ]


def get_pull_request(owner_repo: str, pr_number: int) -> dict:
    repo = _parse_owner_repo(owner_repo)
    pr = _gh_api("GET", f"repos/{repo}/pulls/{pr_number}")
    files = _gh_api("GET", f"repos/{repo}/pulls/{pr_number}/files")
    return {
        "number": pr["number"],
        "title": pr["title"],
        "state": pr["state"],
        "body": pr.get("body"),
        "author": pr.get("user", {}).get("login"),
        "head": pr.get("head", {}).get("ref"),
        "base": pr.get("base", {}).get("ref"),
        "mergeable": pr.get("mergeable"),
        "additions": pr.get("additions"),
        "deletions": pr.get("deletions"),
        "url": pr.get("html_url"),
        "files_changed": [{"filename": f["filename"], "status": f["status"], "additions": f["additions"], "deletions": f["deletions"]} for f in (files if isinstance(files, list) else [])],
    }


def create_pull_request(owner_repo: str, title: str, head: str, base: str, body: str = "") -> dict:
    data = _gh_api(
        "POST", f"repos/{_parse_owner_repo(owner_repo)}/pulls", fields={"title": title, "head": head, "base": base, "body": body}
    )
    return {"number": data["number"], "url": data.get("html_url")}


def comment_on_pull_request(owner_repo: str, pr_number: int, body: str) -> dict:
    # PR (non-review) comments use the issues endpoint - GitHub models a PR as an issue underneath
    data = _gh_api("POST", f"repos/{_parse_owner_repo(owner_repo)}/issues/{pr_number}/comments", fields={"body": body})
    return {"id": data["id"], "url": data.get("html_url")}
