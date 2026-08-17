"""Shared filesystem-safety helpers for the investigation layer.

Every investigation tool that touches individual files (search, read) goes
through resolve_within_project() before opening anything. This is the one
place path-traversal protection lives, so every caller gets it for free
instead of re-implementing it.
"""

from pathlib import Path

# Filenames/suffixes that look like secrets. We refuse to search their
# contents or read them, even though they live inside a registered project.
SECRET_FILE_NAMES = {
    "credentials.json",
    "secrets.yaml",
    "secrets.yml",
    ".npmrc",
    ".pypirc",
    ".netrc",
}
SECRET_FILE_SUFFIXES = (".pem", ".key", ".pfx", ".p12")


class PathSecurityError(Exception):
    """Raised when a path would escape the registered project."""


def is_secret_file(filename: str) -> bool:
    if filename in SECRET_FILE_NAMES or filename.startswith(".env"):
        return True
    return filename.endswith(SECRET_FILE_SUFFIXES)


def resolve_within_project(root: Path, relative_path: str) -> Path:
    """Resolve relative_path against root, guaranteeing the result stays inside root.

    Rejects absolute paths outright, then resolves ".." segments and checks
    the final, real location is still a descendant of root. This blocks both
    "../../.env" style traversal and absolute paths like "/etc/passwd" or
    "C:\\Windows\\System32\\...".
    """
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise PathSecurityError(f"Absolute paths are not allowed: {relative_path}")

    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()

    try:
        resolved.relative_to(resolved_root)
    except ValueError:
        raise PathSecurityError(f"Path escapes the registered project: {relative_path}") from None

    return resolved
