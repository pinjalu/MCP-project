"""Safe single-file reading, scoped to a registered project.

Separate from code_search.py on purpose: search reads many files looking
for a match, this reads exactly one named file in full (up to a size cap).
Different job, different safety rules (secret-file rejection here is a hard
error, not a silent skip - the caller explicitly asked for this one file).
"""

from pathlib import Path

from mcp_project.code_investigation.security import PathSecurityError, is_secret_file, resolve_within_project

MAX_READ_BYTES = 200_000  # ~200 KB


class FileAccessError(Exception):
    """Raised when a requested file can't be safely read."""


def read_project_file(root: Path, relative_path: str) -> dict:
    try:
        target = resolve_within_project(root, relative_path)
    except PathSecurityError as e:
        raise FileAccessError(str(e)) from e

    if is_secret_file(target.name):
        raise FileAccessError(f"Refusing to read a secret-looking file: {relative_path}")
    if not target.exists():
        raise FileAccessError(f"File not found: {relative_path}")
    if target.is_dir():
        raise FileAccessError(f"Path is a directory, not a file: {relative_path}")

    try:
        size = target.stat().st_size
        with open(target, "rb") as f:
            raw = f.read(MAX_READ_BYTES)
    except OSError as e:
        raise FileAccessError(f"Could not read file: {relative_path} ({e})") from e

    if b"\x00" in raw:
        raise FileAccessError(f"Refusing to read binary file: {relative_path}")

    content = raw.decode("utf-8", errors="replace")

    return {
        "path": target.relative_to(root.resolve()).as_posix(),
        "content": content,
        "size_bytes": size,
        "truncated": size > MAX_READ_BYTES,
    }
