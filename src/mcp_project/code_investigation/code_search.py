"""Read-only text search inside a single registered project.

Like ProjectScanner, this only ever touches the exact root directory it is
given - it has no concept of project_id or the registry. It walks the tree
(pruning the same ignored directories the scanner uses), skips binary and
secret-looking files, and returns line-level matches.
"""

import os
from pathlib import Path

from mcp_project.code_investigation.scanner import IGNORED_DIR_NAMES
from mcp_project.code_investigation.security import is_secret_file

MAX_FILE_SIZE_FOR_SEARCH = 2_000_000  # 2 MB - larger files are skipped (likely binary/data)
DEFAULT_MAX_RESULTS = 100
MAX_RESULTS_CAP = 500


class CodeSearchError(Exception):
    """Raised when a code search request can't be carried out."""


def search_code(root: Path, query: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict]:
    if not query:
        raise CodeSearchError("query must not be empty")
    if not root.exists() or not root.is_dir():
        raise CodeSearchError(f"Cannot search missing directory: {root}")

    max_results = max(1, min(max_results, MAX_RESULTS_CAP))
    resolved_root = root.resolve()
    matches: list[dict] = []

    for dirpath, dirnames, filenames in os.walk(resolved_root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIR_NAMES)

        for filename in sorted(filenames):
            if is_secret_file(filename):
                continue

            file_path = Path(dirpath) / filename
            try:
                if file_path.stat().st_size > MAX_FILE_SIZE_FOR_SEARCH:
                    continue
            except OSError:
                continue

            text = _read_text_if_not_binary(file_path)
            if text is None:
                continue

            for line_no, line in enumerate(text.splitlines(), start=1):
                if query in line:
                    matches.append(
                        {
                            "file": file_path.relative_to(resolved_root).as_posix(),
                            "line": line_no,
                            "text": line.strip(),
                        }
                    )
                    if len(matches) >= max_results:
                        return matches

    return matches


def _read_text_if_not_binary(path: Path) -> str | None:
    try:
        with open(path, "rb") as f:
            chunk = f.read(1024)
    except OSError:
        return None
    if b"\x00" in chunk:
        return None
    try:
        return path.read_text(encoding="utf-8", errors="strict")
    except (UnicodeDecodeError, OSError):
        return None
