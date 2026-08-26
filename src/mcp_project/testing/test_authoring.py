"""Writes new test files into a registered project.

This is the one write capability this project's investigation/testing
tools have, and it's deliberately scoped down to test files only (see
_looks_like_test_file, reusing the exact same naming convention
test_discovery.py already uses to FIND tests - one canonical definition,
not two that could drift apart) so it can never be used to modify real
source code, unlike a general-purpose file-write tool would.

Pairs with run_test_file (test_service.py) for the actual workflow this
was built for: a file has no test coverage yet, so read its source
(file_reader.py), write a new test file here, then run it for real and
report what actually happened - this module only ever handles the write
step, never claims a test passed on its own.
"""

from pathlib import Path

from mcp_project.code_investigation.security import PathSecurityError, is_secret_file, resolve_within_project
from mcp_project.testing.test_discovery import JS_TEST_FILE_RE, PY_TEST_FILE_RE

MAX_WRITE_BYTES = 200_000  # matches file_reader.py's MAX_READ_BYTES

# Where AI-generated tests (test_generation.py) always land - physically
# separate from human-authored tests, so a generated test can never collide
# with (or be mistaken for) one a developer wrote (Part 22/23/27).
GENERATED_SUBDIR = "generated"


class TestFileWriteError(Exception):
    """Raised when a test file can't be safely written."""

    __test__ = False


def _looks_like_test_file(filename: str) -> bool:
    return bool(PY_TEST_FILE_RE.match(filename) or JS_TEST_FILE_RE.match(filename))


def write_test_file(root: Path, relative_path: str, content: str) -> dict:
    try:
        target = resolve_within_project(root, relative_path)
    except PathSecurityError as e:
        raise TestFileWriteError(str(e)) from e

    if not _looks_like_test_file(target.name):
        raise TestFileWriteError(
            f"'{relative_path}' doesn't look like a test file name (expected e.g. 'test_*.py', "
            "'*_test.py', or '*.test.js'/'*.spec.js') - refusing to write it. This tool only "
            "creates or updates test files, never other source code."
        )
    if is_secret_file(target.name):
        raise TestFileWriteError(f"Refusing to write a secret-looking file: {relative_path}")
    if target.is_dir():
        raise TestFileWriteError(f"Path is a directory, not a file: {relative_path}")

    encoded = content.encode("utf-8")
    if len(encoded) > MAX_WRITE_BYTES:
        raise TestFileWriteError(f"Content too large to write ({len(encoded)} bytes, max {MAX_WRITE_BYTES})")

    created = not target.exists()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as e:
        raise TestFileWriteError(f"Could not write file: {relative_path} ({e})") from e

    return {
        "path": target.relative_to(root.resolve()).as_posix(),
        "created": created,
        "size_bytes": len(encoded),
    }
