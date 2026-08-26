"""Isolated-workspace primitives, extracted from reproduction_engine.py
(Phase 3) so fix_verification_engine.py (Phase 5) can reuse the EXACT
same mechanism rather than a second copy of it - per Phase 5's own
explicit instruction ("reuse the Phase 3 workspace isolation mechanism;
do not duplicate workspace-copy logic if it can be extracted safely").

Pure relocation, not a rewrite: every function here is byte-for-byte the
same logic reproduction_engine.py already had and already had tests for
(see test_reproduction_engine.py) - only the module it lives in changed.
reproduction_engine.py now imports this module instead of defining these
itself.

create_workspace()/cleanup_workspace() together guarantee: the ONLY
directory ever written to is a throwaway temp copy, never the registered
project itself. hash_file() is the tripwire callers use to CONFIRM that
guarantee held (compare a target file's hash before/after) - see both
reproduction_engine.py's and fix_verification_engine.py's own source-
integrity checks.
"""

import hashlib
import os
import shutil
import stat
import tempfile
from pathlib import Path

from mcp_project.code_investigation import security

# .venv/node_modules are DELIBERATELY NOT excluded here - copying them
# lets the workspace reuse the project's ALREADY-installed dependencies
# instead of test_executor.py's own project_env.py bootstrap re-installing
# from scratch into every single throwaway workspace. Everything else
# that's pure noise for a test run is excluded to keep the copy fast.
WORKSPACE_COPY_EXCLUDE = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".idea", ".vscode"}


def create_workspace(root: Path, prefix: str = "mcp-verify-") -> tuple[Path, Path]:
    workspace_root = Path(tempfile.mkdtemp(prefix=prefix))
    project_copy = workspace_root / "project"
    shutil.copytree(root, project_copy, ignore=shutil.ignore_patterns(*WORKSPACE_COPY_EXCLUDE))
    return workspace_root, project_copy


def _clear_readonly_and_retry(func, path, exc_info) -> None:
    """shutil.rmtree's onerror hook. Root cause confirmed directly (not
    hypothetical, see reproduction_engine.py's original Phase 3 report):
    shutil.copytree's default copystat() propagates the SOURCE directory's
    Windows read-only attribute onto the copied workspace directory - and
    a directory with that attribute set fails os.rmdir() with "Access is
    denied" on Windows, even though the attribute never blocked reading/
    writing its contents. Clearing FILE_ATTRIBUTE_READONLY on the specific
    failing path and retrying the exact operation that failed (rmdir/
    unlink) resolves this without weakening any real permission check - a
    genuinely permission-denied path still fails after the retry,
    surfacing as "cleanup_failed"."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def cleanup_workspace(workspace_root: Path | None) -> str:
    if workspace_root is None:
        return "not_attempted"
    shutil.rmtree(workspace_root, onerror=_clear_readonly_and_retry)
    return "cleanup_failed" if workspace_root.exists() else "cleaned_up"


def hash_file(root: Path, relative_path: str) -> str | None:
    try:
        target = security.resolve_within_project(root, relative_path)
    except security.PathSecurityError:
        return None
    if not target.is_file():
        return None
    return hashlib.sha256(target.read_bytes()).hexdigest()
