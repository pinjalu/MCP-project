"""In-memory registry of projects known to this MCP server.

This module has no knowledge of MCP. It is the application-layer
component that MCP tool functions delegate to.

Guarded by a threading.Lock, same pattern as qa_task_store.py's
QATaskStore: register()/remove() mutate self._projects and get()/list()
read it, all from the MCP server's normal request-handling code, while a
background task thread (start_qa_task/start_bug_scan_task) can be calling
registry.get() concurrently with another request's register_project/
remove_project. Without a lock, register()'s duplicate-path check
(iterating self._projects.values()) racing a concurrent insert/removal on
another thread can raise "RuntimeError: dictionary changed size during
iteration" - a real, if narrow, window (see test_registry.py's concurrency
tests). The lock is taken around each method's own dict access only; the
potentially-slow git clone in register() runs OUTSIDE the lock so a slow
clone doesn't block unrelated get()/list() calls on other threads.
"""

import re
import threading
from pathlib import Path

from mcp_project.code_investigation.git_clone import GitCloneError, ensure_local_clone, is_git_url, repo_name_from_url
from mcp_project.core.models import Project

_SLUG_RE = re.compile(r"[^a-z0-9]+")


class ProjectRegistryError(Exception):
    """Raised for invalid registry operations (bad path, duplicate, not found)."""


def _slugify(name: str) -> str:
    slug = _SLUG_RE.sub("-", name.lower()).strip("-")
    return slug or "project"


class ProjectRegistry:
    """Owns the collection of registered projects: register/list/get/remove."""

    def __init__(self) -> None:
        self._projects: dict[str, Project] = {}
        self._lock = threading.Lock()

    def register(self, path: str, project_id: str | None = None) -> Project:
        if is_git_url(path):
            try:
                resolved = ensure_local_clone(path)
            except GitCloneError as e:
                raise ProjectRegistryError(str(e)) from e
            display_name = repo_name_from_url(path)
        else:
            resolved = Path(path).expanduser().resolve()
            display_name = resolved.name

        if not resolved.exists():
            raise ProjectRegistryError(f"Path does not exist: {resolved}")
        if not resolved.is_dir():
            raise ProjectRegistryError(f"Path is not a directory: {resolved}")

        with self._lock:
            for existing in self._projects.values():
                if existing.path == str(resolved):
                    raise ProjectRegistryError(
                        f"Project already registered at this path as '{existing.project_id}'"
                    )

            candidate_id = _slugify(project_id or display_name)
            unique_id = candidate_id
            suffix = 2
            while unique_id in self._projects:
                unique_id = f"{candidate_id}-{suffix}"
                suffix += 1

            project = Project(project_id=unique_id, name=display_name, path=str(resolved))
            self._projects[unique_id] = project
            return project

    def list(self) -> list[Project]:
        with self._lock:
            return list(self._projects.values())

    def get(self, project_id: str) -> Project:
        with self._lock:
            try:
                return self._projects[project_id]
            except KeyError:
                raise ProjectRegistryError(f"No project registered with id '{project_id}'") from None

    def remove(self, project_id: str) -> Project:
        with self._lock:
            try:
                return self._projects.pop(project_id)
            except KeyError:
                raise ProjectRegistryError(f"No project registered with id '{project_id}'") from None
