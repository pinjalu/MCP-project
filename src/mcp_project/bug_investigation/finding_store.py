"""Phase 6: repository-backed store giving a UnifiedFinding (unified_models.py)
a stable id a caller can look up again in a LATER tool call - or after a
FULL SERVER RESTART, now that this is backed by SQLite (database.py) via
FindingRepository rather than a bare in-memory dict. The public interface
(save_batch/get, UnifiedFindingNotFoundError) is UNCHANGED from Phases 2-4
on purpose - server.py's run_static_analysis/investigate_finding/verify_finding
tool bodies, and every existing test in test_finding_store.py, call this
exactly as they always did and never need to know persistence changed
underneath.

Written to from: server.py's run_static_analysis tool (no investigation_id -
a synthetic one is generated, see save_batch) and, starting Phase 6,
project_investigation_orchestrator.py (passes its real INV-<id>, so those
findings are queryable later via list_investigations/get_investigation/
get_finding_history).

Keyed by (project_id, finding_id) for get(), exactly as before - see
finding_repository.py's own docstring for why the underlying findings TABLE
is additionally keyed by investigation_id (full history), and how get()
resolves back to the single most-recently-saved row to preserve this
store's existing "last write wins" contract byte-for-byte (see
test_rerunning_save_batch_overwrites_same_id_last_write_wins).

No more threading.Lock: the in-memory dict needed one because concurrent
dict mutation is unsafe in general; SQLite itself now provides that safety
(connection-per-operation, WAL mode, a busy timeout - see database.py) so
adding a redundant Python-level lock on top would only add contention
without adding correctness. This satisfies item 12's "connection-per-
operation or safe connection management" requirement directly.
"""

import uuid

from mcp_project.core.database import Database
from mcp_project.core.repositories.finding_repository import FindingRepository
from mcp_project.bug_investigation.unified_models import UnifiedFinding


class UnifiedFindingNotFoundError(Exception):
    """Raised when (project_id, finding_id) doesn't correspond to any stored finding."""


class UnifiedFindingStore:
    def __init__(self, database: Database | None = None, repository: FindingRepository | None = None) -> None:
        self._repo = repository if repository is not None else FindingRepository(database)

    def save_batch(self, project_id: str, findings: list[UnifiedFinding], investigation_id: str | None = None) -> None:
        """investigation_id is optional (added Phase 6): run_static_analysis
        has no investigation concept, so a synthetic id is generated when
        omitted, purely so the findings table's NOT NULL investigation_id
        column is always satisfiable without changing run_static_analysis's
        own call site. project_investigation_orchestrator.py passes its
        real INV-<id> explicitly instead."""
        investigation_id = investigation_id or f"standalone-{uuid.uuid4().hex[:12]}"
        self._repo.save_findings(project_id, investigation_id, findings)

    def get(self, project_id: str, finding_id: str) -> UnifiedFinding:
        raw = self._repo.get_finding(project_id, finding_id)
        if raw is None:
            raise UnifiedFindingNotFoundError(f"No finding '{finding_id}' stored for project '{project_id}'")
        return UnifiedFinding.model_validate_json(raw)
