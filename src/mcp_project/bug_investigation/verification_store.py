"""Phase 6: repository-backed store giving a (ReproductionResult,
Verification) pair from verify_finding() a stable id verify_fix() can look
up in a LATER tool call - or after a full server restart, now backed by
SQLite via FindingRepository instead of a bare in-memory dict. Public
interface (save/get, VerificationNotFoundError) is UNCHANGED from Phase 5 -
see finding_store.py's own docstring for the identical reasoning (including
why no threading.Lock is needed anymore).

Written to from server.py's verify_finding tool, right after
BugReproductionEngine.verify() returns.
"""

import json

from mcp_project.core.database import Database
from mcp_project.bug_investigation.reproduction_models import ReproductionResult
from mcp_project.core.repositories.finding_repository import FindingRepository
from mcp_project.bug_investigation.unified_models import Verification


class VerificationNotFoundError(Exception):
    """Raised when (project_id, finding_id) has no stored verification
    result - verify_fix() surfaces this as "call verify_finding first"."""


class VerificationStore:
    def __init__(self, database: Database | None = None, repository: FindingRepository | None = None) -> None:
        self._repo = repository if repository is not None else FindingRepository(database)

    def save(self, project_id: str, reproduction: ReproductionResult, verification: Verification) -> None:
        self._repo.save_verification(project_id, verification.finding_id, reproduction, verification)

    def get(self, project_id: str, finding_id: str) -> tuple[ReproductionResult, Verification]:
        raw = self._repo.get_verification(project_id, finding_id)
        if raw is None:
            raise VerificationNotFoundError(
                f"No verification stored for finding '{finding_id}' in project '{project_id}' - call verify_finding first"
            )
        payload = json.loads(raw)
        return ReproductionResult.model_validate(payload["reproduction"]), Verification.model_validate(payload["verification"])
