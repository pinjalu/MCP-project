"""Phase 6: repository-backed store giving an AIInvestigationResult
(ai_investigator.py) a stable id verify_finding() can look up in a LATER
tool call - or after a full server restart, now backed by SQLite via
FindingRepository instead of a bare in-memory dict. Public interface
(save/get, AIInvestigationNotFoundError) is UNCHANGED from Phase 2 - see
finding_store.py's own docstring for the identical reasoning (including
why no threading.Lock is needed anymore).

Written to from server.py's investigate_finding tool, right after
ai_investigator.investigate() returns.
"""

from mcp_project.bug_investigation.ai_investigator import AIInvestigationResult
from mcp_project.core.database import Database
from mcp_project.core.repositories.finding_repository import FindingRepository


class AIInvestigationNotFoundError(Exception):
    """Raised when (project_id, finding_id) has no stored AI investigation -
    verify_finding() surfaces this as "call investigate_finding first"."""


class AIInvestigationStore:
    def __init__(self, database: Database | None = None, repository: FindingRepository | None = None) -> None:
        self._repo = repository if repository is not None else FindingRepository(database)

    def save(self, project_id: str, result: AIInvestigationResult, investigation_id: str | None = None) -> None:
        self._repo.save_ai_investigation(project_id, result.finding_id, investigation_id, result)

    def get(self, project_id: str, finding_id: str) -> AIInvestigationResult:
        raw = self._repo.get_ai_investigation(project_id, finding_id)
        if raw is None:
            raise AIInvestigationNotFoundError(
                f"No AI investigation stored for finding '{finding_id}' in project '{project_id}' - call investigate_finding first"
            )
        return AIInvestigationResult.model_validate_json(raw)
