"""Phase 6: repository for the investigations table - one row per
investigate_project() call (a fresh row per RE-investigation too, linked
via previous_investigation_id, never overwritten in place - history stays
intact). create()/update() are the only write paths; update() takes
**fields rather than one setter per column so the orchestrator can save
whichever subset of fields a given stage actually produced (a FAILED
investigation may only ever set status+summary, never
findings_detected/verified_bugs/etc.) - but the set of column NAMES
update() will accept is a fixed allow-list defined in THIS module, never
derived from the caller's kwargs, so this still never builds SQL out of
external input (item 11): a typo'd or malicious kwarg key raises
InvestigationRepositoryError instead of silently being interpolated.
"""

from datetime import datetime

from mcp_project.core.database import Database, validate_identifier
from mcp_project.core.time_utils import IST

_UPDATABLE_FIELDS = {
    "status",
    "summary",
    "git_commit",
    "updated_at",
    "started_at",
    "completed_at",
    "duration",
    "files_scanned",
    "findings_detected",
    "findings_after_deduplication",
    "findings_selected",
    "ai_investigated",
    "reproduction_attempted",
    "verified_bugs",
    "not_reproduced",
    "inconclusive",
    "verification_failed",
    "unavailable_components",
    "stage_durations",
    "graph_json",
    "report_json",
}


class InvestigationRepositoryError(Exception):
    """Raised for an invalid update() field name - see module docstring."""


class InvestigationRepository:
    def __init__(self, database: Database | None = None) -> None:
        self._db = database if database is not None else Database()

    def create(self, investigation_id: str, project_id: str, status: str = "CREATED", previous_investigation_id: str | None = None) -> None:
        investigation_id = validate_identifier(investigation_id, "investigation_id")
        project_id = validate_identifier(project_id, "project_id")
        if previous_investigation_id is not None:
            previous_investigation_id = validate_identifier(previous_investigation_id, "previous_investigation_id")
        now = datetime.now(IST).isoformat()
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO projects (project_id, name, path, first_seen_at, last_seen_at) VALUES (?, ?, ?, ?, ?)",
                (project_id, project_id, "", now, now),
            )
            conn.execute(
                "INSERT INTO investigations (investigation_id, project_id, status, previous_investigation_id, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (investigation_id, project_id, status, previous_investigation_id, now, now),
            )

    def update(self, investigation_id: str, **fields) -> None:
        """Updates only the given fields; always also bumps updated_at.
        Raises InvestigationRepositoryError if a field name isn't in the
        fixed allow-list above - see module docstring."""
        investigation_id = validate_identifier(investigation_id, "investigation_id")
        unknown = set(fields) - _UPDATABLE_FIELDS
        if unknown:
            raise InvestigationRepositoryError(f"cannot update unknown investigation field(s): {sorted(unknown)}")
        fields = dict(fields)
        fields.setdefault("updated_at", datetime.now(IST).isoformat())
        set_clause = ", ".join(f"{col} = ?" for col in fields)
        params = list(fields.values()) + [investigation_id]
        with self._db.connect() as conn:
            conn.execute(f"UPDATE investigations SET {set_clause} WHERE investigation_id = ?", params)

    def get(self, investigation_id: str) -> dict | None:
        investigation_id = validate_identifier(investigation_id, "investigation_id")
        with self._db.connect() as conn:
            row = conn.execute("SELECT * FROM investigations WHERE investigation_id = ?", (investigation_id,)).fetchone()
        return dict(row) if row else None

    def list_for_project(self, project_id: str, limit: int = 20) -> list[dict]:
        project_id = validate_identifier(project_id, "project_id")
        limit = max(1, min(limit, 500))
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM investigations WHERE project_id = ? ORDER BY created_at DESC LIMIT ?", (project_id, limit)
            ).fetchall()
        return [dict(r) for r in rows]
