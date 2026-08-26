"""Phase 6: repository for the projects table - a lightweight METADATA
snapshot (project_id/name/path/first_seen_at/last_seen_at) kept for
historical foreign-key integrity, deliberately NOT a replacement for
registry.ProjectRegistry (which stays exactly as it was - in-memory,
owns the LIVE set of registered projects a running server can act on
right now). A restarted server has an EMPTY ProjectRegistry until
register_project() is called again, but investigation HISTORY
(list_investigations/get_investigation/get_finding_history) must still
resolve regardless - this table is what those queries join against.
"""

from datetime import datetime

from mcp_project.core.database import Database, validate_identifier
from mcp_project.core.time_utils import IST


class ProjectRepository:
    def __init__(self, database: Database | None = None) -> None:
        self._db = database if database is not None else Database()

    def upsert(self, project_id: str, name: str, path: str) -> None:
        project_id = validate_identifier(project_id, "project_id")
        now = datetime.now(IST).isoformat()
        with self._db.connect() as conn:
            conn.execute(
                "INSERT INTO projects (project_id, name, path, first_seen_at, last_seen_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(project_id) DO UPDATE SET name = excluded.name, path = excluded.path, last_seen_at = excluded.last_seen_at",
                (project_id, name, path, now, now),
            )

    def get(self, project_id: str) -> dict | None:
        project_id = validate_identifier(project_id, "project_id")
        with self._db.connect() as conn:
            row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
        return dict(row) if row else None
