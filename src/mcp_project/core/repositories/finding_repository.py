"""Phase 6: repository for everything keyed by (project_id, finding_id) -
findings themselves, their evidence, and each pipeline stage's result
(AI investigation, verification, fix proposal, fix verification). This is
the ONLY place SQL for these tables lives; finding_store.py/
ai_investigation_store.py/verification_store.py, and the fix-verification
persistence call from server.py, are callers - never raw SQL themselves.

Every query is parameterized (item 11 - "never construct SQL from raw
user input"): no f-string/format()/% ever builds a SQL string from a
caller-supplied VALUE anywhere in this module. The one place column
NAMES vary (none, in this module - every statement here is fixed-shape)
would still be safe regardless, since SQL identifiers can't be
parameterized the way values can; this module simply never needs that.

findings.PRIMARY KEY is (investigation_id, finding_id), not
(project_id, finding_id) - finding_id is only unique WITHIN one
deduplication run (finding_dedup.py restarts numbering at
"unified-finding-1" every call, confirmed since Phase 0), so this
schema keeps every investigation's full finding set instead of only the
latest. get_finding() (the store-replacement lookup) queries "most
recent by created_at" specifically to preserve the EXACT observable
"last write wins" behavior finding_store.py's own existing, already-
passing tests assert - this is a backward-compatibility deliberate
choice, not an oversight.
"""

import uuid
from datetime import datetime

from mcp_project.core.database import Database, dumps_redacted, validate_identifier
from mcp_project.core.time_utils import IST


class FindingRepository:
    def __init__(self, database: Database | None = None) -> None:
        self._db = database if database is not None else Database()

    @staticmethod
    def _ensure_project_placeholder(conn, project_id: str) -> None:
        now = datetime.now(IST).isoformat()
        conn.execute(
            "INSERT OR IGNORE INTO projects (project_id, name, path, first_seen_at, last_seen_at) VALUES (?, ?, ?, ?, ?)",
            (project_id, project_id, "", now, now),
        )

    @staticmethod
    def _ensure_investigation_placeholder(conn, investigation_id: str, project_id: str) -> None:
        """findings.investigation_id is a real FK (item 2's "explicit
        relationships/foreign keys"); a standalone save_batch() call (e.g.
        run_static_analysis, which predates the investigation concept and
        has no real one - see finding_store.py) generates a synthetic
        investigation_id that must still satisfy that FK. INSERT OR IGNORE
        so this never clobbers a REAL investigation row the orchestrator
        already created via InvestigationRepository.create()."""
        now = datetime.now(IST).isoformat()
        conn.execute(
            "INSERT OR IGNORE INTO investigations (investigation_id, project_id, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (investigation_id, project_id, "COMPLETED", now, now),
        )

    # --- findings + evidence ---

    def save_findings(self, project_id: str, investigation_id: str, findings: list) -> None:
        """findings: list[UnifiedFinding]. Each finding's embedded
        evidence is stored alongside it in the evidence table - not
        persisted separately by callers."""
        project_id = validate_identifier(project_id, "project_id")
        investigation_id = validate_identifier(investigation_id, "investigation_id")
        now = datetime.now(IST).isoformat()
        with self._db.connect() as conn:
            self._ensure_project_placeholder(conn, project_id)
            self._ensure_investigation_placeholder(conn, investigation_id, project_id)
            for finding in findings:
                conn.execute(
                    "INSERT OR REPLACE INTO findings "
                    "(finding_id, investigation_id, project_id, file, line, category, severity, priority, status, "
                    "source, title, result_category, decision_reason, finding_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        finding.finding_id, investigation_id, project_id, finding.location.file, finding.location.line,
                        finding.category, finding.severity, None, finding.status, finding.source, finding.title,
                        None, None, dumps_redacted(finding.model_dump(mode="json")), now,
                    ),
                )
                for ev in finding.evidence:
                    conn.execute(
                        "INSERT OR REPLACE INTO evidence "
                        "(evidence_id, finding_id, investigation_id, type, source, description, confidence, file, line, commit_hash, metadata_json, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            ev.id or f"ev-{uuid.uuid4().hex[:8]}", finding.finding_id, investigation_id, ev.type, ev.source,
                            ev.description, ev.confidence, ev.file, ev.line, ev.commit, dumps_redacted(ev.metadata), now,
                        ),
                    )

    def save_findings_with_categories(self, project_id: str, investigation_id: str, entries: list) -> None:
        """entries: list[ProjectFindingEntry] (project_investigation_models.py) -
        same as save_findings() but also records each entry's
        result_category/decision_reason, since the orchestrator computes
        those and plain save_findings() (used by run_static_analysis,
        which has no such concept) does not."""
        project_id = validate_identifier(project_id, "project_id")
        investigation_id = validate_identifier(investigation_id, "investigation_id")
        now = datetime.now(IST).isoformat()
        with self._db.connect() as conn:
            self._ensure_project_placeholder(conn, project_id)
            for entry in entries:
                finding = entry.finding
                conn.execute(
                    "INSERT OR REPLACE INTO findings "
                    "(finding_id, investigation_id, project_id, file, line, category, severity, priority, status, "
                    "source, title, result_category, decision_reason, finding_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        finding.finding_id, investigation_id, project_id, finding.location.file, finding.location.line,
                        finding.category, finding.severity, entry.priority.priority, finding.status, finding.source,
                        finding.title, entry.result_category, entry.decision_reason,
                        dumps_redacted(finding.model_dump(mode="json")), now,
                    ),
                )
                for ev in finding.evidence:
                    conn.execute(
                        "INSERT OR REPLACE INTO evidence "
                        "(evidence_id, finding_id, investigation_id, type, source, description, confidence, file, line, commit_hash, metadata_json, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            ev.id or f"ev-{uuid.uuid4().hex[:8]}", finding.finding_id, investigation_id, ev.type, ev.source,
                            ev.description, ev.confidence, ev.file, ev.line, ev.commit, dumps_redacted(ev.metadata), now,
                        ),
                    )

    def get_finding(self, project_id: str, finding_id: str) -> str | None:
        """Returns the stored finding_json (str) for the MOST RECENT row
        matching (project_id, finding_id) across all investigations - the
        caller (finding_store.py) deserializes it back into a
        UnifiedFinding. None if never saved."""
        project_id = validate_identifier(project_id, "project_id")
        finding_id = validate_identifier(finding_id, "finding_id")
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT finding_json FROM findings WHERE project_id = ? AND finding_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (project_id, finding_id),
            ).fetchone()
        return row["finding_json"] if row else None

    def get_finding_history(self, project_id: str, file: str | None = None, status: str | None = None, limit: int = 50) -> list[dict]:
        project_id = validate_identifier(project_id, "project_id")
        limit = max(1, min(limit, 500))
        query = "SELECT * FROM findings WHERE project_id = ?"
        params: list = [project_id]
        if file is not None:
            query += " AND file = ?"
            params.append(file)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._db.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def list_findings_for_investigation(self, investigation_id: str) -> list[dict]:
        investigation_id = validate_identifier(investigation_id, "investigation_id")
        with self._db.connect() as conn:
            rows = conn.execute("SELECT * FROM findings WHERE investigation_id = ? ORDER BY rowid", (investigation_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_evidence_for_finding(self, investigation_id: str, finding_id: str) -> list[dict]:
        investigation_id = validate_identifier(investigation_id, "investigation_id")
        finding_id = validate_identifier(finding_id, "finding_id")
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evidence WHERE investigation_id = ? AND finding_id = ? ORDER BY rowid", (investigation_id, finding_id)
            ).fetchall()
        return [dict(r) for r in rows]

    # --- ai investigations ---

    def save_ai_investigation(self, project_id: str, finding_id: str, investigation_id: str | None, result) -> None:
        project_id = validate_identifier(project_id, "project_id")
        finding_id = validate_identifier(finding_id, "finding_id")
        now = datetime.now(IST).isoformat()
        with self._db.connect() as conn:
            self._ensure_project_placeholder(conn, project_id)
            conn.execute(
                "INSERT OR REPLACE INTO ai_investigations "
                "(project_id, finding_id, investigation_id, is_likely_bug, false_positive_likelihood, root_cause, confidence, model_used, provider_used, result_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    project_id, finding_id, investigation_id, result.is_likely_bug, result.false_positive_likelihood,
                    result.root_cause, result.confidence, result.model_used, result.provider_used,
                    dumps_redacted(result.model_dump(mode="json")), now,
                ),
            )

    def get_ai_investigation(self, project_id: str, finding_id: str) -> str | None:
        project_id = validate_identifier(project_id, "project_id")
        finding_id = validate_identifier(finding_id, "finding_id")
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM ai_investigations WHERE project_id = ? AND finding_id = ?", (project_id, finding_id)
            ).fetchone()
        return row["result_json"] if row else None

    # --- verifications ---

    def save_verification(self, project_id: str, finding_id: str, reproduction, verification) -> None:
        project_id = validate_identifier(project_id, "project_id")
        finding_id = validate_identifier(finding_id, "finding_id")
        now = datetime.now(IST).isoformat()
        payload = {"reproduction": reproduction.model_dump(mode="json"), "verification": verification.model_dump(mode="json")}
        with self._db.connect() as conn:
            self._ensure_project_placeholder(conn, project_id)
            conn.execute(
                "INSERT OR REPLACE INTO verifications (project_id, finding_id, status, method, reproduced, exception_type, result_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (project_id, finding_id, verification.status, verification.method, int(reproduction.reproduced), reproduction.exception_type, dumps_redacted(payload), now),
            )

    def get_verification(self, project_id: str, finding_id: str) -> str | None:
        project_id = validate_identifier(project_id, "project_id")
        finding_id = validate_identifier(finding_id, "finding_id")
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM verifications WHERE project_id = ? AND finding_id = ?", (project_id, finding_id)
            ).fetchone()
        return row["result_json"] if row else None

    # --- fix proposals / fix verifications ---

    def save_fix_verification(self, project_id: str, finding_id: str, result) -> None:
        project_id = validate_identifier(project_id, "project_id")
        finding_id = validate_identifier(finding_id, "finding_id")
        now = datetime.now(IST).isoformat()
        with self._db.connect() as conn:
            self._ensure_project_placeholder(conn, project_id)
            if result.proposal is not None:
                conn.execute(
                    "INSERT OR REPLACE INTO fix_proposals (project_id, finding_id, root_cause, confidence, changed_file_count, proposal_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        project_id, finding_id, result.proposal.root_cause, result.proposal.confidence,
                        len({c.file for c in result.proposal.changes}), dumps_redacted(result.proposal.model_dump(mode="json")), now,
                    ),
                )
            conn.execute(
                "INSERT OR REPLACE INTO fix_verifications (project_id, finding_id, status, cleanup_status, source_integrity_verified, result_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    project_id, finding_id, result.status, result.cleanup_status,
                    None if result.source_integrity_verified is None else int(result.source_integrity_verified),
                    dumps_redacted(result.model_dump(mode="json")), now,
                ),
            )

    def get_fix_verification(self, project_id: str, finding_id: str) -> str | None:
        project_id = validate_identifier(project_id, "project_id")
        finding_id = validate_identifier(finding_id, "finding_id")
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM fix_verifications WHERE project_id = ? AND finding_id = ?", (project_id, finding_id)
            ).fetchone()
        return row["result_json"] if row else None
