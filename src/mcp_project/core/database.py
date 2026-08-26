"""Phase 6: SQLite connection management + schema initialization.

No investigation/business logic lives here - that's repositories/ and the
services that call them. This module only knows how to open a safe
connection and make sure the schema exists.

Connection-per-operation (item 12), not one shared global connection:
sqlite3 connections are not safe to share across threads by default, and
this deliberately keeps that default (check_same_thread stays True) -
every repository call opens its OWN connection via connect(), used as a
context manager (auto-commits on success, auto-rolls-back on exception -
Python's own sqlite3.Connection context-manager semantics, not
reimplemented here) and closes it when done. WAL journal mode lets
concurrent READERS proceed while a write is in flight; SQLite still
serializes actual writes to one at a time - a real, documented property
of SQLite itself, not a bug this module works around (see this module's
own docstring in the Phase 6 report for why that's an accepted, correctly
scoped tradeoff at this project's scale).

Location is configurable (item 3) via the MCP_PROJECT_DB_PATH env var;
defaults to ~/.mcp_project/investigations.db - the same conventional
per-user state directory git_clone.py already uses for cloned repos, not
a new scattered location. Tests never hit this real default: conftest.py's
existing autouse fixture (which already isolates every test into its own
tmp_path) additionally points MCP_PROJECT_DB_PATH at a file INSIDE that
same tmp_path, so every test gets a fresh, isolated database with zero
changes needed to individual test files.
"""

import json
import os
import re
import sqlite3
import threading
from pathlib import Path

from mcp_project.core import log_provider

DEFAULT_DB_DIR_NAME = ".mcp_project"
DEFAULT_DB_FILE_NAME = "investigations.db"
ENV_DB_PATH = "MCP_PROJECT_DB_PATH"

_VALID_ID_RE = re.compile(r"^[A-Za-z0-9_\-.:]{1,200}$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    path TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS investigations (
    investigation_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    status TEXT NOT NULL,
    summary TEXT,
    previous_investigation_id TEXT,
    git_commit TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    duration REAL,
    files_scanned INTEGER,
    findings_detected INTEGER,
    findings_after_deduplication INTEGER,
    findings_selected INTEGER,
    ai_investigated INTEGER,
    reproduction_attempted INTEGER,
    verified_bugs INTEGER,
    not_reproduced INTEGER,
    inconclusive INTEGER,
    verification_failed INTEGER,
    unavailable_components TEXT,
    stage_durations TEXT,
    graph_json TEXT,
    report_json TEXT,
    FOREIGN KEY (project_id) REFERENCES projects(project_id),
    FOREIGN KEY (previous_investigation_id) REFERENCES investigations(investigation_id)
);
CREATE INDEX IF NOT EXISTS idx_investigations_project_id ON investigations(project_id);
CREATE INDEX IF NOT EXISTS idx_investigations_status ON investigations(status);
CREATE INDEX IF NOT EXISTS idx_investigations_created_at ON investigations(created_at);

CREATE TABLE IF NOT EXISTS findings (
    finding_id TEXT NOT NULL,
    investigation_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    file TEXT,
    line INTEGER,
    category TEXT,
    severity TEXT,
    priority TEXT,
    status TEXT,
    source TEXT,
    title TEXT,
    result_category TEXT,
    decision_reason TEXT,
    reused_from_investigation_id TEXT,
    finding_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (investigation_id, finding_id),
    FOREIGN KEY (investigation_id) REFERENCES investigations(investigation_id),
    FOREIGN KEY (project_id) REFERENCES projects(project_id)
);
CREATE INDEX IF NOT EXISTS idx_findings_investigation_id ON findings(investigation_id);
CREATE INDEX IF NOT EXISTS idx_findings_project_id ON findings(project_id);
CREATE INDEX IF NOT EXISTS idx_findings_status ON findings(status);
CREATE INDEX IF NOT EXISTS idx_findings_severity ON findings(severity);
CREATE INDEX IF NOT EXISTS idx_findings_created_at ON findings(created_at);
CREATE INDEX IF NOT EXISTS idx_findings_file ON findings(file);

CREATE TABLE IF NOT EXISTS evidence (
    evidence_id TEXT NOT NULL,
    finding_id TEXT NOT NULL,
    investigation_id TEXT NOT NULL,
    type TEXT,
    source TEXT,
    description TEXT,
    confidence TEXT,
    file TEXT,
    line INTEGER,
    commit_hash TEXT,
    metadata_json TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (investigation_id, finding_id, evidence_id),
    FOREIGN KEY (investigation_id, finding_id) REFERENCES findings(investigation_id, finding_id)
);
CREATE INDEX IF NOT EXISTS idx_evidence_finding_id ON evidence(finding_id);

CREATE TABLE IF NOT EXISTS ai_investigations (
    project_id TEXT NOT NULL,
    finding_id TEXT NOT NULL,
    investigation_id TEXT,
    is_likely_bug INTEGER,
    false_positive_likelihood TEXT,
    root_cause TEXT,
    confidence TEXT,
    model_used TEXT,
    provider_used TEXT,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (project_id, finding_id)
);
CREATE INDEX IF NOT EXISTS idx_ai_investigations_project_id ON ai_investigations(project_id);

CREATE TABLE IF NOT EXISTS verifications (
    project_id TEXT NOT NULL,
    finding_id TEXT NOT NULL,
    status TEXT,
    method TEXT,
    reproduced INTEGER,
    exception_type TEXT,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (project_id, finding_id)
);
CREATE INDEX IF NOT EXISTS idx_verifications_project_id ON verifications(project_id);
CREATE INDEX IF NOT EXISTS idx_verifications_status ON verifications(status);

CREATE TABLE IF NOT EXISTS fix_proposals (
    project_id TEXT NOT NULL,
    finding_id TEXT NOT NULL,
    root_cause TEXT,
    confidence TEXT,
    changed_file_count INTEGER,
    proposal_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (project_id, finding_id)
);

CREATE TABLE IF NOT EXISTS fix_verifications (
    project_id TEXT NOT NULL,
    finding_id TEXT NOT NULL,
    status TEXT,
    cleanup_status TEXT,
    source_integrity_verified INTEGER,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (project_id, finding_id)
);
CREATE INDEX IF NOT EXISTS idx_fix_verifications_project_id ON fix_verifications(project_id);
CREATE INDEX IF NOT EXISTS idx_fix_verifications_status ON fix_verifications(status);
"""


class DatabaseError(Exception):
    """Raised for a database-layer problem (corrupt file, disk error,
    invalid identifier) - callers get one exception type to handle rather
    than needing to know sqlite3's own exception hierarchy."""


def default_db_path() -> Path:
    override = os.environ.get(ENV_DB_PATH)
    if override:
        return Path(override).expanduser()
    return Path.home() / DEFAULT_DB_DIR_NAME / DEFAULT_DB_FILE_NAME


def validate_identifier(value: str, label: str = "identifier") -> str:
    """Defense in depth, not the primary SQL-injection defense (every
    query in this project's repositories is parameterized - see
    repositories/ - so injection is already structurally prevented
    regardless). This is a data-integrity guard: reject obviously-invalid
    identifiers (empty, absurdly long, containing characters no real
    project_id/investigation_id/finding_id would ever have) before they
    reach a query at all."""
    if not isinstance(value, str) or not _VALID_ID_RE.match(value):
        raise DatabaseError(f"invalid {label}: {value!r}")
    return value


def redact_json_blob(data):
    """Recursively redacts a dict/list structure before it is ever
    serialized into a *_json column - a blanket safety net so a project's
    own captured stdout/stderr/description/metadata text can never carry
    a secret into persisted storage, regardless of which field it landed
    in. Uses BOTH of log_provider.py's redaction functions deliberately,
    for different shapes of data (confirmed by testing - using only
    redact_secrets() here missed key/value pairs like {"password": "x"},
    exactly the distinction log_provider.py's own docstring already
    draws): dict VALUES go through redact_tag_value(key, value) since the
    key name is the only signal for already-key/value-split data (a bare
    value string like "hunter2xyz" has no "password" text in it for
    redact_secrets()'s shape-based patterns to match); list items and any
    other bare string go through redact_secrets() for its shape-based
    patterns (e.g. a stray "Authorization: Bearer ..." inside free text)."""
    if isinstance(data, dict):
        return {k: _redact_value(k, v) for k, v in data.items()}
    if isinstance(data, list):
        return [redact_json_blob(v) for v in data]
    if isinstance(data, str):
        return log_provider.redact_secrets(data)
    return data


def _redact_value(key: str, value):
    if isinstance(value, str):
        return log_provider.redact_tag_value(key, value)
    return redact_json_blob(value)


def dumps_redacted(data) -> str:
    return json.dumps(redact_json_blob(data))


class Database:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path if db_path is not None else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_lock = threading.Lock()
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        """Idempotent (item 3): CREATE TABLE/INDEX IF NOT EXISTS never
        touches or destroys data already there. The lock only guards this
        process's own concurrent Database() construction from racing
        itself; SQLite's own file-level locking (see connect()) is what
        actually protects against a second PROCESS initializing at the
        same time."""
        with self._init_lock:
            try:
                with self.connect() as conn:
                    conn.executescript(_SCHEMA)
            except sqlite3.DatabaseError as e:
                raise DatabaseError(f"could not initialize database at {self.db_path}: {e}") from e

    def connect(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        except sqlite3.DatabaseError as e:
            raise DatabaseError(f"could not open database at {self.db_path}: {e}") from e
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.row_factory = sqlite3.Row
        return conn
