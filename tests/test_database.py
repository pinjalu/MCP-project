"""Phase 6 (Step 14, scenarios 1-17 and 28): database.py + repositories/ -
schema init, idempotency, per-table persistence, foreign keys, duplicate
IDs, transaction rollback, concurrent writes, restart survival, secret
redaction, parameterized-SQL/injection safety, and corrupt-database
handling. Every test uses its own tmp_path-scoped Database(db_path=...) -
NOT the conftest.py env-var default - so restart/corruption scenarios can
precisely control when a Database object is constructed/destroyed."""

import sqlite3
import threading

import pytest

from mcp_project.ai_investigator import AIInvestigationResult
from mcp_project.database import Database, DatabaseError, dumps_redacted, redact_json_blob, validate_identifier
from mcp_project.evidence import Evidence
from mcp_project.fix_models import FixChange, FixProposal, FixVerificationResult
from mcp_project.reproduction_models import ReproductionResult
from mcp_project.repositories.finding_repository import FindingRepository
from mcp_project.repositories.investigation_repository import InvestigationRepository, InvestigationRepositoryError
from mcp_project.repositories.project_repository import ProjectRepository
from mcp_project.unified_models import Location, UnifiedFinding, Verification


def _finding(finding_id="f-1", file="a.py", line=1, title="t"):
    return UnifiedFinding(
        finding_id=finding_id, category="bug", title=title, description="d", severity="high",
        location=Location(file=file, line=line),
        evidence=[Evidence(id="ev-1", type="source_code", source="static_analysis", description="observed")],
    )


# --- 1: database init creates the schema ---


def test_database_init_creates_all_expected_tables(tmp_path):
    db = Database(db_path=tmp_path / "x.db")

    with db.connect() as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

    assert {"projects", "investigations", "findings", "evidence", "ai_investigations", "verifications", "fix_proposals", "fix_verifications"} <= tables


# --- 2: idempotent init ---


def test_second_database_init_does_not_destroy_existing_data(tmp_path):
    db_path = tmp_path / "x.db"
    db1 = Database(db_path=db_path)
    ProjectRepository(db1).upsert("proj-1", "Proj One", "/some/path")

    db2 = Database(db_path=db_path)  # simulates a second process/instance opening the same file

    assert ProjectRepository(db2).get("proj-1") == {
        "project_id": "proj-1", "name": "Proj One", "path": "/some/path",
        "first_seen_at": ProjectRepository(db2).get("proj-1")["first_seen_at"], "last_seen_at": ProjectRepository(db2).get("proj-1")["last_seen_at"],
    }


# --- 3: project persistence ---


def test_project_repository_upsert_then_get(tmp_path):
    repo = ProjectRepository(Database(db_path=tmp_path / "x.db"))

    repo.upsert("proj-1", "My Project", "/repo/path")
    row = repo.get("proj-1")

    assert row["project_id"] == "proj-1"
    assert row["name"] == "My Project"
    assert row["path"] == "/repo/path"


def test_project_repository_upsert_twice_updates_not_duplicates(tmp_path):
    repo = ProjectRepository(Database(db_path=tmp_path / "x.db"))

    repo.upsert("proj-1", "First Name", "/path/a")
    repo.upsert("proj-1", "Second Name", "/path/b")

    assert repo.get("proj-1")["name"] == "Second Name"
    assert repo.get("proj-1")["path"] == "/path/b"


# --- 4/5: finding + evidence persistence ---


def test_save_findings_persists_finding_and_its_evidence(tmp_path):
    repo = FindingRepository(Database(db_path=tmp_path / "x.db"))

    repo.save_findings("proj-1", "inv-1", [_finding()])

    stored = repo.get_finding("proj-1", "f-1")
    assert stored is not None
    finding = UnifiedFinding.model_validate_json(stored)
    assert finding.finding_id == "f-1"
    assert finding.title == "t"

    evidence_rows = repo.get_evidence_for_finding("inv-1", "f-1")
    assert len(evidence_rows) == 1
    assert evidence_rows[0]["evidence_id"] == "ev-1"


def test_list_findings_for_investigation_returns_only_that_investigations_findings(tmp_path):
    repo = FindingRepository(Database(db_path=tmp_path / "x.db"))
    repo.save_findings("proj-1", "inv-1", [_finding("f-1"), _finding("f-2")])
    repo.save_findings("proj-1", "inv-2", [_finding("f-1", title="different run")])

    rows = repo.list_findings_for_investigation("inv-1")

    assert {r["finding_id"] for r in rows} == {"f-1", "f-2"}


# --- 6: investigation persistence ---


def test_investigation_create_then_get(tmp_path):
    repo = InvestigationRepository(Database(db_path=tmp_path / "x.db"))

    repo.create("INV-1", "proj-1", status="CREATED")
    row = repo.get("INV-1")

    assert row["investigation_id"] == "INV-1"
    assert row["project_id"] == "proj-1"
    assert row["status"] == "CREATED"


def test_investigation_update_sets_only_given_fields(tmp_path):
    repo = InvestigationRepository(Database(db_path=tmp_path / "x.db"))
    repo.create("INV-1", "proj-1")

    repo.update("INV-1", status="COMPLETED", verified_bugs=3)

    row = repo.get("INV-1")
    assert row["status"] == "COMPLETED"
    assert row["verified_bugs"] == 3


def test_investigation_update_rejects_unknown_field_name(tmp_path):
    repo = InvestigationRepository(Database(db_path=tmp_path / "x.db"))
    repo.create("INV-1", "proj-1")

    with pytest.raises(InvestigationRepositoryError):
        repo.update("INV-1", not_a_real_column="whatever")


def test_list_for_project_orders_most_recent_first(tmp_path):
    repo = InvestigationRepository(Database(db_path=tmp_path / "x.db"))
    repo.create("INV-1", "proj-1")
    repo.create("INV-2", "proj-1")

    rows = repo.list_for_project("proj-1")

    assert [r["investigation_id"] for r in rows] == ["INV-2", "INV-1"]


# --- 7: ai_investigation persistence ---


def test_save_and_get_ai_investigation(tmp_path):
    repo = FindingRepository(Database(db_path=tmp_path / "x.db"))
    result = AIInvestigationResult(investigation_id="ai-1", project_id="proj-1", finding_id="f-1", is_likely_bug=True, root_cause="null check missing")

    repo.save_ai_investigation("proj-1", "f-1", "INV-1", result)

    stored = AIInvestigationResult.model_validate_json(repo.get_ai_investigation("proj-1", "f-1"))
    assert stored.is_likely_bug is True
    assert stored.root_cause == "null check missing"


# --- 8: verification persistence ---


def test_save_and_get_verification(tmp_path):
    repo = FindingRepository(Database(db_path=tmp_path / "x.db"))
    reproduction = ReproductionResult(finding_id="f-1", status="REPRODUCED", reproduced=True, exception_type="ValueError")
    verification = Verification(verification_id="v-1", finding_id="f-1", status="VERIFIED_BUG", method="reproduction_test")

    repo.save_verification("proj-1", "f-1", reproduction, verification)

    raw = repo.get_verification("proj-1", "f-1")
    assert raw is not None
    import json

    payload = json.loads(raw)
    assert payload["verification"]["status"] == "VERIFIED_BUG"
    assert payload["reproduction"]["exception_type"] == "ValueError"


# --- 9: fix_verification (+ fix_proposal) persistence ---


def test_save_and_get_fix_verification_also_persists_proposal(tmp_path):
    repo = FindingRepository(Database(db_path=tmp_path / "x.db"))
    proposal = FixProposal(
        finding_id="f-1", root_cause="missing null check", explanation="add a guard",
        changes=[FixChange(file="a.py", start_line=1, end_line=1, original_content="x", replacement_content="if x: pass")],
    )
    result = FixVerificationResult(finding_id="f-1", status="FIX_VERIFIED", proposal=proposal, cleanup_status="cleaned_up")

    repo.save_fix_verification("proj-1", "f-1", result)

    stored = FixVerificationResult.model_validate_json(repo.get_fix_verification("proj-1", "f-1"))
    assert stored.status == "FIX_VERIFIED"

    with Database(db_path=repo._db.db_path).connect() as conn:
        row = conn.execute("SELECT root_cause FROM fix_proposals WHERE project_id=? AND finding_id=?", ("proj-1", "f-1")).fetchone()
    assert row["root_cause"] == "missing null check"


# --- 10: foreign keys enforced ---


def test_foreign_keys_are_enforced(tmp_path):
    db = Database(db_path=tmp_path / "x.db")

    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO findings (finding_id, investigation_id, project_id, finding_json, created_at) VALUES (?, ?, ?, ?, ?)",
                ("f-1", "no-such-investigation", "no-such-project", "{}", "2026-01-01T00:00:00"),
            )


def test_save_findings_auto_creates_project_and_investigation_placeholders_for_fk_safety(tmp_path):
    """A standalone save (no prior register_project()/investigate_project()
    call - e.g. run_static_analysis) must still satisfy the FK without the
    caller doing anything extra - see finding_repository.py's own
    docstring for why this is a deliberate design choice, not a gap."""
    repo = FindingRepository(Database(db_path=tmp_path / "x.db"))

    repo.save_findings("brand-new-proj", "standalone-abc", [_finding()])

    assert ProjectRepository(repo._db).get("brand-new-proj") is not None


# --- 11: indexes exist ---


def test_expected_indexes_exist(tmp_path):
    db = Database(db_path=tmp_path / "x.db")

    with db.connect() as conn:
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}

    for expected in (
        "idx_investigations_project_id", "idx_investigations_status", "idx_investigations_created_at",
        "idx_findings_investigation_id", "idx_findings_project_id", "idx_findings_status",
        "idx_findings_severity", "idx_findings_created_at", "idx_findings_file",
    ):
        assert expected in indexes


# --- 12: duplicate IDs ---


def test_saving_the_same_finding_id_twice_in_one_investigation_replaces_not_duplicates(tmp_path):
    repo = FindingRepository(Database(db_path=tmp_path / "x.db"))
    repo.save_findings("proj-1", "inv-1", [_finding("f-1", title="first")])

    repo.save_findings("proj-1", "inv-1", [_finding("f-1", title="second")])

    rows = repo.list_findings_for_investigation("inv-1")
    assert len(rows) == 1
    assert rows[0]["title"] == "second"


def test_creating_an_investigation_with_a_duplicate_id_raises(tmp_path):
    repo = InvestigationRepository(Database(db_path=tmp_path / "x.db"))
    repo.create("INV-1", "proj-1")

    with pytest.raises(sqlite3.IntegrityError):
        repo.create("INV-1", "proj-1")


# --- 13: transaction rollback ---


def test_connection_context_manager_rolls_back_on_exception(tmp_path):
    """Every repository method uses `with self._db.connect() as conn:` -
    this test exercises that exact mechanism directly (not through a
    repository) to confirm the underlying guarantee every repository
    method relies on: a raised exception mid-transaction rolls back
    everything written on that connection so far, it doesn't partially
    commit."""
    db = Database(db_path=tmp_path / "x.db")
    ProjectRepository(db).upsert("proj-1", "existing", "/p")

    with pytest.raises(RuntimeError):
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO projects (project_id, name, path, first_seen_at, last_seen_at) VALUES (?, ?, ?, ?, ?)",
                ("proj-2", "should not stick", "/p2", "t", "t"),
            )
            raise RuntimeError("simulated failure mid-transaction")

    assert ProjectRepository(db).get("proj-2") is None
    assert ProjectRepository(db).get("proj-1") is not None  # unrelated, already-committed data is untouched


def test_evidence_foreign_key_violation_rejected_without_corrupting_prior_data(tmp_path):
    """The evidence table's FK to findings (investigation_id, finding_id)
    rejects an orphan evidence row outright - and a rejected write in a
    later, unrelated connection never touches data already committed by
    an earlier one."""
    repo = FindingRepository(Database(db_path=tmp_path / "x.db"))
    repo.save_findings("proj-1", "inv-1", [_finding("f-1")])

    with pytest.raises(sqlite3.IntegrityError):
        with repo._db.connect() as conn:
            conn.execute(
                "INSERT INTO evidence (evidence_id, finding_id, investigation_id, type, source, description, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("ev-orphan", "no-such-finding", "inv-1", "source_code", "test", "d", "t"),
            )

    assert repo.get_finding("proj-1", "f-1") is not None


# --- 14: concurrent writes ---


def test_concurrent_writes_from_multiple_threads_all_succeed(tmp_path):
    repo = FindingRepository(Database(db_path=tmp_path / "x.db"))
    errors = []

    def _write(i):
        try:
            repo.save_findings("proj-1", f"inv-{i}", [_finding(f"f-{i}", title=f"finding {i}")])
        except Exception as e:  # pragma: no cover - only hit on a real regression
            errors.append(e)

    threads = [threading.Thread(target=_write, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert errors == []
    for i in range(16):
        assert repo.get_finding("proj-1", f"f-{i}") is not None


# --- 15: restart persistence ---


def test_data_survives_a_simulated_server_restart(tmp_path):
    db_path = tmp_path / "x.db"
    InvestigationRepository(Database(db_path=db_path)).create("INV-1", "proj-1", status="COMPLETED")
    # simulate a restart: brand new Database/repository objects reading the SAME file

    fresh_row = InvestigationRepository(Database(db_path=db_path)).get("INV-1")

    assert fresh_row is not None
    assert fresh_row["status"] == "COMPLETED"


# --- 16: secret rejection/redaction ---


def test_redact_json_blob_redacts_key_value_secrets():
    redacted = redact_json_blob({"password": "hunter2xyz", "api_key": "sk-abcdef123456", "note": "not a secret"})

    assert "hunter2xyz" not in redacted["password"]
    assert "sk-abcdef123456" not in redacted["api_key"]
    assert redacted["note"] == "not a secret"


def test_redact_json_blob_redacts_free_text_bearer_tokens():
    redacted = redact_json_blob({"log": "Authorization: Bearer sk-abcdef1234567890"})

    assert "sk-abcdef1234567890" not in redacted["log"]


def test_saved_finding_metadata_secrets_are_redacted_before_persistence(tmp_path):
    repo = FindingRepository(Database(db_path=tmp_path / "x.db"))
    finding = _finding()
    finding.metadata = {"api_key": "sk-live-should-never-be-stored"}

    repo.save_findings("proj-1", "inv-1", [finding])

    raw = repo.get_finding("proj-1", "f-1")
    assert "sk-live-should-never-be-stored" not in raw


def test_dumps_redacted_handles_nested_lists_and_dicts():
    payload = {"steps": [{"password": "abc123XYZ"}, "Authorization: Bearer zzz999yyy888"]}

    text = dumps_redacted(payload)

    assert "abc123XYZ" not in text
    assert "zzz999yyy888" not in text


# --- 17: parameterized SQL / injection safety ---


def test_validate_identifier_rejects_sql_injection_shaped_input():
    with pytest.raises(DatabaseError):
        validate_identifier("proj-1'; DROP TABLE projects; --", "project_id")


def test_project_repository_get_with_injection_shaped_id_is_safely_rejected(tmp_path):
    repo = ProjectRepository(Database(db_path=tmp_path / "x.db"))
    repo.upsert("proj-1", "Real Project", "/path")

    with pytest.raises(DatabaseError):
        repo.get("proj-1' OR '1'='1")

    assert repo.get("proj-1") is not None  # the real row is untouched


def test_finding_history_file_filter_with_injection_shaped_value_finds_nothing_but_does_not_error(tmp_path):
    """file/status are ordinary VALUES bound with '?' placeholders (not
    identifiers), so validate_identifier() doesn't apply to them - the
    real safety guarantee here is that they can never be interpreted as
    SQL regardless of content, which this test demonstrates directly."""
    repo = FindingRepository(Database(db_path=tmp_path / "x.db"))
    repo.save_findings("proj-1", "inv-1", [_finding()])

    rows = repo.get_finding_history("proj-1", file="a.py' OR '1'='1")

    assert rows == []
    assert repo.get_finding_history("proj-1", file="a.py") != []


# --- 28: corrupt/error database handling ---


def test_database_error_message_includes_the_path(tmp_path):
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"garbage, not a real sqlite file")

    with pytest.raises(DatabaseError) as exc_info:
        Database(db_path=corrupt)

    assert str(corrupt) in str(exc_info.value)
