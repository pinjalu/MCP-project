"""Phase 6 (Step 14, scenarios 18-27 + Step 15's restart demo, orchestrator
half): investigation status transitions, partial/failed persistence, and
re-investigation (git-aware reuse + safety-first fallback). Same
monkeypatching style as test_project_investigation_orchestrator.py - every
underlying stage (static analysis, tests, bug scan, AI investigation,
reproduction) is faked so these tests exercise persistence/re-investigation
logic itself, not the already-tested pipelines each stage delegates to.

Every test builds its OWN Database(db_path=tmp_path/...) explicitly (not
the conftest.py env-var default) and passes it into every store/repository
by hand - this is what lets a test construct TWO separate
ProjectInvestigationOrchestrator instances that still share the same
on-disk data, exactly simulating "run investigate_project, restart the
server, run it again" without an actual process restart.
"""

from mcp_project import project_investigation_orchestrator as po
from mcp_project.ai_investigation_store import AIInvestigationStore
from mcp_project.ai_investigator import AIInvestigationResult
from mcp_project.bug_scan_models import CodeScanReport
from mcp_project.database import Database
from mcp_project.finding_store import UnifiedFindingStore
from mcp_project.reproduction_models import REPRODUCTION_STATUS_REPRODUCED, ReproductionResult
from mcp_project.repositories.finding_repository import FindingRepository
from mcp_project.repositories.investigation_repository import InvestigationRepository
from mcp_project.repositories.project_repository import ProjectRepository
from mcp_project.test_history import TestRunStore
from mcp_project.unified_models import Location, UnifiedFinding, Verification
from mcp_project.verification_store import VerificationStore


def _finding(finding_id="f-1", severity="medium", category="bug", file="a.py", line=1, **kw):
    return UnifiedFinding(finding_id=finding_id, category=category, title=f"finding {finding_id}", description="d", severity=severity, location=Location(file=file, line=line), source="static_analysis", **kw)


def _static_result(project_id, findings):
    return {
        "project_id": project_id, "status": "COMPLETED",
        "analyzers": [{"tool": "ruff", "status": "COMPLETED", "finding_count": len(findings), "duration": 0.1, "errors": [], "warnings": []}],
        "findings": [f.model_dump(mode="json") for f in findings],
    }


def _orchestrator(db):
    return po.ProjectInvestigationOrchestrator(
        UnifiedFindingStore(db), AIInvestigationStore(db), TestRunStore(), VerificationStore(db),
        InvestigationRepository(db), FindingRepository(db), ProjectRepository(db),
    )


def _no_bug_scan(monkeypatch, project_id="proj-1"):
    monkeypatch.setattr(po.code_review_scan, "run_bug_scan", lambda *a, **kw: CodeScanReport(project_id=project_id, findings=[], verdict="COMPLETED"))


def _no_tests(monkeypatch):
    monkeypatch.setattr(po.test_discovery, "discover_tests", lambda root: {"framework": None})


def _no_git(monkeypatch):
    monkeypatch.setattr(po.git_inspector, "get_current_commit", lambda root: None)


def _minimal_setup(monkeypatch, findings, project_id="proj-1"):
    monkeypatch.setattr(po.static_analysis_service, "run_static_analysis", lambda root, pid, timeout=None: _static_result(pid, findings))
    _no_bug_scan(monkeypatch, project_id)
    _no_tests(monkeypatch)


def _tracking_ai_investigate(call_counts):
    def _investigate(root, project_id, finding, model, provider):
        call_counts[finding.title] = call_counts.get(finding.title, 0) + 1
        return AIInvestigationResult(investigation_id=f"ai-{finding.finding_id}", project_id=project_id, finding_id=finding.finding_id, is_likely_bug=True, root_cause=f"cause for {finding.title}")

    return _investigate


def _tracking_reproduction_engine(call_counts):
    class _Engine:
        def verify(self, root, project_id, finding, ai_result, model, provider, timeout):
            call_counts[finding.title] = call_counts.get(finding.title, 0) + 1
            return (
                ReproductionResult(finding_id=finding.finding_id, status=REPRODUCTION_STATUS_REPRODUCED, reproduced=True, cleanup_status="cleaned_up"),
                Verification(verification_id=f"v-{finding.finding_id}", finding_id=finding.finding_id, status="VERIFIED_BUG", method="reproduction_test"),
            )

    return _Engine


# --- 21: investigation status transitions ---


def test_investigation_row_transitions_running_then_completed(tmp_path, monkeypatch):
    db = Database(db_path=tmp_path / "t.db")
    _minimal_setup(monkeypatch, [])
    _no_git(monkeypatch)
    statuses = []
    original_update = InvestigationRepository.update

    def _tracking_update(self, investigation_id, **fields):
        if "status" in fields:
            statuses.append(fields["status"])
        return original_update(self, investigation_id, **fields)

    monkeypatch.setattr(InvestigationRepository, "update", _tracking_update)

    report = _orchestrator(db).investigate(tmp_path, "proj-1")

    # PARTIAL, not COMPLETED: _minimal_setup's _no_tests() means "tests: no
    # framework detected" is always in unavailable_components here - see
    # test_no_tests_is_reported_as_unavailable in
    # test_project_investigation_orchestrator.py for the same fixture
    # producing the same PARTIAL outcome. What this test actually checks
    # (RUNNING happens before the FINAL status, and that final status is
    # exactly what the report itself reports) holds regardless of which
    # terminal status is reached.
    assert statuses[0] == "RUNNING"
    assert statuses[-1] == report.status == "PARTIAL"


# --- 22: partial investigation ---


def test_partial_investigation_status_is_persisted(tmp_path, monkeypatch):
    db = Database(db_path=tmp_path / "t.db")
    _minimal_setup(monkeypatch, [])  # no _no_git: tmp_path is not a git repo, so git stays genuinely UNAVAILABLE -> PARTIAL

    report = _orchestrator(db).investigate(tmp_path, "proj-1")

    assert report.status == "PARTIAL"
    assert InvestigationRepository(db).get(report.investigation_id)["status"] == "PARTIAL"


# --- 23: failed investigation ---


def test_failed_investigation_status_is_persisted_and_does_not_crash(tmp_path, monkeypatch):
    db = Database(db_path=tmp_path / "t.db")
    _minimal_setup(monkeypatch, [])
    _no_git(monkeypatch)
    monkeypatch.setattr(po.finding_dedup, "deduplicate_findings", lambda findings: (_ for _ in ()).throw(RuntimeError("boom")))

    report = _orchestrator(db).investigate(tmp_path, "proj-1")  # must not raise

    assert report.status == "FAILED"
    row = InvestigationRepository(db).get(report.investigation_id)
    assert row["status"] == "FAILED"
    assert row["investigation_id"] == report.investigation_id  # the row is a coherent, non-corrupt record, not half-written


# --- 24/25/26: re-investigation reuse + git change detection + previous investigation still retrievable ---


def test_reinvestigation_reuses_unchanged_file_but_reinvestigates_changed_file(tmp_path, monkeypatch):
    db = Database(db_path=tmp_path / "t.db")
    findings = [_finding("f-unchanged", severity="critical", file="unchanged.py"), _finding("f-changed", severity="critical", file="changed.py")]
    ai_calls, repro_calls = {}, {}

    _minimal_setup(monkeypatch, findings)
    monkeypatch.setattr(po.git_inspector, "get_current_commit", lambda root: "commit-1")
    monkeypatch.setattr(po.ai_investigator, "investigate", _tracking_ai_investigate(ai_calls))
    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _tracking_reproduction_engine(repro_calls))

    report1 = _orchestrator(db).investigate(tmp_path, "proj-1")
    assert report1.status == "PARTIAL"  # _no_tests() -> "tests: no framework detected" always in unavailable_components here
    assert ai_calls == {"finding f-unchanged": 1, "finding f-changed": 1}

    # --- re-investigation: only changed.py actually changed ---
    monkeypatch.setattr(po.git_inspector, "get_current_commit", lambda root: "commit-2")
    monkeypatch.setattr(po.git_inspector, "get_changed_files", lambda root, frm, to: {"files": [{"path": "changed.py", "status": "modified"}]})

    report2 = _orchestrator(db).investigate(tmp_path, "proj-1", previous_investigation_id=report1.investigation_id)

    assert report2.previous_investigation_id == report1.investigation_id
    by_title = {e.finding.title: e for e in report2.findings}
    assert by_title["finding f-unchanged"].reused_from_investigation_id == report1.investigation_id
    assert by_title["finding f-changed"].reused_from_investigation_id is None

    # reused entry: AI investigation/reproduction were NOT called again
    assert ai_calls["finding f-unchanged"] == 1
    assert repro_calls.get("finding f-unchanged", 0) == 1  # only from report1's run
    # changed entry: re-investigated for real
    assert ai_calls["finding f-changed"] == 2
    assert repro_calls["finding f-changed"] == 2

    # reused verification/reproduction still carries the real prior result
    assert by_title["finding f-unchanged"].verification.status == "VERIFIED_BUG"


def test_previous_investigation_remains_retrievable_unmodified_after_reinvestigation(tmp_path, monkeypatch):
    db = Database(db_path=tmp_path / "t.db")
    findings = [_finding("f-1", severity="critical", file="a.py")]
    _minimal_setup(monkeypatch, findings)
    monkeypatch.setattr(po.git_inspector, "get_current_commit", lambda root: "commit-1")
    monkeypatch.setattr(po.ai_investigator, "investigate", _tracking_ai_investigate({}))
    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _tracking_reproduction_engine({}))

    report1 = _orchestrator(db).investigate(tmp_path, "proj-1")

    monkeypatch.setattr(po.git_inspector, "get_current_commit", lambda root: "commit-2")
    monkeypatch.setattr(po.git_inspector, "get_changed_files", lambda root, frm, to: {"files": []})
    report2 = _orchestrator(db).investigate(tmp_path, "proj-1", previous_investigation_id=report1.investigation_id)

    previous_row = InvestigationRepository(db).get(report1.investigation_id)
    assert previous_row is not None
    assert previous_row["git_commit"] == "commit-1"  # unmodified by the later run
    assert previous_row["status"] == "PARTIAL"  # _no_tests() -> "tests: no framework detected" always in unavailable_components here

    listed = InvestigationRepository(db).list_for_project("proj-1")
    assert {r["investigation_id"] for r in listed} == {report1.investigation_id, report2.investigation_id}


# --- 27: fallback to full investigation when git history can't be trusted ---


def test_reinvestigation_falls_back_to_full_investigation_when_no_previous_git_commit(tmp_path, monkeypatch):
    db = Database(db_path=tmp_path / "t.db")
    findings = [_finding("f-1", severity="critical", file="a.py")]
    ai_calls = {}
    _minimal_setup(monkeypatch, findings)
    _no_git(monkeypatch)  # first run has NO git commit at all
    monkeypatch.setattr(po.ai_investigator, "investigate", _tracking_ai_investigate(ai_calls))
    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _tracking_reproduction_engine({}))

    report1 = _orchestrator(db).investigate(tmp_path, "proj-1")
    assert ai_calls["finding f-1"] == 1

    report2 = _orchestrator(db).investigate(tmp_path, "proj-1", previous_investigation_id=report1.investigation_id)

    assert ai_calls["finding f-1"] == 2  # re-investigated for real - reuse was never even attempted
    assert any("re-investigation" in u for u in report2.unavailable_components)
    assert all(e.reused_from_investigation_id is None for e in report2.findings)


def test_reinvestigation_with_unknown_previous_investigation_id_falls_back_to_full_investigation(tmp_path, monkeypatch):
    db = Database(db_path=tmp_path / "t.db")
    findings = [_finding("f-1", severity="critical", file="a.py")]
    _minimal_setup(monkeypatch, findings)
    _no_git(monkeypatch)
    monkeypatch.setattr(po.ai_investigator, "investigate", _tracking_ai_investigate({}))
    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _tracking_reproduction_engine({}))

    report = _orchestrator(db).investigate(tmp_path, "proj-1", previous_investigation_id="INV-does-not-exist")

    assert report.status in ("COMPLETED", "PARTIAL")  # never FAILED just because the previous id was bad
    assert any("previous_investigation_id" in u for u in report.unavailable_components)
    assert report.findings and report.findings[0].ai_investigation is not None
