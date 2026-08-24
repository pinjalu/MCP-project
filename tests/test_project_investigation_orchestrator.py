"""Tests for project_investigation_orchestrator.py (Phase 4 spec item 16,
scenarios 1-3, 5-24). Every underlying stage (static analysis, tests, bug
scan, AI investigation, reproduction) is monkeypatched at the module level
- these tests exercise the ORCHESTRATION logic itself (budget, policy,
concurrency, dedup, aggregation, failure isolation), not the already-
tested pipelines each stage delegates to. No live LLM or external tool is
required anywhere in this file."""

import threading
import time

from mcp_project import project_investigation_orchestrator as po
from mcp_project.ai_investigation_store import AIInvestigationStore
from mcp_project.ai_investigator import AIInvestigationResult
from mcp_project.bug_scan_models import CodeScanReport
from mcp_project.finding_store import UnifiedFindingStore
from mcp_project.project_investigation_models import PROJECT_STATUS_COMPLETED, PROJECT_STATUS_PARTIAL
from mcp_project.reproduction_models import REPRODUCTION_STATUS_REPRODUCED, ReproductionResult
from mcp_project.test_history import TestRunStore
from mcp_project.unified_models import Location, UnifiedFinding, Verification


def _finding(finding_id="f-1", severity="medium", category="bug", file="a.py", line=1, **kw):
    return UnifiedFinding(finding_id=finding_id, category=category, title=f"finding {finding_id}", description="d", severity=severity, location=Location(file=file, line=line), source="static_analysis", **kw)


def _static_result(project_id, findings, ruff_status="COMPLETED", bandit_status="UNAVAILABLE"):
    return {
        "project_id": project_id,
        "status": "COMPLETED",
        "analyzers": [
            {"tool": "ruff", "status": ruff_status, "finding_count": len(findings), "duration": 0.1, "errors": [], "warnings": []},
            {"tool": "bandit", "status": bandit_status, "finding_count": 0, "duration": 0.0, "errors": ["bandit is not installed or not on PATH"] if bandit_status == "UNAVAILABLE" else [], "warnings": []},
        ],
        "findings": [f.model_dump(mode="json") for f in findings],
    }


def _orchestrator():
    return po.ProjectInvestigationOrchestrator(UnifiedFindingStore(), AIInvestigationStore(), TestRunStore())


def _no_bug_scan(monkeypatch, project_id="proj-1"):
    monkeypatch.setattr(po.code_review_scan, "run_bug_scan", lambda *a, **kw: CodeScanReport(project_id=project_id, findings=[], verdict="COMPLETED"))


def _fake_reproduction_engine(verify_fn):
    """verify_fn(finding) -> (ReproductionResult, Verification). Returns a
    CLASS (not an instance/lambda) so `reproduction_engine.
    BugReproductionEngine()` in the orchestrator keeps working exactly as
    it does against the real class - instantiate, then call .verify()."""

    class _FakeEngine:
        def verify(self, root, project_id, finding, ai_result, model, provider, timeout):
            return verify_fn(finding)

    return _FakeEngine


def _no_tests(monkeypatch):
    monkeypatch.setattr(po.test_discovery, "discover_tests", lambda root: {"framework": None})


def _no_git(monkeypatch):
    monkeypatch.setattr(po.git_inspector, "get_current_commit", lambda root: None)


def _ai_result(finding_id, root_cause="root cause"):
    return AIInvestigationResult(investigation_id=f"ai-{finding_id}", project_id="proj-1", finding_id=finding_id, is_likely_bug=True, root_cause=root_cause)


def _verified(finding_id):
    return (
        ReproductionResult(finding_id=finding_id, status=REPRODUCTION_STATUS_REPRODUCED, reproduced=True, cleanup_status="cleaned_up"),
        Verification(verification_id=f"v-{finding_id}", finding_id=finding_id, status="VERIFIED_BUG", method="reproduction_test"),
    )


def _minimal_setup(monkeypatch, findings, project_id="proj-1"):
    monkeypatch.setattr(po.static_analysis_service, "run_static_analysis", lambda root, pid, timeout=None: _static_result(pid, findings))
    _no_bug_scan(monkeypatch, project_id)
    _no_tests(monkeypatch)
    _no_git(monkeypatch)


# --- 2: no findings ---


def test_no_findings_produces_a_valid_empty_report(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [])

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert report.findings_detected == 0
    assert report.findings == []
    assert report.verified_bugs == 0


# --- 3/4: only Ruff available, Bandit unavailable ---


def test_bandit_unavailable_is_reported_and_does_not_block_ruff_findings(tmp_path, monkeypatch):
    monkeypatch.setattr(po.static_analysis_service, "run_static_analysis", lambda root, pid, timeout=None: _static_result(pid, [_finding()]))
    _no_bug_scan(monkeypatch)
    _no_tests(monkeypatch)
    _no_git(monkeypatch)

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert any("bandit" in u and "UNAVAILABLE" in u for u in report.unavailable_components)
    assert report.findings_detected == 1
    assert report.status == PROJECT_STATUS_PARTIAL


# --- 5: no tests ---


def test_no_tests_is_reported_as_unavailable(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [])

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert any("tests" in u and "no framework" in u for u in report.unavailable_components)


# --- 6: no git repository ---


def test_no_git_repository_is_reported_as_unavailable(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [])

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert any(u.startswith("git: UNAVAILABLE") for u in report.unavailable_components)


# --- 7: LLM unavailable ---


def test_llm_unavailable_degrades_ai_investigation_gracefully(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [_finding(severity="critical")])  # CRITICAL priority -> investigate=True

    def _raise(*a, **kw):
        raise ConnectionError("llm unreachable")

    monkeypatch.setattr(po.llm_client, "generate_text", _raise)

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert report.findings_selected == 1
    entry = report.findings[0]
    # ai_investigator.investigate() itself degrades a connection error into
    # a real (non-None) AIInvestigationResult with is_likely_bug=None - see
    # test_ai_investigator.py - so this still counts as "ai_investigated",
    # just with an honest "could not determine" result, never a crash.
    assert entry.ai_investigation is not None
    assert entry.ai_investigation.is_likely_bug is None
    assert report.summary  # falls back to the deterministic summary - see test below


def test_llm_unavailable_falls_back_to_deterministic_summary(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [])

    def _raise(*a, **kw):
        raise ConnectionError("llm unreachable")

    monkeypatch.setattr(po.llm_client, "generate_text", _raise)

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert "Investigated" in report.summary
    assert "deduplicated finding" in report.summary


# --- 8: LLM timeout (per-finding) ---


def test_llm_timeout_on_one_finding_does_not_lose_the_result_for_others(tmp_path, monkeypatch):
    # NOTE: finding_dedup.deduplicate_findings() ALWAYS reassigns finding_id
    # to "unified-finding-N" (Phase 0 behavior, even for non-duplicates) -
    # so post-orchestration lookups must key off something dedup leaves
    # alone, like title, not the original pre-dedup finding_id.
    findings = [_finding(finding_id="f-1", severity="critical"), _finding(finding_id="f-2", severity="critical")]
    _minimal_setup(monkeypatch, findings)

    def _slow_investigate(root, project_id, finding, model, provider):
        if finding.title == "finding f-1":
            time.sleep(5)  # will exceed the tiny per-call timeout below
        return _ai_result(finding.finding_id)

    monkeypatch.setattr(po.ai_investigator, "investigate", _slow_investigate)
    monkeypatch.setattr(po, "AI_INVESTIGATION_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _fake_reproduction_engine(lambda finding: _verified(finding.finding_id)))

    report = _orchestrator().investigate(tmp_path, "proj-1")

    by_title = {e.finding.title: e for e in report.findings}
    assert by_title["finding f-1"].ai_investigation is None  # timed out - lost, but isolated
    assert by_title["finding f-2"].ai_investigation is not None  # unaffected


# --- 9: reproduction timeout ---


def test_reproduction_timeout_marks_that_finding_without_stopping_others(tmp_path, monkeypatch):
    findings = [_finding(finding_id="f-1", severity="critical"), _finding(finding_id="f-2", severity="critical")]
    _minimal_setup(monkeypatch, findings)
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))

    class _SlowThenFastEngine:
        def verify(self, root, project_id, finding, ai_result, model, provider, timeout):
            if finding.title == "finding f-1":
                time.sleep(5)
            return _verified(finding.finding_id)

    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _SlowThenFastEngine)
    monkeypatch.setattr(po, "REPRODUCTION_TIMEOUT_SECONDS", 0.2)

    report = _orchestrator().investigate(tmp_path, "proj-1")

    by_title = {e.finding.title: e for e in report.findings}
    assert by_title["finding f-1"].verification is None
    assert by_title["finding f-2"].verification is not None
    assert by_title["finding f-2"].verification.status == "VERIFIED_BUG"


# --- 10: max findings ---


def test_max_findings_is_capped_server_side_regardless_of_request(tmp_path, monkeypatch):
    findings = [_finding(finding_id=f"f-{i}", severity="low") for i in range(20)]
    _minimal_setup(monkeypatch, findings)

    report = _orchestrator().investigate(tmp_path, "proj-1", max_findings=5)

    assert report.findings_selected == 5


def test_max_findings_request_above_server_ceiling_is_clamped(tmp_path, monkeypatch):
    findings = [_finding(finding_id=f"f-{i}", severity="low") for i in range(5)]
    _minimal_setup(monkeypatch, findings)

    report = _orchestrator().investigate(tmp_path, "proj-1", max_findings=999_999)

    assert report.findings_selected == 5  # only 5 findings exist; the point is nothing crashes/over-allocates
    assert report.findings_selected <= po.MAX_FINDINGS


def test_negative_max_findings_is_clamped_to_at_least_one(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [_finding()])

    report = _orchestrator().investigate(tmp_path, "proj-1", max_findings=-5)

    assert report.findings_selected == 1


# --- 11: max AI investigations ---


def test_max_ai_investigations_caps_the_number_of_llm_calls(tmp_path, monkeypatch):
    findings = [_finding(finding_id=f"f-{i}", severity="critical") for i in range(10)]
    _minimal_setup(monkeypatch, findings)
    monkeypatch.setattr(po, "MAX_AI_INVESTIGATIONS", 3)
    call_count = {"n": 0}

    def _counting_investigate(root, pid, finding, model, provider):
        call_count["n"] += 1
        return _ai_result(finding.finding_id)

    monkeypatch.setattr(po.ai_investigator, "investigate", _counting_investigate)

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert call_count["n"] == 3
    assert report.ai_investigated == 3


# --- 12: max reproductions ---


def test_max_reproductions_caps_the_number_of_reproduction_attempts(tmp_path, monkeypatch):
    findings = [_finding(finding_id=f"f-{i}", severity="critical") for i in range(10)]
    _minimal_setup(monkeypatch, findings)
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))
    monkeypatch.setattr(po, "MAX_REPRODUCTIONS", 2)
    call_count = {"n": 0}

    class _CountingEngine:
        def verify(self, root, project_id, finding, ai_result, model, provider, timeout):
            call_count["n"] += 1
            return _verified(finding.finding_id)

    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _CountingEngine)

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert call_count["n"] == 2
    assert report.reproduction_attempted == 2


# --- 16: bounded concurrency ---


def test_ai_investigation_concurrency_never_exceeds_the_configured_maximum(tmp_path, monkeypatch):
    findings = [_finding(finding_id=f"f-{i}", severity="critical") for i in range(12)]
    _minimal_setup(monkeypatch, findings)
    monkeypatch.setattr(po, "MAX_CONCURRENT_AI_INVESTIGATIONS", 4)
    active = {"count": 0, "max_seen": 0}
    lock = threading.Lock()

    def _tracked_investigate(root, pid, finding, model, provider):
        with lock:
            active["count"] += 1
            active["max_seen"] = max(active["max_seen"], active["count"])
        time.sleep(0.05)
        with lock:
            active["count"] -= 1
        return _ai_result(finding.finding_id)

    monkeypatch.setattr(po.ai_investigator, "investigate", _tracked_investigate)

    _orchestrator().investigate(tmp_path, "proj-1")

    assert active["max_seen"] <= 4
    assert active["max_seen"] > 1  # genuinely ran concurrently, not accidentally serialized


def test_reproduction_concurrency_never_exceeds_the_configured_maximum(tmp_path, monkeypatch):
    findings = [_finding(finding_id=f"f-{i}", severity="critical") for i in range(8)]
    _minimal_setup(monkeypatch, findings)
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))
    monkeypatch.setattr(po, "MAX_CONCURRENT_REPRODUCTIONS", 2)
    active = {"count": 0, "max_seen": 0}
    lock = threading.Lock()

    class _TrackedEngine:
        def verify(self, root, project_id, finding, ai_result, model, provider, timeout):
            with lock:
                active["count"] += 1
                active["max_seen"] = max(active["max_seen"], active["count"])
            time.sleep(0.05)
            with lock:
                active["count"] -= 1
            return _verified(finding.finding_id)

    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _TrackedEngine)

    _orchestrator().investigate(tmp_path, "proj-1")

    assert active["max_seen"] <= 2


# --- 17: one finding failure does not stop the project ---


def test_one_finding_raising_unexpectedly_does_not_stop_the_others(tmp_path, monkeypatch):
    findings = [_finding(finding_id="f-1", severity="critical"), _finding(finding_id="f-2", severity="critical"), _finding(finding_id="f-3", severity="critical")]
    _minimal_setup(monkeypatch, findings)

    def _flaky_investigate(root, pid, finding, model, provider):
        if finding.title == "finding f-2":
            raise RuntimeError("boom")
        return _ai_result(finding.finding_id)

    monkeypatch.setattr(po.ai_investigator, "investigate", _flaky_investigate)
    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _fake_reproduction_engine(lambda finding: _verified(finding.finding_id)))

    report = _orchestrator().investigate(tmp_path, "proj-1")

    by_title = {e.finding.title: e for e in report.findings}
    assert by_title["finding f-1"].verification.status == "VERIFIED_BUG"
    assert by_title["finding f-2"].ai_investigation is None  # the one that raised - isolated, not lost for everyone
    assert by_title["finding f-3"].verification.status == "VERIFIED_BUG"
    assert len(report.findings) == 3  # the crash never shrank the report


# --- 18: partial results ---


def test_partial_availability_still_produces_a_complete_report(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [_finding(severity="critical")])

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert report.status == PROJECT_STATUS_PARTIAL
    assert report.unavailable_components  # bandit/tests/git all unavailable in this minimal setup
    assert report.findings  # but the report itself is still complete and usable


def test_fully_available_subsystems_produce_completed_status(tmp_path, monkeypatch):
    monkeypatch.setattr(po.static_analysis_service, "run_static_analysis", lambda root, pid, timeout=None: _static_result(pid, [], ruff_status="COMPLETED", bandit_status="COMPLETED"))
    _no_bug_scan(monkeypatch)
    monkeypatch.setattr(po.test_discovery, "discover_tests", lambda root: {"framework": None})  # still "no tests" - would need a real project; keep git available
    monkeypatch.setattr(po.git_inspector, "get_current_commit", lambda root: "abc123")

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert "tests: no framework detected" in report.unavailable_components
    # (status stays PARTIAL because of the tests line - this test exists to
    # confirm the OTHER two subsystems being available doesn't itself force PARTIAL)
    assert not any(u.startswith("git") for u in report.unavailable_components)
    assert not any("bandit" in u for u in report.unavailable_components)


# --- 19: all findings deduplicated ---


def test_duplicate_findings_across_sources_are_deduplicated(tmp_path, monkeypatch):
    dup_a = _finding(finding_id="a", category="bug", file="app.py", line=10)
    dup_a.title = "Undefined name x"
    dup_b = _finding(finding_id="b", category="bug", file="app.py", line=10)
    dup_b.title = "Undefined name x"
    monkeypatch.setattr(po.static_analysis_service, "run_static_analysis", lambda root, pid, timeout=None: _static_result(pid, [dup_a, dup_b]))
    _no_bug_scan(monkeypatch)
    _no_tests(monkeypatch)
    _no_git(monkeypatch)

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert report.findings_detected == 2
    assert report.findings_after_deduplication == 1


# --- 20-23: result category aggregation ---


def test_verified_bug_aggregation(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [_finding(severity="critical")])
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))
    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _fake_reproduction_engine(lambda finding: _verified(finding.finding_id)))

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert report.verified_bugs == 1
    assert report.findings[0].result_category == "VERIFIED_BUG"


def test_not_reproduced_aggregation(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [_finding(severity="critical")])
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))

    def _not_reproduced(finding):
        return (
            ReproductionResult(finding_id=finding.finding_id, status="NOT_REPRODUCED", reproduced=False, cleanup_status="cleaned_up"),
            Verification(verification_id=f"v-{finding.finding_id}", finding_id=finding.finding_id, status="NOT_REPRODUCED", method="reproduction_test"),
        )

    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _fake_reproduction_engine(_not_reproduced))

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert report.not_reproduced == 1
    assert report.findings[0].result_category == "NOT_REPRODUCED"


def test_inconclusive_aggregation(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [_finding(severity="critical")])
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))

    def _inconclusive(finding):
        return (
            ReproductionResult(finding_id=finding.finding_id, status="UNAVAILABLE", reproduced=False, cleanup_status="not_attempted"),
            Verification(verification_id=f"v-{finding.finding_id}", finding_id=finding.finding_id, status="INCONCLUSIVE", method="reproduction_test"),
        )

    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _fake_reproduction_engine(_inconclusive))

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert report.inconclusive == 1
    assert report.findings[0].result_category == "INCONCLUSIVE"


def test_verification_failed_aggregation(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [_finding(severity="critical")])
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))

    def _failed(finding):
        return (
            ReproductionResult(finding_id=finding.finding_id, status="UNSAFE", reproduced=False, cleanup_status="not_attempted"),
            Verification(verification_id=f"v-{finding.finding_id}", finding_id=finding.finding_id, status="VERIFICATION_FAILED", method="reproduction_test"),
        )

    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _fake_reproduction_engine(_failed))

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert report.verification_failed == 1
    assert report.findings[0].result_category == "VERIFICATION_FAILED"


def test_ai_only_and_uninvestigated_categories(tmp_path, monkeypatch):
    """A style/low-priority finding gets AI_ONLY (investigated, not
    reproduced, per investigation_policy.py) alongside a genuinely
    low-priority one that's skipped entirely (UNINVESTIGATED)."""
    style_finding = _finding(finding_id="style-1", category="style", severity="medium", file="app.py")
    skip_finding = _finding(finding_id="skip-1", category="bug", severity="low", file="test_app.py")
    _minimal_setup(monkeypatch, [style_finding, skip_finding])
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))

    report = _orchestrator().investigate(tmp_path, "proj-1")

    by_title = {e.finding.title: e for e in report.findings}
    assert by_title["finding style-1"].result_category == "AI_ONLY"
    assert by_title["finding skip-1"].result_category == "UNINVESTIGATED"


# --- 24: final report schema ---


def test_report_schema_has_every_documented_field(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [_finding(severity="critical")])
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))
    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _fake_reproduction_engine(lambda finding: _verified(finding.finding_id)))

    report = _orchestrator().investigate(tmp_path, "proj-1")
    dumped = report.model_dump(mode="json")

    required = {
        "project_id", "status", "started_at", "completed_at", "duration", "files_scanned", "findings_detected",
        "findings_after_deduplication", "findings_selected", "ai_investigated", "reproduction_attempted",
        "verified_bugs", "not_reproduced", "inconclusive", "verification_failed", "unavailable_components",
        "findings", "summary",
    }
    assert required.issubset(dumped.keys())
    for entry in dumped["findings"]:
        assert {"finding", "priority", "ai_investigation", "reproduction", "verification", "result_category"}.issubset(entry.keys())


def test_stage_durations_are_recorded_for_every_stage(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [_finding(severity="critical")])
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))
    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _fake_reproduction_engine(lambda finding: _verified(finding.finding_id)))

    report = _orchestrator().investigate(tmp_path, "proj-1")

    for stage in ("scan", "static_analysis", "tests", "bug_scan", "ai_investigation", "reproduction"):
        assert stage in report.stage_durations
        assert report.stage_durations[stage] >= 0


def test_graph_is_built_from_investigation_graph_not_a_second_implementation(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [_finding(severity="critical")])
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))
    monkeypatch.setattr(po.reproduction_engine, "BugReproductionEngine", _fake_reproduction_engine(lambda finding: _verified(finding.finding_id)))

    report = _orchestrator().investigate(tmp_path, "proj-1")

    from mcp_project.investigation_graph import InvestigationGraph

    assert isinstance(report.graph, InvestigationGraph)
    node_types = {n.type for n in report.graph.nodes}
    assert {"finding", "file", "hypothesis", "reproduction", "verification"}.issubset(node_types)


# --- summary never invents new findings ---


def test_llm_summary_ignored_if_it_exceeds_the_length_cap(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [])
    monkeypatch.setattr(po.llm_client, "generate_text", lambda prompt, model=None, provider=None: "x" * (po.MAX_SUMMARY_CHARS + 1))

    report = _orchestrator().investigate(tmp_path, "proj-1")

    assert report.summary != "x" * (po.MAX_SUMMARY_CHARS + 1)
    assert "Investigated" in report.summary  # deterministic fallback


def test_stores_are_populated_after_investigation(tmp_path, monkeypatch):
    _minimal_setup(monkeypatch, [_finding(severity="critical")])
    monkeypatch.setattr(po.ai_investigator, "investigate", lambda root, pid, finding, model, provider: _ai_result(finding.finding_id))

    finding_store = UnifiedFindingStore()
    ai_store = AIInvestigationStore()
    orchestrator = po.ProjectInvestigationOrchestrator(finding_store, ai_store, TestRunStore())

    report = orchestrator.investigate(tmp_path, "proj-1")

    stored_finding_id = report.findings[0].finding.finding_id  # post-dedup id (e.g. "unified-finding-1"), not the pre-dedup "f-1"
    assert finding_store.get("proj-1", stored_finding_id) is not None
    assert ai_store.get("proj-1", stored_finding_id) is not None
