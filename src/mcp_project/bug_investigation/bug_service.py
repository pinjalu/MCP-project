"""The Bug Investigation Service - the orchestrator every Step 4 MCP tool
delegates to.

Mirrors test_service.py's role in Step 3: it knows nothing about MCP, it
takes a plain `root: Path` (always obtained by the caller from
ProjectRegistry.get()), and it calls Step 2/3 capabilities directly rather
than reimplementing them:
  - code_search.search_code / symbols.find_symbol  → find_related_code()
  - test_discovery.discover_tests / list_test_cases → find_related_tests()
  - test_service.run_single / get_failure           → _run_related_tests()
  - git_inspector.get_git_log / get_git_commit       → get_recent_code_changes()

investigate() runs every stage in order and stores each result on the
BugInvestigation record (so the individual get_*() tools can later re-read
any single stage). Every stage getter below assumes investigate() already
ran - by design, start_bug_investigation() is synchronous and runs the
whole pipeline in one call, so there is no "call get_bug_context() before
the context exists" state reachable through the MCP tools.
"""

import os
from pathlib import Path

from mcp_project.bug_investigation import bug_context
from mcp_project.code_investigation import code_search, git_inspector, symbols
from mcp_project.core import log_provider
from mcp_project.testing import test_discovery, test_executor, test_service
from mcp_project.bug_investigation.bug_models import BugEvidence, BugInvestigation, BugInvestigationReport, BugInvestigationStore, RootCauseAssessment
from mcp_project.code_investigation.scanner import IGNORED_DIR_NAMES
from mcp_project.testing.test_history import TestRunStore

MAX_RELATED_CODE_RESULTS = 20
MAX_TESTS_TO_RUN = 5
MAX_RECENT_COMMITS = 10


# --- the full pipeline ---


def investigate(
    root: Path,
    project_id: str,
    store: BugInvestigationStore,
    test_run_store: TestRunStore,
    bug_description: str,
    error_message: str | None = None,
    endpoint: str | None = None,
    timestamp: str | None = None,
    environment: str | None = None,
) -> BugInvestigationReport:
    investigation = BugInvestigation(
        investigation_id=store.next_investigation_id(),
        project_id=project_id,
        bug_description=bug_description,
        error_message=error_message,
        endpoint=endpoint,
        timestamp=timestamp,
        environment=environment,
    )

    context = bug_context.extract_context(bug_description, error_message, endpoint)
    investigation.context = context
    investigation.status = "context_identified"

    related_code = find_related_code(root, context["identified_keywords"])
    investigation.related_code = related_code
    investigation.status = "code_found"

    related_code_files = [item["file"] for item in related_code]
    related_tests = find_related_tests(root, context["identified_keywords"], related_code_files)
    investigation.related_tests = related_tests
    investigation.status = "tests_found"

    test_run_results = _run_related_tests(root, project_id, test_run_store, related_tests)

    logs = log_provider.get_error_logs(root, context["identified_keywords"])
    investigation.logs = logs
    investigation.status = "logs_collected"

    recent_changes = get_recent_code_changes(root, related_code_files, context["identified_keywords"])
    investigation.recent_changes = recent_changes
    investigation.status = "git_changes_found"

    timeline = build_timeline(recent_changes, logs, test_run_results)
    investigation.timeline = timeline
    investigation.status = "timeline_built"

    evidence = collect_evidence(related_code, test_run_results, recent_changes, logs)
    investigation.evidence = evidence
    investigation.status = "evidence_collected"

    root_cause = assess_root_cause(test_run_results, recent_changes, logs)
    investigation.root_cause = root_cause
    investigation.status = "root_cause_assessed"

    limitations = _build_limitations(root, related_code, related_tests, logs, root_cause, error_message, endpoint)

    investigation.status = "completed"
    store.save(investigation)

    return BugInvestigationReport(
        investigation_id=investigation.investigation_id,
        project_id=project_id,
        bug_description=bug_description,
        status=investigation.status,
        context=context,
        affected_components=context["possible_components"],
        related_code=related_code,
        related_tests=related_tests,
        errors=logs,
        recent_changes=recent_changes,
        timeline=timeline,
        evidence=evidence,
        root_cause_assessment=root_cause,
        limitations=limitations,
    )


# --- individual stage getters (re-read an already-completed investigation) ---


def get_context(store: BugInvestigationStore, investigation_id: str) -> dict:
    return store.get(investigation_id).context


def get_related_code_for(store: BugInvestigationStore, investigation_id: str) -> list[dict]:
    return store.get(investigation_id).related_code


def get_related_tests_for(store: BugInvestigationStore, investigation_id: str) -> list[dict]:
    return store.get(investigation_id).related_tests


def get_logs_for(store: BugInvestigationStore, investigation_id: str) -> list[dict]:
    return store.get(investigation_id).logs


def get_recent_changes_for(store: BugInvestigationStore, investigation_id: str) -> list[dict]:
    return store.get(investigation_id).recent_changes


def get_timeline_for(store: BugInvestigationStore, investigation_id: str) -> list[dict]:
    return store.get(investigation_id).timeline


# --- stage implementations (each reuses Step 2/3 capabilities) ---


def find_related_code(root: Path, keywords: list[str]) -> list[dict]:
    """Deterministic relevance signals, weakest to strongest:
    content match (+1, "low" alone), filename match or symbol definition
    (+5 each, "high" alone). Never claims a file IS the cause - only that
    it's related evidence."""
    if not keywords:
        return []
    resolved_root = root.resolve()
    scored: dict[str, dict] = {}

    for filename in _walk_all_files(resolved_root):
        lower_name = filename.lower()
        for kw in keywords:
            if kw in lower_name:
                _add_signal(scored, filename, f"filename contains '{kw}'", 5)

    for kw in keywords:
        try:
            matches = code_search.search_code(resolved_root, kw, max_results=20)
        except code_search.CodeSearchError:
            matches = []
        for m in matches:
            _add_signal(scored, m["file"], f"content mentions '{kw}'", 1)

        for symbol_name in {kw, kw.capitalize()}:
            try:
                symbol_matches = symbols.find_symbol(resolved_root, symbol_name)
            except symbols.SymbolAnalysisError:
                symbol_matches = []
            for m in symbol_matches:
                _add_signal(scored, m["file"], f"defines {m['type']} '{symbol_name}'", 5)

    results = []
    for file, data in scored.items():
        if data["score"] >= 5:
            relevance = "high"
        elif data["score"] >= 2:
            relevance = "medium"
        else:
            relevance = "low"
        results.append({"file": file, "reason": "; ".join(data["reasons"]), "relevance": relevance})

    order = {"high": 0, "medium": 1, "low": 2}
    results.sort(key=lambda r: (order[r["relevance"]], r["file"]))
    return results[:MAX_RELATED_CODE_RESULTS]


def find_related_tests(root: Path, keywords: list[str], related_code_files: list[str]) -> list[dict]:
    """A related test is only a LEAD - it is not proof it covers the bug
    until it's actually run (see _run_related_tests / investigate())."""
    discovery = test_discovery.discover_tests(root)
    if discovery["framework"] is None:
        return []

    related_stems = {Path(f).stem.lower() for f in related_code_files if Path(f).stem}
    results = []
    for test_file in discovery["test_files"]:
        lower_test_file = test_file.lower()
        reason = next((f"test file name contains '{kw}'" for kw in keywords if kw in lower_test_file), None)
        if reason is None:
            test_stem = Path(test_file).stem.lower()
            reason = next(
                (f"test file name relates to '{stem}'" for stem in related_stems if stem and stem in test_stem),
                None,
            )
        if reason is None:
            continue

        try:
            cases = test_discovery.list_test_cases(root, test_file)
        except test_discovery.TestDiscoveryError:
            continue
        for case in cases:
            results.append({"file": test_file, "test": case["name"], "reason": reason})

    return results


def get_recent_code_changes(root: Path, related_files: list[str], keywords: list[str], limit: int = MAX_RECENT_COMMITS) -> list[dict]:
    """Composed entirely from Step 2's get_git_log/get_git_commit - no new
    git subprocess logic. Returns [] for a non-git project, never an error -
    a bug investigation should degrade gracefully, not fail outright, just
    because the project has no git history."""
    if git_inspector.get_current_commit(root) is None:
        return []

    try:
        log = git_inspector.get_git_log(root, limit=limit)
    except git_inspector.GitInspectorError:
        return []

    related_files_set = set(related_files)
    keywords_lower = [k.lower() for k in keywords]
    changes = []
    for commit in log["commits"]:
        try:
            detail = git_inspector.get_git_commit(root, commit["hash"])
        except git_inspector.GitInspectorError:
            continue
        relevant = [
            f
            for f in detail["files_changed"]
            if f in related_files_set or any(kw in f.lower() for kw in keywords_lower)
        ]
        if relevant:
            changes.append(
                {
                    "commit": commit["hash"],
                    "author": commit["author"],
                    "message": commit["message"],
                    "date": commit["date"],
                    "files": relevant,
                }
            )
    return changes


def build_timeline(recent_changes: list[dict], logs: list[dict], test_run_results: list[dict]) -> list[dict]:
    """Merges chronological evidence (real timestamps, sorted) with events
    whose ordering we can't actually prove (timestamp=None). The two are
    kept visibly separate in the output rather than silently interleaved,
    so a reader never mistakes an inferred position for an observed one."""
    events = []
    for change in recent_changes:
        events.append(
            {
                "timestamp": change.get("date"),
                "type": "git_commit",
                "description": f"{change['message']} ({change['commit'][:8]})",
            }
        )
    for log in logs:
        events.append({"timestamp": log.get("timestamp"), "type": "log", "description": log["message"]})
    for result in test_run_results:
        event_type = "test_failure" if result["status"] == "failed" else "test_run"
        events.append(
            {"timestamp": result.get("timestamp"), "type": event_type, "description": f"{result['test']} {result['status']}"}
        )

    dated = sorted((e for e in events if e["timestamp"]), key=lambda e: e["timestamp"])
    undated = [e for e in events if not e["timestamp"]]
    return dated + undated


def collect_evidence(related_code: list[dict], test_run_results: list[dict], recent_changes: list[dict], logs: list[dict]) -> list[BugEvidence]:
    evidence = []

    for item in related_code:
        if item["relevance"] == "high":
            evidence.append(
                BugEvidence(type="code", source="code_search", description=f"{item['file']}: {item['reason']}", confidence="possible", file=item["file"])
            )

    for result in test_run_results:
        if result["status"] == "failed":
            evidence.append(
                BugEvidence(
                    type="test", source="test_run", description=f"{result['test']} failed",
                    confidence="likely", file=result["file"], timestamp=result.get("timestamp"),
                )
            )
            if result["failure_file"]:
                evidence.append(
                    BugEvidence(
                        type="stack_trace", source="test_run",
                        description=f"Failure traced to {result['failure_file']}",
                        confidence="likely", file=result["failure_file"],
                    )
                )

    for change in recent_changes:
        for f in change["files"]:
            evidence.append(
                BugEvidence(
                    type="git_commit", source="git", description=f"{f} changed: {change['message']}",
                    confidence="possible", file=f, commit=change["commit"], timestamp=change.get("date"),
                )
            )

    for log in logs:
        evidence.append(
            BugEvidence(type="log", source="log_file", description=log["message"], confidence="possible", timestamp=log.get("timestamp"))
        )

    return evidence


def assess_root_cause(test_run_results: list[dict], recent_changes: list[dict], logs: list[dict]) -> RootCauseAssessment:
    """Deterministic rule - no LLM. See module docstring for the reasoning;
    the bar for "confirmed" is intentionally the hardest to reach."""
    changed_files = {f for change in recent_changes for f in change["files"]}
    failing = [r for r in test_run_results if r["status"] == "failed"]
    passing = [r for r in test_run_results if r["status"] == "passed"]

    candidate_file = failing[0]["failure_file"] if failing else None
    stack_trace_evidence = candidate_file is not None

    commit_for_candidate = None
    commit_evidence = False
    if candidate_file and candidate_file in changed_files:
        commit_evidence = True
        commit_for_candidate = next((c["commit"] for c in recent_changes if candidate_file in c["files"]), None)

    log_evidence = False
    if candidate_file and logs:
        needle = Path(candidate_file).stem.lower()
        log_evidence = any(needle in (log["message"] or "").lower() for log in logs)

    supporting, contradicting = [], []
    if stack_trace_evidence:
        supporting.append(f"{failing[0]['test']} failed, with the failure traced to {candidate_file}")
    if commit_evidence:
        supporting.append(f"{candidate_file} was changed in commit {commit_for_candidate}")
    if log_evidence:
        supporting.append("Application logs show errors related to the same file")
    if not failing and passing:
        contradicting.append(f"{len(passing)} related test(s) were run and passed")

    if stack_trace_evidence and commit_evidence and log_evidence:
        status, confidence = "confirmed", "high"
    elif stack_trace_evidence and commit_evidence:
        status, confidence = "likely", "high"
    elif stack_trace_evidence or changed_files:
        # Either a related test failed (but doesn't correlate with a specific
        # recent commit), OR related files changed recently (but no test
        # confirms it) - either alone is a real lead, just not a strong one.
        status, confidence = "possible", "medium"
    else:
        status, confidence = "unknown", "low"

    if candidate_file:
        candidate_cause = f"Recent change in {candidate_file}"
    elif changed_files:
        candidate_cause = f"Recent changes in: {', '.join(sorted(changed_files))}"
    else:
        candidate_cause = None

    return RootCauseAssessment(
        candidate_cause=candidate_cause,
        supporting_evidence=supporting,
        contradicting_evidence=contradicting,
        confidence=confidence,
        status=status,
    )


# --- internals ---


def _run_related_tests(root: Path, project_id: str, test_run_store: TestRunStore, related_tests: list[dict]) -> list[dict]:
    results = []
    for entry in related_tests[:MAX_TESTS_TO_RUN]:
        try:
            run = test_service.run_single(root, project_id, test_run_store, entry["file"], entry["test"], timeout=30)
        except test_executor.TestExecutionError:
            continue

        failure_file = None
        if run["status"] == "failed":
            failure_file = test_service.get_failure(test_run_store, run["run_id"])["file"]

        results.append(
            {
                "file": entry["file"],
                "test": entry["test"],
                "run_id": run["run_id"],
                "status": run["status"],
                "timestamp": run["timestamp"],
                "failure_file": failure_file,
            }
        )
    return results


def _build_limitations(
    root: Path,
    related_code: list[dict],
    related_tests: list[dict],
    logs: list[dict],
    root_cause: RootCauseAssessment,
    error_message: str | None,
    endpoint: str | None,
) -> list[str]:
    limitations = [
        "Bug context was extracted with keyword heuristics, not natural-language "
        "understanding - identified components/endpoints are leads to check, not confirmed facts."
    ]
    if git_inspector.get_current_commit(root) is None:
        limitations.append("This project is not a git repository (or has no commits yet) - no git history evidence is available.")
    if not logs:
        limitations.append("No log files were found in this project - log-based evidence is unavailable.")
    if len(related_tests) > MAX_TESTS_TO_RUN:
        limitations.append(f"{len(related_tests)} related tests were found; only the first {MAX_TESTS_TO_RUN} were executed.")
    if not related_code:
        limitations.append("No related source code was found from the extracted keywords.")

    has_strong_lead = any(item["relevance"] in ("high", "medium") for item in related_code)
    if not error_message and not endpoint and not has_strong_lead and root_cause.status == "unknown":
        limitations.append(
            "No specific symptom (error message, endpoint, or a strong code match) was found "
            "in this description. If you want a general check of the whole project for bugs or "
            "vulnerabilities rather than investigating one incident, use start_bug_scan_task instead."
        )
    return limitations


def _walk_all_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIR_NAMES]
        for filename in filenames:
            yield (Path(dirpath) / filename).relative_to(root).as_posix()


def _add_signal(scored: dict, file: str, reason: str, weight: int) -> None:
    entry = scored.setdefault(file, {"reasons": [], "score": 0})
    if reason not in entry["reasons"]:
        entry["reasons"].append(reason)
    entry["score"] += weight
