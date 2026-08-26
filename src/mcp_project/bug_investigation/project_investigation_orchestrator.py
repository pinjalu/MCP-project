"""Phase 4: ProjectInvestigationOrchestrator - runs a full project-wide
bug investigation in one call, coordinating everything Phases 0-3 already
built. It does not reimplement any of: static analysis (static_analyzers.py/
static_analysis_service.py), test execution (test_executor.py/
test_service.py), the LLM-based code-review scan (code_review_scan.py), AI
investigation (ai_investigator.py), or reproduction/verification
(reproduction_engine.py) - each stage below is a thin call into the
existing service, wrapped only with the timeout/failure-isolation/budget
bookkeeping this phase specifically adds.

Concurrency model: AI investigation and reproduction each run in their own
bounded ThreadPoolExecutor (MAX_CONCURRENT_AI_INVESTIGATIONS /
MAX_CONCURRENT_REPRODUCTIONS workers - the same bounded-pool pattern
code_review_scan.py already uses for batch review, not a new one). Every
worker's result is collected back on the MAIN thread via
concurrent.futures.as_completed()/future.result() BEFORE anything is
written to finding_store/ai_investigation_store - so even though those
stores now carry a threading.Lock (added this phase, defense in depth),
this orchestrator's own design never actually writes to them from more
than one thread at a time.

Failure isolation is structural, not incidental: every per-finding worker
call is wrapped so an exception (including a future.result() timeout)
downgrades that ONE finding to "no result for this stage", never aborts
the executor or the run - see _run_ai_investigations/_run_reproductions.
Every STAGE (static analysis, tests, git-backed bug scan, AI, reproduction)
is similarly wrapped so one subsystem being unavailable/failing never
stops the others - see investigate()'s own try/except per stage and the
`unavailable_components` list it accumulates.

Budget: MAX_FINDINGS/MAX_AI_INVESTIGATIONS/MAX_REPRODUCTIONS/
MAX_TOTAL_TIME_SECONDS are server-side hard ceilings - investigate_project()
in server.py clamps a caller's max_findings against MAX_FINDINGS, never
trusts it directly (see that tool's own docstring). MAX_TOTAL_TIME_SECONDS
is a deadline checked before starting each stage/before submitting each
unit of concurrent work - once past it, remaining work is skipped (not
force-killed; Python threads can't be forcibly terminated, the same
tradeoff every background-task pattern in this project already accepts),
and the report is still returned with whatever was collected so far.
"""

import concurrent.futures
import time
import uuid
from datetime import datetime
from pathlib import Path

from mcp_project.bug_investigation import ai_investigator, code_review_scan, finding_adapters, finding_dedup, finding_prioritizer, investigation_policy, reproduction_engine
from mcp_project.code_investigation import git_inspector, static_analysis_service
from mcp_project.core import llm_client
from mcp_project.testing import test_discovery, test_service
from mcp_project.bug_investigation.ai_investigation_store import AIInvestigationNotFoundError, AIInvestigationStore
from mcp_project.core.database import dumps_redacted
from mcp_project.bug_investigation.finding_store import UnifiedFindingStore
from mcp_project.bug_investigation.investigation_graph import InvestigationEdge, InvestigationGraph, InvestigationNode
from mcp_project.bug_investigation.investigation_policy import InvestigationDecision
from mcp_project.bug_investigation.project_investigation_models import INVESTIGATION_STATUS_CREATED, INVESTIGATION_STATUS_RUNNING, PROJECT_STATUS_COMPLETED, PROJECT_STATUS_FAILED, PROJECT_STATUS_PARTIAL, RESULT_CATEGORY_AI_ONLY, RESULT_CATEGORY_UNINVESTIGATED, ProjectFindingEntry, ProjectInvestigationReport
from mcp_project.core.repositories.finding_repository import FindingRepository
from mcp_project.core.repositories.investigation_repository import InvestigationRepository
from mcp_project.core.repositories.project_repository import ProjectRepository
from mcp_project.testing.test_history import TestRunStore
from mcp_project.core.time_utils import IST
from mcp_project.bug_investigation.unified_models import UnifiedFinding
from mcp_project.bug_investigation.verification_store import VerificationNotFoundError, VerificationStore

# --- budget (server-side hard ceilings - see module docstring) ---
MAX_FINDINGS = 100
MAX_AI_INVESTIGATIONS = 30
MAX_REPRODUCTIONS = 15
MAX_TOTAL_TIME_SECONDS = 600

# --- bounded concurrency ---
MAX_CONCURRENT_AI_INVESTIGATIONS = 4
MAX_CONCURRENT_REPRODUCTIONS = 2

# --- per-stage timeouts ---
STATIC_ANALYSIS_TIMEOUT_SECONDS = 60
TEST_SUITE_TIMEOUT_SECONDS = 60
BUG_SCAN_TIMEOUT_SECONDS = 120
BUG_SCAN_MAX_FILES = 50  # smaller than code_review_scan.DEFAULT_MAX_FILES (200) - this stage is one of several, not the whole call
AI_INVESTIGATION_TIMEOUT_SECONDS = 90  # per finding
REPRODUCTION_TIMEOUT_SECONDS = 90  # per finding

MAX_SUMMARY_CHARS = 2000
_MAX_SUMMARY_FINDINGS_SHOWN = 30


class ProjectInvestigationOrchestrator:
    def __init__(
        self,
        finding_store: UnifiedFindingStore,
        ai_investigation_store: AIInvestigationStore,
        test_run_store: TestRunStore,
        verification_store: VerificationStore | None = None,
        investigation_repository: InvestigationRepository | None = None,
        finding_repository: FindingRepository | None = None,
        project_repository: ProjectRepository | None = None,
    ) -> None:
        self.finding_store = finding_store
        self.ai_investigation_store = ai_investigation_store
        self.test_run_store = test_run_store
        # Phase 6: verification_store/*_repository are all optional and
        # default to their own real (SQLite-backed) instance when omitted -
        # existing callers (server.py, every Phase 4 test) construct this
        # class with only the first 3 positional args and keep working
        # unchanged; verification_store is needed here (not just by
        # server.py's verify_finding tool) so re-investigation (item 9) can
        # look up a PREVIOUS run's verification to reuse.
        self.verification_store = verification_store if verification_store is not None else VerificationStore()
        self.investigation_repository = investigation_repository if investigation_repository is not None else InvestigationRepository()
        self.finding_repository = finding_repository if finding_repository is not None else FindingRepository()
        self.project_repository = project_repository if project_repository is not None else ProjectRepository()

    def investigate(
        self,
        root: Path,
        project_id: str,
        max_findings: int = MAX_FINDINGS,
        model: str = llm_client.CHAT_MODEL,
        provider: str = llm_client.CHAT_PROVIDER,
        previous_investigation_id: str | None = None,
    ) -> ProjectInvestigationReport:
        max_findings = max(1, min(max_findings, MAX_FINDINGS))  # never trust the caller's value directly - see module docstring
        deadline = time.monotonic() + MAX_TOTAL_TIME_SECONDS
        investigation_id = f"INV-{uuid.uuid4().hex[:16]}"
        report = ProjectInvestigationReport(project_id=project_id, investigation_id=investigation_id, previous_investigation_id=previous_investigation_id)
        stage_durations: dict[str, float] = {}
        unavailable: list[str] = []

        current_commit = self._current_commit_safe(root)
        self._persist_started(project_id, root, investigation_id, previous_investigation_id, current_commit)

        try:
            report.files_scanned = self._scan(root, stage_durations)
            self._check_git(root, unavailable)

            static_findings = self._run_static_analysis(root, project_id, stage_durations, unavailable)
            test_findings = self._run_tests(root, project_id, stage_durations, unavailable)
            bug_scan_findings = self._run_bug_scan(root, project_id, model, provider, deadline, stage_durations, unavailable)

            all_findings = static_findings + test_findings + bug_scan_findings
            report.findings_detected = len(all_findings)
            deduped = finding_dedup.deduplicate_findings(all_findings)
            report.findings_after_deduplication = len(deduped)

            priorities = finding_prioritizer.prioritize_all(deduped)
            ranked = sorted(zip(deduped, priorities), key=lambda fp: -fp[1].score)
            selected = ranked[:max_findings]
            report.findings_selected = len(selected)

            entries = [ProjectFindingEntry(finding=f, priority=p) for f, p in selected]
            decisions = {e.finding.finding_id: investigation_policy.decide(e.finding, e.priority.priority) for e in entries}
            for e in entries:
                e.decision_reason = decisions[e.finding.finding_id].reason

            reused_finding_ids = self._apply_reuse(root, project_id, entries, previous_investigation_id, current_commit, unavailable)

            self._run_ai_investigations(root, project_id, entries, decisions, model, provider, deadline, stage_durations, reused_finding_ids)
            self._run_reproductions(root, project_id, entries, decisions, model, provider, deadline, stage_durations, reused_finding_ids)

            # Store writes happen HERE, after both concurrent phases have
            # fully completed and been collected back onto this (the only)
            # thread - see module docstring.
            self.finding_store.save_batch(project_id, [e.finding for e in entries], investigation_id=investigation_id)
            for e in entries:
                if e.ai_investigation is not None:
                    self.ai_investigation_store.save(project_id, e.ai_investigation, investigation_id=investigation_id)
                if e.reproduction is not None and e.verification is not None:
                    self.verification_store.save(project_id, e.reproduction, e.verification)

            for e in entries:
                e.result_category = _categorize(e)

            report.findings = entries
            report.ai_investigated = sum(1 for e in entries if e.ai_investigation is not None)
            report.reproduction_attempted = sum(1 for e in entries if e.reproduction is not None)
            report.verified_bugs = sum(1 for e in entries if e.verification is not None and e.verification.status == "VERIFIED_BUG")
            report.not_reproduced = sum(1 for e in entries if e.verification is not None and e.verification.status == "NOT_REPRODUCED")
            report.inconclusive = sum(1 for e in entries if e.verification is not None and e.verification.status == "INCONCLUSIVE")
            report.verification_failed = sum(1 for e in entries if e.verification is not None and e.verification.status == "VERIFICATION_FAILED")

            report.unavailable_components = unavailable
            report.stage_durations = stage_durations
            report.graph = _build_graph(project_id, entries)
            report.status = PROJECT_STATUS_PARTIAL if unavailable else PROJECT_STATUS_COMPLETED
            report.summary = self._build_summary(report, model, provider)

            try:
                self.finding_repository.save_findings_with_categories(project_id, investigation_id, entries)
            except Exception as e:
                report.limitations.append(f"could not persist findings for this investigation: {e}")
        except Exception as e:  # the outermost safety net - a bug in orchestration itself must not blow up the MCP call
            report.status = PROJECT_STATUS_FAILED
            report.unavailable_components = unavailable
            report.stage_durations = stage_durations
            report.limitations.append(f"project investigation failed unexpectedly: {e}")

        report.completed_at = datetime.now(IST)
        report.duration = round((report.completed_at - report.started_at).total_seconds(), 3)
        self._persist_finished(project_id, investigation_id, report)
        return report

    # --- Phase 6: persistence (never allowed to raise out of investigate() - a
    # persistence failure must not turn a real investigation result into a
    # server error; see module docstring's failure-isolation discipline,
    # now extended to the DB layer too) ---

    def _current_commit_safe(self, root: Path) -> str | None:
        try:
            return git_inspector.get_current_commit(root)
        except Exception:
            return None

    def _persist_started(self, project_id: str, root: Path, investigation_id: str, previous_investigation_id: str | None, current_commit: str | None) -> None:
        try:
            self.project_repository.upsert(project_id, name=project_id, path=str(root))
            self.investigation_repository.create(investigation_id, project_id, status=INVESTIGATION_STATUS_CREATED, previous_investigation_id=previous_investigation_id)
            self.investigation_repository.update(investigation_id, status=INVESTIGATION_STATUS_RUNNING, git_commit=current_commit, started_at=datetime.now(IST).isoformat())
        except Exception:
            pass  # DB unavailable at start-up must not block the investigation itself - see this method's docstring above

    def _persist_finished(self, project_id: str, investigation_id: str, report: ProjectInvestigationReport) -> None:
        try:
            self.investigation_repository.update(
                investigation_id,
                status=report.status,
                summary=report.summary,
                completed_at=report.completed_at.isoformat() if report.completed_at else None,
                duration=report.duration,
                files_scanned=report.files_scanned,
                findings_detected=report.findings_detected,
                findings_after_deduplication=report.findings_after_deduplication,
                findings_selected=report.findings_selected,
                ai_investigated=report.ai_investigated,
                reproduction_attempted=report.reproduction_attempted,
                verified_bugs=report.verified_bugs,
                not_reproduced=report.not_reproduced,
                inconclusive=report.inconclusive,
                verification_failed=report.verification_failed,
                unavailable_components=dumps_redacted(report.unavailable_components),
                stage_durations=dumps_redacted(report.stage_durations),
                graph_json=dumps_redacted(report.graph.model_dump(mode="json")),
                # The findings/evidence tables (via finding_repository) only
                # hold each finding itself plus result_category/decision_reason
                # - NOT the embedded ai_investigation/reproduction/verification
                # detail each ProjectFindingEntry also carries. report_json is
                # kept whole (including `findings`) so get_investigation's own
                # "report" key stays the single complete record - never
                # includes temp workspace paths, secrets, or env vars (item 6)
                # since ProjectInvestigationReport never carries any of those
                # in the first place.
                report_json=dumps_redacted(report.model_dump(mode="json")),
            )
        except Exception:
            pass  # see _persist_started - never let persistence failure mask a real report

    # --- Phase 6 item 9: re-investigation - reuse previous ai_investigation/
    # verification for findings whose file did not change, per SAFETY > PERFORMANCE
    # (module docstring): any uncertainty about the git comparison falls back to
    # investigating everything selected this run, exactly as a first-time run would ---

    def _apply_reuse(
        self, root: Path, project_id: str, entries: list[ProjectFindingEntry],
        previous_investigation_id: str | None, current_commit: str | None, unavailable: list[str],
    ) -> set[str]:
        if not previous_investigation_id:
            return set()

        previous = None
        try:
            previous = self.investigation_repository.get(previous_investigation_id)
        except Exception:
            previous = None
        if previous is None:
            unavailable.append(f"re-investigation: previous_investigation_id '{previous_investigation_id}' not found - performing a full investigation")
            return set()

        previous_commit = previous.get("git_commit")
        if not previous_commit or not current_commit:
            unavailable.append("re-investigation: git commit unavailable for comparison - performing a full investigation")
            return set()

        try:
            changed_files = {f["path"] for f in git_inspector.get_changed_files(root, previous_commit, current_commit)["files"]}
        except Exception as e:
            unavailable.append(f"re-investigation: could not compare git history ({e}) - performing a full investigation")
            return set()

        try:
            previous_rows = self.finding_repository.list_findings_for_investigation(previous_investigation_id)
        except Exception:
            unavailable.append("re-investigation: could not load previous findings - performing a full investigation")
            return set()

        previous_index: dict[tuple, str] = {}  # fingerprint -> previous finding_id
        for row in previous_rows:
            try:
                previous_finding = UnifiedFinding.model_validate_json(row["finding_json"])
            except Exception:
                continue
            previous_index[_fingerprint(previous_finding)] = previous_finding.finding_id

        reused_finding_ids: set[str] = set()
        for entry in entries:
            finding = entry.finding
            if finding.location.file and finding.location.file in changed_files:
                continue  # file changed since the previous investigation - never safe to reuse, must re-investigate
            previous_finding_id = previous_index.get(_fingerprint(finding))
            if previous_finding_id is None:
                continue  # no matching previous finding - this is new, must be investigated

            try:
                previous_ai = self.ai_investigation_store.get(project_id, previous_finding_id)
            except AIInvestigationNotFoundError:
                continue
            entry.ai_investigation = previous_ai
            entry.reused_from_investigation_id = previous_investigation_id
            try:
                previous_reproduction, previous_verification = self.verification_store.get(project_id, previous_finding_id)
                entry.reproduction = previous_reproduction
                entry.verification = previous_verification
            except VerificationNotFoundError:
                pass
            reused_finding_ids.add(finding.finding_id)

        return reused_finding_ids

    # --- stage 1/2: scan ---

    def _scan(self, root: Path, stage_durations: dict) -> int:
        start = time.monotonic()
        try:
            selected, _skipped = code_review_scan.select_files(root)
            count = len(selected)
        except Exception:
            count = 0
        stage_durations["scan"] = round(time.monotonic() - start, 3)
        return count

    def _check_git(self, root: Path, unavailable: list[str]) -> None:
        """Cheap, read-only reuse of git_inspector.get_current_commit
        (already used by bug_service.py) - reports "git: UNAVAILABLE" the
        same way ruff/bandit/tests report their own unavailability (item
        9's own example list names Git explicitly), never raises for a
        non-git project."""
        try:
            has_git = git_inspector.get_current_commit(root) is not None
        except Exception:
            has_git = False
        if not has_git:
            unavailable.append("git: UNAVAILABLE - not a git repository")

    # --- stage 3: static analysis (ruff/bandit - reused as-is) ---

    def _run_static_analysis(self, root: Path, project_id: str, stage_durations: dict, unavailable: list[str]) -> list[UnifiedFinding]:
        start = time.monotonic()
        try:
            result = static_analysis_service.run_static_analysis(root, project_id, timeout=STATIC_ANALYSIS_TIMEOUT_SECONDS)
        except Exception as e:
            unavailable.append(f"static_analysis: failed - {e}")
            stage_durations["static_analysis"] = round(time.monotonic() - start, 3)
            return []

        for analyzer in result["analyzers"]:
            if analyzer["status"] != "COMPLETED":
                detail = f" - {analyzer['errors'][0]}" if analyzer["errors"] else ""
                unavailable.append(f"{analyzer['tool']}: {analyzer['status']}{detail}")

        stage_durations["static_analysis"] = round(time.monotonic() - start, 3)
        return [UnifiedFinding.model_validate(f) for f in result["findings"]]

    # --- stage 4: existing tests (reused as-is; failures become findings via finding_adapters.from_test_failure) ---

    def _run_tests(self, root: Path, project_id: str, stage_durations: dict, unavailable: list[str]) -> list[UnifiedFinding]:
        start = time.monotonic()
        try:
            discovery = test_discovery.discover_tests(root)
        except test_discovery.TestDiscoveryError as e:
            unavailable.append(f"tests: discovery failed - {e}")
            stage_durations["tests"] = round(time.monotonic() - start, 3)
            return []

        if discovery["framework"] is None:
            unavailable.append("tests: no framework detected")
            stage_durations["tests"] = round(time.monotonic() - start, 3)
            return []

        try:
            run_summary = test_service.run_suite(root, project_id, self.test_run_store, timeout=TEST_SUITE_TIMEOUT_SECONDS)
            run = self.test_run_store.get(run_summary["run_id"])
        except Exception as e:
            unavailable.append(f"tests: execution failed - {e}")
            stage_durations["tests"] = round(time.monotonic() - start, 3)
            return []

        stage_durations["tests"] = round(time.monotonic() - start, 3)
        if run_summary["status"] == "timeout":
            unavailable.append("tests: suite execution timed out")

        findings = []
        for case in run.cases:
            if case.status != "failed":
                continue
            finding = finding_adapters.from_test_failure(run, case)
            if finding is not None:
                findings.append(finding)
        return findings

    # --- stage 5: LLM-based bug scan (reused as-is; cooperative-cancel bounded by the overall deadline) ---

    def _run_bug_scan(
        self, root: Path, project_id: str, model: str, provider: str, deadline: float, stage_durations: dict, unavailable: list[str]
    ) -> list[UnifiedFinding]:
        start = time.monotonic()
        try:
            scan_report = code_review_scan.run_bug_scan(
                root, project_id, model=model, provider=provider, max_files=BUG_SCAN_MAX_FILES,
                should_cancel=lambda: time.monotonic() > deadline,
            )
        except Exception as e:
            unavailable.append(f"bug_scan: failed - {e}")
            stage_durations["bug_scan"] = round(time.monotonic() - start, 3)
            return []

        stage_durations["bug_scan"] = round(time.monotonic() - start, 3)
        if scan_report.verdict == "CANCELLED":
            unavailable.append("bug_scan: cancelled - time budget exceeded")
        return finding_adapters.from_code_scan_report(scan_report)

    # --- stage 9: AI investigation (bounded concurrency, budget-capped, per-finding failure isolation) ---

    def _run_ai_investigations(
        self, root: Path, project_id: str, entries: list[ProjectFindingEntry], decisions: dict[str, InvestigationDecision],
        model: str, provider: str, deadline: float, stage_durations: dict, reused_finding_ids: set[str] = frozenset(),
    ) -> None:
        start = time.monotonic()
        candidates = [
            e for e in entries if decisions[e.finding.finding_id].investigate and e.finding.finding_id not in reused_finding_ids
        ][:MAX_AI_INVESTIGATIONS]

        if candidates and time.monotonic() < deadline:
            # NOT `for future in concurrent.futures.as_completed(futures):
            # future.result(timeout=X)` - as_completed() only YIELDS a
            # future once it's already done, so a per-future timeout
            # applied AFTER that point is a no-op (confirmed the hard way -
            # see the regression tests for this exact bug). Iterating the
            # submitted futures directly and calling .result(timeout=X) on
            # EACH one gives a genuine per-finding deadline: all candidates
            # are already running concurrently (submitted below before any
            # .result() call), so collecting them in this fixed order costs
            # nothing when a later one is already done.
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_AI_INVESTIGATIONS)
            futures = {executor.submit(ai_investigator.investigate, root, project_id, entry.finding, model, provider): entry for entry in candidates}
            for future, entry in futures.items():
                try:
                    entry.ai_investigation = future.result(timeout=AI_INVESTIGATION_TIMEOUT_SECONDS)
                except Exception:
                    entry.ai_investigation = None  # failure isolation (including a timeout) - see module docstring
            # wait=False: a future that already timed out above keeps running
            # in the background (Python threads can't be forcibly killed -
            # see module docstring) - this call must not block returning the
            # report on a straggler whose result nothing will read.
            executor.shutdown(wait=False)

        stage_durations["ai_investigation"] = round(time.monotonic() - start, 3)

    # --- stage 10/11: reproduction + verification (bounded concurrency, budget-capped, per-finding failure isolation) ---

    def _run_reproductions(
        self, root: Path, project_id: str, entries: list[ProjectFindingEntry], decisions: dict[str, InvestigationDecision],
        model: str, provider: str, deadline: float, stage_durations: dict, reused_finding_ids: set[str] = frozenset(),
    ) -> None:
        start = time.monotonic()
        candidates = [
            e for e in entries
            if decisions[e.finding.finding_id].reproduce and e.ai_investigation is not None and e.finding.finding_id not in reused_finding_ids
        ][:MAX_REPRODUCTIONS]

        if candidates and time.monotonic() < deadline:
            # Same fix as _run_ai_investigations - iterate submitted futures
            # directly (not via as_completed()) so .result(timeout=X) is a
            # genuine per-finding deadline, and shut down without waiting
            # for an abandoned straggler.
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REPRODUCTIONS)
            futures = {
                executor.submit(
                    reproduction_engine.BugReproductionEngine().verify,
                    root, project_id, entry.finding, entry.ai_investigation, model, provider, REPRODUCTION_TIMEOUT_SECONDS,
                ): entry
                for entry in candidates
            }
            for future, entry in futures.items():
                try:
                    reproduction, verification = future.result(timeout=REPRODUCTION_TIMEOUT_SECONDS)
                    entry.reproduction = reproduction
                    entry.verification = verification
                except Exception:
                    pass  # failure isolation (including a timeout) - see module docstring
            executor.shutdown(wait=False)

        stage_durations["reproduction"] = round(time.monotonic() - start, 3)

    # --- summary (item 13: deterministic first, LLM optional on top) ---

    def _build_summary(self, report: ProjectInvestigationReport, model: str, provider: str) -> str:
        deterministic = _build_deterministic_summary(report)
        prompt = _build_summary_prompt(report, deterministic)
        try:
            narrative = llm_client.generate_text(prompt, model=model, provider=provider)
        except (ConnectionError, LookupError):
            return deterministic
        narrative = narrative.strip()
        if not narrative or len(narrative) > MAX_SUMMARY_CHARS:
            return deterministic
        return narrative


# --- pure helpers ---


def _fingerprint(finding: UnifiedFinding) -> tuple:
    """A deterministic, non-LLM way to recognize "the same finding" across
    two SEPARATE investigation runs, for re-investigation reuse (item 9).
    finding_id itself can't be used for this: finding_dedup.py restarts
    numbering at "unified-finding-1" every run (see finding_repository.py's
    own docstring), so the SAME finding_id string in two different runs is
    not reliably the same finding. (file, line, category, title) is what
    every adapter already derives deterministically from the underlying
    tool/finding, so two runs over the SAME unchanged file+ruff-rule+line
    naturally produce the same fingerprint without any new bookkeeping."""
    return (finding.location.file, finding.location.line, finding.category, finding.title)


def _categorize(entry: ProjectFindingEntry) -> str:
    if entry.verification is not None:
        return entry.verification.status  # VERIFIED_BUG | NOT_REPRODUCED | INCONCLUSIVE | VERIFICATION_FAILED - Phase 3's own values, reused verbatim
    if entry.ai_investigation is not None:
        return RESULT_CATEGORY_AI_ONLY
    return RESULT_CATEGORY_UNINVESTIGATED


def _build_deterministic_summary(report: ProjectInvestigationReport) -> str:
    parts = [
        f"Investigated {report.findings_selected} of {report.findings_after_deduplication} deduplicated finding(s) "
        f"({report.findings_detected} detected before deduplication) in project '{report.project_id}'.",
        f"AI-investigated: {report.ai_investigated}. Reproduction attempted: {report.reproduction_attempted}.",
        f"Verified bugs: {report.verified_bugs}. Not reproduced: {report.not_reproduced}. "
        f"Inconclusive: {report.inconclusive}. Verification failed: {report.verification_failed}.",
    ]
    if report.unavailable_components:
        parts.append("Unavailable: " + "; ".join(report.unavailable_components) + ".")
    return " ".join(parts)


def _build_summary_prompt(report: ProjectInvestigationReport, deterministic_summary: str) -> str:
    shown = report.findings[:_MAX_SUMMARY_FINDINGS_SHOWN]
    finding_lines = "\n".join(f"- [{e.result_category}] {e.finding.title} ({e.finding.location.file or 'no location'})" for e in shown)
    return (
        "Write a short (3-6 sentence), plain-text, human-readable summary of this project bug "
        "investigation for a developer who has not seen the details yet.\n\n"
        f"DETERMINISTIC SUMMARY (the ground truth - do not contradict it):\n{deterministic_summary}\n\n"
        f"FINDINGS (first {len(shown)} of {len(report.findings)}):\n{finding_lines or '(none)'}\n\n"
        "RULES: Only describe what is listed above. NEVER invent a finding, count, file, or verdict "
        "that is not already present here. Plain text only - no markdown, no JSON, no code fences."
    )


def _build_graph(project_id: str, entries: list[ProjectFindingEntry]) -> InvestigationGraph:
    graph = InvestigationGraph()
    for entry in entries:
        finding = entry.finding
        finding_node = InvestigationNode(id=f"finding:{finding.finding_id}", type="finding", label=finding.title, project_id=project_id)
        graph.add_node(finding_node)

        if finding.location.file:
            file_node = InvestigationNode(id=f"file:{finding.location.file}", type="file", label=finding.location.file, project_id=project_id)
            graph.add_node(file_node)
            graph.add_edge(
                InvestigationEdge(source=finding_node.id, target=file_node.id, relationship="located_in", evidence_ids=[e.id for e in finding.evidence if e.id])
            )

        for test in finding.related_tests:
            test_node = InvestigationNode(id=f"test:{test}", type="test", label=test, project_id=project_id)
            graph.add_node(test_node)
            graph.add_edge(InvestigationEdge(source=finding_node.id, target=test_node.id, relationship="tested_by"))

        for commit in finding.related_commits:
            commit_node = InvestigationNode(id=f"commit:{commit}", type="commit", label=commit[:12], project_id=project_id)
            graph.add_node(commit_node)
            graph.add_edge(InvestigationEdge(source=finding_node.id, target=commit_node.id, relationship="changed_by"))

        if entry.ai_investigation is None:
            continue
        hypothesis_node = InvestigationNode(
            id=f"hypothesis:{finding.finding_id}", type="hypothesis", label=entry.ai_investigation.root_cause or "AI hypothesis", project_id=project_id
        )
        graph.add_node(hypothesis_node)
        graph.add_edge(InvestigationEdge(source=finding_node.id, target=hypothesis_node.id, relationship="investigated_by"))

        if entry.reproduction is None:
            continue
        reproduction_node = InvestigationNode(id=f"reproduction:{finding.finding_id}", type="reproduction", label=entry.reproduction.status, project_id=project_id)
        graph.add_node(reproduction_node)
        graph.add_edge(InvestigationEdge(source=hypothesis_node.id, target=reproduction_node.id, relationship="reproduced_by"))

        if entry.verification is None:
            continue
        verification_node = InvestigationNode(id=f"verification:{finding.finding_id}", type="verification", label=entry.verification.status, project_id=project_id)
        graph.add_node(verification_node)
        graph.add_edge(InvestigationEdge(source=reproduction_node.id, target=verification_node.id, relationship="verified_by"))

    return graph
