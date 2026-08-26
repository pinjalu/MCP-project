"""MCP server entry point and tool definitions.

Tool functions here stay thin: they parse arguments and delegate to
ProjectRegistry (project management) or the investigation modules
(code_search, file_reader, symbols, git_inspector), which own the real
logic. Every tool that touches a project's files gets that project's path
from ProjectRegistry.get() and nowhere else - that's what keeps every tool,
old and new, isolated to exactly the project it was asked about.
"""

import json
import threading
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from mcp_project.bug_investigation import ai_investigator, bug_service, code_review_scan, fix_verification_engine, project_investigation_orchestrator, reproduction_engine
from mcp_project.code_investigation import code_search, file_reader, git_inspector, static_analysis_service, symbols
from mcp_project.connectors import github_connector, messaging_service
from mcp_project.core import llm_client
from mcp_project.ml_investigation import ml_service
from mcp_project.testing import qa_orchestrator, test_authoring, test_service
from mcp_project.bug_investigation.ai_investigation_store import AIInvestigationStore
from mcp_project.bug_investigation.bug_models import BugInvestigationStore
from mcp_project.connectors.connector_store import ConnectorStore
from mcp_project.code_investigation.detectors import build_profile
from mcp_project.bug_investigation.finding_store import UnifiedFindingStore
from mcp_project.bug_investigation.investigation_engine import InvestigationEngine
from mcp_project.bug_investigation.investigation_models import InvestigationStore
from mcp_project.testing.qa_task_store import QATaskStore
from mcp_project.core.registry import ProjectRegistry
from mcp_project.core.repositories.finding_repository import FindingRepository
from mcp_project.core.repositories.investigation_repository import InvestigationRepository
from mcp_project.code_investigation.scanner import ProjectScanner
from mcp_project.testing.test_history import TestRunStore
from mcp_project.bug_investigation.unified_models import UnifiedFinding
from mcp_project.bug_investigation.verification_store import VerificationStore

MAX_STATUS_WAIT_SECONDS = 300


def _get_task_status_with_wait(store: QATaskStore, task_id: str, wait_seconds: int) -> dict:
    """Blocks (polling the in-memory store once a second) until the task
    leaves "running" or wait_seconds elapses, then returns its current
    state - lets a caller get the FINAL result in ONE tool call instead of
    many rapid short polls, each of which is a full LLM round-trip from a
    chat loop that returns instantly regardless of whether the task is
    actually any closer to done. Still returns promptly for an
    already-finished task (wait_seconds is a ceiling, not a fixed delay),
    and still honestly returns a "running" state if the ceiling is reached
    first - never fabricates completion."""
    deadline = time.monotonic() + wait_seconds
    task = store.get(task_id)  # validates task_id up front - raises immediately if unknown
    while task.status == "running" and time.monotonic() < deadline:
        time.sleep(1)
        task = store.get(task_id)
    return task.model_dump(mode="json")


def _investigation_summary(row: dict) -> dict:
    """Phase 6: shapes an investigations-table row (a plain dict from
    InvestigationRepository - see that module) into the JSON-safe summary
    list_investigations/get_investigation return. Deliberately excludes
    graph_json/report_json (large, and report_json duplicates what
    get_investigation's own "report"/"findings" keys already expose) -
    list_investigations is meant to stay a lightweight index."""
    return {
        "investigation_id": row["investigation_id"],
        "project_id": row["project_id"],
        "status": row["status"],
        "summary": row.get("summary"),
        "previous_investigation_id": row.get("previous_investigation_id"),
        "git_commit": row.get("git_commit"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "started_at": row.get("started_at"),
        "completed_at": row.get("completed_at"),
        "duration": row.get("duration"),
        "files_scanned": row.get("files_scanned"),
        "findings_detected": row.get("findings_detected"),
        "findings_after_deduplication": row.get("findings_after_deduplication"),
        "findings_selected": row.get("findings_selected"),
        "ai_investigated": row.get("ai_investigated"),
        "reproduction_attempted": row.get("reproduction_attempted"),
        "verified_bugs": row.get("verified_bugs"),
        "not_reproduced": row.get("not_reproduced"),
        "inconclusive": row.get("inconclusive"),
        "verification_failed": row.get("verification_failed"),
        "unavailable_components": json.loads(row["unavailable_components"]) if row.get("unavailable_components") else [],
    }


def create_server(
    registry: ProjectRegistry | None = None,
    test_run_store: TestRunStore | None = None,
    bug_investigation_store: BugInvestigationStore | None = None,
    investigation_store: InvestigationStore | None = None,
    connector_store: ConnectorStore | None = None,
    qa_task_store: QATaskStore | None = None,
    bug_scan_task_store: QATaskStore | None = None,
    finding_store: UnifiedFindingStore | None = None,
    ai_investigation_store: AIInvestigationStore | None = None,
    verification_store: VerificationStore | None = None,
    investigation_repository: InvestigationRepository | None = None,
    finding_repository: FindingRepository | None = None,
) -> MCPServer:
    """Build the MCP server and wire its tools to a ProjectRegistry and the
    stores each investigation layer needs.

    All are passed in (instead of always creating fresh globals inside this
    function) so tests can supply their own isolated instances instead of
    sharing state across every test. The Step 6 InvestigationEngine is built
    on top of the SAME registry/test_run_store/bug_investigation_store every
    other tool uses - a bug sub-investigation triggered through the new
    investigate() tool shows up in get_bug_context() etc. too, exactly as if
    start_bug_investigation() had been called directly.
    """
    registry = registry if registry is not None else ProjectRegistry()
    test_run_store = test_run_store if test_run_store is not None else TestRunStore()
    bug_investigation_store = bug_investigation_store if bug_investigation_store is not None else BugInvestigationStore()
    investigation_store = investigation_store if investigation_store is not None else InvestigationStore()
    connector_store = connector_store if connector_store is not None else ConnectorStore()
    qa_task_store = qa_task_store if qa_task_store is not None else QATaskStore()
    bug_scan_task_store = bug_scan_task_store if bug_scan_task_store is not None else QATaskStore(id_prefix="bug-scan-task")
    finding_store = finding_store if finding_store is not None else UnifiedFindingStore()
    ai_investigation_store = ai_investigation_store if ai_investigation_store is not None else AIInvestigationStore()
    verification_store = verification_store if verification_store is not None else VerificationStore()
    # Phase 6: shared repositories - same instances the stores above and
    # ProjectInvestigationOrchestrator use, so investigate_project's writes
    # and list_investigations/get_investigation/get_finding_history's reads
    # (and verify_fix's fix persistence) all see the same on-disk database.
    investigation_repository = investigation_repository if investigation_repository is not None else InvestigationRepository()
    finding_repository = finding_repository if finding_repository is not None else FindingRepository()
    engine = InvestigationEngine(registry, test_run_store, bug_investigation_store, investigation_store)
    scanner = ProjectScanner()
    mcp = MCPServer("mcp-project")

    @mcp.tool()
    def register_project(path: str, project_id: str | None = None) -> dict:
        """Register a project so it can be referenced by its project_id in later
        tool calls. `path` is either a local folder path, or an https:// git
        repository URL (GitHub, GitLab, Bitbucket, or self-hosted) - a URL is
        cloned into a local cache first, then treated identically to a local
        folder by every other tool. Re-registering the same URL later reuses
        the existing clone and pulls the latest changes rather than
        re-cloning from scratch."""
        project = registry.register(path, project_id=project_id)
        return project.model_dump(mode="json")

    @mcp.tool()
    def list_projects() -> list[dict]:
        """List every project currently registered with this server."""
        return [project.model_dump(mode="json") for project in registry.list()]

    @mcp.tool()
    def get_project(project_id: str) -> dict:
        """Get the details of a single registered project by its project_id."""
        project = registry.get(project_id)
        return project.model_dump(mode="json")

    @mcp.tool()
    def remove_project(project_id: str) -> dict:
        """Un-register a project by its project_id. Does not delete any files on disk."""
        project = registry.remove(project_id)
        return project.model_dump(mode="json")

    @mcp.tool()
    def scan_project(project_id: str) -> dict:
        """Scan a registered project for well-known marker files (e.g. pyproject.toml,
        package.json, .git). Read-only: only checks filenames, never reads file
        contents and never executes any code from the project."""
        project = registry.get(project_id)
        markers = scanner.find_markers(Path(project.path))
        return {"project_id": project.project_id, "root": project.path, "markers_found": markers}

    @mcp.tool()
    def get_project_structure(project_id: str, max_depth: int = 3) -> dict:
        """Get a bounded directory-tree view of a registered project. max_depth
        controls how many folder levels deep to describe (1-6)."""
        if not 1 <= max_depth <= 6:
            raise ValueError("max_depth must be between 1 and 6")

        project = registry.get(project_id)
        structure = scanner.build_structure(Path(project.path), max_depth=max_depth)
        return {"project_id": project.project_id, "root": project.path, "structure": structure}

    @mcp.tool()
    def get_project_profile(project_id: str) -> dict:
        """Build a profile of a registered project (languages, test frameworks, git,
        ML tools, Docker usage) by scanning for marker files and interpreting them.
        Read-only static discovery: no project code is ever executed."""
        project = registry.get(project_id)
        markers = scanner.find_markers(Path(project.path))
        profile = build_profile(project.project_id, markers)
        return profile.model_dump(mode="json")

    @mcp.tool()
    def search_code(project_id: str, query: str, max_results: int = 100) -> dict:
        """Search for a text query inside a registered project's files. Returns
        matching file paths, line numbers, and line text. Read-only: skips binary
        files, ignored directories (node_modules, .git, ...), and secret-looking
        files (.env, *.pem, ...)."""
        if not 1 <= max_results <= code_search.MAX_RESULTS_CAP:
            raise ValueError(f"max_results must be between 1 and {code_search.MAX_RESULTS_CAP}")

        project = registry.get(project_id)
        matches = code_search.search_code(Path(project.path), query, max_results=max_results)
        return {"project_id": project.project_id, "query": query, "matches": matches}

    @mcp.tool()
    def read_project_file(project_id: str, file_path: str) -> dict:
        """Read a single file's contents from inside a registered project. The
        file_path must resolve to a location inside the project - path traversal
        (e.g. '../../.env') and secret-looking files are rejected."""
        project = registry.get(project_id)
        return file_reader.read_project_file(Path(project.path), file_path)

    @mcp.tool()
    def find_symbol(project_id: str, symbol: str) -> dict:
        """Find Python class/function/method DEFINITIONS matching a symbol name,
        using static AST analysis (no code execution). Python only."""
        project = registry.get(project_id)
        matches = symbols.find_symbol(Path(project.path), symbol)
        return {"project_id": project.project_id, "symbol": symbol, "matches": matches}

    @mcp.tool()
    def find_references(project_id: str, symbol: str) -> dict:
        """Find places a Python symbol is USED (referenced), using static AST
        analysis (no code execution). Python only; does not resolve imports or
        attribute chains like self.x.y()."""
        project = registry.get(project_id)
        references = symbols.find_references(Path(project.path), symbol)
        return {"project_id": project.project_id, "symbol": symbol, "references": references}

    @mcp.tool()
    def get_git_status(project_id: str) -> dict:
        """Get the working tree status (branch, modified/untracked/staged/deleted
        files) of a registered project's git repository."""
        project = registry.get(project_id)
        return git_inspector.get_git_status(Path(project.path))

    @mcp.tool()
    def get_git_log(project_id: str, limit: int = 10) -> dict:
        """Get recent commit history (hash, author, date, message) for a
        registered project's git repository, newest first."""
        if not 1 <= limit <= git_inspector.MAX_LOG_LIMIT:
            raise ValueError(f"limit must be between 1 and {git_inspector.MAX_LOG_LIMIT}")

        project = registry.get(project_id)
        return git_inspector.get_git_log(Path(project.path), limit=limit)

    @mcp.tool()
    def get_git_commit(project_id: str, commit_hash: str) -> dict:
        """Get metadata for a single commit: author, date, message, changed
        files, insertions and deletions."""
        project = registry.get(project_id)
        return git_inspector.get_git_commit(Path(project.path), commit_hash)

    @mcp.tool()
    def get_git_diff(project_id: str, commit_hash: str) -> dict:
        """Get the diff introduced by a single commit. Large diffs are truncated
        (see the 'truncated' flag in the response)."""
        project = registry.get(project_id)
        return git_inspector.get_git_diff(Path(project.path), commit_hash)

    @mcp.tool()
    def get_changed_files(project_id: str, from_commit: str, to_commit: str) -> dict:
        """List files that changed between two commits, with each file's status
        (added/modified/deleted/renamed/copied)."""
        project = registry.get(project_id)
        return git_inspector.get_changed_files(Path(project.path), from_commit, to_commit)

    # --- Step 3: Test Discovery ---

    @mcp.tool()
    def discover_tests(project_id: str) -> dict:
        """Discover a registered project's testing setup: which framework it
        uses (pytest/unittest/Jest) and which files contain tests. Includes
        tests_detected, confidence (high/medium/low), and evidence (why that
        framework was picked - declared dependency, config file, etc) - never
        a silent guess. Read-only - never runs anything."""
        project = registry.get(project_id)
        return test_service.discover(Path(project.path))

    @mcp.tool()
    def list_test_files(project_id: str) -> dict:
        """List every discovered test file in a registered project."""
        project = registry.get(project_id)
        return {"test_files": test_service.list_files(Path(project.path))}

    @mcp.tool()
    def list_test_cases(project_id: str, test_file: str) -> dict:
        """List the individual test cases (name, line, enclosing class) inside
        one test file, using static analysis (Python AST / heuristic Jest scan)."""
        project = registry.get(project_id)
        return test_service.list_cases(Path(project.path), test_file)

    @mcp.tool()
    def get_test_case(project_id: str, test_file: str, test_name: str) -> dict:
        """Get one test case's location, framework, and (size-limited) source code."""
        project = registry.get(project_id)
        return test_service.get_case(Path(project.path), test_file, test_name)

    @mcp.tool()
    def write_test_file(project_id: str, test_file: str, content: str) -> dict:
        """Create or update a test file inside a registered project. test_file
        must look like a test file name (e.g. 'test_foo.py', 'foo_test.py',
        'foo.test.js', 'foo.spec.js') - this tool refuses anything else, so it
        can never overwrite real source code. Use this to add coverage for a
        file that has none: read the source with read_project_file, write a
        matching test with this tool (follow the project's existing framework
        and conventions - check discover_tests/list_test_files first), then
        actually run it with run_test_file and report the real result. Never
        claim a test passes without running it."""
        project = registry.get(project_id)
        return test_authoring.write_test_file(Path(project.path), test_file, content)

    # --- Step 3: Test Execution ---

    @mcp.tool()
    def run_test(project_id: str, test_file: str, test_name: str, timeout: int = 60) -> dict:
        """Run ONE specific test as a real subprocess and capture a structured
        result. Executes real project code - scoped to the registered project,
        with a timeout, no shell, no source changes. If the project declares
        dependencies (requirements.txt/pyproject.toml/package.json) but has no
        environment set up yet, installs them ONCE into a .venv/ or
        node_modules/ inside the project itself (see the 'environment_setup'
        field in the response) - later calls reuse it rather than reinstalling."""
        if not 1 <= timeout <= test_service.MAX_TIMEOUT_SECONDS:
            raise ValueError(f"timeout must be between 1 and {test_service.MAX_TIMEOUT_SECONDS}")

        project = registry.get(project_id)
        return test_service.run_single(Path(project.path), project.project_id, test_run_store, test_file, test_name, timeout=timeout)

    @mcp.tool()
    def run_test_file(project_id: str, test_file: str, timeout: int = 60) -> dict:
        """Run every test in one file and capture a structured summary.
        Installs the project's declared dependencies first if none are set up
        yet (see run_test's docstring) - only once, reused afterward."""
        if not 1 <= timeout <= test_service.MAX_TIMEOUT_SECONDS:
            raise ValueError(f"timeout must be between 1 and {test_service.MAX_TIMEOUT_SECONDS}")

        project = registry.get(project_id)
        return test_service.run_file(Path(project.path), project.project_id, test_run_store, test_file, timeout=timeout)

    @mcp.tool()
    def run_test_suite(project_id: str, timeout: int = 60) -> dict:
        """Run the registered project's whole discovered test suite.
        Installs the project's declared dependencies first if none are set up
        yet (see run_test's docstring) - only once, reused afterward."""
        if not 1 <= timeout <= test_service.MAX_TIMEOUT_SECONDS:
            raise ValueError(f"timeout must be between 1 and {test_service.MAX_TIMEOUT_SECONDS}")

        project = registry.get(project_id)
        return test_service.run_suite(Path(project.path), project.project_id, test_run_store, timeout=timeout)

    # --- Step 3: Test Output & Failure Analysis ---

    @mcp.tool()
    def get_test_output(project_id: str, run_id: str, max_chars: int = 20000) -> dict:
        """Get the captured stdout/stderr for a previous test run, size-limited."""
        registry.get(project_id)  # validates project_id even though output is looked up by run_id
        return test_service.get_output(test_run_store, run_id, max_chars=max_chars)

    @mcp.tool()
    def get_test_failure(project_id: str, run_id: str) -> dict:
        """Get structured failure info (exception type, message, file, line) for
        a previous test run - parsed from the run's captured output."""
        registry.get(project_id)
        return test_service.get_failure(test_run_store, run_id)

    @mcp.tool()
    def get_stack_trace(project_id: str, run_id: str) -> dict:
        """Get parsed stack-trace frames (file, line, function) for a previous
        failing test run."""
        registry.get(project_id)
        return test_service.get_stack_trace(test_run_store, run_id)

    # --- Step 3: Test History ---

    @mcp.tool()
    def get_test_history(project_id: str, test_name: str) -> dict:
        """Get every run of a given test THIS server has actually executed and
        recorded. Never invents history that wasn't observed."""
        registry.get(project_id)
        return test_service.get_history(test_run_store, project_id, test_name)

    @mcp.tool()
    def compare_test_runs(project_id: str, run_id_a: str, run_id_b: str) -> dict:
        """Compare two recorded test runs: status, commit, and (if both runs
        have commit info) which files changed between them."""
        project = registry.get(project_id)
        return test_service.compare_runs(test_run_store, Path(project.path), run_id_a, run_id_b)

    # --- Step 3: The full investigation ---

    @mcp.tool()
    def investigate_test_failure(project_id: str, test_file: str, test_name: str, timeout: int = 60) -> dict:
        """Run a test and, if it fails, investigate why: parse the failure,
        connect it to source code and recent git history, compare against the
        last known passing run, and return evidence-backed results with a
        deterministic confidence level (never an invented root cause). Also
        classifies the failure as TEST_FAILURE / APPLICATION_FAILURE /
        ENVIRONMENT_FAILURE / DEPENDENCY_FAILURE / UNKNOWN, with its own
        evidence - deterministic, no LLM."""
        if not 1 <= timeout <= test_service.MAX_TIMEOUT_SECONDS:
            raise ValueError(f"timeout must be between 1 and {test_service.MAX_TIMEOUT_SECONDS}")

        project = registry.get(project_id)
        result = test_service.investigate(
            Path(project.path), project.project_id, test_run_store, test_file, test_name, timeout=timeout
        )
        return result.model_dump(mode="json")

    # --- AI QA/Test Engineer: the automatic testing workflow ---

    @mcp.tool()
    def test_project(
        project_id: str,
        generate_missing_tests: bool = True,
        max_generated_tests: int = 10,
        dry_run: bool = False,
        timeout: int = 60,
        model: str = llm_client.DEFAULT_MODEL,
        provider: str = llm_client.PROVIDER_OLLAMA,
    ) -> dict:
        """The full AI QA/Test Engineer workflow in one call: detect the test
        framework with evidence, run any existing tests, analyze source code
        for untested functions/routes and prioritize the gaps, and - unless
        dry_run or generate_missing_tests=False - generate, validate, run,
        and (if a generated test is itself wrong) self-correct tests for the
        highest-priority gaps, via a real call to an LLM. Generated tests are
        always written to a dedicated generated/ subfolder, never mixed with
        or overwriting human-authored tests, and application source code is
        never modified - only reported on.
        Returns a full QAReport: what was found, tested, generated, passed,
        failed, and what remains unknown. Never claims a project is "fully
        tested" - dry_run=True skips generation/execution for a quick,
        read-only analysis first. If the default cloud model is being rate-
        limited (HTTP 429), pass model to a locally-pulled model instead
        (one without a ':cloud' suffix, e.g. 'qwen2.5:3b' if you have it
        pulled) - local models never hit that limit. provider stays
        'ollama' for ANY Ollama-hosted model - local (e.g. 'qwen2.5:3b') or
        Ollama's own cloud-proxied ones (e.g. 'minimax-m3:cloud', needs a
        working `ollama signin` session on the server). For a direct cloud
        API instead, pass provider='openai' (a real OpenAI model name, e.g.
        'gpt-4o-mini' - requires OPENAI_API_KEY), provider='grok' (a real
        xAI model name, e.g. 'grok-4.6' - requires XAI_API_KEY), or
        provider='groq' (a real Groq-hosted model name, e.g.
        'openai/gpt-oss-120b' - requires GROQ_API_KEY; note Groq is a
        DIFFERENT service from Grok/xAI, despite the similar name). If
        the user asks for a specific model/provider, honor it - it's independent of whatever
        model is driving this chat conversation."""
        if not 1 <= timeout <= test_service.MAX_TIMEOUT_SECONDS:
            raise ValueError(f"timeout must be between 1 and {test_service.MAX_TIMEOUT_SECONDS}")
        if max_generated_tests < 0:
            raise ValueError("max_generated_tests must not be negative")
        if provider not in (llm_client.PROVIDER_OLLAMA, llm_client.PROVIDER_OPENAI, llm_client.PROVIDER_GROK, llm_client.PROVIDER_GROQ):
            raise ValueError(
                f"provider must be '{llm_client.PROVIDER_OLLAMA}', '{llm_client.PROVIDER_OPENAI}', "
                f"'{llm_client.PROVIDER_GROK}', or '{llm_client.PROVIDER_GROQ}', got '{provider}'"
            )

        project = registry.get(project_id)
        report = qa_orchestrator.run_qa_workflow(
            Path(project.path),
            project.project_id,
            test_run_store,
            generate_missing_tests=generate_missing_tests,
            max_generated_tests=max_generated_tests,
            dry_run=dry_run,
            timeout=timeout,
            model=model,
            provider=provider,
        )
        return report.model_dump()

    @mcp.tool()
    def start_qa_task(
        project_id: str,
        generate_missing_tests: bool = True,
        max_generated_tests: int = 10,
        dry_run: bool = False,
        timeout: int = 60,
        model: str = llm_client.DEFAULT_MODEL,
        provider: str = llm_client.PROVIDER_OLLAMA,
    ) -> dict:
        """Starts test_project()'s full AI QA/Test Engineer workflow in the
        BACKGROUND and returns immediately with a task_id - for callers (the
        web UI's "Run Tests" panel) that want live progress and the ability
        to stop a run instead of one opaque multi-minute wait. Poll
        get_qa_task_status(task_id) for progress/result; call
        stop_qa_task(task_id) to request cancellation. Prefer the plain
        test_project() tool when you just want the final report in one call
        and don't need progress or cancellation. provider stays 'ollama' for
        any Ollama-hosted model, local or cloud-proxied (e.g.
        'minimax-m3:cloud', needs a working `ollama signin` session); pass
        provider='openai', provider='grok', or provider='groq' with a real
        model name for that provider instead to use OpenAI's, xAI's, or
        Groq's API directly (Groq is a different service from Grok/xAI,
        despite the similar name) - requires OPENAI_API_KEY, XAI_API_KEY,
        or GROQ_API_KEY (respectively) to be set."""
        if not 1 <= timeout <= test_service.MAX_TIMEOUT_SECONDS:
            raise ValueError(f"timeout must be between 1 and {test_service.MAX_TIMEOUT_SECONDS}")
        if max_generated_tests < 0:
            raise ValueError("max_generated_tests must not be negative")
        if provider not in (llm_client.PROVIDER_OLLAMA, llm_client.PROVIDER_OPENAI, llm_client.PROVIDER_GROK, llm_client.PROVIDER_GROQ):
            raise ValueError(
                f"provider must be '{llm_client.PROVIDER_OLLAMA}', '{llm_client.PROVIDER_OPENAI}', "
                f"'{llm_client.PROVIDER_GROK}', or '{llm_client.PROVIDER_GROQ}', got '{provider}'"
            )

        project = registry.get(project_id)
        task = qa_task_store.create(project.project_id)

        def _run_in_background() -> None:
            try:
                report = qa_orchestrator.run_qa_workflow(
                    Path(project.path),
                    project.project_id,
                    test_run_store,
                    generate_missing_tests=generate_missing_tests,
                    max_generated_tests=max_generated_tests,
                    dry_run=dry_run,
                    timeout=timeout,
                    model=model,
                    provider=provider,
                    progress=lambda message: qa_task_store.append_step(task.task_id, message),
                    should_cancel=lambda: qa_task_store.is_cancel_requested(task.task_id),
                )
                qa_task_store.mark_completed(task.task_id, report.model_dump())
            except Exception as e:  # a crash mid-run must still be visible to the poller, not silently lost
                qa_task_store.mark_failed(task.task_id, str(e))

        threading.Thread(target=_run_in_background, daemon=True).start()
        return {"task_id": task.task_id}

    @mcp.tool()
    def get_qa_task_status(task_id: str, wait_seconds: int = 0) -> dict:
        """Current status of a background QA task started with
        start_qa_task(): status ("running"/"completed"/"failed"/"cancelled"),
        the live step log so far, and the final QAReport once status is
        "completed" or "cancelled" (a partial report - see test_project()).
        Pass wait_seconds > 0 (e.g. 90) to block here until the task
        finishes or that many seconds elapse, returning the final result in
        ONE call - prefer this over calling this tool repeatedly in a tight
        loop, which burns tool-call hops without any real time passing
        between them. If still 'running' after wait_seconds, call again
        with a fresh wait_seconds rather than looping rapidly."""
        if not 0 <= wait_seconds <= MAX_STATUS_WAIT_SECONDS:
            raise ValueError(f"wait_seconds must be between 0 and {MAX_STATUS_WAIT_SECONDS}")
        return _get_task_status_with_wait(qa_task_store, task_id, wait_seconds)

    @mcp.tool()
    def stop_qa_task(task_id: str) -> dict:
        """Requests cancellation of a running QA task. Cooperative, not
        instant: an in-flight pytest run or LLM call already in progress
        finishes normally, but the workflow stops before starting its NEXT
        step and returns a partial QAReport (verdict="CANCELLED")."""
        task = qa_task_store.request_cancel(task_id)
        return task.model_dump(mode="json")

    # --- Step 4: Bug Investigation ---

    @mcp.tool()
    def start_bug_investigation(
        project_id: str,
        bug_description: str,
        error_message: str | None = None,
        endpoint: str | None = None,
        timestamp: str | None = None,
        environment: str | None = None,
    ) -> dict:
        """Investigate a bug from a free-text description (no failing test
        required). Runs the full pipeline - context extraction, related code
        search, related test discovery + execution, log search, recent git
        changes, timeline, evidence, and a deterministic root-cause assessment
        - and returns the complete BugInvestigationReport. Use the investigation_id
        in the response with get_bug_context/find_related_code/etc. to re-inspect
        any single stage afterward.

        This tool needs an actual observed incident to correlate - an error
        message, a failing endpoint, or other described unexpected behavior.
        For a general "check my whole project for bugs" request with no
        specific symptom described, use start_bug_scan_task instead; if no
        symptom is found here, the report's limitations will say so and point
        you at that tool."""
        project = registry.get(project_id)
        report = bug_service.investigate(
            Path(project.path),
            project.project_id,
            bug_investigation_store,
            test_run_store,
            bug_description,
            error_message=error_message,
            endpoint=endpoint,
            timestamp=timestamp,
            environment=environment,
        )
        return report.model_dump(mode="json")

    # --- Step 4b: project-wide static bug scan ---
    #
    # Distinct from start_bug_investigation above: that tool correlates a
    # DESCRIBED symptom against tests/git/logs. This one has no symptom to
    # correlate - it reads real source code and reviews it for concrete
    # defects, the same thing a human reviewer does when asked "is anything
    # wrong with this project" with no specific incident in hand. Runs in
    # the background (real, possibly slow LLM calls) with the same
    # start/poll/stop shape as start_qa_task, above.

    @mcp.tool()
    def start_bug_scan_task(
        project_id: str,
        model: str = llm_client.CHAT_MODEL,
        provider: str = llm_client.CHAT_PROVIDER,
        max_files: int = code_review_scan.DEFAULT_MAX_FILES,
        dry_run: bool = False,
    ) -> dict:
        """Starts a project-wide static bug scan in the BACKGROUND and
        returns immediately with a task_id. Use this - NOT
        start_bug_investigation - when asked to check a project for bugs/
        vulnerabilities IN GENERAL, with no specific symptom described
        (e.g. "find bugs in this project", "check for any known bugs").
        Reserve start_bug_investigation for when the user describes an
        actual observed incident (an error, a failing endpoint, unexpected
        behavior) to correlate against tests/git/logs - keyword correlation
        can't find a logic bug that was never observed failing.

        Reviews application source file-by-file (in LLM-sized batches) for
        concrete logic/security/reliability defects, combined with a fast
        deterministic pattern pre-filter (hardcoded secrets, eval/exec,
        shell injection, XSS sinks, ...). dry_run=True runs only the
        pattern pre-filter - fast and free, no LLM calls. Poll
        get_bug_scan_task_status(task_id) for progress/result; call
        stop_bug_scan_task(task_id) to request cancellation. Every finding
        is a heuristic lead to verify, never a confirmed defect - absence
        of a finding is not proof of absence. Defaults to whatever the chat
        itself is currently using (llm_client.CHAT_MODEL/CHAT_PROVIDER) -
        NOT llm_client.DEFAULT_MODEL (the local model test generation uses),
        since a bug-scan finding has no self-correction safety net and
        benefits far more from a capable model. To use a different model:
        pass any other Ollama-hosted model name in `model` (local or
        cloud-proxied like 'minimax-m3:cloud' - needs a working
        `ollama signin` session on the server) while leaving provider='ollama',
        or pass provider='openai' (e.g. model='gpt-4o-mini', requires
        OPENAI_API_KEY), provider='grok' (e.g. model='grok-4.6', requires
        XAI_API_KEY), or provider='groq' (e.g. model='openai/gpt-oss-120b',
        requires GROQ_API_KEY - Groq is a different service from Grok/xAI,
        despite the similar name) for a direct cloud API instead. If the
        user asks to use a specific model/provider for the
        scan, honor it even if it differs from the chat's own current
        model/provider - they're independent settings."""
        if max_files < 1:
            raise ValueError("max_files must be at least 1")
        if provider not in (llm_client.PROVIDER_OLLAMA, llm_client.PROVIDER_OPENAI, llm_client.PROVIDER_GROK, llm_client.PROVIDER_GROQ):
            raise ValueError(
                f"provider must be '{llm_client.PROVIDER_OLLAMA}', '{llm_client.PROVIDER_OPENAI}', "
                f"'{llm_client.PROVIDER_GROK}', or '{llm_client.PROVIDER_GROQ}', got '{provider}'"
            )

        project = registry.get(project_id)
        task = bug_scan_task_store.create(project.project_id)

        def _run_in_background() -> None:
            try:
                report = code_review_scan.run_bug_scan(
                    Path(project.path),
                    project.project_id,
                    model=model,
                    provider=provider,
                    max_files=max_files,
                    dry_run=dry_run,
                    progress=lambda message: bug_scan_task_store.append_step(task.task_id, message),
                    should_cancel=lambda: bug_scan_task_store.is_cancel_requested(task.task_id),
                    on_partial_result=lambda partial: bug_scan_task_store.update_partial_result(task.task_id, partial),
                )
                bug_scan_task_store.mark_completed(task.task_id, report.model_dump())
            except Exception as e:  # a crash mid-scan must still be visible to the poller, not silently lost
                bug_scan_task_store.mark_failed(task.task_id, str(e))

        threading.Thread(target=_run_in_background, daemon=True).start()
        return {"task_id": task.task_id}

    @mcp.tool()
    def get_bug_scan_task_status(task_id: str, wait_seconds: int = 0) -> dict:
        """Current status of a background bug scan started with
        start_bug_scan_task(): status ("running"/"completed"/"failed"/
        "cancelled"), the live step log so far, and a CodeScanReport in
        `result`. IMPORTANT: `result` can be populated even while status is
        still "running" - it's updated after the deterministic pattern
        scan and after EACH batch completes, carrying verdict="RUNNING" and
        whatever findings have been gathered so far (batches run
        concurrently, so this can appear well before all of them finish).
        Treat a "RUNNING" verdict's findings as real but INCOMPLETE - safe
        to share with the user ("N findings so far, review still in
        progress"), just don't present it as the final answer. Once status
        is "completed" or "cancelled", `result`'s verdict changes to
        "COMPLETED"/"CANCELLED" and is final.
        Pass wait_seconds > 0 (e.g. 90) to block here until the task
        finishes or that many seconds elapse, returning the final result in
        ONE call - prefer this over calling this tool repeatedly in a tight
        loop, which burns tool-call hops without any real time passing
        between them. If still 'running' after wait_seconds, call again
        with a fresh wait_seconds rather than looping rapidly."""
        if not 0 <= wait_seconds <= MAX_STATUS_WAIT_SECONDS:
            raise ValueError(f"wait_seconds must be between 0 and {MAX_STATUS_WAIT_SECONDS}")
        return _get_task_status_with_wait(bug_scan_task_store, task_id, wait_seconds)

    @mcp.tool()
    def stop_bug_scan_task(task_id: str) -> dict:
        """Requests cancellation of a running bug scan. Cooperative, not
        instant: an in-flight LLM batch call already in progress finishes
        normally, but the scan stops before starting its NEXT batch and
        returns a partial CodeScanReport (verdict="CANCELLED")."""
        task = bug_scan_task_store.request_cancel(task_id)
        return task.model_dump(mode="json")

    @mcp.tool()
    def get_bug_context(investigation_id: str) -> dict:
        """Get the keywords/possible components/possible endpoints extracted
        from a bug investigation's description. Heuristic, not confirmed fact."""
        return bug_service.get_context(bug_investigation_store, investigation_id)

    @mcp.tool()
    def find_related_code(investigation_id: str) -> dict:
        """Get the source files a bug investigation identified as possibly
        related, with a reason and relevance level for each."""
        return {"related_code": bug_service.get_related_code_for(bug_investigation_store, investigation_id)}

    @mcp.tool()
    def get_related_tests(investigation_id: str) -> dict:
        """Get the tests a bug investigation identified as possibly related to
        the affected code. A related test is a lead, not proof of coverage."""
        return {"related_tests": bug_service.get_related_tests_for(bug_investigation_store, investigation_id)}

    @mcp.tool()
    def get_error_logs(investigation_id: str) -> dict:
        """Get the log entries a bug investigation found (from local log files
        in the registered project only). Empty if no log files exist - never invented."""
        return {"logs": bug_service.get_logs_for(bug_investigation_store, investigation_id)}

    @mcp.tool()
    def get_recent_code_changes(investigation_id: str) -> dict:
        """Get recent git commits a bug investigation found touching related
        files. Evidence only - the newest commit is not assumed to be the cause."""
        return {"changes": bug_service.get_recent_changes_for(bug_investigation_store, investigation_id)}

    @mcp.tool()
    def build_bug_timeline(investigation_id: str) -> dict:
        """Get the merged, time-ordered sequence of git/log/test events a bug
        investigation assembled. Events with no known timestamp are listed
        separately at the end, never guessed into a false position."""
        return {"timeline": bug_service.get_timeline_for(bug_investigation_store, investigation_id)}

    # --- Step 5: ML Experiment Investigation ---

    @mcp.tool()
    def detect_ml_project(project_id: str) -> dict:
        """Detect whether a registered project looks like an ML project, and
        separately, whether MLflow tracking specifically appears to be
        configured. These are different claims - see the 'evidence' list for
        what was actually found. Read-only static detection."""
        project = registry.get(project_id)
        return ml_service.detect(Path(project.path))

    @mcp.tool()
    def list_experiments(project_id: str, max_results: int = 50) -> dict:
        """List MLflow experiments for a registered project's tracking store
        (a local mlflow.db or mlruns/ found at the project root)."""
        if not 1 <= max_results <= 100:
            raise ValueError("max_results must be between 1 and 100")
        project = registry.get(project_id)
        return ml_service.list_experiments(Path(project.path), max_results=max_results)

    @mcp.tool()
    def get_experiment(project_id: str, experiment_id: str) -> dict:
        """Get metadata for one MLflow experiment (name, artifact location,
        lifecycle status, tags). Does not list its runs - experiments can
        contain thousands; use list_experiments/get_run per run instead."""
        project = registry.get(project_id)
        return ml_service.get_experiment(Path(project.path), experiment_id)

    @mcp.tool()
    def list_runs(project_id: str, experiment_id: str, max_results: int = 20) -> dict:
        """List an experiment's runs, newest first (added alongside Step 6's
        cross-domain investigation, which needs to find "the most recent
        runs" without being given a specific run_id up front)."""
        if not 1 <= max_results <= 100:
            raise ValueError("max_results must be between 1 and 100")
        project = registry.get(project_id)
        return ml_service.list_runs(Path(project.path), experiment_id, max_results=max_results)

    @mcp.tool()
    def get_run(project_id: str, run_id: str) -> dict:
        """Get one MLflow run's metadata: status, timing, parameters, metrics
        (latest values), tags, and its recorded git commit if any."""
        project = registry.get(project_id)
        return ml_service.get_run(Path(project.path), run_id)

    @mcp.tool()
    def get_run_metrics(project_id: str, run_id: str) -> dict:
        """Get a run's metrics. 'metrics' is each metric's latest value;
        'history' additionally includes the full logged sequence for any
        metric that was logged more than once (e.g. per training epoch) -
        metrics logged only once have no history entry."""
        project = registry.get(project_id)
        return ml_service.get_run_metrics(Path(project.path), run_id)

    @mcp.tool()
    def get_run_parameters(project_id: str, run_id: str) -> dict:
        """Get a run's logged parameters (hyperparameters/config, as strings)."""
        project = registry.get(project_id)
        return ml_service.get_run_parameters(Path(project.path), run_id)

    @mcp.tool()
    def get_run_artifacts(project_id: str, run_id: str) -> dict:
        """List a run's artifact files/directories (metadata only - paths and
        types, never downloaded or read)."""
        project = registry.get(project_id)
        return ml_service.get_run_artifacts(Path(project.path), run_id)

    @mcp.tool()
    def get_dataset_information(project_id: str, run_id: str) -> dict:
        """Get dataset metadata MLflow recorded for a run (name, digest, row
        count, source). If the run never logged a dataset, returns
        available=false with a reason - never invented."""
        project = registry.get(project_id)
        return ml_service.get_dataset_information(Path(project.path), run_id)

    @mcp.tool()
    def get_model_information(project_id: str, run_id: str) -> dict:
        """Get model metadata MLflow recorded for a run (name, model type,
        model URI, status). If no model was logged, returns available=false."""
        project = registry.get(project_id)
        return ml_service.get_model_information(Path(project.path), run_id)

    @mcp.tool()
    def get_feature_schema(project_id: str, run_id: str) -> dict:
        """Get the feature schema (column names/types) from a run's logged
        dataset, if available. Cannot determine which column is the
        prediction target from schema alone - target is always null."""
        project = registry.get(project_id)
        return ml_service.get_feature_schema(Path(project.path), run_id)

    @mcp.tool()
    def compare_runs(project_id: str, run_id_a: str, run_id_b: str, primary_metric: str | None = None) -> dict:
        """Compare two MLflow runs: metrics, parameters, dataset, model,
        feature schema, and (via each run's recorded git commit) code
        changes. Every field is an observed difference, not a claim about
        cause - see investigate_ml_experiment for ranked candidate causes."""
        project = registry.get(project_id)
        return ml_service.compare_runs(Path(project.path), run_id_a, run_id_b, primary_metric=primary_metric)

    @mcp.tool()
    def investigate_ml_experiment(
        project_id: str, run_id_a: str, run_id_b: str, primary_metric: str | None = None, question: str | None = None
    ) -> dict:
        """Investigate why two MLflow runs differ in performance: compares
        metrics/parameters/dataset/model/feature schema/git history, then
        builds ranked candidate causes from that evidence with a deterministic
        confidence level (never an invented root cause)."""
        project = registry.get(project_id)
        report = ml_service.investigate_ml_experiment(
            Path(project.path), project.project_id, run_id_a, run_id_b, primary_metric=primary_metric, question=question
        )
        return report.model_dump(mode="json")

    # --- Step 6: Unified Investigation Engine ---

    @mcp.tool()
    def investigate(project_id: str, question: str) -> dict:
        """Investigate a free-text question that may span bug/test/ML domains
        (e.g. "Why did the ML service performance degrade after the latest
        code change?"). Deterministically routes to the relevant domain
        investigator(s) - based on keywords in the question, not an LLM -
        merges their evidence into one timeline and graph, and returns a
        single evidence-backed conclusion with an honest confidence level
        and explicitly tracked unknowns. This is additive: all existing
        start_bug_investigation/investigate_test_failure/investigate_ml_experiment
        tools are unchanged and unaffected by this tool."""
        investigation = engine.investigate(project_id, question)
        return investigation.model_dump(mode="json")

    @mcp.tool()
    def get_investigation_graph(investigation_id: str) -> dict:
        """Get the full node/edge graph a unified investigation built
        (commits, files, tests, runs, and how they connect)."""
        graph = engine.get_graph(investigation_id)
        return {"nodes": [n.model_dump() for n in graph.nodes], "edges": [e.model_dump() for e in graph.edges]}

    @mcp.tool()
    def trace_evidence(investigation_id: str, entity_id: str, max_depth: int = 3) -> dict:
        """Trace why a specific graph entity (e.g. "run:abc123", "file:x.py")
        is connected to the investigation: returns its local neighborhood in
        the graph, with the specific Evidence justifying each connection -
        the answer to "why do you think X is related to Y?"."""
        if not 1 <= max_depth <= 6:
            raise ValueError("max_depth must be between 1 and 6")
        return engine.trace_evidence(investigation_id, entity_id, max_depth=max_depth)

    # --- Phase 1: Real Static Analysis ---

    @mcp.tool()
    def run_static_analysis(project_id: str, timeout: int = static_analysis_service.DEFAULT_TIMEOUT_SECONDS) -> dict:
        """Runs real static-analysis tools (currently ruff and bandit, if
        installed on THIS server - not the client) against a registered
        project's source tree and returns findings normalized into the
        shared UnifiedFinding shape, deduplicated against each other.

        Every finding is a lead from a real tool's rule set, not a
        confirmed bug: status is POTENTIAL_ISSUE for every ruff finding,
        and POTENTIAL_ISSUE/PROBABLE_BUG for bandit findings depending on
        bandit's own confidence - never CONFIRMED_BUG, and
        verification_status always stays NOT_VERIFIED (nothing here
        re-executes any code). A tool that isn't installed reports
        status="UNAVAILABLE" for itself under `analyzers` rather than
        failing the whole call, and one analyzer erroring/timing out never
        stops the others from running - see each entry's own `status` and
        `errors`/`warnings`. Read-only: analyzes source text only, never
        modifies the project, and never reads .env files or environment
        variables as part of the scan. Every returned finding's finding_id
        can be passed to investigate_finding() afterward for a deeper,
        single-finding AI investigation."""
        if not 1 <= timeout <= static_analysis_service.MAX_TIMEOUT_SECONDS:
            raise ValueError(f"timeout must be between 1 and {static_analysis_service.MAX_TIMEOUT_SECONDS}")

        project = registry.get(project_id)
        result = static_analysis_service.run_static_analysis(Path(project.path), project.project_id, timeout=timeout)
        finding_store.save_batch(project.project_id, [UnifiedFinding.model_validate(f) for f in result["findings"]])
        return result

    # --- Phase 2: AI Investigation (one finding at a time) ---

    @mcp.tool()
    def investigate_finding(
        project_id: str,
        finding_id: str,
        model: str = llm_client.CHAT_MODEL,
        provider: str = llm_client.CHAT_PROVIDER,
    ) -> dict:
        """Investigates ONE finding previously returned by
        run_static_analysis (pass the exact same finding_id from that
        tool's `findings` list - call run_static_analysis first if you
        don't have one yet) using a real LLM call, via the same multi-
        provider client (llm_client.py) start_bug_scan_task uses.

        Gathers a BOUNDED amount of extra context for just this one
        finding - a small source-code excerpt around its line
        (file_reader.py), tests that might relate to its file
        (bug_service.find_related_tests), and recent git commits touching
        that file (bug_service.get_recent_code_changes) - never the whole
        repository, and never re-runs anything.

        Asks the LLM to judge whether this is a real bug (explicitly
        considering false positives), give a root-cause explanation, and
        separate FACTS (each backed by a real evidence_id actually shown
        to it - see evidence_considered), HYPOTHESES (plausible but
        unconfirmed), and UNKNOWNS (real gaps). A claimed fact citing
        evidence that wasn't actually gathered is dropped, never trusted -
        see `limitations` if any were.

        If that first pass comes back UNCERTAIN (no verdict, or the model's
        own confidence is low/unknown), this automatically escalates ONCE:
        widens the context to the finding's full enclosing function plus
        its real caller sites (via static AST analysis, never a guess) and
        asks again. See `escalated` in the result to tell a one-pass
        confident verdict from a two-pass escalated one.

        Read-only and non-authoritative: does not modify the finding,
        generate or apply a fix, or verify anything by execution - this is
        a lead to review, not a confirmed verdict. provider/model follow
        start_bug_scan_task's convention: 'ollama' for any Ollama-hosted
        model (local or cloud-proxied), or 'openai'/'grok'/'groq' with a
        real model name for that provider (requires the matching API key
        env var). The result is remembered for this finding_id so
        verify_finding() can use it afterward."""
        if provider not in (llm_client.PROVIDER_OLLAMA, llm_client.PROVIDER_OPENAI, llm_client.PROVIDER_GROK, llm_client.PROVIDER_GROQ):
            raise ValueError(
                f"provider must be '{llm_client.PROVIDER_OLLAMA}', '{llm_client.PROVIDER_OPENAI}', "
                f"'{llm_client.PROVIDER_GROK}', or '{llm_client.PROVIDER_GROQ}', got '{provider}'"
            )

        project = registry.get(project_id)
        finding = finding_store.get(project.project_id, finding_id)
        result = ai_investigator.investigate(Path(project.path), project.project_id, finding, model=model, provider=provider)
        ai_investigation_store.save(project.project_id, result)
        return result.model_dump(mode="json")

    # --- Phase 3: Bug Reproduction and Verification ---

    @mcp.tool()
    def verify_finding(
        project_id: str,
        finding_id: str,
        model: str = llm_client.CHAT_MODEL,
        provider: str = llm_client.CHAT_PROVIDER,
        timeout: int = reproduction_engine.DEFAULT_EXECUTION_TIMEOUT_SECONDS,
    ) -> dict:
        """Attempts to REPRODUCE a finding's AI-hypothesized bug by real
        execution, and returns whether it actually verified. Requires
        investigate_finding() to have been called first for this exact
        finding_id (raises if not).

        Generates a small pytest reproduction test (via the same LLM
        client as investigate_finding), rejects it outright if it contains
        anything dangerous (subprocess/eval/exec/network access/env-var or
        credential access/filesystem escape - see reproduction_safety.py;
        untrusted generated code is NEVER executed to check it, only
        statically parsed), then runs it for real - but ONLY inside a
        throwaway, isolated COPY of the project, created fresh for this
        call and deleted afterward (see `reproduction.workspace_id`/
        `cleanup_status`). The registered project itself is never written
        to; a SHA-256 hash of the target file is checked before and after
        and surfaces as `reproduction.source_integrity_verified` - false
        if anything unexpected happened.

        AI CONFIDENCE ALONE IS NEVER TREATED AS VERIFICATION: the returned
        `verification.status` (VERIFIED_BUG / NOT_REPRODUCED / INCONCLUSIVE
        / VERIFICATION_FAILED) is decided from the ACTUAL exception type
        and failure location the real test run produced, compared against
        what the hypothesis predicted - a test that merely fails, or fails
        with the wrong exception, or fails somewhere unrelated, is
        explicitly NOT treated as VERIFIED_BUG. Up to 3 generation attempts
        are made if a test comes back invalid or unsafe; no automatic
        fixing, patching, or committing happens anywhere in this tool.
        The result is remembered for this finding_id so verify_fix() can
        require an actual VERIFIED_BUG before proposing a fix.
        provider/model follow investigate_finding's convention."""
        if provider not in (llm_client.PROVIDER_OLLAMA, llm_client.PROVIDER_OPENAI, llm_client.PROVIDER_GROK, llm_client.PROVIDER_GROQ):
            raise ValueError(
                f"provider must be '{llm_client.PROVIDER_OLLAMA}', '{llm_client.PROVIDER_OPENAI}', "
                f"'{llm_client.PROVIDER_GROK}', or '{llm_client.PROVIDER_GROQ}', got '{provider}'"
            )
        if not 1 <= timeout <= test_service.MAX_TIMEOUT_SECONDS:
            raise ValueError(f"timeout must be between 1 and {test_service.MAX_TIMEOUT_SECONDS}")

        project = registry.get(project_id)
        finding = finding_store.get(project.project_id, finding_id)
        ai_result = ai_investigation_store.get(project.project_id, finding_id)
        reproduction, verification = reproduction_engine.BugReproductionEngine().verify(
            Path(project.path), project.project_id, finding, ai_result, model=model, provider=provider, timeout=timeout
        )
        verification_store.save(project.project_id, reproduction, verification)
        return {"reproduction": reproduction.model_dump(mode="json"), "verification": verification.model_dump(mode="json")}

    # --- Phase 4: Project-Wide Bug Investigation Orchestrator ---

    @mcp.tool()
    def investigate_project(
        project_id: str,
        max_findings: int = project_investigation_orchestrator.MAX_FINDINGS,
        model: str = llm_client.CHAT_MODEL,
        provider: str = llm_client.CHAT_PROVIDER,
        previous_investigation_id: str | None = None,
    ) -> dict:
        """Runs a FULL, end-to-end bug investigation across an entire
        registered project in one call: static analysis (ruff/bandit),
        the project's own existing tests, an LLM-based code-review scan,
        deduplication, deterministic prioritization, then AI investigation
        and real reproduction/verification for the findings that matter
        most - all built entirely from the existing run_static_analysis/
        investigate_finding/verify_finding pipeline, just orchestrated
        across every finding in the project instead of one at a time.

        max_findings is capped server-side at
        project_investigation_orchestrator.MAX_FINDINGS regardless of what's
        requested - a project can have far more findings than can safely be
        AI-investigated or reproduced in one call, so a small, deterministic,
        non-LLM-decided PRIORITY score (severity, confidence, security
        category, test failures, recent git changes, corroboration across
        pipelines) picks which findings consume that budget
        (MAX_AI_INVESTIGATIONS / MAX_REPRODUCTIONS - both far smaller than
        MAX_FINDINGS) and a deterministic policy (never the LLM) decides
        whether a given finding is even worth investigating/reproducing at
        all - see finding_prioritizer.py/investigation_policy.py.

        Every subsystem (ruff, bandit, tests, git, the LLM) can be
        unavailable independently without failing the whole call - see
        `unavailable_components` and each finding's own result_category
        (VERIFIED_BUG/NOT_REPRODUCED/INCONCLUSIVE/VERIFICATION_FAILED/
        AI_ONLY/UNINVESTIGATED). AI confidence alone is NEVER
        VERIFIED_BUG - only a finding that was actually reproduced by
        real execution can reach that category (see verify_finding's own
        docstring for why). Never modifies the registered project, never
        applies a fix, never commits - identical safety guarantees to
        run_static_analysis/investigate_finding/verify_finding, just
        applied project-wide. Bounded by a hard overall time budget
        (MAX_TOTAL_TIME_SECONDS); remaining work is skipped, not the
        whole report, if that's reached.

        Every call is persisted (Phase 6) under a stable "INV-<id>"
        (returned as `investigation_id`) that survives a server restart -
        see list_investigations/get_investigation/get_finding_history.
        Pass a prior call's investigation_id as previous_investigation_id
        to RE-investigate: findings whose file has not changed in Git
        since that run reuse its stored AI investigation/verification
        instead of re-running them; anything in a changed (or new) file is
        always investigated fresh. Safety over performance: if Git history
        is unavailable, the previous investigation can't be found, or the
        comparison can't otherwise be trusted, this silently falls back to
        a full investigation exactly as if previous_investigation_id had
        been omitted (see `unavailable_components` for why, when that
        happens)."""
        if provider not in (llm_client.PROVIDER_OLLAMA, llm_client.PROVIDER_OPENAI, llm_client.PROVIDER_GROK, llm_client.PROVIDER_GROQ):
            raise ValueError(
                f"provider must be '{llm_client.PROVIDER_OLLAMA}', '{llm_client.PROVIDER_OPENAI}', "
                f"'{llm_client.PROVIDER_GROK}', or '{llm_client.PROVIDER_GROQ}', got '{provider}'"
            )

        project = registry.get(project_id)
        orchestrator = project_investigation_orchestrator.ProjectInvestigationOrchestrator(
            finding_store, ai_investigation_store, test_run_store, verification_store, investigation_repository, finding_repository
        )
        report = orchestrator.investigate(
            Path(project.path), project.project_id, max_findings=max_findings, model=model, provider=provider,
            previous_investigation_id=previous_investigation_id,
        )
        return report.model_dump(mode="json")

    # --- Phase 5: AI Fix Generation + Safe Fix Verification ---

    @mcp.tool()
    def verify_fix(
        project_id: str,
        finding_id: str,
        model: str = llm_client.CHAT_MODEL,
        provider: str = llm_client.CHAT_PROVIDER,
        timeout: int = fix_verification_engine.DEFAULT_TIMEOUT_SECONDS,
    ) -> dict:
        """Attempts to GENERATE and VERIFY a fix for a finding, and returns
        whether it actually worked. Requires verify_finding() to have been
        called first for this exact finding_id AND to have reached
        VERIFIED_BUG (raises if no verification is stored; a stored
        NOT_REPRODUCED/INCONCLUSIVE/VERIFICATION_FAILED result is reported
        back as FIX_VERIFICATION_FAILED, never silently upgraded - AI
        confidence is never treated as proof here any more than it is in
        verify_finding itself).

        Asks the LLM for a STRUCTURED fix only - a small set of exact
        (file, line range, replacement text) changes, never a shell
        command, script, or any other executable action; there is no code
        path anywhere in this tool that could run one even if an LLM
        response tried to smuggle one in (see fix_generator.py). The
        proposal is then deterministically validated (no LLM) before
        anything happens: project-relative paths only (absolute paths and
        "../" traversal are rejected the same way security.py already
        rejects them everywhere else), no .git/.env/credential/secret
        files, the file must actually exist, its CURRENT content must
        still match what the fix claims to be based on (checked twice -
        once at validation, once again immediately before applying), and
        hard caps on both the number of files touched and total patch
        size.

        If (and only if) validation passes, the fix is applied - but ONLY
        inside a throwaway, isolated COPY of the project (the same
        mechanism verify_finding's own reproduction workspace uses),
        never the registered project itself. The SAME reproduction test
        that originally proved the bug is re-run against the patched
        copy; if it now passes, the project's EXISTING test suite is also
        re-run there, to catch a fix that resolves the bug but breaks
        something else. The workspace is always deleted afterward, and a
        SHA-256 hash of the original file in the REAL project confirms
        nothing there ever changed (`source_integrity_verified`).

        Returns one of FIX_VERIFIED / FIX_FAILED (the bug still
        reproduces) / REGRESSION_INTRODUCED (bug fixed, but another test
        broke) / FIX_VALIDATION_FAILED (the proposal itself was rejected,
        never applied) / FIX_VERIFICATION_FAILED (could not reach a clean
        determination - e.g. no VERIFIED_BUG on record, generation
        exhausted its attempt limit, or execution/timeout problems).
        Never modifies the registered project, never applies a patch
        outside the temporary workspace, never commits or pushes to Git -
        no such capability exists anywhere in this tool."""
        if provider not in (llm_client.PROVIDER_OLLAMA, llm_client.PROVIDER_OPENAI, llm_client.PROVIDER_GROK, llm_client.PROVIDER_GROQ):
            raise ValueError(
                f"provider must be '{llm_client.PROVIDER_OLLAMA}', '{llm_client.PROVIDER_OPENAI}', "
                f"'{llm_client.PROVIDER_GROK}', or '{llm_client.PROVIDER_GROQ}', got '{provider}'"
            )
        if not 1 <= timeout <= test_service.MAX_TIMEOUT_SECONDS:
            raise ValueError(f"timeout must be between 1 and {test_service.MAX_TIMEOUT_SECONDS}")

        project = registry.get(project_id)
        finding = finding_store.get(project.project_id, finding_id)
        ai_result = ai_investigation_store.get(project.project_id, finding_id)
        reproduction, verification = verification_store.get(project.project_id, finding_id)
        result = fix_verification_engine.FixVerificationEngine().verify_fix(
            Path(project.path), project.project_id, finding, ai_result, reproduction, verification, model=model, provider=provider, timeout=timeout
        )
        try:
            finding_repository.save_fix_verification(project.project_id, finding_id, result)
        except Exception:
            pass  # Phase 6: persistence is best-effort here - a DB problem must not turn a real fix-verification result into a tool error
        return result.model_dump(mode="json")

    # --- Phase 6: Persistence + Investigation History ---

    @mcp.tool()
    def list_investigations(project_id: str, limit: int = 20) -> dict:
        """Lists past investigate_project() runs for a project, most recent
        first - this reads from SQLite (database.py), so it works even
        after a full server restart, unlike everything else in this
        server that only lives in memory. Each entry is a lightweight
        summary (status/counts/timestamps/git commit); call
        get_investigation(investigation_id) for the complete stored report
        and every finding from that specific run. limit is clamped
        server-side to [1, 500] regardless of what's requested (see
        FindingRepository/InvestigationRepository's own clamping)."""
        registry.get(project_id)  # raises if project_id is unknown - same validation every other project-scoped tool does
        rows = investigation_repository.list_for_project(project_id, limit=limit)
        return {"project_id": project_id, "investigations": [_investigation_summary(r) for r in rows]}

    @mcp.tool()
    def get_investigation(investigation_id: str) -> dict:
        """Returns one persisted investigation by its "INV-<id>" (as
        returned by investigate_project's own `investigation_id` field) -
        the full stored report plus every finding recorded for that
        specific run. Works after a server restart: reads only from
        SQLite, never from any in-memory state. Raises ValueError if
        investigation_id is unknown."""
        row = investigation_repository.get(investigation_id)
        if row is None:
            raise ValueError(f"No investigation found with id '{investigation_id}'")
        findings = finding_repository.list_findings_for_investigation(investigation_id)
        return {
            **_investigation_summary(row),
            "report": json.loads(row["report_json"]) if row.get("report_json") else None,
            "findings": [json.loads(f["finding_json"]) for f in findings],
        }

    @mcp.tool()
    def get_finding_history(project_id: str, file: str | None = None, status: str | None = None, limit: int = 50) -> dict:
        """Returns findings recorded for a project across ALL past
        investigations (not just the most recent one) - e.g. "has this
        file kept showing up across runs?" - without re-running anything.
        Optionally filtered to one file and/or one FINDING_STATUSES value
        (POTENTIAL_ISSUE/PROBABLE_BUG/CONFIRMED_BUG/NOT_A_BUG/UNCERTAIN).
        Most recent first; limit is clamped server-side to [1, 500]."""
        registry.get(project_id)
        rows = finding_repository.get_finding_history(project_id, file=file, status=status, limit=limit)
        return {
            "project_id": project_id,
            "findings": [
                {
                    "finding_id": r["finding_id"],
                    "investigation_id": r["investigation_id"],
                    "file": r["file"],
                    "line": r["line"],
                    "category": r["category"],
                    "severity": r["severity"],
                    "status": r["status"],
                    "result_category": r["result_category"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ],
        }

    # --- Messaging Connectors (Slack / Teams) ---

    @mcp.tool()
    def connect_slack_account() -> dict:
        """Start connecting a Slack workspace: returns a login link to open in
        a browser. Requires SLACK_CLIENT_ID/SLACK_CLIENT_SECRET to be set in
        this server's environment (one-time Slack App registration at
        api.slack.com/apps). After approving access in the browser, call
        get_slack_connection_status to confirm the connection completed."""
        return messaging_service.start_slack_connect(connector_store)

    @mcp.tool()
    def get_slack_connection_status() -> dict:
        """Check whether a Slack workspace is currently connected."""
        return messaging_service.get_slack_status(connector_store)

    @mcp.tool()
    def send_slack_message(target: str, text: str) -> dict:
        """Send a Slack message. target is either a channel name starting
        with '#' (e.g. '#general') or a person's Slack display/real name
        (e.g. 'Parth Patel'), which is DMed. Requires a connected Slack
        workspace - call connect_slack_account first if not yet connected."""
        return messaging_service.send_slack(connector_store, target, text)

    @mcp.tool()
    def connect_teams_account() -> dict:
        """Start connecting a Microsoft Teams / 365 account: returns a login
        link to open in a browser. Requires TEAMS_CLIENT_ID (and optionally
        TEAMS_TENANT_ID) to be set in this server's environment (one-time
        Azure AD app registration at portal.azure.com). After approving
        access in the browser, call get_teams_connection_status to confirm."""
        return messaging_service.start_teams_connect(connector_store)

    @mcp.tool()
    def get_teams_connection_status() -> dict:
        """Check whether a Microsoft Teams / 365 account is currently connected."""
        return messaging_service.get_teams_status(connector_store)

    @mcp.tool()
    def send_teams_message(target: str, text: str) -> dict:
        """Send a Microsoft Teams message. target is either 'Team Name/Channel
        Name' for a channel post, or a person's display name (e.g. 'Parth
        Patel') for a 1:1 chat. Requires a connected Teams account - call
        connect_teams_account first if not yet connected."""
        return messaging_service.send_teams(connector_store, target, text)

    # --- GitHub (repos, files/commits, issues, pull requests) ---
    # Uses the GitHub CLI's own login (gh auth login) - no separate OAuth
    # flow like Slack/Teams, since gh already handles authentication.

    @mcp.tool()
    def github_get_repo(owner_repo: str) -> dict:
        """Get metadata for a GitHub repository (default_branch, description,
        stars, open issue count, ...). owner_repo is 'owner/repo' or a full
        github.com URL."""
        return github_connector.get_repo(owner_repo)

    @mcp.tool()
    def github_list_repos(owner: str, max_results: int = 30) -> dict:
        """List a GitHub user's public repositories, most recently updated first."""
        if not 1 <= max_results <= github_connector.MAX_LIST_RESULTS:
            raise ValueError(f"max_results must be between 1 and {github_connector.MAX_LIST_RESULTS}")
        return {"repos": github_connector.list_repos(owner, max_results=max_results)}

    @mcp.tool()
    def github_read_file(owner_repo: str, path: str, ref: str | None = None) -> dict:
        """Read a single file's contents directly from a GitHub repository (no
        local clone needed). ref is a branch/tag/commit SHA; omit for the
        default branch."""
        return github_connector.read_file(owner_repo, path, ref=ref)

    @mcp.tool()
    def github_write_file(owner_repo: str, path: str, content: str, commit_message: str, branch: str | None = None) -> dict:
        """Create or update a single file directly on GitHub as a real commit
        (creates the file if it doesn't exist yet at this path/branch, updates
        it otherwise). branch defaults to the repository's default branch."""
        return github_connector.write_file(owner_repo, path, content, commit_message, branch=branch)

    @mcp.tool()
    def github_list_issues(owner_repo: str, state: str = "open", max_results: int = 30) -> dict:
        """List a GitHub repository's issues (state: 'open', 'closed', or 'all'). Excludes pull requests."""
        if not 1 <= max_results <= github_connector.MAX_LIST_RESULTS:
            raise ValueError(f"max_results must be between 1 and {github_connector.MAX_LIST_RESULTS}")
        return {"issues": github_connector.list_issues(owner_repo, state=state, max_results=max_results)}

    @mcp.tool()
    def github_create_issue(owner_repo: str, title: str, body: str = "") -> dict:
        """Create a new issue on a GitHub repository."""
        return github_connector.create_issue(owner_repo, title, body=body)

    @mcp.tool()
    def github_comment_on_issue(owner_repo: str, issue_number: int, body: str) -> dict:
        """Post a comment on an existing GitHub issue."""
        return github_connector.comment_on_issue(owner_repo, issue_number, body)

    @mcp.tool()
    def github_list_pull_requests(owner_repo: str, state: str = "open", max_results: int = 30) -> dict:
        """List a GitHub repository's pull requests (state: 'open', 'closed', or 'all')."""
        if not 1 <= max_results <= github_connector.MAX_LIST_RESULTS:
            raise ValueError(f"max_results must be between 1 and {github_connector.MAX_LIST_RESULTS}")
        return {"pull_requests": github_connector.list_pull_requests(owner_repo, state=state, max_results=max_results)}

    @mcp.tool()
    def github_get_pull_request(owner_repo: str, pr_number: int) -> dict:
        """Get a single pull request's details, including the list of files it changes."""
        return github_connector.get_pull_request(owner_repo, pr_number)

    @mcp.tool()
    def github_create_pull_request(owner_repo: str, title: str, head: str, base: str, body: str = "") -> dict:
        """Open a new pull request. head is the branch with the changes,
        base is the branch to merge into (e.g. 'main')."""
        return github_connector.create_pull_request(owner_repo, title, head, base, body=body)

    @mcp.tool()
    def github_comment_on_pull_request(owner_repo: str, pr_number: int, body: str) -> dict:
        """Post a comment on an existing GitHub pull request."""
        return github_connector.comment_on_pull_request(owner_repo, pr_number, body)

    return mcp


mcp = create_server()

if __name__ == "__main__":
    mcp.run()
