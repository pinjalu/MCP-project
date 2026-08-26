"""StaticAnalysisService: the orchestrator run_static_analysis (the MCP
tool in server.py) delegates to.

Mirrors bug_service.py's/code_review_scan.py's role: it knows nothing
about MCP, takes a plain `root: Path` (always obtained by the caller from
ProjectRegistry.get() - see server.py), and owns no subprocess/parsing
logic of its own (that lives in static_analyzers.py). This module's only
job is: run every registered analyzer, tolerate any single one failing or
being unavailable, adapt+deduplicate their combined findings, and shape
the result the MCP tool returns.

Project scoping: the ONLY input this whole module (and static_analyzers.py
below it) ever touches is `root`, which is always the resolved path
ProjectRegistry.get(project_id) already validated - there is no second,
caller-supplied path argument anywhere in this call chain for a tool to
escape with (unlike read_project_file/search_code, which take a relative
path from the caller and must route it through security.
resolve_within_project). Every analyzer is invoked with cwd=root and a
literal "." target - nothing else is possible to pass. That IS this
module's path-security control, just enforced structurally (no such
argument exists) rather than by a runtime check.
"""

from pathlib import Path

from mcp_project.bug_investigation import finding_adapters
from mcp_project.bug_investigation.finding_dedup import deduplicate_findings
from mcp_project.code_investigation.static_analysis_models import ANALYZER_STATUS_COMPLETED, ANALYZER_STATUS_UNAVAILABLE
from mcp_project.code_investigation.static_analyzers import ANALYZERS, DEFAULT_TIMEOUT_SECONDS, MAX_TIMEOUT_SECONDS, StaticAnalyzer

__all__ = ["run_static_analysis", "DEFAULT_TIMEOUT_SECONDS", "MAX_TIMEOUT_SECONDS"]

STATUS_COMPLETED = "COMPLETED"
STATUS_NO_ANALYZERS_AVAILABLE = "NO_ANALYZERS_AVAILABLE"
STATUS_FAILED = "FAILED"


def run_static_analysis(root: Path, project_id: str, timeout: int = DEFAULT_TIMEOUT_SECONDS, analyzers: list[StaticAnalyzer] | None = None) -> dict:
    """Runs every analyzer in `analyzers` (defaults to static_analyzers.
    ANALYZERS = [RuffAnalyzer(), BanditAnalyzer()]) against `root`. One
    analyzer failing/being unavailable/timing out never stops the others -
    each runs in its own try/except, and an unexpected exception from a
    provider itself (not just a subprocess-level failure, which the
    provider already turns into a FAILED result) is caught here too, so a
    bug in one provider can't take down the whole tool call."""
    analyzers = analyzers if analyzers is not None else ANALYZERS

    analyzer_summaries = []
    all_findings = []
    for analyzer in analyzers:
        try:
            result = analyzer.run(root, timeout=timeout)
        except Exception as e:  # a provider bug must not crash the whole scan - see docstring
            analyzer_summaries.append(
                {"tool": analyzer.name, "status": "FAILED", "finding_count": 0, "duration": 0.0, "errors": [f"unexpected error running {analyzer.name}: {e}"], "warnings": []}
            )
            continue

        findings = finding_adapters.from_static_analysis_result(result)
        all_findings.extend(findings)
        analyzer_summaries.append(
            {
                "tool": result.tool,
                "status": result.status,
                "finding_count": len(findings),
                "duration": result.duration,
                "errors": result.errors,
                "warnings": result.warnings,
            }
        )

    deduped = deduplicate_findings(all_findings)

    if any(s["status"] == ANALYZER_STATUS_COMPLETED for s in analyzer_summaries):
        overall_status = STATUS_COMPLETED
    elif all(s["status"] == ANALYZER_STATUS_UNAVAILABLE for s in analyzer_summaries):
        overall_status = STATUS_NO_ANALYZERS_AVAILABLE
    else:
        overall_status = STATUS_FAILED

    return {
        "project_id": project_id,
        "status": overall_status,
        "analyzers": analyzer_summaries,
        "findings": [f.model_dump(mode="json") for f in deduped],
    }
