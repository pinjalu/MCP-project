"""BugInvestigationCoordinator: Phase 0's internal consolidation layer.

Takes whatever combination of the three EXISTING pipelines' already-
produced reports a caller has on hand:
  - BugInvestigationReport, from bug_service.investigate()
  - CodeScanReport,         from code_review_scan.run_bug_scan()
  - Investigation,          from InvestigationEngine.investigate()

adapts each into the shared UnifiedFinding representation via
finding_adapters.py, and deduplicates the combined result via
finding_dedup.py.

Deliberately does NOT gather any new evidence, run any new analysis, call
an LLM, or verify anything - it is a pure consolidation step over reports
that already exist, run by the tools that already produce them. No new
project I/O happens here.

Not yet wired into server.py as a new MCP tool: Phase 0's brief is to
establish this internal architecture without adding new capabilities, so
this coordinator is available for later phases (and for direct use/tests)
but isn't exposed to end users yet. Exposing it (e.g. a
get_unified_findings tool) is a natural, low-risk Phase 1 candidate - a
deliberate scope decision, not an oversight.
"""

from mcp_project.bug_investigation import finding_adapters
from mcp_project.bug_investigation.bug_models import BugInvestigationReport
from mcp_project.bug_investigation.bug_scan_models import CodeScanReport
from mcp_project.bug_investigation.finding_dedup import deduplicate_findings
from mcp_project.bug_investigation.investigation_models import Investigation
from mcp_project.bug_investigation.unified_models import UnifiedFinding


class BugInvestigationCoordinator:
    def consolidate(
        self,
        *,
        bug_report: BugInvestigationReport | None = None,
        scan_report: CodeScanReport | None = None,
        investigation: Investigation | None = None,
    ) -> list[UnifiedFinding]:
        """Every argument is optional and independent - pass whichever
        existing reports you have (one, two, or all three); this never
        calls back into bug_service/code_review_scan/investigation_engine
        itself to produce a missing one."""
        findings: list[UnifiedFinding] = []
        if bug_report is not None:
            findings.extend(finding_adapters.from_bug_investigation_report(bug_report))
        if scan_report is not None:
            findings.extend(finding_adapters.from_code_scan_report(scan_report))
        if investigation is not None:
            findings.extend(finding_adapters.from_investigation(investigation))
        return deduplicate_findings(findings)
