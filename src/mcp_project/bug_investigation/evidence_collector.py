"""EvidenceCollector: normalizes each existing pipeline's own evidence
shape into the shared evidence.Evidence type.

This is pure normalization, not new gathering. It performs no project I/O
of its own (no new file reads, no new git/test/log calls) - it adapts
evidence bug_service.py, code_review_scan.py, and investigation_engine.py
already collected. Real external evidence sources (a static analyzer
subprocess, a dependency scanner) are a later phase; this module's job is
only to give whatever evidence already exists ONE shared shape.

Every method is a stateless pure function - no instance state, so this
class exists purely for a discoverable namespace (`EvidenceCollector.
from_x(...)`), matching how MLflowProvider/other adapters in this project
are organized.
"""

from mcp_project.bug_investigation.bug_models import BugEvidence
from mcp_project.bug_investigation.bug_scan_models import CodeFinding
from mcp_project.bug_investigation.evidence import Evidence
from mcp_project.code_investigation.static_analysis_models import StaticAnalysisFinding


class EvidenceCollector:
    @staticmethod
    def from_bug_evidence(items: list[BugEvidence], id_prefix: str = "ev") -> list[Evidence]:
        """bug_service.py's BugEvidence already carries every field the
        shared Evidence type needs (type/source/description/confidence/
        timestamp/file/line/commit) - this is a direct field copy, not a
        reinterpretation."""
        return [
            Evidence(
                id=f"{id_prefix}-{i}",
                type=item.type,
                source=item.source,
                description=item.description,
                confidence=item.confidence,
                timestamp=item.timestamp,
                file=item.file,
                line=item.line,
                commit=item.commit,
            )
            for i, item in enumerate(items, start=1)
        ]

    @staticmethod
    def from_code_finding(finding: CodeFinding, id_: str) -> Evidence:
        """A CodeFinding IS itself the observation (a static-pattern hit or
        an LLM's read of the source) - `type` distinguishes which, since
        those carry very different evidentiary weight. reproduction/
        severity/category are preserved in metadata rather than dropped,
        since finding_adapters.py's Finding-level fields are built FROM
        this evidence, not the other way around."""
        return Evidence(
            id=id_,
            type="static_pattern" if finding.source.startswith("pattern:") else "llm_code_review",
            source=finding.source,
            description=finding.description,
            confidence=finding.confidence,
            file=finding.file,
            line=finding.line,
            metadata={
                "reproduction": finding.reproduction,
                "severity": finding.severity,
                "category": finding.category,
            },
        )

    @staticmethod
    def from_static_analysis_finding(finding: StaticAnalysisFinding, id_: str) -> Evidence:
        """A real tool's own reported fact (a ruff rule match, a bandit
        finding) - `confidence` maps the tool's OWN confidence signal
        where it has one (bandit) onto Evidence's possible/likely scale;
        ruff has no confidence concept, so its evidence stays at the
        possible/likely default ("possible"). Every tool-native detail
        (rule id, bandit's test_name, column, the tool's raw severity/
        confidence strings) is kept in metadata - never dropped - so a
        finding stays traceable back to exactly what the tool reported."""
        confidence = "likely" if finding.confidence == "high" else "possible"
        description = f"[{finding.rule}] {finding.message}" if finding.rule else finding.message
        return Evidence(
            id=id_,
            type="static_analysis",
            source=finding.tool,
            description=description,
            confidence=confidence,
            file=finding.file,
            line=finding.line,
            metadata={
                "tool": finding.tool,
                "rule": finding.rule,
                "test_name": finding.test_name,
                "column": finding.column,
                "tool_severity": finding.severity,
                "tool_confidence": finding.confidence,
                **finding.raw,
            },
        )

    @staticmethod
    def from_investigation_evidence(items: list[Evidence]) -> list[Evidence]:
        """investigation_engine.py already emits the shared Evidence type
        directly (Step 6's design decision) - genuinely a pass-through.
        Kept as an explicit method, not skipped, so every pipeline is
        normalized through EvidenceCollector the same way, and a future
        change that needs to touch ALL evidence (e.g. redaction, a new
        derived field) has exactly one place to land for every source."""
        return list(items)
