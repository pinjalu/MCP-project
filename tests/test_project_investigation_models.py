from mcp_project.finding_prioritizer import FindingPriority
from mcp_project.investigation_graph import InvestigationGraph
from mcp_project.project_investigation_models import (
    PROJECT_STATUS_COMPLETED,
    PROJECT_STATUSES,
    RESULT_CATEGORIES,
    RESULT_CATEGORY_UNINVESTIGATED,
    ProjectFindingEntry,
    ProjectInvestigationReport,
)
from mcp_project.unified_models import UnifiedFinding


def _finding():
    return UnifiedFinding(finding_id="f-1", category="bug", title="t", description="d")


def test_finding_entry_defaults_to_uninvestigated():
    entry = ProjectFindingEntry(finding=_finding(), priority=FindingPriority(finding_id="f-1", priority="LOW", score=0))

    assert entry.result_category == RESULT_CATEGORY_UNINVESTIGATED
    assert entry.ai_investigation is None
    assert entry.reproduction is None
    assert entry.verification is None


def test_report_defaults_are_empty_and_completed():
    report = ProjectInvestigationReport(project_id="proj-1")

    assert report.status == PROJECT_STATUS_COMPLETED
    assert report.findings == []
    assert report.verified_bugs == 0
    assert isinstance(report.graph, InvestigationGraph)


def test_result_categories_match_the_brief():
    assert RESULT_CATEGORIES == ("VERIFIED_BUG", "NOT_REPRODUCED", "INCONCLUSIVE", "VERIFICATION_FAILED", "AI_ONLY", "UNINVESTIGATED")


def test_project_statuses_include_completed_partial_failed():
    assert set(PROJECT_STATUSES) == {"COMPLETED", "PARTIAL", "FAILED"}


def test_report_is_json_serializable_with_nested_entries():
    import json

    report = ProjectInvestigationReport(
        project_id="proj-1",
        findings=[ProjectFindingEntry(finding=_finding(), priority=FindingPriority(finding_id="f-1", priority="HIGH", score=60))],
    )

    json.dumps(report.model_dump(mode="json"))  # must not raise
