"""Thin adapters wrapping the existing Step 3/4/5 domain services,
translating their already-correct output into the shared Evidence /
TimelineEvent / graph-node / graph-edge shapes InvestigationEngine
understands.

None of bug_service.py, test_service.py, or ml_service.py were changed to
build this - every existing Step 3/4/5 MCP tool still calls exactly the
code it always did. These adapters are purely additive, and each one
REUSES existing functions rather than re-implementing their logic:
  - BugInvestigator  -> bug_service.investigate() directly (Step 4)
  - TestInvestigator -> bug_service.find_related_tests() (Step 4, to go
    from free-text keywords to candidate tests - Step 3 never needed this,
    it always took an exact test name) + test_service.run_single() /
    get_failure() / get_stack_trace() (Step 3, to actually run them and
    analyze failures)
  - MLInvestigator   -> ml_service.list_experiments() / list_runs() (to
    find "the two most recent runs" when none were named) +
    ml_service.investigate_ml_experiment() (Step 5, which ALREADY returns
    the shared Evidence type - zero translation needed for ML evidence)
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from mcp_project.bug_investigation import bug_context, bug_service
from mcp_project.testing import test_discovery, test_executor, test_service
from mcp_project.ml_investigation import ml_service
from mcp_project.bug_investigation.evidence import Evidence
from mcp_project.bug_investigation.investigation_graph import InvestigationEdge, InvestigationNode
from mcp_project.bug_investigation.investigation_models import TimelineEvent, Unknown
from mcp_project.ml_investigation.mlflow_provider import MLflowProviderError

MAX_TESTS_TO_RUN = 5
MAX_ML_RUNS_PER_EXPERIMENT = 10

_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*")


def _matches(question: str, keywords: set[str]) -> bool:
    words = {w.lower() for w in _WORD_RE.findall(question)}
    return bool(words & keywords)


@dataclass
class InvestigatorResult:
    """What one investigator hands back to the engine - not yet merged,
    not yet deduplicated, evidence/edge ids are still investigator-local."""

    domain: str
    evidence: list[Evidence] = field(default_factory=list)
    timeline_events: list[TimelineEvent] = field(default_factory=list)
    nodes: list[InvestigationNode] = field(default_factory=list)
    edges: list[InvestigationEdge] = field(default_factory=list)
    unknowns: list[Unknown] = field(default_factory=list)
    candidate: str | None = None
    candidate_confidence: str = "unknown"


class BugInvestigator:
    domain = "bug"
    keywords = {
        "bug", "error", "errors", "fail", "fails", "failing", "crash", "crashing",
        "exception", "500", "api", "service", "endpoint", "broken",
    }

    def supports(self, question: str) -> bool:
        return _matches(question, self.keywords)

    def investigate(self, root: Path, project_id: str, question: str, engine) -> InvestigatorResult:
        report = bug_service.investigate(root, project_id, engine.bug_investigation_store, engine.test_run_store, question)
        result = InvestigatorResult(domain=self.domain)

        for i, be in enumerate(report.evidence, start=1):
            result.evidence.append(
                Evidence(
                    id=f"local-{i}", type=be.type, source=be.source, description=be.description,
                    confidence=be.confidence, timestamp=be.timestamp, file=be.file, line=be.line, commit=be.commit,
                )
            )

        for item in report.related_code:
            result.nodes.append(
                InvestigationNode(id=f"file:{item['file']}", type="file", label=item["file"], project_id=project_id, metadata={"relevance": item["relevance"]})
            )

        for change in report.recent_changes:
            commit_node = InvestigationNode(id=f"commit:{change['commit']}", type="commit", label=change["message"], project_id=project_id)
            result.nodes.append(commit_node)
            for f in change["files"]:
                file_node = InvestigationNode(id=f"file:{f}", type="file", label=f, project_id=project_id)
                result.nodes.append(file_node)
                result.edges.append(InvestigationEdge(source=commit_node.id, target=file_node.id, relationship="modifies", confidence="possible"))

        for t in report.related_tests:
            result.nodes.append(InvestigationNode(id=f"test:{t['file']}::{t['test']}", type="test", label=t["test"], project_id=project_id))

        for event in report.timeline:
            result.timeline_events.append(
                TimelineEvent(timestamp=event.get("timestamp"), type=event.get("type", "event"), description=event.get("description", ""), source="bug_investigation")
            )

        for limitation in report.limitations:
            result.unknowns.append(Unknown(question="What could the bug investigation not determine?", reason=limitation, impact="Some bug-domain evidence may be incomplete."))

        if report.root_cause_assessment and report.root_cause_assessment.candidate_cause:
            result.candidate = report.root_cause_assessment.candidate_cause
            result.candidate_confidence = report.root_cause_assessment.confidence

        return result


class TestInvestigator:
    domain = "test"
    keywords = {"test", "tests", "pytest", "assert", "unittest", "testing"}

    def supports(self, question: str) -> bool:
        return _matches(question, self.keywords)

    def investigate(self, root: Path, project_id: str, question: str, engine) -> InvestigatorResult:
        result = InvestigatorResult(domain=self.domain)
        keywords = bug_context.extract_context(question)["identified_keywords"]

        try:
            related_tests = bug_service.find_related_tests(root, keywords, [])
        except test_discovery.TestDiscoveryError:
            related_tests = []

        if not related_tests:
            result.unknowns.append(
                Unknown(question="Which tests are related to this question?", reason="No test files matched the extracted keywords", impact="Test evidence could not be gathered")
            )
            return result

        any_failed = False
        local_id = 0
        for entry in related_tests[:MAX_TESTS_TO_RUN]:
            try:
                run = test_service.run_single(root, project_id, engine.test_run_store, entry["file"], entry["test"], timeout=30)
            except test_executor.TestExecutionError:
                continue

            test_node = InvestigationNode(id=f"test:{entry['file']}::{entry['test']}", type="test", label=entry["test"], project_id=project_id)
            result.nodes.append(test_node)
            result.timeline_events.append(
                TimelineEvent(
                    timestamp=run.get("timestamp"), type="test_failure" if run["status"] == "failed" else "test_run",
                    description=f"{entry['test']} {run['status']}", source="test_run",
                )
            )

            if run["status"] == "failed":
                any_failed = True
                failure_info = test_service.get_failure(engine.test_run_store, run["run_id"])
                local_id += 1
                result.evidence.append(
                    Evidence(
                        id=f"local-{local_id}", type="test_failure", source="test_run",
                        description=f"{entry['test']} failed: {failure_info.get('exception')}",
                        confidence="likely", file=entry["file"],
                    )
                )
                if failure_info.get("file"):
                    local_id += 1
                    result.evidence.append(
                        Evidence(
                            id=f"local-{local_id}", type="stack_trace", source="test_run",
                            description=f"Failure traced to {failure_info['file']}:{failure_info.get('line')}",
                            confidence="likely", file=failure_info["file"], line=failure_info.get("line"),
                        )
                    )
                    file_node = InvestigationNode(id=f"file:{failure_info['file']}", type="file", label=failure_info["file"], project_id=project_id)
                    result.nodes.append(file_node)
                    result.edges.append(InvestigationEdge(source=test_node.id, target=file_node.id, relationship="fails", confidence="likely", evidence_ids=[f"local-{local_id}"]))

        if any_failed:
            result.candidate = "Related test failure"
            result.candidate_confidence = "medium"

        return result


class MLInvestigator:
    domain = "ml"
    keywords = {"ml", "model", "experiment", "experiments", "f1", "accuracy", "metric", "metrics", "mlflow", "dataset", "run", "regression", "performance", "degrade", "degraded"}

    def supports(self, question: str) -> bool:
        return _matches(question, self.keywords)

    def investigate(self, root: Path, project_id: str, question: str, engine) -> InvestigatorResult:
        result = InvestigatorResult(domain=self.domain)

        detection = ml_service.detect(root)
        if not detection.get("mlflow_detected"):
            result.unknowns.append(
                Unknown(question="Was there a relevant ML experiment?", reason="No MLflow tracking store detected for this project", impact="ML evidence could not be gathered")
            )
            return result

        try:
            experiments = ml_service.list_experiments(root)["experiments"]
            all_runs = []
            for exp in experiments:
                all_runs.extend(ml_service.list_runs(root, exp["experiment_id"], max_results=MAX_ML_RUNS_PER_EXPERIMENT)["runs"])
        except MLflowProviderError as e:
            result.unknowns.append(Unknown(question="Which ML runs are relevant?", reason=str(e), impact="ML evidence could not be gathered"))
            return result

        dated_runs = sorted((r for r in all_runs if r.get("start_time")), key=lambda r: r["start_time"])
        if len(dated_runs) < 2:
            result.unknowns.append(
                Unknown(question="Which two runs should be compared?", reason="Fewer than two MLflow runs with timestamps were found", impact="ML run comparison could not be performed")
            )
            return result

        run_a_id, run_b_id = dated_runs[-2]["run_id"], dated_runs[-1]["run_id"]
        report = ml_service.investigate_ml_experiment(root, project_id, run_a_id, run_b_id, question=question)

        # ML's evidence is ALREADY the shared Evidence type (Step 5's design
        # decision paying off) - no translation needed, just local ids.
        for i, ev in enumerate(report.evidence, start=1):
            ev.id = f"local-{i}"
            result.evidence.append(ev)

        run_a_node = InvestigationNode(id=f"run:{run_a_id}", type="run", label="earlier run", project_id=project_id)
        run_b_node = InvestigationNode(id=f"run:{run_b_id}", type="run", label="later run", project_id=project_id)
        result.nodes.extend([run_a_node, run_b_node])

        git = report.git_changes
        if git.get("available"):
            commit_a_node = InvestigationNode(id=f"commit:{git['commit_a']}", type="commit", label=git["commit_a"][:12], project_id=project_id)
            commit_b_node = InvestigationNode(id=f"commit:{git['commit_b']}", type="commit", label=git["commit_b"][:12], project_id=project_id)
            result.nodes.extend([commit_a_node, commit_b_node])
            result.edges.append(InvestigationEdge(source=run_a_node.id, target=commit_a_node.id, relationship="uses_commit", confidence="observed"))
            result.edges.append(InvestigationEdge(source=run_b_node.id, target=commit_b_node.id, relationship="uses_commit", confidence="observed"))
            for f in git.get("changed_files", []):
                file_node = InvestigationNode(id=f"file:{f['path']}", type="file", label=f["path"], project_id=project_id)
                result.nodes.append(file_node)
                result.edges.append(InvestigationEdge(source=commit_b_node.id, target=file_node.id, relationship="modifies", confidence="possible"))

        for name, diff in report.metric_differences.items():
            result.timeline_events.append(
                TimelineEvent(timestamp=None, type="metric_change", description=f"{name}: {diff['run_a']} -> {diff['run_b']}", source="mlflow")
            )

        for limitation in report.limitations:
            result.unknowns.append(Unknown(question="What could the ML investigation not determine?", reason=limitation, impact="Some ML-domain evidence may be incomplete."))

        if report.candidate_causes:
            top = report.candidate_causes[0]
            result.candidate = top.cause
            result.candidate_confidence = top.confidence

        return result
