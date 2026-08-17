"""Unit tests for the Step 6 investigator adapters. Uses real temp git
repos and a real (throwaway, sqlite) MLflow store - never mocks the
underlying Step 3/4/5 services, since the whole point of these adapters
is to prove they compose correctly with the real thing."""

import subprocess

import mlflow

from mcp_project.bug_models import BugInvestigationStore
from mcp_project.investigators import BugInvestigator, MLInvestigator, TestInvestigator
from mcp_project.registry import ProjectRegistry
from mcp_project.test_history import TestRunStore


class _FakeEngine:
    """investigators only ever touch .bug_investigation_store / .test_run_store."""

    def __init__(self):
        self.bug_investigation_store = BugInvestigationStore()
        self.test_run_store = TestRunStore()


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _init_repo(path):
    _run_git(["init", "-q", "-b", "main"], path)
    _run_git(["config", "user.email", "test@example.com"], path)
    _run_git(["config", "user.name", "Test User"], path)


def _commit_all(path, message):
    _run_git(["add", "-A"], path)
    _run_git(["commit", "-q", "-m", message], path)


# --- routing (.supports()) ---


def test_bug_investigator_supports_bug_keywords():
    assert BugInvestigator().supports("Why is the checkout API failing?") is True


def test_bug_investigator_does_not_support_unrelated_question():
    assert BugInvestigator().supports("What color is the sky?") is False


def test_test_investigator_supports_test_keywords():
    assert TestInvestigator().supports("Why is this test failing?") is True


def test_ml_investigator_supports_ml_keywords():
    assert MLInvestigator().supports("Why did the F1 metric regress?") is True
    assert MLInvestigator().supports("Why did the ML service performance degrade?") is True


# --- BugInvestigator.investigate ---


def test_bug_investigator_gathers_evidence_and_graph_nodes(tmp_path):
    (tmp_path / "checkout.py").write_text("class Checkout:\n    pass\n")
    engine = _FakeEngine()

    result = BugInvestigator().investigate(tmp_path, "project-a", "checkout is broken", engine)

    assert result.domain == "bug"
    assert any(n.type == "file" and n.id == "file:checkout.py" for n in result.nodes)


# --- TestInvestigator.investigate ---


def test_test_investigator_runs_related_tests_and_reports_failure(tmp_path):
    (tmp_path / "test_checkout.py").write_text("def test_checkout():\n    assert 1 == 2\n")
    engine = _FakeEngine()

    result = TestInvestigator().investigate(tmp_path, "project-a", "checkout test is failing", engine)

    assert result.candidate == "Related test failure"
    assert any(ev.type == "test_failure" for ev in result.evidence)
    assert any(ev.type == "stack_trace" and ev.file == "test_checkout.py" for ev in result.evidence)


def test_test_investigator_reports_unknown_when_no_related_tests(tmp_path):
    (tmp_path / "README.md").write_text("nothing here")
    engine = _FakeEngine()

    result = TestInvestigator().investigate(tmp_path, "project-a", "checkout is broken", engine)

    assert result.evidence == []
    assert any("related to this question" in u.question for u in result.unknowns)


# --- MLInvestigator.investigate ---


def test_ml_investigator_reports_unknown_when_mlflow_not_detected(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')")
    engine = _FakeEngine()

    result = MLInvestigator().investigate(tmp_path, "project-a", "why did the model f1 regress?", engine)

    assert result.evidence == []
    assert any("MLflow tracking store" in u.reason for u in result.unknowns)


def test_ml_investigator_compares_latest_two_runs_automatically(tmp_path):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("customer-churn")
    with mlflow.start_run(run_name="run-a"):
        mlflow.log_metric("f1", 0.87)
    with mlflow.start_run(run_name="run-b"):
        mlflow.log_metric("f1", 0.74)

    engine = _FakeEngine()
    result = MLInvestigator().investigate(tmp_path, "project-a", "why did the model f1 regress?", engine)

    assert any(ev.type == "metric" for ev in result.evidence)
    assert any(n.type == "run" for n in result.nodes)
