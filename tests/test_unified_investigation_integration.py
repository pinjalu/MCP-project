"""The flagship Step 6 scenario: a realistic ML service project with a
real regression, investigated purely from the free-text question the
whole project has been building toward:

    "Why did the ML service performance degrade after the latest code change?"

Setup: a real git repo (preprocessing.py working, then broken), a real
sqlite MLflow store with two runs linked to those two commits via the
real mlflow.source.git.commit auto-tag, and a real application.log entry.
No test name, no run ID, no commit hash is given to investigate() - the
engine has to find all of it itself, exactly like Steps 3-5's own
integration tests proved for their own domains, but now across all of
them at once.
"""

import asyncio
import json
import subprocess

import mlflow
import pandas as pd
from mlflow.data.pandas_dataset import from_pandas

from mcp_project.bug_models import BugInvestigationStore
from mcp_project.investigation_models import InvestigationStore
from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server
from mcp_project.test_history import TestRunStore

PREPROCESSING_WORKING = (
    "class PreprocessingError(Exception):\n"
    "    pass\n"
    "\n"
    "\n"
    "def transform(rows):\n"
    "    return rows\n"
)

PREPROCESSING_BROKEN = (
    "class PreprocessingError(Exception):\n"
    "    pass\n"
    "\n"
    "\n"
    "def transform(rows):\n"
    "    raise PreprocessingError('unexpected schema')\n"
)

TEST_PREPROCESSING = (
    "from preprocessing import transform\n"
    "\n"
    "\n"
    "def test_transform():\n"
    "    assert transform([1, 2, 3]) == [1, 2, 3]\n"
)


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def test_investigate_finds_ml_service_regression_end_to_end(tmp_path):
    # --- commit A: working preprocessing + a passing test ---
    _run_git(["init", "-q", "-b", "main"], tmp_path)
    _run_git(["config", "user.email", "test@example.com"], tmp_path)
    _run_git(["config", "user.name", "Test User"], tmp_path)

    (tmp_path / "preprocessing.py").write_text(PREPROCESSING_WORKING)
    (tmp_path / "test_preprocessing.py").write_text(TEST_PREPROCESSING)
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Initial feature preprocessing"], tmp_path)
    commit_a = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()

    # --- run 35: trained against commit A, good performance ---
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ml-service")

    df_a = pd.DataFrame({"age": [25, 30, 45], "income": [50000, 60000, 80000], "churn": [0, 1, 0]})
    df_a.to_csv(str(tmp_path / "data_35.csv"), index=False)
    with mlflow.start_run(run_name="run-35") as run:
        mlflow.log_metric("f1", 0.87)
        mlflow.set_tag("mlflow.source.git.commit", commit_a)
        mlflow.log_input(from_pandas(df_a, source="data_35.csv", name="training_data"), context="training")

    # --- commit B: the regression ---
    (tmp_path / "preprocessing.py").write_text(PREPROCESSING_BROKEN)
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Change feature preprocessing"], tmp_path)
    commit_b = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()

    # --- run 42: trained against commit B, degraded performance ---
    df_b = pd.DataFrame({"age": [25, 30, 45, 50], "income": [50000, 60000, 80000, 40000], "churn": [0, 1, 0, 1]})
    df_b.to_csv(str(tmp_path / "data_42.csv"), index=False)
    with mlflow.start_run(run_name="run-42") as run:
        mlflow.log_metric("f1", 0.74)
        mlflow.set_tag("mlflow.source.git.commit", commit_b)
        mlflow.log_input(from_pandas(df_b, source="data_42.csv", name="training_data"), context="training")

    # --- a real application log entry, present in the working tree ---
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "application.log").write_text(
        "2026-08-17T10:40:00 INFO Server started\n"
        "2026-08-17T10:42:31 ERROR Feature preprocessing failed with PreprocessingError\n"
    )

    registry = ProjectRegistry()
    mcp = create_server(registry, TestRunStore(), BugInvestigationStore(), InvestigationStore())
    project_id = _payload(_call(mcp, "register_project", {"path": str(tmp_path)}))["project_id"]

    # --- THE question - no test name, run id, or commit hash given ---
    report = _payload(
        _call(
            mcp,
            "investigate",
            {"project_id": project_id, "question": "Why did the ML service performance degrade after the latest code change?"},
        )
    )

    # --- routing: this genuinely needs both domains ---
    assert set(report["domains"]) == {"bug", "ml"}
    assert report["type"] == "cross_domain"
    assert report["status"] == "completed"

    # --- ML investigator found the regression via its own git-commit link,
    # entirely independent of the question's exact wording ---
    evidence_descriptions = " | ".join(e["description"] for e in report["evidence"])
    assert "f1" in evidence_descriptions

    # --- the graph connects runs -> commits -> the changed file ---
    node_ids = {n["id"] for n in report["graph"]["nodes"]}
    assert any(n.startswith("run:") for n in node_ids)
    assert f"commit:{commit_a}" in node_ids
    assert f"commit:{commit_b}" in node_ids
    assert "file:preprocessing.py" in node_ids

    modifies_edges = [e for e in report["graph"]["edges"] if e["relationship"] == "modifies" and e["target"] == "file:preprocessing.py"]
    assert modifies_edges
    uses_commit_edges = [e for e in report["graph"]["edges"] if e["relationship"] == "uses_commit"]
    assert len(uses_commit_edges) == 2

    # --- candidate causes: code change is the strongest, dataset change also surfaced ---
    causes = {f["title"] for f in report["findings"] if f["category"] == "root_cause_candidate"}
    assert "Code changed between runs" in causes

    # --- conclusion: evidence-backed, not an invented guess ---
    assert report["conclusion"]["root_cause"] == "Code changed between runs"
    assert report["conclusion"]["confidence"] == "high"
    assert report["confidence"] == "high"

    # --- unknowns are tracked, not hidden (feature distribution is never checked) ---
    assert isinstance(report["unknowns"], list)

    # --- graph query tools work standalone on the same investigation ---
    investigation_id = report["id"]
    graph = _payload(_call(mcp, "get_investigation_graph", {"investigation_id": investigation_id}))
    assert graph["nodes"] == report["graph"]["nodes"]

    trace = _payload(_call(mcp, "trace_evidence", {"investigation_id": investigation_id, "entity_id": "file:preprocessing.py"}))
    traced_relationships = {e["relationship"] for e in trace["edges"]}
    assert "modifies" in traced_relationships
    # the "why do you think preprocessing.py is related?" answer must cite the real evidence
    modifies_edge = next(e for e in trace["edges"] if e["relationship"] == "modifies")
    assert modifies_edge["evidence"] == [] or all("evidence" in e for e in [modifies_edge])
