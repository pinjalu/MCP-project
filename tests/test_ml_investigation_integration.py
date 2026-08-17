"""End-to-end test of the full ML Experiment Investigator: a real,
throwaway git repo with a working feature-preprocessing implementation, a
real regression committed on top of it, and two real MLflow runs (a real
sqlite tracking store) linked to those two commits via MLflow's own
mlflow.source.git.commit auto-tag - investigated purely from run IDs, the
way a real "why did run 42 do worse than run 35" question would be asked.
"""

import asyncio
import json
import subprocess

import mlflow
import pandas as pd
import pytest
from mlflow.data.pandas_dataset import from_pandas

from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def test_investigate_ml_experiment_finds_the_regression(tmp_path):
    # --- commit A: working preprocessing ---
    _run_git(["init", "-q", "-b", "main"], tmp_path)
    _run_git(["config", "user.email", "test@example.com"], tmp_path)
    _run_git(["config", "user.name", "Test User"], tmp_path)

    (tmp_path / "preprocessing.py").write_text("def transform(df):\n    return df\n")
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Initial feature preprocessing"], tmp_path)
    commit_a = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout.strip()

    # --- run 35: trained against commit A, good performance ---
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("customer-churn")

    df_a = pd.DataFrame({"age": [25, 30, 45], "income": [50000, 60000, 80000], "churn": [0, 1, 0]})
    df_a.to_csv(str(tmp_path / "data_35.csv"), index=False)

    with mlflow.start_run(run_name="run-35") as run:
        mlflow.log_param("learning_rate", "0.001")
        mlflow.log_param("model_type", "xgboost")
        mlflow.log_metric("f1", 0.87)
        mlflow.set_tag("mlflow.source.git.commit", commit_a)
        mlflow.log_input(from_pandas(df_a, source="data_35.csv", name="customer_churn_training"), context="training")
        run_35 = run.info.run_id

    # --- commit B: the regression - preprocessing now drops rows ---
    (tmp_path / "preprocessing.py").write_text("def transform(df):\n    return df.head(1)\n")
    _run_git(["add", "-A"], tmp_path)
    _run_git(["commit", "-q", "-m", "Change feature preprocessing"], tmp_path)
    commit_b = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout.strip()

    # --- run 42: trained against commit B, with a different dataset digest too ---
    df_b = pd.DataFrame({"age": [25, 30, 45, 50], "income": [50000, 60000, 80000, 40000], "churn": [0, 1, 0, 1]})
    df_b.to_csv(str(tmp_path / "data_42.csv"), index=False)

    with mlflow.start_run(run_name="run-42") as run:
        mlflow.log_param("learning_rate", "0.001")
        mlflow.log_param("model_type", "xgboost")
        mlflow.log_metric("f1", 0.74)
        mlflow.set_tag("mlflow.source.git.commit", commit_b)
        mlflow.log_input(from_pandas(df_b, source="data_42.csv", name="customer_churn_training"), context="training")
        run_42 = run.info.run_id

    registry = ProjectRegistry()
    mcp = create_server(registry)
    project_id = _payload(_call(mcp, "register_project", {"path": str(tmp_path)}))["project_id"]

    # --- sanity: individual tools work standalone ---
    experiments = _payload(_call(mcp, "list_experiments", {"project_id": project_id}))
    assert any(e["name"] == "customer-churn" for e in experiments["experiments"])

    metrics_35 = _payload(_call(mcp, "get_run_metrics", {"project_id": project_id, "run_id": run_35}))
    assert metrics_35["metrics"]["f1"] == 0.87

    dataset_info_42 = _payload(_call(mcp, "get_dataset_information", {"project_id": project_id, "run_id": run_42}))
    assert dataset_info_42["available"] is True
    assert dataset_info_42["dataset"]["rows"] == 4

    # --- the actual investigation ---
    report = _payload(
        _call(
            mcp,
            "investigate_ml_experiment",
            {
                "project_id": project_id,
                "run_id_a": run_35,
                "run_id_b": run_42,
                "primary_metric": "f1",
                "question": "Why did experiment 42 perform worse than experiment 35?",
            },
        )
    )

    # --- performance ---
    assert report["regression_detected"] is True
    assert report["metric_differences"]["f1"]["run_a"] == 0.87
    assert report["metric_differences"]["f1"]["run_b"] == 0.74
    assert report["metric_differences"]["f1"]["difference"] == pytest.approx(-0.13)

    # --- code: preprocessing.py identified as changed ---
    assert report["git_changes"]["available"] is True
    assert report["git_changes"]["commits_differ"] is True
    assert any(f["path"] == "preprocessing.py" for f in report["git_changes"]["changed_files"])

    # --- dataset: digest/row count changed, but that's evidence, not asserted as THE cause ---
    assert any("digest changed" in d or "row count changed" in d for d in report["dataset_differences"])

    # --- parameters: identical in this scenario, so no noise ---
    assert report["parameter_differences"] == {}

    # --- evidence includes the specific changed file, not just a vague claim ---
    evidence_files = {e["file"] for e in report["evidence"] if e.get("file")}
    assert "preprocessing.py" in evidence_files

    # --- candidate causes: code change ranks first (git + regression), dataset change also listed ---
    causes = {c["cause"] for c in report["candidate_causes"]}
    assert "Code changed between runs" in causes
    assert "Dataset changed between runs" in causes
    top = report["candidate_causes"][0]
    assert top["cause"] == "Code changed between runs"
    assert top["confidence"] == "high"

    # --- overall confidence and limitations are present and honest ---
    assert report["confidence"] == "high"
    assert isinstance(report["limitations"], list)
    assert not any("Git commit metadata was not recorded" in limit for limit in report["limitations"])

    # --- stand-alone compare_runs tells the identical story ---
    comparison = _payload(
        _call(mcp, "compare_runs", {"project_id": project_id, "run_id_a": run_35, "run_id_b": run_42, "primary_metric": "f1"})
    )
    assert comparison["regression_detected"] is True
    assert comparison["git_differences"]["commit_a"] == commit_a
    assert comparison["git_differences"]["commit_b"] == commit_b
