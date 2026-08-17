"""Tests use a real sqlite-backed mlflow tracking store under tmp_path,
and real throwaway git repos - never a real MLflow server or real repos."""

import subprocess

import mlflow
import pandas as pd
from mlflow.data.pandas_dataset import from_pandas

from mcp_project.ml_service import compare_runs, investigate_ml_experiment


def _uri_for(root):
    return f"sqlite:///{(root / 'mlflow.db').as_posix()}"


def _log_run(root, run_name, params=None, metrics=None, tags=None, dataset_rows=None, dataset_digest_seed=None):
    mlflow.set_tracking_uri(_uri_for(root))
    mlflow.set_experiment("customer-churn")
    with mlflow.start_run(run_name=run_name) as run:
        for k, v in (params or {}).items():
            mlflow.log_param(k, v)
        for k, v in (metrics or {}).items():
            mlflow.log_metric(k, v)
        for k, v in (tags or {}).items():
            mlflow.set_tag(k, v)
        if dataset_rows is not None:
            df = pd.DataFrame(dataset_rows)
            source_name = f"data_{dataset_digest_seed or run_name}.csv"
            df.to_csv(source_name, index=False)
            dataset = from_pandas(df, source=source_name, name="training_data")
            mlflow.log_input(dataset, context="training")
        return run.info.run_id


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _init_repo(path):
    _run_git(["init", "-q", "-b", "main"], path)
    _run_git(["config", "user.email", "test@example.com"], path)
    _run_git(["config", "user.name", "Test User"], path)


def _commit_all(path, message):
    _run_git(["add", "-A"], path)
    _run_git(["commit", "-q", "-m", message], path)


def _head_hash(path):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=True).stdout.strip()


# --- compare_runs: metrics ---


def test_compare_runs_detects_metric_regression_for_higher_is_better(tmp_path):
    run_a = _log_run(tmp_path, "run-a", metrics={"f1": 0.87})
    run_b = _log_run(tmp_path, "run-b", metrics={"f1": 0.74})

    result = compare_runs(tmp_path, run_a, run_b)

    assert result["metric_differences"]["f1"]["regressed"] is True
    assert result["metric_differences"]["f1"]["direction"] == "higher_is_better"
    assert result["regressed_metrics"] == ["f1"]
    assert result["regression_detected"] is True


def test_compare_runs_detects_improvement_not_regression(tmp_path):
    run_a = _log_run(tmp_path, "run-a", metrics={"f1": 0.70})
    run_b = _log_run(tmp_path, "run-b", metrics={"f1": 0.90})

    result = compare_runs(tmp_path, run_a, run_b)

    assert result["metric_differences"]["f1"]["regressed"] is False
    assert result["regression_detected"] is False


def test_compare_runs_handles_lower_is_better_metrics(tmp_path):
    run_a = _log_run(tmp_path, "run-a", metrics={"loss": 0.2})
    run_b = _log_run(tmp_path, "run-b", metrics={"loss": 0.5})

    result = compare_runs(tmp_path, run_a, run_b)

    assert result["metric_differences"]["loss"]["direction"] == "lower_is_better"
    assert result["metric_differences"]["loss"]["regressed"] is True


def test_compare_runs_respects_explicit_primary_metric(tmp_path):
    run_a = _log_run(tmp_path, "run-a", metrics={"f1": 0.87, "accuracy": 0.5})
    run_b = _log_run(tmp_path, "run-b", metrics={"f1": 0.74, "accuracy": 0.9})

    result = compare_runs(tmp_path, run_a, run_b, primary_metric="accuracy")

    # accuracy improved, even though f1 regressed - primary_metric should drive regression_detected
    assert result["regression_detected"] is False


def test_compare_runs_leaves_direction_unknown_for_unrecognized_metric_name(tmp_path):
    run_a = _log_run(tmp_path, "run-a", metrics={"custom_score": 5.0})
    run_b = _log_run(tmp_path, "run-b", metrics={"custom_score": 3.0})

    result = compare_runs(tmp_path, run_a, run_b)

    assert result["metric_differences"]["custom_score"]["direction"] == "unknown"
    assert result["metric_differences"]["custom_score"]["regressed"] is None


# --- compare_runs: parameters ---


def test_compare_runs_only_reports_differing_parameters(tmp_path):
    run_a = _log_run(tmp_path, "run-a", params={"learning_rate": "0.001", "model_type": "xgboost"})
    run_b = _log_run(tmp_path, "run-b", params={"learning_rate": "0.01", "model_type": "xgboost"})

    result = compare_runs(tmp_path, run_a, run_b)

    assert result["parameter_differences"] == {"learning_rate": {"run_a": "0.001", "run_b": "0.01"}}


# --- compare_runs: dataset ---


def test_compare_runs_detects_dataset_digest_change(tmp_path):
    run_a = _log_run(tmp_path, "run-a", dataset_rows={"age": [25, 30]}, dataset_digest_seed="a")
    run_b = _log_run(tmp_path, "run-b", dataset_rows={"age": [25, 30, 45]}, dataset_digest_seed="b")

    result = compare_runs(tmp_path, run_a, run_b)

    assert any("digest changed" in d for d in result["dataset_differences"])
    assert any("row count changed" in d for d in result["dataset_differences"])
    assert result["datasets_available"] is True


def test_compare_runs_dataset_unavailable_when_not_logged(tmp_path):
    run_a = _log_run(tmp_path, "run-a")
    run_b = _log_run(tmp_path, "run-b")

    result = compare_runs(tmp_path, run_a, run_b)

    assert result["dataset_differences"] == []
    assert result["datasets_available"] is False


# --- compare_runs: feature schema ---


def test_compare_runs_detects_added_feature(tmp_path):
    run_a = _log_run(tmp_path, "run-a", dataset_rows={"age": [25, 30]}, dataset_digest_seed="a")
    run_b = _log_run(tmp_path, "run-b", dataset_rows={"age": [25, 30], "income": [1, 2]}, dataset_digest_seed="b")

    result = compare_runs(tmp_path, run_a, run_b)

    assert result["feature_schema_differences"]["added"] == ["income"]


# --- compare_runs: git ---


def test_compare_runs_links_git_commits_and_finds_changed_files(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "preprocessing.py").write_text("v1")
    _commit_all(tmp_path, "initial")
    commit_a = _head_hash(tmp_path)

    (tmp_path / "preprocessing.py").write_text("v2")
    _commit_all(tmp_path, "change preprocessing")
    commit_b = _head_hash(tmp_path)

    run_a = _log_run(tmp_path, "run-a", tags={"mlflow.source.git.commit": commit_a})
    run_b = _log_run(tmp_path, "run-b", tags={"mlflow.source.git.commit": commit_b})

    result = compare_runs(tmp_path, run_a, run_b)

    assert result["git_differences"]["available"] is True
    assert result["git_differences"]["commits_differ"] is True
    assert any(f["path"] == "preprocessing.py" for f in result["git_differences"]["changed_files"])


def test_compare_runs_git_unavailable_when_commit_not_recorded(tmp_path):
    run_a = _log_run(tmp_path, "run-a")
    run_b = _log_run(tmp_path, "run-b")

    result = compare_runs(tmp_path, run_a, run_b)

    assert result["git_differences"]["available"] is False


# --- investigate_ml_experiment ---


def test_investigate_ml_experiment_builds_high_confidence_candidate_from_code_and_regression(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "preprocessing.py").write_text("v1")
    _commit_all(tmp_path, "initial")
    commit_a = _head_hash(tmp_path)
    (tmp_path / "preprocessing.py").write_text("v2")
    _commit_all(tmp_path, "change preprocessing")
    commit_b = _head_hash(tmp_path)

    run_a = _log_run(tmp_path, "run-35", metrics={"f1": 0.87}, tags={"mlflow.source.git.commit": commit_a})
    run_b = _log_run(tmp_path, "run-42", metrics={"f1": 0.74}, tags={"mlflow.source.git.commit": commit_b})

    report = investigate_ml_experiment(tmp_path, "project-a", run_a, run_b, question="Why did run 42 do worse?")

    assert report.regression_detected is True
    assert report.confidence == "high"
    top_candidate = report.candidate_causes[0]
    assert "Code changed" in top_candidate.cause
    assert any(e.type == "git_diff" and e.file == "preprocessing.py" for e in report.evidence)


def test_investigate_ml_experiment_reports_unknown_confidence_with_no_signals(tmp_path):
    run_a = _log_run(tmp_path, "run-a", metrics={"f1": 0.8})
    run_b = _log_run(tmp_path, "run-b", metrics={"f1": 0.8})

    report = investigate_ml_experiment(tmp_path, "project-a", run_a, run_b)

    assert report.regression_detected is False
    assert report.candidate_causes == []
    assert report.confidence == "unknown"


def test_investigate_ml_experiment_never_fabricates_missing_dataset_or_git_info(tmp_path):
    run_a = _log_run(tmp_path, "run-a", metrics={"f1": 0.9})
    run_b = _log_run(tmp_path, "run-b", metrics={"f1": 0.7})

    report = investigate_ml_experiment(tmp_path, "project-a", run_a, run_b)

    assert report.dataset_differences == []
    assert report.git_changes["available"] is False
    assert any("Git commit metadata was not recorded" in limit for limit in report.limitations)
    assert any("Dataset metadata was not recorded" in limit for limit in report.limitations)
