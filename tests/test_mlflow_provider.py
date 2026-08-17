"""Tests use a REAL, throwaway mlflow tracking store (sqlite, or file-based
for the legacy-store test) under pytest's tmp_path - never a real MLflow
server, never the developer's actual tracking data."""

import mlflow
import pandas as pd
import pytest
from mlflow.data.pandas_dataset import from_pandas

from mcp_project.mlflow_provider import (
    ExperimentNotFoundError,
    MLflowProvider,
    RunNotFoundError,
    _safe_json_loads,
    _strip_uri_credentials,
    resolve_tracking_uri,
)


def _sqlite_uri(tmp_path):
    return f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


def _log_run(tracking_uri, run_name, params=None, metrics=None, metric_steps=None, tags=None, with_dataset=False):
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("customer-churn")
    with mlflow.start_run(run_name=run_name) as run:
        for k, v in (params or {}).items():
            mlflow.log_param(k, v)
        for k, v in (metrics or {}).items():
            mlflow.log_metric(k, v)
        for k, steps in (metric_steps or {}).items():
            for step, value in enumerate(steps):
                mlflow.log_metric(k, value, step=step)
        for k, v in (tags or {}).items():
            mlflow.set_tag(k, v)
        if with_dataset:
            df = pd.DataFrame({"age": [25, 30, 45], "income": [50000, 60000, 80000], "churn": [0, 1, 0]})
            dataset = from_pandas(df, source="test_data.csv", name="customer_churn_training")
            mlflow.log_input(dataset, context="training")
        return run.info.run_id


# --- resolve_tracking_uri ---


def test_resolve_tracking_uri_detects_sqlite_db(tmp_path):
    (tmp_path / "mlflow.db").write_text("")
    assert resolve_tracking_uri(tmp_path) == f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


def test_resolve_tracking_uri_detects_mlruns_dir(tmp_path):
    (tmp_path / "mlruns").mkdir()
    assert resolve_tracking_uri(tmp_path) == f"file:{(tmp_path / 'mlruns').as_posix()}"


def test_resolve_tracking_uri_returns_none_when_nothing_found(tmp_path):
    assert resolve_tracking_uri(tmp_path) is None


# --- MLflowProvider against a real sqlite store ---


def test_list_experiments_returns_created_experiment(tmp_path):
    uri = _sqlite_uri(tmp_path)
    _log_run(uri, "run-a", params={"x": "1"}, metrics={"f1": 0.5})

    provider = MLflowProvider(uri)
    experiments = provider.list_experiments()

    assert any(e["name"] == "customer-churn" for e in experiments)


def test_get_experiment_returns_metadata(tmp_path):
    uri = _sqlite_uri(tmp_path)
    _log_run(uri, "run-a")

    provider = MLflowProvider(uri)
    exp = next(e for e in provider.list_experiments() if e["name"] == "customer-churn")
    fetched = provider.get_experiment(exp["experiment_id"])

    assert fetched["name"] == "customer-churn"
    assert fetched["lifecycle_stage"] == "active"


def test_get_experiment_raises_for_missing_id(tmp_path):
    provider = MLflowProvider(_sqlite_uri(tmp_path))
    with pytest.raises(ExperimentNotFoundError):
        provider.get_experiment("99999")


def test_get_run_returns_params_metrics_and_status(tmp_path):
    uri = _sqlite_uri(tmp_path)
    run_id = _log_run(uri, "run-35", params={"learning_rate": "0.001"}, metrics={"f1": 0.87})

    run = MLflowProvider(uri).get_run(run_id)

    assert run["status"] == "FINISHED"
    assert run["parameters"]["learning_rate"] == "0.001"
    assert run["metrics"]["f1"] == 0.87
    assert run["run_name"] == "run-35"


def test_get_run_raises_for_missing_id(tmp_path):
    provider = MLflowProvider(_sqlite_uri(tmp_path))
    with pytest.raises(RunNotFoundError):
        provider.get_run("does-not-exist")


def test_get_run_extracts_git_commit_tag(tmp_path):
    uri = _sqlite_uri(tmp_path)
    run_id = _log_run(uri, "run-with-git", tags={"mlflow.source.git.commit": "abc123def456"})

    run = MLflowProvider(uri).get_run(run_id)

    assert run["git_commit"] == "abc123def456"


def test_get_run_falls_back_to_custom_git_commit_tag(tmp_path):
    uri = _sqlite_uri(tmp_path)
    run_id = _log_run(uri, "run-custom-git", tags={"git_commit": "def456abc123"})

    run = MLflowProvider(uri).get_run(run_id)

    assert run["git_commit"] == "def456abc123"


def test_get_run_filters_internal_mlflow_tags_from_general_tags(tmp_path):
    uri = _sqlite_uri(tmp_path)
    run_id = _log_run(uri, "run-tags", tags={"team": "data-science"})

    run = MLflowProvider(uri).get_run(run_id)

    assert run["tags"] == {"team": "data-science"}
    assert not any(k.startswith("mlflow.") for k in run["tags"])


def test_get_run_redacts_secret_looking_tags(tmp_path):
    uri = _sqlite_uri(tmp_path)
    run_id = _log_run(uri, "run-secret", tags={"api_key": "sk-abcdefgh12345678"})

    run = MLflowProvider(uri).get_run(run_id)

    assert "sk-abcdefgh12345678" not in run["tags"]["api_key"]
    assert "[REDACTED]" in run["tags"]["api_key"]


def test_get_run_redacts_secret_looking_parameters(tmp_path):
    uri = _sqlite_uri(tmp_path)
    run_id = _log_run(uri, "run-secret-param", params={"db_password": "hunter2222"})

    run = MLflowProvider(uri).get_run(run_id)

    assert "hunter2222" not in run["parameters"]["db_password"]
    assert run["parameters"]["db_password"] == "[REDACTED]"


def test_get_metric_history_includes_all_steps(tmp_path):
    uri = _sqlite_uri(tmp_path)
    run_id = _log_run(uri, "run-history", metric_steps={"f1": [0.5, 0.8, 0.87]})

    history = MLflowProvider(uri).get_metric_history(run_id, "f1")

    assert [h["value"] for h in history] == [0.5, 0.8, 0.87]
    assert [h["step"] for h in history] == [0, 1, 2]


def test_list_artifacts_returns_logged_files(tmp_path):
    uri = _sqlite_uri(tmp_path)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("customer-churn")
    with mlflow.start_run(run_name="run-artifacts") as run:
        artifact_file = tmp_path / "note.txt"
        artifact_file.write_text("hello")
        mlflow.log_artifact(str(artifact_file), artifact_path="model")
        run_id = run.info.run_id

    artifacts = MLflowProvider(uri).list_artifacts(run_id)

    assert any(a["path"] == "model" and a["is_dir"] for a in artifacts)


def test_get_dataset_inputs_returns_recorded_dataset(tmp_path):
    uri = _sqlite_uri(tmp_path)
    run_id = _log_run(uri, "run-dataset", with_dataset=True)

    datasets = MLflowProvider(uri).get_dataset_inputs(run_id)

    assert len(datasets) == 1
    assert datasets[0]["name"] == "customer_churn_training"
    assert datasets[0]["digest"]
    assert datasets[0]["profile"]["num_rows"] == 3
    assert any(c["name"] == "age" for c in datasets[0]["schema"]["mlflow_colspec"])


def test_get_dataset_inputs_empty_when_none_logged(tmp_path):
    uri = _sqlite_uri(tmp_path)
    run_id = _log_run(uri, "run-no-dataset")

    assert MLflowProvider(uri).get_dataset_inputs(run_id) == []


def test_get_logged_models_empty_when_none_logged(tmp_path):
    uri = _sqlite_uri(tmp_path)
    run_id = _log_run(uri, "run-no-model")

    assert MLflowProvider(uri).get_logged_models(run_id) == []


def test_legacy_file_store_is_supported(tmp_path, monkeypatch):
    """A project that already committed an mlruns/ dir (from an older
    mlflow version, before the 3.x maintenance-mode guard existed) should
    still be readable through our provider - and MLFLOW_ALLOW_FILE_STORE
    must not leak into the environment afterward.

    Setup below simulates "data that already exists on disk" by logging
    directly with the env var set (standing in for however that data
    really got there); the assertions that matter are about OUR
    provider's behavior after that, called with no such override active.
    """
    import os

    uri = f"file:{(tmp_path / 'mlruns').as_posix()}"
    with monkeypatch.context() as m:
        m.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        _log_run(uri, "run-file-store", metrics={"f1": 0.5})
    assert "MLFLOW_ALLOW_FILE_STORE" not in os.environ

    provider = MLflowProvider(uri)
    experiments = provider.list_experiments()

    assert any(e["name"] == "customer-churn" for e in experiments)
    assert "MLFLOW_ALLOW_FILE_STORE" not in os.environ  # scoped, not left mutated


# --- pure helper functions ---


def test_strip_uri_credentials_removes_userinfo():
    assert _strip_uri_credentials("postgresql://user:secretpass@host/db") == "postgresql://[REDACTED]@host/db"


def test_strip_uri_credentials_leaves_plain_uri_untouched():
    assert _strip_uri_credentials("file:///tmp/mlruns") == "file:///tmp/mlruns"


def test_strip_uri_credentials_handles_none():
    assert _strip_uri_credentials(None) is None


def test_safe_json_loads_parses_valid_json():
    assert _safe_json_loads('{"a": 1}') == {"a": 1}


def test_safe_json_loads_returns_raw_string_on_invalid_json():
    assert _safe_json_loads("not json") == "not json"


def test_safe_json_loads_returns_none_for_empty_value():
    assert _safe_json_loads(None) is None
    assert _safe_json_loads("") is None
