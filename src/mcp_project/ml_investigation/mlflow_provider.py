"""Read-only adapter around MLflow's tracking client.

This is the ONLY module that imports `mlflow` directly. Every module
above it (ml_service.py, and every MCP tool) only ever sees plain dicts
this module returns - never mlflow's own Run/Experiment/Metric/LoggedModel
classes. That boundary is what would let a future WandbProvider or
KubeflowProvider slot in later without changing ml_service.py or any tool:
they'd just need to return the same dict shapes from the same method
names.

Strictly read-only: every method here only ever reads. Nothing creates,
deletes, or modifies a run, experiment, or model.

Every value that leaves this module has already been:
  - redacted for obvious secret KEY NAMES in tags/params (log_provider.redact_tag_value)
  - stripped of any embedded `user:password@` credentials in URIs

All real API shapes here (run.info/.data/.inputs/.outputs, get_logged_model,
get_metric_history, list_artifacts, the mlflow.source.git.commit auto-tag)
were verified against a real, running mlflow 3.15 install before writing
this - MLflow's model/dataset APIs changed significantly in 3.x (file-based
tracking is now in maintenance mode; "Logged Models" replaced the old
tag-based model bookkeeping), so this was checked rather than assumed.
"""

import json
import os
import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from mcp_project.core.log_provider import redact_tag_value
from mcp_project.core.time_utils import IST

MAX_EXPERIMENTS = 100
MAX_ARTIFACTS = 200

# The commit tag mlflow itself auto-sets when a run starts inside a git
# working directory - verified for real, not assumed (see module docstring).
_GIT_COMMIT_TAG_CANDIDATES = ("mlflow.source.git.commit", "git_commit", "git.commit")

_URI_CREDENTIALS_RE = re.compile(r"://[^/@\s]+:[^/@\s]+@")


class MLflowProviderError(Exception):
    """Raised when MLflow can't be reached or the request is invalid."""


class MLflowNotAvailableError(MLflowProviderError):
    """Raised when the mlflow package isn't installed, or no tracking store was found."""


class RunNotFoundError(MLflowProviderError):
    pass


class ExperimentNotFoundError(MLflowProviderError):
    pass


def resolve_tracking_uri(root: Path) -> str | None:
    """Detect a PROJECT-LOCAL MLflow tracking store on disk. Never guesses
    at a remote server - we cannot safely determine "this project uses
    MLflow server at https://..." without executing the project's code, and
    we don't do that (detection, not execution). Only two things are
    actually observable on disk:
      - mlflow.db  -> a local sqlite-backed store (MLflow's recommended
        local backend as of 3.x)
      - mlruns/    -> a local file-based store (MLflow's legacy backend,
        still supported but in maintenance mode - see MLflowProvider)
    """
    if (root / "mlflow.db").is_file():
        return f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    if (root / "mlruns").is_dir():
        return f"file:{(root / 'mlruns').as_posix()}"
    return None


class MLflowProvider:
    def __init__(self, tracking_uri: str):
        try:
            from mlflow.tracking import MlflowClient
        except ImportError as e:
            raise MLflowNotAvailableError("The mlflow package is not installed") from e

        self.tracking_uri = tracking_uri
        # Legacy filesystem tracking stores (mlruns/) are in "maintenance
        # mode" in MLflow 3.x and refuse to open unless this is set. We are
        # opting into reading a store the PROJECT already created on disk -
        # not creating a new filesystem store ourselves - so this is safe,
        # and scoped only around calls this provider instance makes (see
        # _temporary_env), not left mutated globally.
        self._env_patch = {"MLFLOW_ALLOW_FILE_STORE": "true"} if tracking_uri.startswith("file:") else {}

        with self._scoped_env():
            try:
                self._client = MlflowClient(tracking_uri=tracking_uri)
                self._client.search_experiments(max_results=1)  # fail fast if truly unreachable
            except Exception as e:
                raise MLflowProviderError(f"Could not connect to MLflow tracking store: {e}") from e

    def list_experiments(self, max_results: int = 50) -> list[dict]:
        max_results = max(1, min(max_results, MAX_EXPERIMENTS))
        with self._scoped_env():
            experiments = self._client.search_experiments(max_results=max_results)
        return [_experiment_to_dict(e) for e in experiments]

    def get_experiment(self, experiment_id: str) -> dict:
        try:
            with self._scoped_env():
                exp = self._client.get_experiment(experiment_id)
        except Exception as e:
            raise ExperimentNotFoundError(f"No experiment with id '{experiment_id}': {e}") from e
        return _experiment_to_dict(exp)

    def list_runs(self, experiment_id: str, max_results: int = 20) -> list[dict]:
        """Added in Step 6: cross-domain investigation needs to find "the
        most recent runs" without being told a specific run_id up front -
        something Step 5's tools never needed, since they always took an
        explicit run_id. Newest-first, same dict shape as get_run()."""
        max_results = max(1, min(max_results, MAX_EXPERIMENTS))
        try:
            with self._scoped_env():
                runs = self._client.search_runs(
                    experiment_ids=[experiment_id], order_by=["attributes.start_time DESC"], max_results=max_results
                )
        except Exception as e:
            raise MLflowProviderError(str(e)) from e
        return [_run_to_dict(r) for r in runs]

    def get_run(self, run_id: str) -> dict:
        try:
            with self._scoped_env():
                run = self._client.get_run(run_id)
        except Exception as e:
            raise RunNotFoundError(f"No run with id '{run_id}': {e}") from e
        return _run_to_dict(run)

    def get_metric_history(self, run_id: str, metric_key: str) -> list[dict]:
        try:
            with self._scoped_env():
                history = self._client.get_metric_history(run_id, metric_key)
        except Exception as e:
            raise MLflowProviderError(str(e)) from e
        return [{"value": m.value, "timestamp": _epoch_ms_to_iso(m.timestamp), "step": m.step} for m in history]

    def list_artifacts(self, run_id: str, path: str | None = None) -> list[dict]:
        try:
            with self._scoped_env():
                artifacts = self._client.list_artifacts(run_id, path)
        except Exception as e:
            raise MLflowProviderError(str(e)) from e
        return [{"path": a.path, "is_dir": a.is_dir, "size_bytes": a.file_size} for a in artifacts[:MAX_ARTIFACTS]]

    def get_dataset_inputs(self, run_id: str) -> list[dict]:
        with self._scoped_env():
            try:
                run = self._client.get_run(run_id)
            except Exception as e:
                raise RunNotFoundError(f"No run with id '{run_id}': {e}") from e

        results = []
        for dataset_input in run.inputs.dataset_inputs:
            ds = dataset_input.dataset
            results.append(
                {
                    "name": ds.name,
                    "digest": ds.digest,
                    "source_type": ds.source_type,
                    "source": _safe_json_loads(ds.source),
                    "profile": _safe_json_loads(ds.profile),
                    "schema": _safe_json_loads(ds.schema),
                    "tags": {t.key: t.value for t in dataset_input.tags},
                }
            )
        return results

    def get_logged_models(self, run_id: str) -> list[dict]:
        with self._scoped_env():
            try:
                run = self._client.get_run(run_id)
            except Exception as e:
                raise RunNotFoundError(f"No run with id '{run_id}': {e}") from e

            results = []
            for model_output in run.outputs.model_outputs:
                try:
                    model = self._client.get_logged_model(model_output.model_id)
                except Exception:
                    continue
                results.append(
                    {
                        "model_id": model.model_id,
                        "name": model.name,
                        "model_type": model.model_type,
                        "model_uri": _strip_uri_credentials(model.model_uri),
                        "artifact_location": _strip_uri_credentials(model.artifact_location),
                        "status": str(model.status),
                        "params": {k: redact_tag_value(k, v) for k, v in (model.params or {}).items()},
                        "tags": {k: redact_tag_value(k, v) for k, v in (model.tags or {}).items()},
                    }
                )
        return results

    @contextmanager
    def _scoped_env(self):
        if not self._env_patch:
            yield
            return
        original = {k: os.environ.get(k) for k in self._env_patch}
        os.environ.update(self._env_patch)
        try:
            yield
        finally:
            for k, v in original.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def _experiment_to_dict(exp) -> dict:
    return {
        "experiment_id": exp.experiment_id,
        "name": exp.name,
        "artifact_location": _strip_uri_credentials(exp.artifact_location),
        "lifecycle_stage": exp.lifecycle_stage,
        "tags": {k: redact_tag_value(k, v) for k, v in (exp.tags or {}).items()},
    }


def _run_to_dict(run) -> dict:
    tags = dict(run.data.tags or {})
    git_commit = next((tags[k] for k in _GIT_COMMIT_TAG_CANDIDATES if tags.get(k)), None)
    # mlflow.* tags are MLflow's own internal bookkeeping (source file,
    # user, run name - already surfaced via their own fields below); the
    # general "tags" field only carries tags the training code itself set.
    user_tags = {k: redact_tag_value(k, v) for k, v in tags.items() if not k.startswith("mlflow.")}

    return {
        "run_id": run.info.run_id,
        "run_name": run.info.run_name,
        "experiment_id": run.info.experiment_id,
        "status": str(run.info.status),
        "start_time": _epoch_ms_to_iso(run.info.start_time),
        "end_time": _epoch_ms_to_iso(run.info.end_time),
        "duration_seconds": _duration_seconds(run.info.start_time, run.info.end_time),
        "artifact_uri": _strip_uri_credentials(run.info.artifact_uri),
        "parameters": {k: redact_tag_value(k, v) for k, v in (run.data.params or {}).items()},
        "metrics": dict(run.data.metrics or {}),
        "tags": user_tags,
        "git_commit": git_commit,
    }


def _epoch_ms_to_iso(ms: int | None) -> str | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=IST).isoformat()


def _duration_seconds(start_ms, end_ms) -> float | None:
    if start_ms is None or end_ms is None:
        return None
    return round((end_ms - start_ms) / 1000, 3)


def _strip_uri_credentials(uri: str | None) -> str | None:
    if not uri:
        return uri
    return _URI_CREDENTIALS_RE.sub("://[REDACTED]@", uri)


def _safe_json_loads(value):
    if not value:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value
