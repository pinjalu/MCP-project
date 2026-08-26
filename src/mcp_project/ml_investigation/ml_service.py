"""The ML Investigation Service - the orchestrator every Step 5 MCP tool
delegates to.

Mirrors test_service.py (Step 3) and bug_service.py (Step 4)'s role: it
knows nothing about MCP, takes a plain `root: Path` (always obtained by
the caller from ProjectRegistry.get()), and reuses Step 2's git tools
directly (get_changed_files) rather than reimplementing git logic. All
MLflow-specific work is delegated to mlflow_provider.MLflowProvider - this
module never imports `mlflow` itself.
"""

from pathlib import Path

from mcp_project.code_investigation import git_inspector
from mcp_project.ml_investigation import ml_detector
from mcp_project.bug_investigation.evidence import Evidence, score_confidence
from mcp_project.ml_investigation.ml_models import MLInvestigationReport, RootCauseCandidate
from mcp_project.ml_investigation.mlflow_provider import MLflowNotAvailableError, MLflowProvider, resolve_tracking_uri

_HIGHER_IS_BETTER = {"accuracy", "precision", "recall", "f1", "f1_score", "auc", "roc_auc", "r2", "r2_score"}
_LOWER_IS_BETTER = {"loss", "error", "mae", "mse", "rmse", "log_loss", "logloss"}
_REGRESSION_EPSILON = 1e-9  # ignore float noise, not real regressions
_CODE_EXTENSIONS = (".py", ".ipynb", ".r", ".jl")


# --- detection & basic lookups ---


def detect(root: Path) -> dict:
    return ml_detector.detect_ml_project(root)


def list_experiments(root: Path, max_results: int = 50) -> dict:
    return {"experiments": _get_provider(root).list_experiments(max_results=max_results)}


def get_experiment(root: Path, experiment_id: str) -> dict:
    return _get_provider(root).get_experiment(experiment_id)


def list_runs(root: Path, experiment_id: str, max_results: int = 20) -> dict:
    return {"runs": _get_provider(root).list_runs(experiment_id, max_results=max_results)}


def get_run(root: Path, run_id: str) -> dict:
    return _get_provider(root).get_run(run_id)


def get_run_metrics(root: Path, run_id: str) -> dict:
    provider = _get_provider(root)
    run = provider.get_run(run_id)
    history = {}
    for name in run["metrics"]:
        points = provider.get_metric_history(run_id, name)
        if len(points) > 1:  # never claim a "history" for a metric logged only once
            history[name] = points
    return {"metrics": run["metrics"], "history": history}


def get_run_parameters(root: Path, run_id: str) -> dict:
    return {"parameters": _get_provider(root).get_run(run_id)["parameters"]}


def get_run_artifacts(root: Path, run_id: str) -> dict:
    artifacts = _get_provider(root).list_artifacts(run_id)
    return {"artifacts": [{"path": a["path"], "type": "directory" if a["is_dir"] else "file"} for a in artifacts]}


def get_dataset_information(root: Path, run_id: str) -> dict:
    datasets = _get_provider(root).get_dataset_inputs(run_id)
    if not datasets:
        return {"available": False, "reason": "No dataset metadata recorded for this run", "dataset": None}

    ds = datasets[0]
    profile = ds.get("profile") if isinstance(ds.get("profile"), dict) else {}
    return {
        "available": True,
        "reason": None,
        "dataset": {
            "name": ds.get("name"),
            "digest": ds.get("digest"),
            "source_type": ds.get("source_type"),
            "source": ds.get("source"),
            "rows": profile.get("num_rows"),
            "tags": ds.get("tags") or {},
        },
    }


def get_model_information(root: Path, run_id: str) -> dict:
    models = _get_provider(root).get_logged_models(run_id)
    if not models:
        return {"available": False, "reason": "No model was logged for this run", "model": None}

    m = models[0]
    return {
        "available": True,
        "reason": None,
        "model": {
            "name": m.get("name"),
            "model_type": m.get("model_type"),
            "model_uri": m.get("model_uri"),
            "status": m.get("status"),
        },
    }


def get_feature_schema(root: Path, run_id: str) -> dict:
    datasets = _get_provider(root).get_dataset_inputs(run_id)
    if not datasets:
        return {"available": False, "reason": "No dataset metadata recorded for this run", "features": [], "target": None}

    schema = datasets[0].get("schema")
    colspec = schema.get("mlflow_colspec") if isinstance(schema, dict) else None
    if not colspec:
        return {"available": False, "reason": "Dataset was recorded but has no schema information", "features": [], "target": None}

    # MLflow's dataset schema lists columns but doesn't mark which one is
    # the prediction target - we report the full column list rather than
    # guess which column that is.
    features = [{"name": c.get("name"), "type": c.get("type")} for c in colspec]
    return {"available": True, "reason": None, "features": features, "target": None}


# --- comparison ---


def compare_runs(root: Path, run_id_a: str, run_id_b: str, primary_metric: str | None = None) -> dict:
    provider = _get_provider(root)
    run_a = provider.get_run(run_id_a)
    run_b = provider.get_run(run_id_b)

    metric_differences, regressed_metrics = _diff_metrics(run_a["metrics"], run_b["metrics"])
    regression_detected = (
        bool(metric_differences.get(primary_metric, {}).get("regressed")) if primary_metric else bool(regressed_metrics)
    )

    parameter_differences = _diff_parameters(run_a["parameters"], run_b["parameters"])

    datasets_a = provider.get_dataset_inputs(run_id_a)
    datasets_b = provider.get_dataset_inputs(run_id_b)
    dataset_differences = _diff_datasets(datasets_a, datasets_b)

    models_a = provider.get_logged_models(run_id_a)
    models_b = provider.get_logged_models(run_id_b)
    model_differences = _diff_models(models_a, models_b)

    feature_schema_differences = _diff_feature_schemas(datasets_a, datasets_b)
    git_differences = _diff_git(root, run_a, run_b)

    return {
        "run_a": run_id_a,
        "run_b": run_id_b,
        "status_a": run_a["status"],
        "status_b": run_b["status"],
        "duration_a": run_a["duration_seconds"],
        "duration_b": run_b["duration_seconds"],
        "primary_metric": primary_metric,
        "metric_differences": metric_differences,
        "regressed_metrics": regressed_metrics,
        "regression_detected": regression_detected,
        "parameter_differences": parameter_differences,
        "dataset_differences": dataset_differences,
        "datasets_available": bool(datasets_a and datasets_b),
        "model_differences": model_differences,
        "models_available": bool(models_a and models_b),
        "feature_schema_differences": feature_schema_differences,
        "git_differences": git_differences,
    }


def investigate_ml_experiment(
    root: Path, project_id: str, run_id_a: str, run_id_b: str, primary_metric: str | None = None, question: str | None = None
) -> MLInvestigationReport:
    comparison = compare_runs(root, run_id_a, run_id_b, primary_metric=primary_metric)
    evidence, candidates = _build_evidence_and_candidates(comparison)

    overall_confidence = candidates[0].confidence if candidates else "unknown"
    limitations = _build_limitations(comparison)

    return MLInvestigationReport(
        question=question,
        project_id=project_id,
        run_a=run_id_a,
        run_b=run_id_b,
        primary_metric=comparison["primary_metric"],
        metric_differences=comparison["metric_differences"],
        regressed_metrics=comparison["regressed_metrics"],
        regression_detected=comparison["regression_detected"],
        parameter_differences=comparison["parameter_differences"],
        dataset_differences=comparison["dataset_differences"],
        model_differences=comparison["model_differences"],
        feature_schema_differences=comparison["feature_schema_differences"],
        git_changes=comparison["git_differences"],
        evidence=evidence,
        candidate_causes=candidates,
        confidence=overall_confidence,
        limitations=limitations,
    )


# --- diffing internals ---


def _metric_direction(name: str) -> str:
    lower = name.lower()
    if any(k in lower for k in _HIGHER_IS_BETTER):
        return "higher_is_better"
    if any(k in lower for k in _LOWER_IS_BETTER):
        return "lower_is_better"
    return "unknown"


def _diff_metrics(metrics_a: dict, metrics_b: dict) -> tuple[dict, list[str]]:
    differences = {}
    regressed = []
    for name in sorted(set(metrics_a) | set(metrics_b)):
        va, vb = metrics_a.get(name), metrics_b.get(name)
        direction = _metric_direction(name)
        diff = (vb - va) if (va is not None and vb is not None) else None

        is_regressed = None
        if diff is not None and direction != "unknown":
            if direction == "higher_is_better":
                is_regressed = diff < -_REGRESSION_EPSILON
            else:
                is_regressed = diff > _REGRESSION_EPSILON
        if is_regressed:
            regressed.append(name)

        differences[name] = {"run_a": va, "run_b": vb, "difference": diff, "direction": direction, "regressed": is_regressed}
    return differences, regressed


def _diff_parameters(params_a: dict, params_b: dict) -> dict:
    return {
        name: {"run_a": params_a.get(name), "run_b": params_b.get(name)}
        for name in sorted(set(params_a) | set(params_b))
        if params_a.get(name) != params_b.get(name)
    }


def _diff_datasets(datasets_a: list[dict], datasets_b: list[dict]) -> list[str]:
    if not datasets_a or not datasets_b:
        return []  # nothing recorded to compare - not an error, just no evidence

    a, b = datasets_a[0], datasets_b[0]
    differences = []
    if a.get("digest") != b.get("digest"):
        differences.append(f"dataset digest changed ({a.get('digest')} -> {b.get('digest')})")
    if a.get("name") != b.get("name"):
        differences.append(f"dataset name changed ({a.get('name')} -> {b.get('name')})")

    profile_a = a.get("profile") if isinstance(a.get("profile"), dict) else {}
    profile_b = b.get("profile") if isinstance(b.get("profile"), dict) else {}
    rows_a, rows_b = profile_a.get("num_rows"), profile_b.get("num_rows")
    if rows_a is not None and rows_b is not None and rows_a != rows_b:
        differences.append(f"row count changed ({rows_a} -> {rows_b})")

    return differences


def _diff_models(models_a: list[dict], models_b: list[dict]) -> list[str]:
    if not models_a or not models_b:
        return []

    a, b = models_a[0], models_b[0]
    differences = []
    if a.get("model_type") != b.get("model_type"):
        differences.append(f"model type changed ({a.get('model_type')} -> {b.get('model_type')})")
    return differences


def _diff_feature_schemas(datasets_a: list[dict], datasets_b: list[dict]) -> dict:
    schema_a = _colspec_of(datasets_a)
    schema_b = _colspec_of(datasets_b)
    if schema_a is None or schema_b is None:
        return {}

    types_a = {c["name"]: c["type"] for c in schema_a}
    types_b = {c["name"]: c["type"] for c in schema_b}
    added = sorted(set(types_b) - set(types_a))
    removed = sorted(set(types_a) - set(types_b))
    type_changed = sorted(n for n in (set(types_a) & set(types_b)) if types_a[n] != types_b[n])

    result = {}
    if added:
        result["added"] = added
    if removed:
        result["removed"] = removed
    if type_changed:
        result["type_changed"] = type_changed
    return result


def _colspec_of(datasets: list[dict]):
    if not datasets:
        return None
    schema = datasets[0].get("schema")
    if not isinstance(schema, dict):
        return None
    return schema.get("mlflow_colspec")


def _diff_git(root: Path, run_a: dict, run_b: dict) -> dict:
    commit_a, commit_b = run_a.get("git_commit"), run_b.get("git_commit")
    if not commit_a or not commit_b:
        return {"available": False, "reason": "Git commit not recorded for one or both runs", "commit_a": commit_a, "commit_b": commit_b}

    if commit_a == commit_b:
        return {"available": True, "commits_differ": False, "commit_a": commit_a, "commit_b": commit_b, "changed_files": []}

    try:
        changed_files = git_inspector.get_changed_files(root, commit_a, commit_b)["files"]
    except git_inspector.GitInspectorError:
        changed_files = []

    return {"available": True, "commits_differ": True, "commit_a": commit_a, "commit_b": commit_b, "changed_files": changed_files}


# --- evidence & candidate causes ---


def _looks_code_related(path: str) -> bool:
    return path.endswith(_CODE_EXTENSIONS)


def _build_evidence_and_candidates(comparison: dict) -> tuple[list[Evidence], list[RootCauseCandidate]]:
    evidence: list[Evidence] = []
    candidates: list[RootCauseCandidate] = []

    for name, d in comparison["metric_differences"].items():
        if d.get("regressed"):
            evidence.append(
                Evidence(type="metric", source="mlflow", description=f"{name} regressed ({d['run_a']} -> {d['run_b']})", confidence="likely")
            )

    git = comparison["git_differences"]
    if git.get("available") and git.get("commits_differ"):
        evidence.append(
            Evidence(
                type="git_commit", source="mlflow+git",
                description=f"Git commit changed ({git['commit_a']} -> {git['commit_b']})",
                confidence="possible", commit=git["commit_b"],
            )
        )
        supporting = [f"Git commit changed ({git['commit_a']} -> {git['commit_b']})"]
        code_files = [f for f in git["changed_files"] if _looks_code_related(f["path"])]
        strong = 1
        if code_files:
            supporting.append(f"Changed files include code: {', '.join(f['path'] for f in code_files[:5])}")
            strong = 2
            for f in code_files:
                evidence.append(
                    Evidence(type="git_diff", source="git", description=f"{f['path']} changed ({f['status']})", confidence="possible", file=f["path"], commit=git["commit_b"])
                )
        supporting_count = 1 if comparison["regression_detected"] else 0
        if supporting_count:
            supporting.append("Performance regressed between these runs")
        candidates.append(RootCauseCandidate(cause="Code changed between runs", supporting_evidence=supporting, confidence=score_confidence(strong, supporting_count)))

    if comparison["dataset_differences"]:
        for d in comparison["dataset_differences"]:
            evidence.append(Evidence(type="dataset", source="mlflow", description=d, confidence="possible"))
        strong = 1 if any("digest" in d for d in comparison["dataset_differences"]) else 0
        supporting_count = max(len(comparison["dataset_differences"]) - strong, 0)
        candidates.append(
            RootCauseCandidate(cause="Dataset changed between runs", supporting_evidence=list(comparison["dataset_differences"]), confidence=score_confidence(strong, supporting_count))
        )

    if comparison["parameter_differences"]:
        supporting = [f"{name}: {vals['run_a']} -> {vals['run_b']}" for name, vals in comparison["parameter_differences"].items()]
        for name, vals in comparison["parameter_differences"].items():
            evidence.append(Evidence(type="parameter", source="mlflow", description=f"{name} changed ({vals['run_a']} -> {vals['run_b']})", confidence="possible"))
        strong = 1 if comparison["regression_detected"] else 0
        candidates.append(
            RootCauseCandidate(cause="Hyperparameters changed between runs", supporting_evidence=supporting, confidence=score_confidence(strong, max(len(supporting) - strong, 0)))
        )

    schema_diff = comparison["feature_schema_differences"]
    if schema_diff:
        supporting = []
        if schema_diff.get("added"):
            supporting.append(f"New feature(s): {', '.join(schema_diff['added'])}")
        if schema_diff.get("removed"):
            supporting.append(f"Removed feature(s): {', '.join(schema_diff['removed'])}")
        if schema_diff.get("type_changed"):
            supporting.append(f"Type changed: {', '.join(schema_diff['type_changed'])}")
        for s in supporting:
            evidence.append(Evidence(type="feature_schema", source="mlflow", description=s, confidence="possible"))
        candidates.append(RootCauseCandidate(cause="Feature schema changed between runs", supporting_evidence=supporting, confidence=score_confidence(1, max(len(supporting) - 1, 0))))

    if comparison["model_differences"]:
        for d in comparison["model_differences"]:
            evidence.append(Evidence(type="model", source="mlflow", description=d, confidence="possible"))
        candidates.append(RootCauseCandidate(cause="Model changed between runs", supporting_evidence=list(comparison["model_differences"]), confidence=score_confidence(1, 0)))

    _CONFIDENCE_ORDER = {"high": 0, "medium": 1, "low": 2, "unknown": 3}
    candidates.sort(key=lambda c: _CONFIDENCE_ORDER[c.confidence])
    return evidence, candidates


def _build_limitations(comparison: dict) -> list[str]:
    limitations = [
        "Feature distribution comparison is not performed - only schema (names/types), "
        "not the underlying data values, was compared."
    ]
    if not comparison["git_differences"].get("available"):
        limitations.append("Git commit metadata was not recorded for one or both runs - code-change evidence is unavailable.")
    if not comparison["datasets_available"]:
        limitations.append("Dataset metadata was not recorded for one or both runs - dataset-change evidence is unavailable.")
    if not comparison["models_available"]:
        limitations.append("Model metadata was not recorded for one or both runs - model-change evidence is unavailable.")
    return limitations


# --- internals ---


def _get_provider(root: Path) -> MLflowProvider:
    tracking_uri = resolve_tracking_uri(root)
    if tracking_uri is None:
        raise MLflowNotAvailableError(
            "No MLflow tracking store was found for this project (looked for mlflow.db or "
            "mlruns/ at the project root)."
        )
    return MLflowProvider(tracking_uri)
