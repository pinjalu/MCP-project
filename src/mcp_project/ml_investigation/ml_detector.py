"""Detect whether a registered project looks like an ML project, and
separately, whether MLflow tracking specifically appears to be in use.

These are deliberately different questions:
  - "is_ml_project": does this codebase appear to do ML work at all?
  - "mlflow_detected": is there real evidence MLflow tracking is actually
    configured/used here (not just "the project happens to use Python")?

Reuses Step 1's marker-based detection (ProjectScanner.find_markers +
detectors.MARKER_ML_TOOLS) for the mlflow.yml/MLproject signal rather than
re-scanning for those two filenames a second time. Everything else here is
a narrowly-scoped, bounded check for evidence the scanner doesn't already
collect (dependency file contents, notebooks, training scripts, directory
names) - each one added to `evidence` as a human-readable string, never
silently assumed.
"""

import os
from pathlib import Path

from mcp_project.code_investigation.detectors import MARKER_ML_TOOLS
from mcp_project.code_investigation.scanner import IGNORED_DIR_NAMES, ProjectScanner

# Checked against the CONTENTS of dependency-listing files only (never
# README/docs text) - "mlflow is mentioned in the README" is not the same
# evidence as "mlflow is a declared dependency."
ML_DEPENDENCY_NAMES = {
    "mlflow", "scikit-learn", "sklearn", "tensorflow", "torch", "pytorch",
    "xgboost", "lightgbm", "keras", "transformers",
}
_DEPENDENCY_FILES = ("requirements.txt", "pyproject.toml", "setup.py", "environment.yml", "Pipfile")

_TRAINING_SCRIPT_NAMES = {"train.py", "training.py", "train_model.py"}
_DATASET_DIR_NAMES = {"data", "dataset", "datasets"}
_MODEL_DIR_NAMES = {"model", "models"}


def detect_ml_project(root: Path) -> dict:
    markers = ProjectScanner().find_markers(root)
    marker_names = {m.rsplit("/", 1)[-1] for m in markers}
    evidence: list[str] = []

    mlflow_marker_found = bool(marker_names & set(MARKER_ML_TOOLS))
    if mlflow_marker_found:
        evidence.append("MLflow project marker file found (mlflow.yml or MLproject)")

    mlruns_found = (root / "mlruns").is_dir()
    if mlruns_found:
        evidence.append("mlruns/ tracking directory found (local MLflow tracking store)")

    mlflow_db_found = (root / "mlflow.db").is_file()
    if mlflow_db_found:
        evidence.append("mlflow.db found (local sqlite-backed MLflow tracking store)")

    dependency_hits = _find_ml_dependencies(root)
    if dependency_hits:
        plural = "y" if len(dependency_hits) == 1 else "ies"
        evidence.append(f"ML dependenc{plural} declared: {', '.join(sorted(dependency_hits))}")

    notebooks_found = _has_notebooks(root)
    if notebooks_found:
        evidence.append("Jupyter notebook(s) found")

    training_script_found = _has_training_scripts(root)
    if training_script_found:
        evidence.append("training script found (e.g. train.py)")

    if _has_named_dir(root, _DATASET_DIR_NAMES):
        evidence.append("dataset directory found")

    if _has_named_dir(root, _MODEL_DIR_NAMES):
        evidence.append("model directory found")

    # A dataset/ or models/ folder name alone is common in plenty of
    # non-ML projects too - only count it as evidence, never as sufficient
    # proof on its own. Real code/config signals ARE sufficient alone.
    is_ml_project = bool(
        mlflow_marker_found or mlruns_found or mlflow_db_found or dependency_hits or notebooks_found or training_script_found
    )

    # Narrower and stronger than is_ml_project: specifically about MLflow.
    # Must recognize the SAME tracking-store signals mlflow_provider.
    # resolve_tracking_uri() looks for (mlflow.db, mlruns/) - these two
    # checks drifted apart once sqlite became the recommended backend in
    # Step 5, and only real testing in Step 6 caught it.
    mlflow_detected = mlflow_marker_found or mlruns_found or mlflow_db_found or "mlflow" in dependency_hits

    return {"is_ml_project": is_ml_project, "mlflow_detected": mlflow_detected, "evidence": evidence}


def _find_ml_dependencies(root: Path) -> set[str]:
    hits: set[str] = set()
    for filename in _DEPENDENCY_FILES:
        path = root / filename
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace").lower()
        except OSError:
            continue
        for dep in ML_DEPENDENCY_NAMES:
            if dep in text:
                hits.add(dep)
    return hits


def _has_notebooks(root: Path) -> bool:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIR_NAMES]
        if any(f.endswith(".ipynb") for f in filenames):
            return True
    return False


def _has_training_scripts(root: Path) -> bool:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIR_NAMES]
        if any(f in _TRAINING_SCRIPT_NAMES for f in filenames):
            return True
    return False


def _has_named_dir(root: Path, names: set[str]) -> bool:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIR_NAMES]
        if any(d.lower() in names for d in dirnames):
            return True
    return False
