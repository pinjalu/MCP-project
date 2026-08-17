"""Shared pytest configuration.

MLflow's default local artifact store falls back to "./mlruns" relative
to the process's REAL working directory, regardless of how the tracking
URI (e.g. sqlite:///{tmp_path}/mlflow.db) was scoped - the tracking
DATABASE gets isolated into tmp_path correctly, but logged artifacts
(mlflow.log_artifact, mlflow.log_input, model logging) do not, unless an
explicit artifact_location is set on every experiment.

Discovered the hard way: several Step 5/6 tests left stray `mlruns/`,
`data_a.csv`, `data_b.csv` in the actual project directory after a full
test run - a real leak of test side effects into the developer's real
workspace, not something hypothetical.

This autouse fixture is the systemic fix: for every test that uses
tmp_path (directly, or via a fixture that depends on it), the process's
actual working directory becomes tmp_path for the duration of that test,
so ANY library that writes relative-path files - not just MLflow, not
just the ones already audited - is automatically contained. pytest
restores the real working directory afterward regardless of pass/fail.
"""

import pytest


@pytest.fixture(autouse=True)
def _run_tests_from_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
