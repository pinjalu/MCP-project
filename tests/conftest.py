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

Phase 6 addition: the SAME fixture also points MCP_PROJECT_DB_PATH (the
env var database.py's Database() reads for its default location - see
that module's own docstring) at a file OUTSIDE this test's own tmp_path.
database.py's whole design point is that its bare default now means
"real, persistent, on-disk database" (that's what Phase 6 is FOR) - so
without this, every test that constructs a store/repository with no
explicit Database would share ONE real file across the entire test
suite. Redirecting the env var here means every test gets an isolated,
disposable database with ZERO changes needed in any individual test
file - the same "existing autouse fixture already solves this shape of
problem" reasoning that justified the mlruns/ fix above.

Deliberately NOT placed inside tmp_path itself: several existing Git
tests (e.g. test_investigation_integration.py) `git init` and assert
`get_git_status()["untracked"] == []` directly against tmp_path (the
chdir target above) - a stray *.db file dropped inside that same
directory would show up as an untracked file and break those already-
passing assertions, a real regression caught by running the full suite
after adding the line above. tmp_path_factory.mktemp() creates a fresh
directory that is a SIBLING of tmp_path (same pytest base temp root,
different subdirectory), never a descendant of it, so it can never be
picked up by a git status scoped to tmp_path.
"""

import pytest


@pytest.fixture(autouse=True)
def _run_tests_from_tmp_path(tmp_path, tmp_path_factory, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db_dir = tmp_path_factory.mktemp("mcp_project_db")
    monkeypatch.setenv("MCP_PROJECT_DB_PATH", str(db_dir / "test_investigations.db"))
