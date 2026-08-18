"""Fast unit tests for detection/skip logic - no real pip/npm installs here
(see test_project_env_real_install.py for the real, slower proof)."""

import os
import subprocess
import sys

from mcp_project import project_env
from mcp_project.project_env import (
    find_js_dependency_file,
    find_python_dependency_file,
    python_venv_executable,
    resolve_js_environment,
    resolve_python_interpreter,
    venv_has_pytest,
)


def _fake_venv(tmp_path, with_pytest=True):
    bin_dir = "Scripts" if os.name == "nt" else "bin"
    py_exe_name = "python.exe" if os.name == "nt" else "python"
    venv_bin = tmp_path / ".venv" / bin_dir
    venv_bin.mkdir(parents=True)
    fake_python = venv_bin / py_exe_name
    fake_python.write_text("")
    if with_pytest:
        pytest_exe_name = "pytest.exe" if os.name == "nt" else "pytest"
        (venv_bin / pytest_exe_name).write_text("")
    return fake_python


# --- Python detection ---


def test_find_python_dependency_file_detects_nonempty_requirements(tmp_path):
    (tmp_path / "requirements.txt").write_text("requests\n")
    assert find_python_dependency_file(tmp_path) == tmp_path / "requirements.txt"


def test_find_python_dependency_file_ignores_empty_requirements(tmp_path):
    (tmp_path / "requirements.txt").write_text("   \n")
    assert find_python_dependency_file(tmp_path) is None


def test_find_python_dependency_file_falls_back_to_pyproject(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    assert find_python_dependency_file(tmp_path) == tmp_path / "pyproject.toml"


def test_find_python_dependency_file_none_when_neither_present(tmp_path):
    assert find_python_dependency_file(tmp_path) is None


def test_python_venv_executable_none_when_no_venv(tmp_path):
    assert python_venv_executable(tmp_path) is None


def test_python_venv_executable_found_when_present(tmp_path):
    fake_python = _fake_venv(tmp_path)
    assert python_venv_executable(tmp_path) == fake_python


# --- resolve_python_interpreter ---


def test_resolve_python_interpreter_uses_sys_executable_with_no_dependency_file(tmp_path):
    (tmp_path / "test_x.py").write_text("def test_x():\n    assert True\n")

    interpreter, report = resolve_python_interpreter(tmp_path)

    assert interpreter == sys.executable
    assert report is None


def test_resolve_python_interpreter_reuses_existing_venv_without_reinstalling(tmp_path):
    (tmp_path / "requirements.txt").write_text("some-package\n")
    fake_python = _fake_venv(tmp_path)

    interpreter, report = resolve_python_interpreter(tmp_path)

    assert interpreter == str(fake_python)
    assert report is None  # nothing was (re)installed - the venv was just reused


def test_venv_has_pytest_false_when_venv_missing_the_pytest_script(tmp_path):
    _fake_venv(tmp_path, with_pytest=False)
    assert venv_has_pytest(tmp_path) is False


def test_venv_has_pytest_true_when_pytest_script_present(tmp_path):
    _fake_venv(tmp_path, with_pytest=True)
    assert venv_has_pytest(tmp_path) is True


def test_resolve_python_interpreter_reinstalls_into_a_venv_left_without_pytest(tmp_path, monkeypatch):
    """Reproduces a real incident: a .venv/ that exists (e.g. an earlier
    install got killed/timed out before `pip install pytest` finished) must
    not be treated as ready - it should be installed into again, not reused
    forever with a permanently missing pytest."""
    (tmp_path / "requirements.txt").write_text("some-package\n")
    fake_python = _fake_venv(tmp_path, with_pytest=False)

    calls = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0] == str(fake_python):
            (fake_python.parent / ("pytest.exe" if os.name == "nt" else "pytest")).write_text("")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(project_env.subprocess, "run", _fake_run)

    interpreter, report = resolve_python_interpreter(tmp_path)

    assert interpreter == str(fake_python)
    assert report["attempted"] is True
    assert report["success"] is True
    # venv creation was skipped (the folder already existed) - only the pip install ran
    assert all("venv" not in cmd for cmd in calls)


# --- JS detection ---


def test_find_js_dependency_file_detects_declared_dependencies(tmp_path):
    (tmp_path / "package.json").write_text('{"dependencies": {"left-pad": "^1.0.0"}}')
    assert find_js_dependency_file(tmp_path) == tmp_path / "package.json"


def test_find_js_dependency_file_ignores_empty_package_json(tmp_path):
    (tmp_path / "package.json").write_text("{}")
    assert find_js_dependency_file(tmp_path) is None


def test_find_js_dependency_file_none_when_missing(tmp_path):
    assert find_js_dependency_file(tmp_path) is None


def test_resolve_js_environment_skips_when_node_modules_already_present(tmp_path):
    (tmp_path / "package.json").write_text('{"dependencies": {"left-pad": "^1.0.0"}}')
    (tmp_path / "node_modules").mkdir()

    assert resolve_js_environment(tmp_path) is None


def test_resolve_js_environment_skips_when_no_dependencies_declared(tmp_path):
    (tmp_path / "package.json").write_text("{}")

    assert resolve_js_environment(tmp_path) is None
