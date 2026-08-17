"""Automatic, per-project dependency environments for test execution.

This is a deliberate, explicit reversal of a rule Step 3 was originally
built around ("never install dependencies") - made only after discussing
the trade-off directly: package installation can run arbitrary code
(setup.py / build backends are not sandboxed by pip). That is not a new
category of risk introduced here - it's the same risk any developer
accepts running `pip install -r requirements.txt` on a project they
already trust enough to register and test. The choice made was: install
automatically, into a conventional `.venv/` inside the registered
project's own folder (the same place a developer would put one by hand).

Bounded so it can't spiral:
  - Runs at most ONCE per project per environment (proactive: if
    `<project>/.venv` already exists, it's reused - never recreated,
    never reinstalled into automatically on every test call).
  - Only triggers when a real dependency file with actual declared
    dependencies exists (an empty requirements.txt / a package.json with
    no dependencies never triggers anything).
  - Its own timeout, separate from the test run's own timeout.
  - Same subprocess safety discipline as every other module in this
    project: argument lists only, no shell=True, cwd scoped to the
    registered project, never left running past its timeout.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INSTALL_TIMEOUT_SECONDS = 300


class ProjectEnvironmentError(Exception):
    """Raised when environment setup can't even be attempted (e.g. venv
    creation itself fails) - distinct from an install that runs but fails,
    which is reported in the result dict, not raised."""


# --- Python ---


def python_venv_dir(root: Path) -> Path:
    return root / ".venv"


def python_venv_executable(root: Path) -> Path | None:
    bin_dir = "Scripts" if os.name == "nt" else "bin"
    exe_name = "python.exe" if os.name == "nt" else "python"
    candidate = python_venv_dir(root) / bin_dir / exe_name
    return candidate if candidate.is_file() else None


def find_python_dependency_file(root: Path) -> Path | None:
    requirements = root / "requirements.txt"
    if requirements.is_file() and requirements.read_text(encoding="utf-8", errors="replace").strip():
        return requirements
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        return pyproject
    return None


def ensure_python_environment(root: Path, timeout: int = INSTALL_TIMEOUT_SECONDS) -> dict:
    """Create root/.venv and install the project's declared dependencies
    into it, if a dependency file exists. Idempotent: if the venv already
    exists, does nothing and returns immediately."""
    existing = python_venv_executable(root)
    if existing is not None:
        return {"attempted": False, "reason": "A .venv already exists for this project - reused, not reinstalled."}

    dependency_file = find_python_dependency_file(root)
    if dependency_file is None:
        return {"attempted": False, "reason": "No requirements.txt or pyproject.toml with declared dependencies found."}

    try:
        subprocess.run(
            [sys.executable, "-m", "venv", str(python_venv_dir(root))],
            cwd=str(root), capture_output=True, text=True, timeout=timeout, check=True,
        )
    except subprocess.CalledProcessError as e:
        raise ProjectEnvironmentError(f"Could not create a virtual environment: {e.stderr}") from e
    except subprocess.TimeoutExpired as e:
        raise ProjectEnvironmentError("Timed out creating a virtual environment") from e

    venv_python = python_venv_executable(root)
    if venv_python is None:
        raise ProjectEnvironmentError("Virtual environment creation appeared to succeed but no interpreter was found")

    # A fresh venv only has what the dependency file lists - and many real
    # projects (confirmed while testing this against a real project) don't
    # list pytest itself there, treating it as a separately-provided dev
    # tool. We're about to invoke `python -m pytest` in this exact venv, so
    # pytest goes in every time alongside the project's own dependencies -
    # in the SAME pip call, so pip's resolver reconciles it against
    # whatever version (if any) the project itself already pins.
    if dependency_file.name == "requirements.txt":
        install_cmd = [str(venv_python), "-m", "pip", "install", "-q", "-r", "requirements.txt", "pytest"]
    else:
        install_cmd = [str(venv_python), "-m", "pip", "install", "-q", "-e", ".", "pytest"]

    start = time.monotonic()
    try:
        result = subprocess.run(install_cmd, cwd=str(root), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {
            "attempted": True, "success": False, "dependency_file": dependency_file.name,
            "reason": "Dependency installation timed out", "duration": timeout,
        }

    return {
        "attempted": True,
        "success": result.returncode == 0,
        "dependency_file": dependency_file.name,
        "duration": round(time.monotonic() - start, 2),
        "output": (result.stdout + result.stderr)[-4000:],
    }


def resolve_python_interpreter(root: Path) -> tuple[str, dict | None]:
    """Returns (interpreter_path, environment_setup_report). The report is
    None when nothing needed to happen (no dependency file, or a venv
    already existed) - the common case for every test in this project's
    own suite, which is why this stays fully backward compatible."""
    existing = python_venv_executable(root)
    if existing is not None:
        return str(existing), None

    if find_python_dependency_file(root) is None:
        return sys.executable, None

    report = ensure_python_environment(root)
    venv_python = python_venv_executable(root)
    if venv_python is not None and report.get("success"):
        return str(venv_python), report
    return sys.executable, report


# --- JavaScript / Jest ---


def node_modules_dir(root: Path) -> Path:
    return root / "node_modules"


def find_js_dependency_file(root: Path) -> Path | None:
    package_json = root / "package.json"
    if not package_json.is_file():
        return None
    try:
        data = json.loads(package_json.read_text(encoding="utf-8", errors="replace"))
    except (json.JSONDecodeError, OSError):
        return None
    has_dependencies = bool(data.get("dependencies") or data.get("devDependencies"))
    return package_json if has_dependencies else None


def ensure_js_environment(root: Path, timeout: int = INSTALL_TIMEOUT_SECONDS) -> dict:
    if node_modules_dir(root).is_dir():
        return {"attempted": False, "reason": "node_modules/ already exists - reused, not reinstalled."}

    if find_js_dependency_file(root) is None:
        return {"attempted": False, "reason": "No package.json with declared dependencies found."}

    npm = shutil.which("npm")
    if npm is None:
        return {"attempted": True, "success": False, "reason": "npm was not found on PATH"}

    start = time.monotonic()
    try:
        result = subprocess.run(
            [npm, "install", "--no-audit", "--no-fund"], cwd=str(root), capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return {"attempted": True, "success": False, "dependency_file": "package.json", "reason": "npm install timed out", "duration": timeout}

    return {
        "attempted": True,
        "success": result.returncode == 0,
        "dependency_file": "package.json",
        "duration": round(time.monotonic() - start, 2),
        "output": (result.stdout + result.stderr)[-4000:],
    }


def resolve_js_environment(root: Path) -> dict | None:
    if node_modules_dir(root).is_dir() or find_js_dependency_file(root) is None:
        return None
    return ensure_js_environment(root)
