"""The real proof: an actual pip install from PyPI, not a mock - recreating
the exact scenario that started this feature (a test file that can't even
be collected until its declared dependency is installed).

Uses `iniconfig` on purpose: tiny, zero dependencies of its own, fast to
download - keeps this test's network dependency as light as possible while
still being genuinely real. Slower than the rest of the suite (real venv
creation + a real network install) - kept in its own file so it's easy to
identify/skip separately if ever needed.
"""

import asyncio
import json

from mcp_project.registry import ProjectRegistry
from mcp_project.server import create_server
from mcp_project.test_history import TestRunStore

TEST_FILE = (
    "import iniconfig\n"
    "\n"
    "\n"
    "def test_iniconfig_is_importable():\n"
    "    assert hasattr(iniconfig, 'IniConfig')\n"
)


def _call(mcp, name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def _payload(result):
    return json.loads(result.content[0].text)


def test_run_test_auto_installs_a_real_missing_dependency_then_passes(tmp_path):
    (tmp_path / "requirements.txt").write_text("iniconfig\n")
    (tmp_path / "test_dependency.py").write_text(TEST_FILE)

    registry = ProjectRegistry()
    mcp = create_server(registry, TestRunStore())
    project_id = _payload(_call(mcp, "register_project", {"path": str(tmp_path)}))["project_id"]

    # Before: no .venv exists yet - this is the exact "ModuleNotFoundError"
    # scenario from the participant project, recreated at small scale.
    assert not (tmp_path / ".venv").exists()

    first = _payload(
        _call(mcp, "run_test", {"project_id": project_id, "test_file": "test_dependency.py", "test_name": "test_iniconfig_is_importable", "timeout": 120})
    )

    assert first["status"] == "passed"
    assert (tmp_path / ".venv").exists()
    assert first["environment_setup"]["attempted"] is True
    assert first["environment_setup"]["success"] is True
    assert first["environment_setup"]["dependency_file"] == "requirements.txt"

    # --- second call reuses the venv - no reinstall, no environment_setup noise ---
    second = _payload(
        _call(mcp, "run_test", {"project_id": project_id, "test_file": "test_dependency.py", "test_name": "test_iniconfig_is_importable", "timeout": 30})
    )
    assert second["status"] == "passed"
    assert "environment_setup" not in second
