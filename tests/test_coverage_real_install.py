"""The real proof for Phase 8: an actual pytest-cov install from PyPI, not a
mock - confirms measure_coverage=True produces a real coverage percentage,
not just that the plumbing doesn't crash. Mirrors
test_project_env_real_install.py's pattern (real venv creation + a real,
lightweight network install) - kept in its own file for the same reason:
slower than the rest of the suite, easy to skip separately if ever needed.
"""

from mcp_project import project_env
from mcp_project.test_executor import run_pytest


def test_run_pytest_with_coverage_installs_pytest_cov_and_reports_real_percentage(tmp_path):
    (tmp_path / "requirements.txt").write_text("iniconfig\n")
    (tmp_path / "math_utils.py").write_text("def add(a, b):\n    return a + b\n\n\ndef subtract(a, b):\n    return a - b\n")
    (tmp_path / "test_math_utils.py").write_text("from math_utils import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n")

    # First call: pytest itself gets installed via the existing bootstrap
    # (project_env.py), but NOT pytest-cov - that's a separate, opt-in step.
    first = run_pytest(tmp_path, None, timeout=120)
    assert first["status"] == "passed"
    assert not project_env.venv_has_pytest_cov(tmp_path)

    install_report = project_env.ensure_pytest_cov(tmp_path, timeout=120)
    assert install_report["attempted"] is True
    assert install_report["success"] is True
    assert project_env.venv_has_pytest_cov(tmp_path)

    result = run_pytest(tmp_path, None, timeout=120, measure_coverage=True)

    assert result["status"] == "passed"
    assert result["coverage"] is not None
    # subtract() is never called by the test - real, partial coverage, not 100%.
    assert 0 < result["coverage"]["line_coverage_percent"] < 100
