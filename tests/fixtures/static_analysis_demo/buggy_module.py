"""Intentionally buggy fixture file for static-analysis integration tests.

Every issue below is deliberate - do NOT "fix" this file. Phase 1 tests
and the run_static_analysis() demo run against this fixture and assert
real findings at real lines. No real secrets: the value below is a fixed,
obviously-fake placeholder string, not a credential.
"""


def get_total(items):
    total = 0
    for item in items:
        total += item
    return tota  # undefined name (typo for "total") - ruff F821


def run_command(command_string):
    return eval(command_string)  # dynamic code execution - ruff S307 / bandit B307


API_PASSWORD = "not-a-real-secret-fixture-value"  # hardcoded password string - ruff S105 / bandit B105


def load_settings(path):
    try:
        with open(path) as f:
            return f.read()
    except Exception:
        pass  # silently swallowed exception
