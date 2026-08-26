"""Compares application source (source_analysis.py) against discovered tests
(test_discovery.py) to find coverage gaps, prioritizes them, and folds in
git-recency as a regression-risk signal.

Deterministic, no LLM - matches by naming CONVENTION (does a test named
`test_calculate_discount...` exist for `calculate_discount`?), the same
convention test_authoring.py/test_discovery.py already assume project-wide.
This can't know a test truly EXERCISES a function - that needs call-graph
analysis this project doesn't have. Absence of a plausibly-named test is
reported as a gap, not asserted as "definitely untested" - every gap's
`reasons` says exactly what evidence was used, per Part 34.
"""

from pathlib import Path

from mcp_project.code_investigation import git_inspector, source_analysis
from mcp_project.testing import test_discovery

# Keyword-based priority signal - the same "business-critical surface"
# categories your spec calls out (Part 15): auth, payment, authorization.
HIGH_PRIORITY_KEYWORDS = (
    "auth", "login", "logout", "token", "password", "payment", "charge",
    "checkout", "order", "permission", "authoriz", "security", "credential",
)

REGRESSION_LOOKBACK_COMMITS = 5
_PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def analyze_gaps(root: Path) -> dict:
    testable = source_analysis.list_testable_definitions(root)
    routes = source_analysis.detect_web_routes(root)
    route_targets = {(r["file"], r["name"]) for r in routes}

    discovery = test_discovery.discover_tests(root)
    tested_names = _collect_tested_names(root, discovery["test_files"])
    changed_files = _recently_changed_files(root)

    gaps: list[dict] = []
    tested_count = 0
    for definition in testable:
        if definition["type"] == "class":
            continue  # classes aren't directly tested; their methods are
        if _is_covered(definition["name"], tested_names):
            tested_count += 1
            continue
        is_route = (definition["file"], definition["name"]) in route_targets
        gaps.append(_build_gap(definition, is_route, changed_files))

    gaps.sort(key=lambda g: (_PRIORITY_ORDER[g["priority"]], g["file"], g["line"]))

    return {"tested_count": tested_count, "untested_count": len(gaps), "gaps": gaps}


def _collect_tested_names(root: Path, test_files: list[str]) -> set[str]:
    names: set[str] = set()
    for test_file in test_files:
        try:
            cases = test_discovery.list_test_cases(root, test_file)
        except test_discovery.TestDiscoveryError:
            continue
        names.update(_normalize(case["name"]) for case in cases)
    return names


def _normalize(name: str) -> str:
    name = name.lower()
    return name[len("test_"):] if name.startswith("test_") else name


def _is_covered(function_name: str, tested_names: set[str]) -> bool:
    target = function_name.lower().lstrip("_")
    return any(tested.startswith(target) for tested in tested_names)


def _recently_changed_files(root: Path) -> set[str]:
    commit = git_inspector.get_current_commit(root)
    if not commit:
        return set()
    try:
        changed = git_inspector.get_changed_files(root, f"{commit}~{REGRESSION_LOOKBACK_COMMITS}", commit)
    except git_inspector.GitInspectorError:
        return set()
    return {f["path"] for f in changed["files"]}


def _build_gap(definition: dict, is_route: bool, changed_files: set) -> dict:
    reasons = ["no test found matching this function's naming convention"]
    regression_risk = definition["file"] in changed_files
    if regression_risk:
        reasons.append(f"{definition['file']} changed within the last {REGRESSION_LOOKBACK_COMMITS} commits")
    if is_route:
        reasons.append("this is a web-framework route (part of the API surface)")

    return {
        "name": definition["name"],
        "file": definition["file"],
        "line": definition["line"],
        "class": definition["class"],
        "args": definition["args"],
        "docstring": definition["docstring"],
        "priority": _priority_for(definition, is_route, regression_risk),
        "is_route": is_route,
        "regression_risk": regression_risk,
        "reasons": reasons,
        "suggested_categories": _suggested_categories(definition, is_route),
    }


def _priority_for(definition: dict, is_route: bool, regression_risk: bool) -> str:
    name_lower = definition["name"].lower()
    if is_route or regression_risk or any(kw in name_lower for kw in HIGH_PRIORITY_KEYWORDS):
        return "high"
    if not definition["args"] and not definition["docstring"]:
        return "low"  # looks like a trivial getter/constant - Part 15's explicit LOW example
    return "medium"


def _suggested_categories(definition: dict, is_route: bool) -> list[str]:
    categories = ["happy path"]
    if definition["args"]:
        categories += ["invalid input", "boundary value"]
    if is_route:
        categories += ["unauthorized access", "validation errors"]
    name_lower = definition["name"].lower()
    if any(k in name_lower for k in ("delete", "remove")):
        categories.append("missing/nonexistent target")
    if any(k in name_lower for k in ("create", "add", "insert")):
        categories.append("duplicate values")
    return categories
