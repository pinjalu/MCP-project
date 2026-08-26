"""Application-code source analysis: enumerate testable functions/classes and
detect web-framework routes, so a later gap-analysis pass has something
concrete to compare test coverage against.

Python-only, the same boundary symbols.py (which this module is built on)
already declares for itself - JS/TS route detection would need a real parser,
not this project's regex-heuristic Jest scanner, and is out of scope here.

Test files are explicitly excluded from every function in this module - this
describes APPLICATION code, not the tests that already cover (or don't
cover) it. "What counts as a test file" is defined in exactly one place
project-wide (test_discovery.PY_TEST_FILE_RE), reused here rather than
redefined, the same discipline test_authoring.py already follows.
"""

from pathlib import Path

from mcp_project.code_investigation import symbols
from mcp_project.testing.test_discovery import PY_TEST_FILE_RE

# Decorator tails that mark a function as a web route, regardless of which
# object they're called on (app.get, router.post, bp.route, ...) - checking
# only the tail keeps this working across Flask/FastAPI/Starlette-style
# variable names without hardcoding a specific app/router variable name.
_ROUTE_DECORATOR_TAILS = {"get", "post", "put", "delete", "patch", "route", "websocket"}

# Base class names that mark a class-based view (Django class-based views,
# Django REST Framework). Checked by name only (no import resolution, same
# limitation symbols.py already documents for itself).
_VIEW_BASE_CLASS_NAMES = {"View", "APIView", "GenericAPIView", "ViewSet", "ModelViewSet"}

_WEB_FRAMEWORK_DEPENDENCY_NAMES = ("fastapi", "flask", "django", "djangorestframework")
_DEPENDENCY_FILE_NAMES = ("requirements.txt", "pyproject.toml", "setup.py", "Pipfile")


def list_testable_definitions(root: Path) -> list[dict]:
    """Every function/method/class in application (non-test) source, minus
    dunder methods (__init__, __repr__, ...) - those are rarely unit-tested
    directly, and including them would just inflate a gap-analysis count
    with things no real tester would flag as untested business logic."""
    return [d for d in symbols.list_definitions(root) if not _is_test_file(d["file"]) and not _is_dunder(d)]


def detect_web_routes(root: Path) -> list[dict]:
    """Function-decorator-based routes (FastAPI/Flask) and class-based views
    (Django/DRF) - reuses the decorator/base-class metadata list_definitions
    already captures, no second AST pass over the project."""
    routes: list[dict] = []
    for d in symbols.list_definitions(root):
        if _is_test_file(d["file"]):
            continue
        if d["type"] in ("function", "method"):
            method = _route_http_method(d["decorators"])
            if method:
                routes.append({"file": d["file"], "name": d["name"], "line": d["line"], "method": method, "kind": "route_function"})
        elif d["type"] == "class" and set(d["bases"]) & _VIEW_BASE_CLASS_NAMES:
            routes.append({"file": d["file"], "name": d["name"], "line": d["line"], "method": None, "kind": "view_class"})
    return routes


def detect_web_framework(root: Path) -> dict:
    """Evidence-based, same style as discover_tests()'s framework confidence:
    checks actual dependency-file CONTENTS, never just 'a views.py exists'."""
    evidence: list[str] = []
    frameworks: set[str] = set()

    for filename in _DEPENDENCY_FILE_NAMES:
        path = root / filename
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace").lower()
        except OSError:
            continue
        for name in _WEB_FRAMEWORK_DEPENDENCY_NAMES:
            if name in text and name not in frameworks:
                frameworks.add(name)
                evidence.append(f"{name} declared as a dependency in {filename}")

    return {"frameworks": sorted(frameworks), "evidence": evidence}


def _is_test_file(file_rel: str) -> bool:
    return bool(PY_TEST_FILE_RE.match(Path(file_rel).name))


def _is_dunder(definition: dict) -> bool:
    name = definition["name"]
    return definition["type"] in ("function", "method") and name.startswith("__") and name.endswith("__")


def _route_http_method(decorators: list[str]) -> str | None:
    for decorator in decorators:
        tail = decorator.rsplit(".", 1)[-1]
        if tail in _ROUTE_DECORATOR_TAILS:
            return tail.upper()
    return None
