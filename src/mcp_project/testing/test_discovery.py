"""Static test discovery: find test files, detect the testing framework, and
list individual test cases - all WITHOUT running anything.

This is "detection, not execution," the same principle scanner.py and
detectors.py established in Step 1: we only look at filenames and parse
source into an AST (Python) or scan it with simple patterns (JS). Nothing
here ever imports or runs project code.

Supports exactly three frameworks by design: pytest, unittest, Jest. Other
frameworks (Mocha, Vitest, nose, ...) are out of scope for this step.
"""

import ast
import json
import os
import re
from pathlib import Path

from mcp_project.code_investigation.scanner import IGNORED_DIR_NAMES
from mcp_project.code_investigation.security import resolve_within_project

MAX_SOURCE_CHARS = 5_000

PY_TEST_FILE_RE = re.compile(r"^(test_.+|.+_test)\.py$")
JS_TEST_FILE_RE = re.compile(r"^.+\.(test|spec)\.(js|jsx|ts|tsx)$")

# Evidence sources for framework-detection confidence (see
# _gather_framework_evidence). Content-checked, not just filename presence -
# same "read the actual dependency list" discipline as ml_detector.py.
_PY_DEPENDENCY_FILE_NAMES = ("requirements.txt", "pyproject.toml", "setup.py", "Pipfile")
_PYTEST_CONFIG_FILE_NAMES = ("pytest.ini", "tox.ini")
_JEST_CONFIG_FILE_NAMES = ("jest.config.js", "jest.config.ts", "jest.config.mjs", "jest.config.cjs", "jest.config.json")

_JEST_TEST_RE = re.compile(r"""^\s*(?:test|it)(?:\.\w+)?\(\s*['"`](?P<name>[^'"`]+)['"`]""")
_JEST_DESCRIBE_RE = re.compile(r"""^\s*describe(?:\.\w+)?\(\s*['"`](?P<name>[^'"`]+)['"`]""")


class TestDiscoveryError(Exception):
    """Raised when test discovery can't be carried out for a project/file."""

    __test__ = False


def discover_tests(root: Path) -> dict:
    """Find test files and detect which framework this project uses."""
    if not root.exists() or not root.is_dir():
        raise TestDiscoveryError(f"Cannot discover tests in missing directory: {root}")

    python_files, js_files = _walk_test_files(root)

    if js_files:
        framework = "Jest"
        test_files = js_files
    elif python_files:
        framework = _detect_python_framework(root, python_files)
        test_files = python_files
    else:
        framework = None
        test_files = []

    test_directories = sorted({str(Path(f).parent.as_posix()) for f in test_files} - {"."})
    evidence = _gather_framework_evidence(root, framework, test_files) if framework else []
    confidence = _confidence_from_evidence(evidence) if framework else None
    return {
        "framework": framework,
        "test_directories": test_directories,
        "test_files": sorted(test_files),
        "tests_detected": bool(test_files),
        "confidence": confidence,
        "evidence": evidence,
    }


def list_test_files(root: Path) -> list[str]:
    """Just the discovered test file paths - a thin slice of discover_tests()."""
    return discover_tests(root)["test_files"]


def list_test_cases(root: Path, test_file: str) -> list[dict]:
    """List individual test cases (name, line, enclosing class) inside one test file."""
    target = _resolve_test_file(root, test_file)

    if target.suffix == ".py":
        tree = _parse_python(target)
        return _list_python_test_cases(tree)
    if JS_TEST_FILE_RE.match(target.name):
        source = _read_text(target)
        return _list_jest_test_cases(source)

    raise TestDiscoveryError(f"Unsupported test file type: {test_file}")


def get_test_case(root: Path, test_file: str, test_name: str) -> dict:
    """Find one specific test case's location and (size-limited) source."""
    target = _resolve_test_file(root, test_file)
    cases = list_test_cases(root, test_file)

    match = next((c for c in cases if c["name"] == test_name), None)
    if match is None:
        raise TestDiscoveryError(f"Test case '{test_name}' not found in {test_file}")

    source = _read_text(target)
    if target.suffix == ".py":
        snippet = _extract_python_source(source, match["line"])
    else:
        snippet = _extract_js_block(source, match["line"])

    truncated = len(snippet) > MAX_SOURCE_CHARS
    return {
        "name": match["name"],
        "file": test_file,
        "line": match["line"],
        "class": match["class"],
        "source": snippet[:MAX_SOURCE_CHARS],
        "truncated": truncated,
    }


# --- framework detection evidence (Part 2: never guess silently) ---


def _gather_framework_evidence(root: Path, framework: str, test_files: list[str]) -> list[str]:
    """Human-readable reasons WHY `framework` was picked, one entry per
    independent signal that corroborates it. Matching test-file names is
    always the weakest signal (naming can be coincidental) - a declared
    dependency, a config file, or (for unittest) actual TestCase usage is
    what raises confidence, via _confidence_from_evidence."""
    evidence: list[str] = []
    if test_files:
        plural = "s" if len(test_files) != 1 else ""
        evidence.append(f"{len(test_files)} test file{plural} found matching {framework}'s naming convention")

    if framework == "pytest":
        if _py_dependency_declared(root, "pytest"):
            evidence.append("pytest declared as a dependency")
        config_file = _first_existing(root, _PYTEST_CONFIG_FILE_NAMES)
        if config_file:
            evidence.append(f"{config_file} configuration file found")
        elif _file_contains(root, "pyproject.toml", "[tool.pytest"):
            evidence.append("pyproject.toml has a [tool.pytest.ini_options] section")
        elif _file_contains(root, "setup.cfg", "[tool:pytest]"):
            evidence.append("setup.cfg has a [tool:pytest] section")

    elif framework == "unittest":
        evidence.append("a unittest.TestCase subclass was found in test source")

    elif framework == "Jest":
        if _package_json_declares_dependency(root, "jest"):
            evidence.append("jest declared as a dependency in package.json")
        if _first_existing(root, _JEST_CONFIG_FILE_NAMES):
            evidence.append("jest.config.* file found")
        elif _package_json_has_key(root, "jest"):
            evidence.append('package.json has a top-level "jest" configuration key')

    return evidence


def _confidence_from_evidence(evidence: list[str]) -> str:
    if len(evidence) >= 2:
        return "high"
    if len(evidence) == 1:
        return "medium"
    return "low"


def _py_dependency_declared(root: Path, name: str) -> bool:
    return any(_file_contains(root, filename, name) for filename in _PY_DEPENDENCY_FILE_NAMES)


def _first_existing(root: Path, names: tuple[str, ...]) -> str | None:
    return next((name for name in names if (root / name).is_file()), None)


def _file_contains(root: Path, filename: str, needle: str) -> bool:
    path = root / filename
    if not path.is_file():
        return False
    try:
        return needle.lower() in path.read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        return False


def _package_json_declares_dependency(root: Path, name: str) -> bool:
    data = _read_package_json(root)
    if data is None:
        return False
    deps = {**(data.get("dependencies") or {}), **(data.get("devDependencies") or {})}
    return any(name in dep_name for dep_name in deps)


def _package_json_has_key(root: Path, key: str) -> bool:
    data = _read_package_json(root)
    return data is not None and key in data


def _read_package_json(root: Path) -> dict | None:
    path = root / "package.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (json.JSONDecodeError, OSError):
        return None


# --- internals ---


def _resolve_test_file(root: Path, test_file: str) -> Path:
    try:
        target = resolve_within_project(root, test_file)
    except Exception as e:  # PathSecurityError
        raise TestDiscoveryError(str(e)) from e
    if not target.exists() or not target.is_file():
        raise TestDiscoveryError(f"Test file not found: {test_file}")
    return target


def _walk_test_files(root: Path) -> tuple[list[str], list[str]]:
    resolved_root = root.resolve()
    python_files, js_files = [], []

    for dirpath, dirnames, filenames in os.walk(resolved_root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIR_NAMES]
        for filename in filenames:
            rel = (Path(dirpath) / filename).relative_to(resolved_root).as_posix()
            if PY_TEST_FILE_RE.match(filename):
                python_files.append(rel)
            elif JS_TEST_FILE_RE.match(filename):
                js_files.append(rel)

    return python_files, js_files


def _detect_python_framework(root: Path, test_files: list[str]) -> str:
    """unittest if any test file defines a unittest.TestCase subclass, else pytest.

    pytest is the default because it's a superset runner: it can execute
    both bare `def test_*()` functions AND unittest.TestCase classes. The
    label here is about which CONVENTION the project's tests are written
    in, not which tool we'll use to run them (see test_executor.py).
    """
    for rel_path in test_files:
        tree = _parse_python(root / rel_path, lenient=True)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and any(_base_name(b) == "TestCase" for b in node.bases):
                return "unittest"
    return "pytest"


def _base_name(base: ast.expr) -> str | None:
    if isinstance(base, ast.Attribute):
        return base.attr
    if isinstance(base, ast.Name):
        return base.id
    return None


def _list_python_test_cases(tree: ast.Module) -> list[dict]:
    """Module-level test functions, and test methods one level inside a
    "Test*"-named class - the standard pytest/unittest conventions. We don't
    recurse deeper than that (see module docstring: limitations below)."""
    cases = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name.startswith("test"):
                    cases.append({"name": child.name, "line": child.lineno, "class": node.name})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            cases.append({"name": node.name, "line": node.lineno, "class": None})
    return cases


def _list_jest_test_cases(source: str) -> list[dict]:
    """Heuristic, regex-based scan - NOT a real JS parser (see module docstring).

    Tracks the most recently seen describe(...) name as the "class" for any
    following test()/it() calls. This does not track when a describe block
    actually closes, so tests after a sibling describe may be mislabeled -
    acceptable for common, conventionally-formatted Jest files, not exhaustive.
    """
    cases = []
    current_describe = None
    for line_no, line in enumerate(source.splitlines(), start=1):
        describe_match = _JEST_DESCRIBE_RE.match(line)
        if describe_match:
            current_describe = describe_match.group("name")
            continue
        test_match = _JEST_TEST_RE.match(line)
        if test_match:
            cases.append({"name": test_match.group("name"), "line": line_no, "class": current_describe})
    return cases


def _parse_python(path: Path, lenient: bool = False):
    try:
        source = path.read_text(encoding="utf-8", errors="strict")
        return ast.parse(source, filename=str(path))
    except (UnicodeDecodeError, OSError, SyntaxError) as e:
        if lenient:
            return None
        raise TestDiscoveryError(f"Could not parse {path.name}: {e}") from e


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise TestDiscoveryError(f"Could not read {path.name}: {e}") from e


def _extract_python_source(source: str, start_line: int) -> str:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if hasattr(node, "lineno") and node.lineno == start_line and isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            segment = ast.get_source_segment(source, node)
            if segment:
                return segment
    return ""


def _extract_js_block(source: str, start_line: int, max_lines: int = 200) -> str:
    """Best-effort: from start_line, take lines until brace depth returns to
    zero (after having opened at least one brace), capped at max_lines."""
    lines = source.splitlines()
    collected = []
    depth = 0
    opened = False
    for line in lines[start_line - 1 : start_line - 1 + max_lines]:
        collected.append(line)
        depth += line.count("{") - line.count("}")
        if "{" in line:
            opened = True
        if opened and depth <= 0:
            break
    return "\n".join(collected)
