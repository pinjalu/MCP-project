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
import os
import re
from pathlib import Path

from .scanner import IGNORED_DIR_NAMES
from .security import resolve_within_project

MAX_SOURCE_CHARS = 5_000

_PY_TEST_FILE_RE = re.compile(r"^(test_.+|.+_test)\.py$")
_JS_TEST_FILE_RE = re.compile(r"^.+\.(test|spec)\.(js|jsx|ts|tsx)$")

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
    return {"framework": framework, "test_directories": test_directories, "test_files": sorted(test_files)}


def list_test_files(root: Path) -> list[str]:
    """Just the discovered test file paths - a thin slice of discover_tests()."""
    return discover_tests(root)["test_files"]


def list_test_cases(root: Path, test_file: str) -> list[dict]:
    """List individual test cases (name, line, enclosing class) inside one test file."""
    target = _resolve_test_file(root, test_file)

    if target.suffix == ".py":
        tree = _parse_python(target)
        return _list_python_test_cases(tree)
    if _JS_TEST_FILE_RE.match(target.name):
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
            if _PY_TEST_FILE_RE.match(filename):
                python_files.append(rel)
            elif _JS_TEST_FILE_RE.match(filename):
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
