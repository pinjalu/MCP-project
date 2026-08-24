"""Static (never-executes-the-code) safety gate for LLM-generated
reproduction test code, used by reproduction_engine.py before any
generated test is ever written to disk or run.

The core rule this module exists to enforce: UNTRUSTED AI-GENERATED CODE
MUST NOT BE EXECUTED TO VALIDATE IT. validate() only ever calls `ast.parse`
(builds a syntax tree - never evaluates a single expression in the code)
and walks the resulting tree looking for a short blocklist of dangerous
imports/calls/patterns. This is deliberately NOT a sandbox and NOT a
complete security scanner - the brief is explicit that "the important
requirement is: untrusted AI code must not be executed directly," not
"guarantee arbitrary generated code is 100% safe." A determined adversary
could still write dangerous code this blocklist doesn't recognize; the
real containment for whatever gets past this check is
reproduction_engine.py's isolated workspace (a throwaway directory copy,
never the registered project) plus the post-run source-hash integrity
check - defense in depth, not a single point of trust.

Blocked, at minimum (per the brief):
  - subprocess / os.system / os.popen / process creation
  - eval / exec / __import__ / compile
  - network access (socket, requests, urllib, http, ftplib, smtplib)
  - credential/environment access (os.environ, os.getenv)
  - filesystem escape (an absolute path given to open(), or a "../"/"..\\"
    traversal pattern anywhere in a string literal)
Importing the project's own code under test, and ordinary test/assert
code, is never touched by any of these checks.
"""

import ast
from pathlib import Path

# Blocking the whole `os` module (not just os.system/os.popen/os.environ)
# is a deliberately blunt instrument: a reproduction test investigating a
# Python logic bug essentially never has a legitimate need for it, and the
# brief itself says not to aim for a "perfect security scanner" - simple
# and safe beats clever and leaky here.
_BLOCKED_MODULE_ROOTS = {
    "os", "subprocess", "socket", "requests", "urllib", "http", "ftplib", "smtplib", "telnetlib", "ctypes", "pty", "shutil",
}
_BLOCKED_CALL_NAMES = {"eval", "exec", "__import__", "compile"}
# (module_alias, attribute) pairs blocked even if the blanket module block
# above were ever narrowed later - defense in depth, not load-bearing today.
_BLOCKED_ATTR_CALLS = {
    ("os", "system"), ("os", "popen"), ("os", "fork"), ("os", "spawnl"), ("os", "spawnv"),
    ("subprocess", "run"), ("subprocess", "call"), ("subprocess", "Popen"), ("subprocess", "check_output"),
    ("socket", "socket"),
}
_BLOCKED_ATTRS = {("os", "environ"), ("os", "getenv")}
_TRAVERSAL_MARKERS = ("../", "..\\")


def _looks_absolute(path_value: str) -> bool:
    """Path(...).is_absolute() alone is platform-dependent in a way that
    matters here: on Windows, PureWindowsPath("/etc/passwd").is_absolute()
    is FALSE (Windows requires a drive letter to count as absolute) - a
    real gap this project's own reproduction runs (on Windows) would
    otherwise miss for a POSIX-style path. A leading "/" is checked
    explicitly, in addition to Path.is_absolute(), so this catches both
    styles regardless of which OS this validator itself runs on."""
    return path_value.startswith("/") or Path(path_value).is_absolute()


class UnsafeReproductionTestError(Exception):
    """Raised by callers that treat an unsafe test as fatal rather than
    retryable - reproduction_engine.py itself uses validate()'s return
    value instead, to support its retry-with-feedback loop."""


def validate(code: str) -> tuple[bool, list[str]]:
    """Returns (is_safe, reasons). reasons is empty iff is_safe is True.
    Never raises for merely-unsafe code - a syntax error or a blocked
    pattern are both reported as "not safe", not an exception, so callers
    can uniformly retry generation with the reasons as feedback."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, [f"generated test does not parse as valid Python: {e}"]

    reasons: list[str] = []
    for node in ast.walk(tree):
        reasons.extend(_check_node(node))

    # Belt-and-braces: a traversal pattern can appear in a string literal
    # ast.walk already visits (ast.Constant) - checked separately here so
    # the message is specific to "traversal", not folded into the open()
    # check above (which only looks at open()'s own first argument).
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and any(m in node.value for m in _TRAVERSAL_MARKERS):
            reasons.append(f"blocked path-traversal pattern in string literal: {node.value!r}")

    return not reasons, reasons


def _check_node(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [f"blocked import: {alias.name}" for alias in node.names if alias.name.split(".")[0] in _BLOCKED_MODULE_ROOTS]

    if isinstance(node, ast.ImportFrom):
        root = (node.module or "").split(".")[0]
        return [f"blocked import: {node.module}"] if root in _BLOCKED_MODULE_ROOTS else []

    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if (node.value.id, node.attr) in _BLOCKED_ATTRS:
            return [f"blocked credential/environment access: {node.value.id}.{node.attr}"]
        return []

    if isinstance(node, ast.Call):
        return _check_call(node)

    return []


def _check_call(node: ast.Call) -> list[str]:
    func = node.func
    if isinstance(func, ast.Name):
        if func.id in _BLOCKED_CALL_NAMES:
            return [f"blocked call: {func.id}(...)"]
        if func.id == "open" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            path_value = node.args[0].value
            if _looks_absolute(path_value):
                return [f"blocked filesystem access: open({path_value!r}) uses an absolute path"]
        return []

    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        if (func.value.id, func.attr) in _BLOCKED_ATTR_CALLS:
            return [f"blocked call: {func.value.id}.{func.attr}(...)"]

    return []
