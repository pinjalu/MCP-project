"""Turns a stored TestRun's raw failure text into structured facts:
exception type, message, and stack frames.

This targets the SPECIFIC formats our own executor produces:
  - pytest, invoked with --tb=short: frame lines look like
    "path/to/file.py:10: in test_name", and the JUnit <failure message="...">
    attribute already gives a clean "ExceptionType: message" string.
  - Jest: Node.js-style stack frames, "at functionName (file:line:col)".

This is NOT a general-purpose traceback parser for every possible format
Python or Node can produce - it's scoped to what test_executor.py actually
generates, which keeps the regexes simple and testable against real output
(see test_failure_parser.py, built from an actual pytest run).
"""

import re

_PYTEST_FRAME_RE = re.compile(r"^(?P<file>.+?):(?P<line>\d+): in (?P<function>.+)$", re.MULTILINE)
_JEST_FRAME_RE = re.compile(
    r"^\s*at\s+(?:(?P<function>[^\s(]+)\s+\()?(?P<file>[^()\s][^():]*):(?P<line>\d+):(?P<col>\d+)\)?\s*$",
    re.MULTILINE,
)


def parse_failure(framework: str | None, failure_message: str | None, failure_text: str | None) -> dict:
    """Returns {"exception": str|None, "message": str|None, "frames": [...]}."""
    if framework == "Jest":
        return _parse_jest_failure(failure_message, failure_text)
    return _parse_pytest_failure(failure_message, failure_text)


def _parse_pytest_failure(failure_message: str | None, failure_text: str | None) -> dict:
    exception_type, message = None, None
    if failure_message:
        if failure_message.startswith("assert "):
            # A bare `assert x == y` failure: pytest's own JUnit message is
            # just the assertion expression text, with NO "ExceptionType: "
            # prefix at all (verified against real pytest output - this is
            # not documented anywhere obvious, so don't assume the general
            # "Type: message" split below applies universally).
            exception_type, message = "AssertionError", failure_message
        elif ": " in failure_message:
            exception_type, message = failure_message.split(": ", 1)
        else:
            exception_type, message = failure_message, ""

    frames = []
    if failure_text:
        for m in _PYTEST_FRAME_RE.finditer(failure_text):
            frames.append(
                {"file": m.group("file").strip(), "line": int(m.group("line")), "function": m.group("function").strip()}
            )

    return {"exception": exception_type, "message": message, "frames": frames}


def _parse_jest_failure(failure_message: str | None, failure_text: str | None) -> dict:
    """Best-effort: Jest/Node stack traces and matcher messages vary a lot
    more than Python's fairly uniform traceback format, so this extracts
    what it reliably can (the first line as the message, `at ...` lines as
    frames) rather than trying to fully categorize every Jest matcher's
    output shape."""
    exception_type, message = None, None
    if failure_message:
        first_line = failure_message.splitlines()[0].strip()
        if ": " in first_line:
            exception_type, message = first_line.split(": ", 1)
        else:
            exception_type, message = None, first_line

    frames = []
    if failure_text:
        for m in _JEST_FRAME_RE.finditer(failure_text):
            frames.append(
                {
                    "file": m.group("file").strip(),
                    "line": int(m.group("line")),
                    "function": (m.group("function") or "<anonymous>").strip(),
                }
            )

    return {"exception": exception_type, "message": message, "frames": frames}
