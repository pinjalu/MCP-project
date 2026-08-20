"""Deterministic, zero-LLM, zero-cost pre-filter for a handful of proven
code footguns. Runs per-line, so every finding gets a real, exact line
number - no guessing, unlike the LLM review pass in code_review_scan.py.

Deliberately narrow: this is a short table of well-known, high-signal
patterns, not a linter replacement. It would NOT have caught the
inverted-conditional session bug or the auth-bypass logic found by hand in
the bsa-chatbot review - that class of bug needs actual semantic reading,
which is exactly why code_review_scan.py's LLM pass exists alongside this.
Every finding here is confidence="possible": a regex match is a real
textual fact, but whether it's actually exploitable/wrong requires reading
the surrounding code, which this module deliberately does not attempt.
"""

import re

PATTERN_HARDCODED_SECRET = "hardcoded_secret"
PATTERN_DYNAMIC_EXEC = "dynamic_exec"
PATTERN_SHELL_EXEC = "shell_exec"
PATTERN_PICKLE_LOAD = "pickle_load"
PATTERN_INNERHTML_SINK = "innerhtml_sink"
PATTERN_SWALLOWED_EXCEPTION = "swallowed_exception"
PATTERN_SQL_STRING_BUILDING = "sql_string_building"

_PLACEHOLDER_SECRETS = {
    "",
    "changeme",
    "password",
    "xxx",
    "test",
    "example",
    "your-secret-key",
    "your_password_here",
    "changethis",
    "secret",
    "todo",
}

_ENV_LOOKUP_MARKERS = ("os.environ", "getenv", "process.env", "ENV[", "env.get")

# Assignment identifier is matched generically (any_identifier = "literal"),
# then the identifier is split into snake_case/camelCase segments and
# checked against these keyword sets - NOT a raw substring match, which
# would false-positive on things like "tokenizer_model" containing "token".
_ASSIGNMENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?<![!=<>])[:=](?!=)\s*['\"]([^'\"]{3,})['\"]")
_CAMEL_SEGMENT_RE = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+")
_SECRET_SINGLE_SEGMENTS = {"password", "passwd", "pwd", "secret", "token"}
_SECRET_SEGMENT_BIGRAMS = {("api", "key"), ("access", "key"), ("auth", "token")}


def _identifier_segments(identifier: str) -> list[str]:
    segments = []
    for chunk in identifier.split("_"):
        segments.extend(m.group(0).lower() for m in _CAMEL_SEGMENT_RE.finditer(chunk))
    return segments


def _looks_like_secret_identifier(identifier: str) -> bool:
    segments = _identifier_segments(identifier)
    if any(s in _SECRET_SINGLE_SEGMENTS for s in segments):
        return True
    return any((segments[i], segments[i + 1]) in _SECRET_SEGMENT_BIGRAMS for i in range(len(segments) - 1))

_DYNAMIC_EXEC_RE = re.compile(r"(?<![.\w])(eval|exec)\s*\(")
_SHELL_EXEC_RE = re.compile(r"subprocess\.\w+\([^)]*shell\s*=\s*True|\bos\.system\s*\(")
_PICKLE_LOAD_RE = re.compile(r"\bpickle\.loads?\s*\(")
_INNERHTML_RE = re.compile(r"\.innerHTML\s*\+?=|dangerouslySetInnerHTML")
_BARE_EXCEPT_RE = re.compile(r"^\s*except\s*:\s*$")
_BROAD_EXCEPT_RE = re.compile(r"^\s*except\s+Exception\s*(as\s+\w+)?\s*:\s*$")
_SQL_KEYWORDS = r"(?:SELECT|INSERT|UPDATE|DELETE)"
_SQL_STRING_BUILDING_RE = re.compile(
    rf"(?i)f['\"][^'\"]*\b{_SQL_KEYWORDS}\b[^'\"]*\{{"
    rf"|['\"][^'\"]*\b{_SQL_KEYWORDS}\b[^'\"]*['\"]\s*\.format\("
    rf"|['\"][^'\"]*\b{_SQL_KEYWORDS}\b[^'\"]*['\"]\s*\+"
)


def scan_file(file_rel: str, content: str) -> list[dict]:
    """Returns a list of {file, line, pattern_id, severity, category, title,
    description} dicts - one per matched line. Callers attach `source` and
    `confidence` (see code_review_scan.py), keeping this module's output a
    plain, presentation-agnostic fact list."""
    findings: list[dict] = []
    lines = content.splitlines()

    for i, line in enumerate(lines):
        line_no = i + 1

        match = _ASSIGNMENT_RE.search(line)
        if match and _looks_like_secret_identifier(match.group(1)) and not any(marker in line for marker in _ENV_LOOKUP_MARKERS):
            value = match.group(2).strip().lower()
            if value not in _PLACEHOLDER_SECRETS:
                findings.append(
                    _finding(
                        file_rel, line_no, PATTERN_HARDCODED_SECRET, "high", "security",
                        "Possible hardcoded secret",
                        f"'{match.group(1)}' is assigned a literal string on this line - "
                        "credentials should come from environment/config, not source code.",
                    )
                )

        if _DYNAMIC_EXEC_RE.search(line):
            findings.append(
                _finding(
                    file_rel, line_no, PATTERN_DYNAMIC_EXEC, "high", "security",
                    "Dynamic code execution",
                    "eval()/exec() executes a string as code - if any part of that string is "
                    "influenced by user input, this is a code-injection risk.",
                )
            )

        if _SHELL_EXEC_RE.search(line):
            findings.append(
                _finding(
                    file_rel, line_no, PATTERN_SHELL_EXEC, "high", "security",
                    "Shell command execution",
                    "subprocess(shell=True)/os.system() runs a string through the shell - if any "
                    "part of it is influenced by user input, this is a command-injection risk.",
                )
            )

        if _PICKLE_LOAD_RE.search(line):
            findings.append(
                _finding(
                    file_rel, line_no, PATTERN_PICKLE_LOAD, "medium", "security",
                    "Unsafe deserialization",
                    "pickle.load(s) can execute arbitrary code when deserializing untrusted data.",
                )
            )

        if _INNERHTML_RE.search(line):
            findings.append(
                _finding(
                    file_rel, line_no, PATTERN_INNERHTML_SINK, "medium", "security",
                    "Possible XSS sink",
                    "Assigning to innerHTML/dangerouslySetInnerHTML renders raw HTML - if the "
                    "value includes unsanitized user input, this is a cross-site-scripting risk.",
                )
            )

        if _SQL_STRING_BUILDING_RE.search(line):
            findings.append(
                _finding(
                    file_rel, line_no, PATTERN_SQL_STRING_BUILDING, "high", "security",
                    "Possible SQL injection",
                    "A SQL-keyword string is built via f-string/.format()/concatenation instead of "
                    "a parameterized query - if any interpolated value comes from user input, this "
                    "is a SQL-injection risk.",
                )
            )

        if _BARE_EXCEPT_RE.match(line):
            findings.append(
                _finding(
                    file_rel, line_no, PATTERN_SWALLOWED_EXCEPTION, "low", "reliability",
                    "Bare except clause",
                    "A bare 'except:' catches everything, including KeyboardInterrupt/SystemExit, "
                    "and can hide real bugs.",
                )
            )
        elif _BROAD_EXCEPT_RE.match(line) and _next_meaningful_line(lines, i) == "pass":
            findings.append(
                _finding(
                    file_rel, line_no, PATTERN_SWALLOWED_EXCEPTION, "low", "reliability",
                    "Silently swallowed exception",
                    "'except Exception: pass' discards the error with no logging - failures here "
                    "are invisible.",
                )
            )

    return findings


def _next_meaningful_line(lines: list[str], index: int) -> str | None:
    for candidate in lines[index + 1 :]:
        stripped = candidate.strip()
        if stripped:
            return stripped
    return None


def _finding(file: str, line: int, pattern_id: str, severity: str, category: str, title: str, description: str) -> dict:
    return {
        "file": file,
        "line": line,
        "pattern_id": pattern_id,
        "severity": severity,
        "category": category,
        "title": title,
        "description": description,
    }
