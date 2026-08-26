"""Local, file-based log reading for bug investigation.

Deliberately narrow scope: this reads log FILES that already exist inside
the registered project (a "logs/" directory, or any "*.log" file). It does
NOT connect to CI systems, container runtimes, or external logging
platforms - those would need real credentials/integrations this project
doesn't have, and inventing a connection we can't actually make would
violate the same "never claim access you don't have" principle Step 1-3
followed for git/filesystem access.

If no log files exist, this returns an empty list - it never fabricates
log entries to look like it found something.

Same isolation guarantee as every other module: only ever reads files
inside the one `root` path it's given, using the same ignored-directory
list the scanner uses, and every entry is redacted before being returned.
"""

import os
import re
from datetime import datetime
from pathlib import Path

from mcp_project.code_investigation.scanner import IGNORED_DIR_NAMES

MAX_LOG_FILE_BYTES = 2_000_000  # read at most the last ~2 MB of a large log file
MAX_LOG_LINES_SCANNED = 5_000
DEFAULT_LOG_LIMIT = 50
ERROR_LEVELS = {"ERROR", "CRITICAL", "FATAL"}

_LOG_LINE_RE = re.compile(r"^(?P<timestamp>\S+)\s+(?P<level>[A-Z]+)\s+(?P<message>.*)$")

# Best-effort redaction of common secret shapes. Not a substitute for
# proper secret scanning - just enough to avoid obviously echoing a token
# or password straight back through an MCP tool response.
_SECRET_KEY_HINTS = ("password", "token", "secret", "api_key", "apikey", "credential", "authorization", "private_key")

_REDACT_PATTERNS = [
    re.compile(r"(?i)(authorization:\s*Bearer\s+)\S+"),
    re.compile(r'(?i)(api[_-]?key["\']?\s*[:=]\s*["\']?)[A-Za-z0-9\-_]{8,}'),
    re.compile(r'(?i)(token["\']?\s*[:=]\s*["\']?)[A-Za-z0-9\-_.]{8,}'),
    re.compile(r'(?i)(password["\']?\s*[:=]\s*["\']?)\S+'),
]


def get_error_logs(root: Path, keywords: list[str] | None = None, limit: int = DEFAULT_LOG_LIMIT) -> list[dict]:
    """Return log entries that look like errors, or that mention one of the
    given keywords. Empty list if no log files exist - never invented."""
    keywords = [k.lower() for k in (keywords or [])]
    resolved_root = root.resolve()
    entries: list[dict] = []

    for log_file in _find_log_files(resolved_root):
        rel_source = log_file.relative_to(resolved_root).as_posix()
        for line in _read_log_lines(log_file)[-MAX_LOG_LINES_SCANNED:]:
            if not line.strip():
                continue
            parsed = _parse_log_line(line)
            level = (parsed["level"] or "").upper()
            message_lower = parsed["message"].lower()

            is_error_level = level in ERROR_LEVELS
            matches_keyword = any(kw in message_lower for kw in keywords)
            if not (is_error_level or matches_keyword):
                continue

            entries.append(
                {
                    "timestamp": parsed["timestamp"],
                    "level": parsed["level"],
                    "message": redact_secrets(parsed["message"]),
                    "source": rel_source,
                }
            )

    return entries[-limit:]


def _find_log_files(root: Path) -> list[Path]:
    logs_dir = root / "logs"
    if logs_dir.is_dir():
        return sorted(p for p in logs_dir.iterdir() if p.is_file() and p.suffix == ".log")

    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIR_NAMES]
        for filename in filenames:
            if filename.endswith(".log"):
                found.append(Path(dirpath) / filename)
    return sorted(found)


def _read_log_lines(path: Path) -> list[str]:
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            if size > MAX_LOG_FILE_BYTES:
                f.seek(-MAX_LOG_FILE_BYTES, os.SEEK_END)
                f.readline()  # discard a possibly-partial first line
            raw = f.read()
    except OSError:
        return []
    return raw.decode("utf-8", errors="replace").splitlines()


def _parse_log_line(line: str) -> dict:
    match = _LOG_LINE_RE.match(line.strip())
    if not match:
        return {"timestamp": None, "level": None, "message": line.strip()}

    timestamp = match.group("timestamp")
    if not _looks_like_timestamp(timestamp):
        return {"timestamp": None, "level": None, "message": line.strip()}

    return {"timestamp": timestamp, "level": match.group("level"), "message": match.group("message")}


def _looks_like_timestamp(value: str) -> bool:
    try:
        datetime.fromisoformat(value)
        return True
    except ValueError:
        return False


def redact_secrets(text: str) -> str:
    """Best-effort redaction of common secret SHAPES in free text, e.g. a
    log line containing "api_key: sk-abc123...". Only fires when the key
    name and the value appear together in one string - see
    redact_tag_value() for already-key/value-split data."""
    for pattern in _REDACT_PATTERNS:
        text = pattern.sub(lambda m: m.group(1) + "[REDACTED]", text)
    return text


def redact_tag_value(key: str, value: str) -> str:
    """Redact a value outright if its KEY NAME suggests it holds a secret.

    Structured key/value data (MLflow tags, params) doesn't have the
    "api_key: <value>" shape redact_secrets() looks for - the key and
    value are already separate strings, so the key name itself is the
    only signal available. Falls back to redact_secrets() for shape-based
    patterns embedded within the value itself (e.g. a stray "Bearer ...").
    """
    if any(hint in key.lower() for hint in _SECRET_KEY_HINTS):
        return "[REDACTED]"
    return redact_secrets(value)
