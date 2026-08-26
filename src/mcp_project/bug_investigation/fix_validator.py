"""Phase 5: deterministic (no LLM, ever) validation of a FixProposal
before it's applied to anything.

Reuses security.py exactly as file_reader.py/test_authoring.py already
do: resolve_within_project() is the SAME single choke point that already
guards every path this project touches, catching absolute paths, "../"
traversal, and "outside the project root" all in one call; is_secret_file()
is the SAME check that already blocks .env/credentials.json/secrets.yaml/
*.pem/etc project-wide. Nothing here reimplements either.

validate() only checks whether a proposal is safe/consistent GIVEN
whatever root it's pointed at - fix_verification_engine.py calls this
TWICE in practice: once (optionally) against the registered project for
early feedback, and authoritatively against the isolated WORKSPACE COPY
right before applying, per the Phase 5 brief's own ordering (workspace
created -> then validate -> then confirm content -> then apply). Content-
matching here uses the SAME content_matches()/extract_original_content()
functions the engine reuses for its final pre-apply check - one
definition, not two.
"""

from pathlib import Path

from mcp_project.bug_investigation.fix_models import FixProposal
from mcp_project.code_investigation.security import PathSecurityError, is_secret_file, resolve_within_project

MAX_CHANGED_FILES = 3
MAX_PATCH_CHARS = 5_000  # total across every change's replacement_content
MAX_FILE_BYTES_TO_PATCH = 200_000  # matches file_reader.MAX_READ_BYTES - a file too large to safely read isn't safe to patch either


def validate(root: Path, finding, proposal: FixProposal) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    if proposal.finding_id != finding.finding_id:
        reasons.append(f"proposal.finding_id ({proposal.finding_id!r}) does not match the finding being fixed ({finding.finding_id!r})")

    if not proposal.changes:
        reasons.append("proposal has no changes")
        return False, reasons

    distinct_files = {c.file for c in proposal.changes}
    if len(distinct_files) > MAX_CHANGED_FILES:
        reasons.append(f"proposal touches {len(distinct_files)} file(s), more than the {MAX_CHANGED_FILES} allowed")

    total_patch_chars = sum(len(c.replacement_content) for c in proposal.changes)
    if total_patch_chars > MAX_PATCH_CHARS:
        reasons.append(f"proposal's total replacement content ({total_patch_chars} chars) exceeds the {MAX_PATCH_CHARS}-char limit")

    seen_exact: set[tuple[str, int, int]] = set()
    seen_ranges: dict[str, list[tuple[int, int]]] = {}
    for change in proposal.changes:
        key = (change.file, change.start_line, change.end_line)
        if key in seen_exact:
            reasons.append(f"duplicate change for {change.file}:{change.start_line}-{change.end_line}")
        else:
            seen_exact.add(key)
            for other_start, other_end in seen_ranges.get(change.file, []):
                if change.start_line <= other_end and other_start <= change.end_line:
                    reasons.append(f"overlapping changes on {change.file} (lines {change.start_line}-{change.end_line} overlaps {other_start}-{other_end})")
            seen_ranges.setdefault(change.file, []).append((change.start_line, change.end_line))

        path_reasons, file_text = _validate_path_and_read(root, change.file)
        reasons.extend(path_reasons)
        if file_text is not None:
            actual = extract_original_content(file_text, change.start_line, change.end_line)
            if actual is None:
                reasons.append(f"{change.file}: line range {change.start_line}-{change.end_line} is out of bounds")
            elif not content_matches(actual, change.original_content):
                reasons.append(f"{change.file}:{change.start_line}-{change.end_line}: original_content does not match the file's actual current content")

    return not reasons, reasons


def _validate_path_and_read(root: Path, file: str) -> tuple[list[str], str | None]:
    reasons: list[str] = []
    try:
        target = resolve_within_project(root, file)
    except PathSecurityError as e:
        return [f"{file}: {e}"], None

    if is_secret_file(target.name):
        reasons.append(f"{file}: refusing to modify a secret-looking file")
    if ".git" in Path(file).parts:
        reasons.append(f"{file}: refusing to modify a .git file")
    if reasons:
        return reasons, None

    if not target.exists():
        return reasons + [f"{file}: file does not exist"], None
    if target.is_dir():
        return reasons + [f"{file}: path is a directory, not a file"], None

    try:
        size = target.stat().st_size
    except OSError as e:
        return reasons + [f"{file}: could not stat file: {e}"], None
    if size > MAX_FILE_BYTES_TO_PATCH:
        return reasons + [f"{file}: file is too large to safely patch ({size} bytes)"], None

    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return reasons + [f"{file}: could not read file: {e}"], None

    return reasons, text


def extract_original_content(text: str, start_line: int, end_line: int) -> str | None:
    lines = text.splitlines(keepends=True)
    if start_line < 1 or end_line > len(lines) or start_line > end_line:
        return None
    return "".join(lines[start_line - 1 : end_line])


def content_matches(actual: str, expected: str) -> bool:
    """A single trailing-newline difference is tolerated (common, harmless
    LLM formatting variance); everything else must match EXACTLY - no
    fuzzy/whitespace-collapsing comparison, since this is the safety check
    confirming a patch is being applied to the code it actually claims to
    be based on."""
    return actual.rstrip("\n") == expected.rstrip("\n")
