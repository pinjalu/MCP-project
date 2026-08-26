"""Project-wide static bug scan: batches application source through an LLM
code-review pass, merges the results with bug_patterns.py's deterministic
pre-filter, and returns a single CodeScanReport.

Distinct from bug_service.investigate(): that tool correlates a DESCRIBED
symptom against tests/git/logs. This module has no symptom to correlate -
it reads real source code and asks "what's wrong here", the same thing a
human reviewer does. That makes every LLM-sourced finding a judgment call,
not a proven fact (see CodeFinding.confidence and the standing limitation
this module always attaches) - the same honesty framing test_generation.py
already uses for generated tests it can't fully vouch for.

Every LLM response is validated before being trusted, same discipline as
test_generation._validate: a finding citing a file that wasn't actually in
its batch (a hallucination) is dropped, and an out-of-range line number is
dropped (not guessed) rather than displayed as if it were real.
"""

import concurrent.futures
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mcp_project.bug_investigation import bug_patterns
from mcp_project.code_investigation import file_reader
from mcp_project.core import llm_client
from mcp_project.bug_investigation.bug_scan_models import CodeFinding, CodeScanReport
from mcp_project.code_investigation.scanner import IGNORED_DIR_NAMES
from mcp_project.testing.test_discovery import JS_TEST_FILE_RE, PY_TEST_FILE_RE

SOURCE_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".java", ".rb", ".php", ".cs"}
DEFAULT_MAX_FILES = 200

# Confirmed real bottleneck, twice: a 25-file project at 6000-char batches
# needed 21 round-trips (local qwen2.5:3b); raising to 24000 cut that to 12
# - progress, but a SECOND confirmed case (llm_client.CHAT_MODEL,
# minimax-m3:cloud - a cloud "thinking" model) still took ~100s+ PER BATCH
# fairly flatly regardless of exact batch content, meaning fixed per-call
# overhead (the model's own reasoning pass) dominates over content size -
# so cutting the NUMBER of batches further is what actually helps, more
# than being conservative about per-batch size. 40000 chars (~10K tokens)
# is still well under even qwen2.5:3b's 32K-token context window (so this
# stays safe if a smaller local model is explicitly requested). Also used
# as the per-CHUNK size for a single file larger than this budget (see
# _build_review_units) - same reasoning applies to one big file as to a
# group of small ones.
BATCH_CHAR_BUDGET = 40_000

# Confirmed real bottleneck #3: batches were reviewed strictly one-at-a-time,
# so total wall-clock time was literally batch_count * per_batch_latency -
# 12 batches at ~100s+ each (a slow "thinking" cloud model) meant 20+
# minutes with no way to speed it up by tuning batch size/count alone. Runs
# up to this many batches concurrently instead - bounded (not unlimited) to
# stay considerate of API rate limits, and small enough that a handful of
# genuinely slow batches still make real progress rather than saturating on
# one huge cluster of simultaneous calls.
MAX_CONCURRENT_BATCHES = 4

_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
_VALID_SEVERITIES = set(_SEVERITY_ORDER)
_VALID_CATEGORIES = {"bug", "security", "reliability"}
_VALID_CONFIDENCES = {"possible", "likely"}
_REQUIRED_FIELDS = {"file", "line", "severity", "category", "title", "description", "reproduction"}


@dataclass
class ReviewUnit:
    """One thing to show the LLM in a single review call - either a whole
    small file, or one chunk of a file too large to fit in one call (see
    _build_review_units). `start_line` is the 1-indexed real line in the
    actual file where this unit's content begins - the LLM reports line
    numbers relative to what it's shown (exactly as it already does for a
    whole file), and parse_findings adds this offset deterministically
    rather than trusting the model to do that arithmetic itself.
    `total_lines`, when set, marks this as a partial chunk (not the whole
    file) so build_review_prompt can tell the LLM it's seeing an excerpt."""

    file: str
    start_line: int
    content: str
    total_lines: int | None = None

# A default, pattern-sourced findings get instead of an LLM-stated
# reproduction scenario - a regex hit isn't a claim about a specific
# exploit path the way an LLM finding is, so it isn't held to rule 5.
_PATTERN_FINDING_REPRODUCTION = (
    "Deterministic pattern match (see description) - not independently verified against a concrete exploit scenario."
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)

_NO_OP_PROGRESS: Callable[[str], None] = lambda msg: None  # noqa: E731
_NEVER_CANCEL: Callable[[], bool] = lambda: False  # noqa: E731
_NO_OP_PARTIAL_RESULT: Callable[[dict], None] = lambda result: None  # noqa: E731

STANDING_LIMITATION = (
    "Heuristic/LLM-assisted review - absence of a finding is not proof of absence, "
    "and every finding is a lead to verify, not a confirmed defect."
)


# --- the full pipeline ---


def run_bug_scan(
    root: Path,
    project_id: str,
    model: str = llm_client.CHAT_MODEL,
    provider: str = llm_client.CHAT_PROVIDER,
    max_files: int = DEFAULT_MAX_FILES,
    dry_run: bool = False,
    progress: Callable[[str], None] = _NO_OP_PROGRESS,
    should_cancel: Callable[[], bool] = _NEVER_CANCEL,
    on_partial_result: Callable[[dict], None] = _NO_OP_PARTIAL_RESULT,
) -> CodeScanReport:
    """progress(message)/should_cancel() have the same shape as
    qa_orchestrator.run_qa_workflow. Batches run CONCURRENTLY (up to
    MAX_CONCURRENT_BATCHES at once) - should_cancel() is checked at the
    START of each batch's worker, so an already-in-flight LLM call always
    finishes normally (never interrupted mid-call) but a batch that hasn't
    started yet skips immediately once cancellation is requested. A
    cancelled scan still returns a real (partial) CodeScanReport rather
    than a bare exception.

    on_partial_result(dict) is called with a CodeScanReport-shaped dict
    (verdict="RUNNING") after the pattern scan and after each completed
    batch - lets a caller (the background-task store) publish real findings
    gathered SO FAR while the scan is still going, instead of a poller
    seeing nothing at all until the entire scan finishes.

    Defaults to llm_client.CHAT_MODEL/CHAT_PROVIDER (whatever the chat loop
    itself is currently using), NOT llm_client.DEFAULT_MODEL - deliberately
    different from test_generation.py's one-shot generation, which stays on
    the local model on purpose because it validates/self-corrects its own
    output and needs to work with zero cloud setup. A bug-scan finding has
    no such safety net (the LLM's judgment IS the output), so it benefits
    far more from a capable model, and tracking CHAT_MODEL/CHAT_PROVIDER
    means this stays in sync automatically whenever that's changed, instead
    of silently drifting back to whatever local model happens to be pulled
    (or isn't - confirmed real failure: every batch failing because
    qwen2.5:3b was no longer pulled in Ollama)."""
    start = time.monotonic()
    limitations = [STANDING_LIMITATION]

    progress("Selecting source files...")
    selected, select_skips = select_files(root, max_files=max_files)
    contents, read_skips, read_limitations = _read_selected_files(root, selected)
    files_skipped = select_skips + read_skips
    scanned_files = list(contents.keys())
    limitations.extend(read_limitations)
    progress(f"{len(scanned_files)} file(s) selected, {len(files_skipped)} skipped")

    progress("Running deterministic pattern scan...")
    pattern_findings: list[dict] = []
    for rel_path in scanned_files:
        pattern_findings.extend(bug_patterns.scan_file(rel_path, contents[rel_path]))
    progress(f"Pattern scan: {len(pattern_findings)} finding(s)")

    llm_findings: list[dict] = []
    if should_cancel():
        limitations.append("cancelled after the pattern scan, before LLM review started")
    elif dry_run:
        limitations.append("dry_run=True - only the deterministic pattern scan ran, no LLM review.")
    elif not scanned_files:
        limitations.append("No source files were selected to review.")
    else:
        review_units = _build_review_units(scanned_files, contents)
        batches = build_batches(review_units)
        progress(
            f"Reviewing {len(scanned_files)} file(s) across {len(batches)} batch(es) via {provider}:{model} "
            f"(up to {MAX_CONCURRENT_BATCHES} at a time)..."
        )
        on_partial_result(
            _assemble_report(
                project_id, model, provider, scanned_files, files_skipped, pattern_findings, llm_findings,
                limitations, start, "RUNNING", dry_run,
            ).model_dump()
        )

        completed = 0
        skipped_due_to_cancel = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_BATCHES) as executor:
            futures = [
                executor.submit(_review_one_batch, i, batch, model, provider, should_cancel)
                for i, batch in enumerate(batches, start=1)
            ]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                completed += 1
                batch_files = ", ".join(unit.file for unit in result["batch"])
                if result["note"] and result["note"].startswith("skipped"):
                    skipped_due_to_cancel += 1
                elif result["note"]:
                    limitations.append(f"batch {result['i']}/{len(batches)} ({batch_files}): {result['note']}")
                llm_findings.extend(result["findings"])
                progress(f"Batch {result['i']}/{len(batches)}: {len(result['findings'])} finding(s) ({completed}/{len(batches)} done)")
                on_partial_result(
                    _assemble_report(
                        project_id, model, provider, scanned_files, files_skipped, pattern_findings, llm_findings,
                        limitations, start, "RUNNING", dry_run,
                    ).model_dump()
                )

        if skipped_due_to_cancel:
            limitations.append(
                f"cancelled - {skipped_due_to_cancel}/{len(batches)} batch(es) were skipped before starting; "
                "the rest had already started and were allowed to finish"
            )

    verdict = "CANCELLED" if should_cancel() else "COMPLETED"
    report = _assemble_report(project_id, model, provider, scanned_files, files_skipped, pattern_findings, llm_findings, limitations, start, verdict, dry_run)
    progress(f"Done. Verdict: {report.verdict}, {len(report.findings)} finding(s)")
    return report


def _review_one_batch(
    i: int, batch: list[ReviewUnit], model: str, provider: str, should_cancel: Callable[[], bool]
) -> dict:
    """Runs in a worker thread - deliberately RETURNS its result instead of
    mutating any shared state, so the only place findings/limitations lists
    are ever touched is the single calling thread iterating
    concurrent.futures.as_completed(), which needs no locking."""
    if should_cancel():
        return {"i": i, "batch": batch, "findings": [], "note": "skipped - cancelled before this batch started"}
    prompt = build_review_prompt(batch)
    try:
        raw = llm_client.generate_text(prompt, model=model, provider=provider)
    except (ConnectionError, LookupError) as e:
        return {"i": i, "batch": batch, "findings": [], "note": f"LLM call failed - {e}"}
    findings, parse_error = parse_findings(raw, batch)
    return {"i": i, "batch": batch, "findings": findings, "note": parse_error}


# --- file selection ---


def select_files(root: Path, max_files: int = DEFAULT_MAX_FILES) -> tuple[list[str], list[dict]]:
    """Returns (selected, skipped) - skipped is [{"file", "reason"}], covering
    every source-looking file that was excluded and why. Non-source files
    (README, images, lockfiles, ...) are never candidates in the first place
    and are not recorded - only real exclusions are, so this list stays
    meaningful instead of drowning in the whole repo."""
    candidates: list[str] = []
    skipped: list[dict] = []

    for rel_path in sorted(_walk_source_candidates(root)):
        name = Path(rel_path).name
        if Path(rel_path).suffix not in SOURCE_EXTENSIONS:
            continue
        if PY_TEST_FILE_RE.match(name) or JS_TEST_FILE_RE.match(name):
            skipped.append({"file": rel_path, "reason": "test file, not application code"})
            continue
        candidates.append(rel_path)

    if len(candidates) > max_files:
        overflow = len(candidates) - max_files
        candidates = candidates[:max_files]
        skipped.append({"file": f"{overflow} additional file(s)", "reason": f"max_files limit ({max_files}) reached"})

    return candidates, skipped


def _walk_source_candidates(root: Path):
    resolved_root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(resolved_root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIR_NAMES]
        for filename in filenames:
            yield (Path(dirpath) / filename).relative_to(resolved_root).as_posix()


def _read_selected_files(root: Path, files: list[str]) -> tuple[dict[str, str], list[dict], list[str]]:
    """Reads through file_reader.read_project_file - reuses its existing
    secret-file rejection, binary-file rejection, and safe path resolution
    rather than re-implementing any of it here.

    No file-size skip here - a large file gets chunked for the LLM review
    (see _build_review_units), not excluded outright, so pattern scanning
    and review both actually see it. The only remaining ceiling is
    file_reader's own MAX_READ_BYTES (200,000 bytes): a file bigger than
    that gets its content silently truncated there, which this surfaces
    as an honest limitation string (third return value) rather than
    letting it pass unremarked."""
    contents: dict[str, str] = {}
    skipped: list[dict] = []
    limitations: list[str] = []
    for rel_path in files:
        try:
            result = file_reader.read_project_file(root, rel_path)
        except file_reader.FileAccessError as e:
            skipped.append({"file": rel_path, "reason": str(e)})
            continue
        if result["truncated"]:
            limitations.append(
                f"{rel_path}: only the first {file_reader.MAX_READ_BYTES} bytes were reviewed "
                f"(file is {result['size_bytes']} bytes, over the read limit)."
            )
        contents[rel_path] = result["content"]
    return contents, skipped, limitations


# --- LLM batching / prompting / parsing ---


def _build_review_units(
    scanned_files: list[str], contents: dict[str, str], chunk_char_budget: int = BATCH_CHAR_BUDGET
) -> list[ReviewUnit]:
    """One ReviewUnit per small file (start_line=1, whole content). A file
    whose content exceeds chunk_char_budget is split into multiple units
    by WHOLE LINES (never mid-line), each carrying its real start_line and
    the file's total line count - the pieces needed to remap the LLM's
    (chunk-relative) reported line numbers back to real file line numbers
    in parse_findings, and to tell it it's seeing a partial file in
    build_review_prompt. contents itself is untouched - the pattern-scan
    loop in run_bug_scan still reads full files directly from it."""
    units: list[ReviewUnit] = []
    for rel_path in scanned_files:
        content = contents[rel_path]
        if len(content) <= chunk_char_budget:
            units.append(ReviewUnit(file=rel_path, start_line=1, content=content))
            continue

        lines = content.splitlines(keepends=True)
        total_lines = len(lines)
        chunk_lines: list[str] = []
        chunk_len = 0
        chunk_start = 1
        for i, line in enumerate(lines, start=1):
            if chunk_lines and chunk_len + len(line) > chunk_char_budget:
                units.append(ReviewUnit(rel_path, chunk_start, "".join(chunk_lines), total_lines))
                chunk_lines, chunk_len = [], 0
                chunk_start = i
            chunk_lines.append(line)
            chunk_len += len(line)
        if chunk_lines:
            units.append(ReviewUnit(rel_path, chunk_start, "".join(chunk_lines), total_lines))
    return units


def build_batches(units: list[ReviewUnit], char_budget: int = BATCH_CHAR_BUDGET) -> list[list[ReviewUnit]]:
    """Same greedy char-budget packing as before, plus one invariant: never
    pack two units from the SAME file into one batch together. Without
    this, parse_findings couldn't tell which of a large file's chunks a
    reported line number belongs to when remapping it back to a real file
    line number - a chunk is already close to char_budget in practice, so
    this rarely costs an extra batch."""
    batches: list[list[ReviewUnit]] = []
    current: list[ReviewUnit] = []
    current_len = 0
    current_files: set[str] = set()
    for unit in units:
        content_len = len(unit.content)
        if current and (current_len + content_len > char_budget or unit.file in current_files):
            batches.append(current)
            current, current_len, current_files = [], 0, set()
        current.append(unit)
        current_len += content_len
        current_files.add(unit.file)
    if current:
        batches.append(current)
    return batches


def _unit_marker(unit: ReviewUnit) -> str:
    if unit.total_lines is None:
        return f"--- FILE: {unit.file} ---"
    end_line = unit.start_line + len(unit.content.splitlines()) - 1
    return f"--- FILE: {unit.file} (lines {unit.start_line}-{end_line} of {unit.total_lines}) ---"


def build_review_prompt(batch: list[ReviewUnit]) -> str:
    code_block = "\n\n".join(f"{_unit_marker(unit)}\n{unit.content}" for unit in batch)
    return (
        "You are a code reviewer looking for real, exploitable bugs - not pattern matches. For "
        "every finding, you must be able to answer: \"what concrete input or sequence of calls "
        "makes this produce the wrong result?\" If you can't state that, don't report it.\n\n"
        "RULES\n\n"
        "1. Before calling anything \"SQL injection\", \"XSS\", or a similar named vulnerability "
        "class: confirm the code actually constructs the vulnerable primitive (an SQL string, an "
        "HTML sink, etc). A string concatenation in an error message (\"Failed: \" + e.message) is "
        "not SQL injection. Read the actual line, not just the pattern around it. If the file has "
        "no direct database/HTML-sink call, do not report that vulnerability class from it - trace "
        "to where the primitive is actually built before reporting anything.\n\n"
        "2. Read each function in the context of what it is SUPPOSED to do - its docstring/nearby "
        "comments, its name, and how it's called - before judging what it does. The bugs most "
        "worth finding are places where the code silently does something other than its stated "
        "contract:\n"
        "   - inverted conditions (`if not X` where `if X` was clearly intended)\n"
        "   - off-by-one boundaries (`<` vs `<=`, `>` vs `>=`) at edges a comment/docstring states\n"
        "   - a comment describing behavior the code next to it no longer does\n"
        "   - a constant whose value is out of the range the surrounding code assumes (e.g. a 0-1 "
        "threshold set above 1, a multiplier that doesn't match the unit the field name implies)\n"
        "   - a security/auth check where a boolean operator (and/or) or a negation looks flipped\n"
        "   These require comparing what the code SAYS it does against what it ACTUALLY does - not "
        "a keyword search.\n\n"
        "3. `except: pass`-style findings are fine as low-severity leads, but say in the description "
        "whether it's guarding best-effort cleanup (e.g. killing an already-dead process - low "
        "severity) or discarding a failure later code depends on having succeeded (e.g. a write "
        "whose result is assumed valid downstream - rank this higher).\n\n"
        "4. A literal high-entropy string assigned to a variable named *_KEY, *_SECRET, *_TOKEN, "
        "*_PASSWORD etc. is always worth flagging as a hardcoded secret, regardless of file size or "
        "whether it looks like test/scratch code.\n\n"
        "5. The \"reproduction\" field must state the smallest concrete scenario (an input, a call "
        "sequence, or a config value) that exposes the gap between what the code does and what it "
        "should do. If you cannot fill that in with something concrete, do not report the finding "
        "at all - do not pad the report with findings you're not confident survive this rule. A "
        "short, accurate list is more useful than a long one with false positives mixed in.\n\n"
        "Additional constraints:\n"
        "- Only report a finding if you can point to the exact file and line number shown below.\n"
        "- Never invent a file name or line number that isn't in the code shown.\n"
        "- A file marked \"(lines X-Y of Z)\" is an EXCERPT, not the whole file - report \"line\" "
        "relative to what's shown (the first line of the excerpt is line 1), not the real file's "
        "line number X.\n"
        "- Do not comment on style or formatting.\n"
        "- If nothing here meets this bar, return an empty array.\n"
        "- Output ONLY a JSON array, nothing else - no explanation, no markdown fences.\n"
        "Each item must have exactly these fields: "
        '{"file": "...", "line": <int>, "severity": "critical"|"high"|"medium"|"low", '
        '"category": "bug"|"security"|"reliability", "title": "...", "description": "...", '
        '"reproduction": "...", "confidence": "possible"|"likely"}\n\n'
        f"{code_block}"
    )


def parse_findings(raw_text: str, batch: list[ReviewUnit]) -> tuple[list[dict], str | None]:
    data = _try_parse_json_array(raw_text)
    if data is None:
        return [], "could not parse a JSON findings array from the model's response"

    # Safe: build_batches never puts two units of the same file in one
    # batch, so there's exactly one unit per file name here to look up.
    units_by_file = {unit.file: unit for unit in batch}
    findings: list[dict] = []
    for item in data:
        if not isinstance(item, dict) or not _REQUIRED_FIELDS.issubset(item.keys()):
            continue
        file = str(item["file"]).strip()
        if file.startswith("./"):
            file = file[2:]
        unit = units_by_file.get(file)
        if unit is None:
            continue  # blocks a hallucinated file the model wasn't actually shown

        reproduction = str(item["reproduction"]).strip()
        if not reproduction:
            continue  # the reviewer prompt's own rule 5: no concrete scenario, no finding

        severity = item["severity"] if item["severity"] in _VALID_SEVERITIES else "low"
        category = item["category"] if item["category"] in _VALID_CATEGORIES else "bug"
        confidence = item.get("confidence") if item.get("confidence") in _VALID_CONFIDENCES else "possible"

        # The LLM reports a line number relative to the excerpt it was
        # shown (chunk-local, 1-indexed) - validated against the CHUNK's
        # own line count, then deterministically offset by the chunk's
        # known start_line to get the real file line number. Never trusts
        # the model to do this arithmetic itself.
        reported_line = _coerce_line(item.get("line"))
        chunk_line_count = len(unit.content.splitlines())
        if reported_line is None or not (1 <= reported_line <= chunk_line_count):
            line = None
            confidence = "possible"  # can't verify an out-of-range/unparseable line
        else:
            line = unit.start_line + reported_line - 1

        findings.append(
            {
                "file": file, "line": line, "severity": severity, "category": category,
                "title": str(item["title"])[:200], "description": str(item["description"])[:1000],
                "reproduction": reproduction[:500], "confidence": confidence,
            }
        )
    return findings, None


def _coerce_line(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _try_parse_json_array(raw_text: str) -> list | None:
    text = _strip_fences(raw_text)
    for candidate in (text, _outer_array(text)):
        if candidate is None:
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, list):
            return data
    return None


def _strip_fences(text: str) -> str:
    match = _FENCE_RE.search(text)
    return match.group(1).strip() if match else text.strip()


def _outer_array(text: str) -> str | None:
    match = _ARRAY_RE.search(text)
    return match.group(0) if match else None


# --- merge + assemble ---


def _assemble_report(
    project_id: str, model: str, provider: str, scanned_files: list[str], files_skipped: list[dict],
    pattern_findings: list[dict], llm_findings: list[dict], limitations: list[str],
    start: float, verdict: str, dry_run: bool,
) -> CodeScanReport:
    merged = _merge_findings(pattern_findings, llm_findings)
    merged.sort(key=lambda f: (_SEVERITY_ORDER.get(f["severity"], 9), f["file"], f["line"] or 0))
    return CodeScanReport(
        project_id=project_id,
        model_used=None if dry_run else model,
        provider_used=None if dry_run else provider,
        files_scanned=len(scanned_files),
        files_skipped=files_skipped,
        findings=[CodeFinding(**f) for f in merged],
        pattern_finding_count=len(pattern_findings),
        llm_finding_count=len(llm_findings),
        verdict=verdict,
        duration=round(time.monotonic() - start, 2),
        limitations=limitations,
    )


def _merge_findings(pattern_findings: list[dict], llm_findings: list[dict]) -> list[dict]:
    """Exact (file, line) collisions between a pattern hit and an LLM finding
    merge into one entry noting both sources. Deliberately no fuzzy
    similarity matching across different lines - simpler and harder to get
    wrong than approximate dedup."""
    normalized = [
        {
            "file": f["file"], "line": f["line"], "severity": f["severity"], "category": f["category"],
            "title": f["title"], "description": f["description"], "confidence": "possible",
            "reproduction": _PATTERN_FINDING_REPRODUCTION, "source": f"pattern:{f['pattern_id']}",
        }
        for f in pattern_findings
    ] + [{**f, "source": "llm_review"} for f in llm_findings]

    by_key: dict[tuple, dict] = {}
    order: list[tuple] = []
    for finding in normalized:
        key = (finding["file"], finding["line"]) if finding["line"] is not None else (id(finding),)
        if key in by_key:
            existing = by_key[key]
            if finding["source"] not in existing["source"]:
                existing["source"] = f"{existing['source']}+{finding['source']}"
            if finding["source"] == "llm_review":
                existing.update(
                    title=finding["title"],
                    description=f"{finding['description']} (also matched by a deterministic pattern check)",
                    reproduction=finding["reproduction"],
                    confidence=finding["confidence"],
                    severity=finding["severity"],
                    category=finding["category"],
                )
            continue
        by_key[key] = finding
        order.append(key)

    return [by_key[k] for k in order]
