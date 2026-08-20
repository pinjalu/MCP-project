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
from pathlib import Path
from typing import Callable

from . import bug_patterns, file_reader, llm_client
from .bug_scan_models import CodeFinding, CodeScanReport
from .scanner import IGNORED_DIR_NAMES
from .test_discovery import JS_TEST_FILE_RE, PY_TEST_FILE_RE

SOURCE_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".java", ".rb", ".php", ".cs"}
MAX_FILE_SIZE_BYTES = 40_000
DEFAULT_MAX_FILES = 200

# Confirmed real bottleneck, twice: a 25-file project at 6000-char batches
# needed 21 round-trips (local qwen2.5:3b); raising to 24000 cut that to 12
# - progress, but a SECOND confirmed case (llm_client.CHAT_MODEL,
# minimax-m3:cloud - a cloud "thinking" model) still took ~100s+ PER BATCH
# fairly flatly regardless of exact batch content, meaning fixed per-call
# overhead (the model's own reasoning pass) dominates over content size -
# so cutting the NUMBER of batches further is what actually helps, more
# than being conservative about per-batch size. Raised to match
# MAX_FILE_SIZE_BYTES (40000 chars, ~10K tokens) - still well under even
# qwen2.5:3b's 32K-token context window (so this stays safe if a smaller
# local model is explicitly requested), while meaningfully cutting batch
# count further for both cases above.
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
_REQUIRED_FIELDS = {"file", "line", "severity", "category", "title", "description"}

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
    contents, read_skips = _read_selected_files(root, selected)
    files_skipped = select_skips + read_skips
    scanned_files = list(contents.keys())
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
        batches = build_batches(scanned_files, contents)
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
                executor.submit(_review_one_batch, i, batch, contents, model, provider, should_cancel)
                for i, batch in enumerate(batches, start=1)
            ]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                completed += 1
                if result["note"] and result["note"].startswith("skipped"):
                    skipped_due_to_cancel += 1
                elif result["note"]:
                    limitations.append(f"batch {result['i']}/{len(batches)} ({', '.join(result['batch'])}): {result['note']}")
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
    i: int, batch: list[str], contents: dict[str, str], model: str, provider: str, should_cancel: Callable[[], bool]
) -> dict:
    """Runs in a worker thread - deliberately RETURNS its result instead of
    mutating any shared state, so the only place findings/limitations lists
    are ever touched is the single calling thread iterating
    concurrent.futures.as_completed(), which needs no locking."""
    if should_cancel():
        return {"i": i, "batch": batch, "findings": [], "note": "skipped - cancelled before this batch started"}
    prompt = build_review_prompt(batch, contents)
    try:
        raw = llm_client.generate_text(prompt, model=model, provider=provider)
    except (ConnectionError, LookupError) as e:
        return {"i": i, "batch": batch, "findings": [], "note": f"LLM call failed - {e}"}
    findings, parse_error = parse_findings(raw, batch, contents)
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


def _read_selected_files(root: Path, files: list[str]) -> tuple[dict[str, str], list[dict]]:
    """Reads through file_reader.read_project_file - reuses its existing
    secret-file rejection, binary-file rejection, and safe path resolution
    rather than re-implementing any of it here."""
    contents: dict[str, str] = {}
    skipped: list[dict] = []
    for rel_path in files:
        try:
            result = file_reader.read_project_file(root, rel_path)
        except file_reader.FileAccessError as e:
            skipped.append({"file": rel_path, "reason": str(e)})
            continue
        if result["size_bytes"] > MAX_FILE_SIZE_BYTES:
            skipped.append({"file": rel_path, "reason": f"file too large ({result['size_bytes']} bytes > {MAX_FILE_SIZE_BYTES} limit)"})
            continue
        contents[rel_path] = result["content"]
    return contents, skipped


# --- LLM batching / prompting / parsing ---


def build_batches(files: list[str], contents: dict[str, str], char_budget: int = BATCH_CHAR_BUDGET) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    current_len = 0
    for rel_path in files:
        content_len = len(contents.get(rel_path, ""))
        if current and current_len + content_len > char_budget:
            batches.append(current)
            current, current_len = [], 0
        current.append(rel_path)
        current_len += content_len
    if current:
        batches.append(current)
    return batches


def build_review_prompt(batch_files: list[str], contents: dict[str, str]) -> str:
    code_block = "\n\n".join(f"--- FILE: {rel_path} ---\n{contents[rel_path]}" for rel_path in batch_files)
    return (
        "You are a careful senior code reviewer. Review ONLY the real application code below for "
        "concrete, specific defects: logic bugs, security vulnerabilities, and reliability issues. "
        "Do not comment on style or formatting.\n\n"
        "Rules:\n"
        "- Only report a finding if you can point to the exact file and line number shown below.\n"
        "- Never invent a file name or line number that isn't in the code shown.\n"
        "- Only assert what the code actually does - never guess at intent you can't verify.\n"
        "- If you find nothing wrong, return an empty array.\n"
        "- Output ONLY a JSON array, nothing else - no explanation, no markdown fences.\n"
        "Each item must have exactly these fields: "
        '{"file": "...", "line": <int>, "severity": "critical"|"high"|"medium"|"low", '
        '"category": "bug"|"security"|"reliability", "title": "...", "description": "...", '
        '"confidence": "possible"|"likely"}\n\n'
        f"{code_block}"
    )


def parse_findings(raw_text: str, batch_files: list[str], contents: dict[str, str]) -> tuple[list[dict], str | None]:
    data = _try_parse_json_array(raw_text)
    if data is None:
        return [], "could not parse a JSON findings array from the model's response"

    valid_files = set(batch_files)
    findings: list[dict] = []
    for item in data:
        if not isinstance(item, dict) or not _REQUIRED_FIELDS.issubset(item.keys()):
            continue
        file = str(item["file"]).strip()
        if file.startswith("./"):
            file = file[2:]
        if file not in valid_files:
            continue  # blocks a hallucinated file the model wasn't actually shown

        severity = item["severity"] if item["severity"] in _VALID_SEVERITIES else "low"
        category = item["category"] if item["category"] in _VALID_CATEGORIES else "bug"
        confidence = item.get("confidence") if item.get("confidence") in _VALID_CONFIDENCES else "possible"

        line = _coerce_line(item.get("line"))
        max_line = len(contents.get(file, "").splitlines())
        if line is None or not (1 <= line <= max_line):
            line = None
            confidence = "possible"  # can't verify an out-of-range/unparseable line

        findings.append(
            {
                "file": file, "line": line, "severity": severity, "category": category,
                "title": str(item["title"])[:200], "description": str(item["description"])[:1000],
                "confidence": confidence,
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
            "source": f"pattern:{f['pattern_id']}",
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
                    confidence=finding["confidence"],
                    severity=finding["severity"],
                    category=finding["category"],
                )
            continue
        by_key[key] = finding
        order.append(key)

    return [by_key[k] for k in order]
