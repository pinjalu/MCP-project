"""Phase 2: AI Investigation - investigates ONE UnifiedFinding at a time.

AIInvestigator.investigate() is what the investigate_finding() MCP tool
(server.py) delegates to. It does not re-implement evidence gathering -
every piece of context it collects comes from an EXISTING service, the
same functions bug_service.investigate() (Step 4) already calls:
  - file_reader.read_project_file  -> a bounded source-code excerpt
  - bug_service.find_related_tests -> tests that might exercise the
    affected file (keyword-less call: matches by filename-stem relation
    only, the same "related_code_files" branch bug_service's own pipeline
    uses)
  - bug_service.get_recent_code_changes -> git commits that touched it
Nothing in this module talks to the filesystem, a test runner, or git
directly - it only calls the above.

The one genuinely new piece is: package that gathered evidence into a
small, bounded prompt, ask the LLM (via llm_client.py, the same multi-
provider client code_review_scan.py already uses) to reason over it, and
validate the response with the SAME hallucination-guard discipline
code_review_scan.parse_findings already established - a claim citing
evidence that wasn't actually shown to the model is dropped, never
trusted; a JSON object that won't parse degrades to an honest "could not
determine" result, never a fabricated one.

CONFIRMED / FALSE / UNCERTAIN, with one escalation on UNCERTAIN: a first
pass runs on the bounded evidence _gather_evidence collects. If that comes
back confident either way (is_likely_bug true or false, at "high"/"medium"
confidence), that verdict stands. If it comes back UNCERTAIN (is_likely_bug
null, or confidence "low"/"unknown"), _expand_evidence widens the context
to the finding's FULL enclosing function plus its real caller sites
(symbols.py's AST analysis - no new file-discovery capability, no guessing)
and the LLM is asked again, ONCE. If expansion finds nothing new (no
enclosing function, or no callers), there is no second call - a repeat
prompt would just waste one. See AIInvestigationResult.escalated.

Explicitly NOT this module's job (see the Phase 2 brief): no automatic
fixes, no patch generation/application, no reproduction tests, no
sandboxing, no verification of the LLM's conclusion, no persistence of
the investigation result itself, no project-wide scanning - this
investigates exactly the one finding it's given and returns.
"""

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from mcp_project.bug_investigation import bug_service
from mcp_project.code_investigation import file_reader, symbols
from mcp_project.core import llm_client
from mcp_project.testing import test_discovery
from mcp_project.bug_investigation.evidence import Evidence
from mcp_project.bug_investigation.investigation_models import Unknown
from mcp_project.bug_investigation.unified_models import FINDING_CONFIDENCE_LEVELS, Hypothesis, UnifiedFinding

# Deliberately small - this investigates ONE finding, not a whole file or
# project (contrast code_review_scan.py's 40,000-char BATCH_CHAR_BUDGET,
# which reviews many files at once). "Strict context limits" per the brief.
MAX_SOURCE_LINES_BEFORE = 15
MAX_SOURCE_LINES_AFTER = 15
MAX_RELATED_TESTS = 5
MAX_RECENT_COMMITS = 5
MAX_CONTEXT_CHARS = 12_000

# Escalation-only (_expand_evidence) - tighter than the primary excerpt
# window since this is corroborating context for several call sites at
# once, not the main thing the model is judging.
MAX_CALLER_SITES = 3
CALLER_CONTEXT_LINES = 5

# A confidence/verdict combination this uncertain is not worth returning
# as-is without first trying to widen the context once. See _is_uncertain.
_UNCERTAIN_CONFIDENCES = {"low", "unknown"}

_VALID_FALSE_POSITIVE_LIKELIHOODS = {"low", "medium", "high", "unknown"}
_VALID_CONFIDENCES = set(FINDING_CONFIDENCE_LEVELS)
_MAX_STATEMENT_CHARS = 500
_MAX_TEXT_FIELD_CHARS = 300

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_TASK_INSTRUCTIONS = (
    "TASK\n"
    "1. Decide whether this is likely a real bug (is_likely_bug: true/false/null if you truly "
    "cannot tell), explicitly considering it could be a FALSE POSITIVE - e.g. the pattern matched "
    "but the surrounding code makes it safe, it's test/fixture code, or it's intentional. State your "
    "false_positive_likelihood (low/medium/high) either way.\n"
    "2. If it looks like a real bug, give your best root_cause explanation in plain text.\n"
    "3. List FACTS - claims you can back with a SPECIFIC evidence_id from the EVIDENCE list above. "
    "Every fact must cite at least one real evidence_id EXACTLY as given (e.g. \"ev-2\").\n"
    "4. List HYPOTHESES - plausible explanations you believe but cannot fully confirm from the "
    "evidence shown. Give each a confidence (high/medium/low); citing an evidence_id is optional.\n"
    "5. List UNKNOWNS - specific questions this evidence cannot answer (e.g. \"is this function ever "
    "called with untrusted input?\") and why that matters.\n\n"
    "STRICT RULES\n"
    "- NEVER invent a file, line number, test name, commit hash, or execution result that is not "
    "shown to you above. If you have no real evidence for a claim, it belongs under hypotheses or "
    "unknowns, never facts.\n"
    "- Only cite evidence_id values that literally appear in the EVIDENCE list above.\n"
    "- Output ONLY a JSON object, nothing else - no explanation, no markdown fences. Exact shape:\n"
    '{"is_likely_bug": true|false|null, "false_positive_likelihood": "low"|"medium"|"high", '
    '"root_cause": "..."|null, "confidence": "high"|"medium"|"low", '
    '"facts": [{"statement": "...", "evidence_ids": ["ev-1"]}], '
    '"hypotheses": [{"statement": "...", "confidence": "medium", "evidence_ids": []}], '
    '"unknowns": [{"question": "...", "reason": "...", "impact": "..."}]}'
)


class Fact(BaseModel):
    """A claim the investigation can point to REAL evidence for - never
    the LLM's own unsupported assertion. See _parse_facts: a "fact"
    citing no valid evidence_id is rejected, not trusted."""

    statement: str
    evidence_ids: list[str] = Field(default_factory=list)


class AIInvestigationResult(BaseModel):
    investigation_id: str
    project_id: str
    finding_id: str
    is_likely_bug: bool | None = None
    false_positive_likelihood: str = "unknown"  # "low" | "medium" | "high" | "unknown"
    root_cause: str | None = None
    confidence: str = "unknown"  # one of FINDING_CONFIDENCE_LEVELS - the investigation's OWN confidence in its conclusion
    facts: list[Fact] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    unknowns: list[Unknown] = Field(default_factory=list)
    evidence_considered: list[Evidence] = Field(default_factory=list)  # everything actually shown to the LLM - fully traceable
    model_used: str | None = None
    provider_used: str | None = None
    limitations: list[str] = Field(default_factory=list)
    escalated: bool = False  # True if the first pass was UNCERTAIN and this reflects a second pass with expanded (function + callers) context
    raw_response: str | None = None  # the model's exact, unparsed text for THIS pass - None only when the LLM call itself never returned (see limitations); lets a caller see why a parse failed instead of just "unknown"


# --- the full pipeline ---


def investigate(
    root: Path,
    project_id: str,
    finding: UnifiedFinding,
    model: str = llm_client.CHAT_MODEL,
    provider: str = llm_client.CHAT_PROVIDER,
) -> AIInvestigationResult:
    investigation_id = f"ai-investigation-{finding.finding_id}"
    evidence, limitations = _gather_evidence(root, finding)

    result, got_response = _run_llm_pass(investigation_id, project_id, finding, evidence, limitations, model, provider)
    if not got_response or not _is_uncertain(result):
        return result

    expanded_evidence, expand_limitations = _expand_evidence(root, finding, evidence)
    if expanded_evidence is evidence:
        # Nothing new to show the model - a second, identical call would
        # just repeat the same prompt, so the first (uncertain) verdict
        # stands, with a note on why it wasn't escalated.
        result.limitations = result.limitations + expand_limitations
        return result

    escalated, _ = _run_llm_pass(
        investigation_id, project_id, finding, expanded_evidence, limitations + expand_limitations, model, provider
    )
    escalated.escalated = True
    escalated.limitations = escalated.limitations + [
        "Escalated: the initial pass was uncertain, so this reflects a second pass with expanded context "
        "(the full enclosing function and its real caller sites)."
    ]
    return escalated


def _is_uncertain(result: AIInvestigationResult) -> bool:
    """CONFIRMED (is_likely_bug true) and FALSE (is_likely_bug false) both
    stand as-is once the model commits to them at real confidence. Anything
    else - no verdict at all, or a verdict the model itself flagged as
    low-confidence/unknown - is UNCERTAIN and worth one escalation."""
    return result.is_likely_bug is None or result.confidence in _UNCERTAIN_CONFIDENCES


def _run_llm_pass(
    investigation_id: str,
    project_id: str,
    finding: UnifiedFinding,
    evidence: list[Evidence],
    limitations: list[str],
    model: str,
    provider: str,
) -> tuple[AIInvestigationResult, bool]:
    """One LLM call over the given evidence. Returns (result, got_response) -
    got_response is False only when the LLM call itself failed (no response
    to parse at all), so investigate() can tell that apart from a
    successful-but-uncertain verdict and avoid escalating into a second
    doomed call."""
    evidence_by_id = {ev.id: ev for ev in evidence if ev.id}

    prompt = _build_prompt(finding, evidence)
    try:
        raw = llm_client.generate_text(prompt, model=model, provider=provider)
    except (ConnectionError, LookupError) as e:
        return (
            AIInvestigationResult(
                investigation_id=investigation_id,
                project_id=project_id,
                finding_id=finding.finding_id,
                unknowns=[
                    Unknown(
                        question="Is this finding a real bug?",
                        reason=str(e),
                        impact="The AI investigation could not run - no LLM response was obtained.",
                    )
                ],
                evidence_considered=evidence,
                model_used=model,
                provider_used=provider,
                limitations=limitations + [f"LLM call failed: {e}"],
            ),
            False,
        )

    parsed, parse_limitations = _parse_ai_response(raw, evidence_by_id, finding.finding_id, investigation_id)

    return (
        AIInvestigationResult(
            investigation_id=investigation_id,
            project_id=project_id,
            finding_id=finding.finding_id,
            is_likely_bug=parsed["is_likely_bug"],
            false_positive_likelihood=parsed["false_positive_likelihood"],
            root_cause=parsed["root_cause"],
            confidence=parsed["confidence"],
            facts=parsed["facts"],
            hypotheses=parsed["hypotheses"],
            unknowns=parsed["unknowns"],
            evidence_considered=evidence,
            model_used=model,
            provider_used=provider,
            limitations=limitations + parse_limitations,
            raw_response=raw,
        ),
        True,
    )


# --- evidence gathering (reuses existing services only) ---


def _gather_evidence(root: Path, finding: UnifiedFinding) -> tuple[list[Evidence], list[str]]:
    limitations: list[str] = []
    evidence: list[Evidence] = []
    counter = 0

    def _next_id() -> str:
        nonlocal counter
        counter += 1
        return f"ev-{counter}"

    # The finding's OWN embedded evidence (already real, from finding_adapters.py) -
    # re-ID'd into this investigation's local numbering, nothing re-derived.
    for ev in finding.evidence:
        copy = ev.model_copy(deep=True)
        copy.id = _next_id()
        evidence.append(copy)

    file = finding.location.file
    if not file:
        limitations.append("The finding has no file location - no source excerpt, related tests, or git history could be gathered.")
        return evidence, limitations

    excerpt, excerpt_limitation = _read_source_excerpt(root, file, finding.location.line)
    if excerpt_limitation:
        limitations.append(excerpt_limitation)
    if excerpt is not None:
        evidence.append(
            Evidence(
                id=_next_id(),
                type="source_excerpt",
                source="file_reader",
                description=f"Lines {excerpt['start_line']}-{excerpt['end_line']} of {file}",
                file=file,
                line=finding.location.line,
                metadata={"excerpt": excerpt["text"], "start_line": excerpt["start_line"], "end_line": excerpt["end_line"]},
            )
        )

    try:
        related_tests = bug_service.find_related_tests(root, [], [file])
    except test_discovery.TestDiscoveryError:
        related_tests = []
    for t in related_tests[:MAX_RELATED_TESTS]:
        evidence.append(
            Evidence(id=_next_id(), type="test_reference", source="test_discovery", description=f"{t['file']}::{t['test']} - {t['reason']}", file=t["file"])
        )

    recent_changes = bug_service.get_recent_code_changes(root, [file], [])
    for change in recent_changes[:MAX_RECENT_COMMITS]:
        evidence.append(
            Evidence(
                id=_next_id(), type="git_commit", source="git", description=f"{change['message']} ({change['commit'][:8]})",
                file=file, commit=change["commit"], timestamp=change.get("date"),
            )
        )

    return evidence, limitations


def _read_source_excerpt(root: Path, file: str, line: int | None) -> tuple[dict | None, str | None]:
    try:
        result = file_reader.read_project_file(root, file)
    except file_reader.FileAccessError as e:
        return None, f"Could not read {file} for source context: {e}"

    lines = result["content"].splitlines()
    if not lines:
        return None, f"{file} is empty - no source context available."

    if line is None or not (1 <= line <= len(lines)):
        start_line = 1
        end_line = min(len(lines), MAX_SOURCE_LINES_BEFORE + MAX_SOURCE_LINES_AFTER)
    else:
        start_line = max(1, line - MAX_SOURCE_LINES_BEFORE)
        end_line = min(len(lines), line + MAX_SOURCE_LINES_AFTER)

    return _format_excerpt(lines, start_line, end_line), None


def _read_line_range(root: Path, file: str, start_line: int, end_line: int) -> tuple[dict | None, str | None]:
    """Like _read_source_excerpt, but an EXACT range rather than a window
    centered on one line - used by _expand_evidence to show a full function
    body or a small band around a caller site, instead of a fixed offset
    that might cut either in half."""
    try:
        result = file_reader.read_project_file(root, file)
    except file_reader.FileAccessError as e:
        return None, f"Could not read {file}: {e}"

    lines = result["content"].splitlines()
    if not lines:
        return None, f"{file} is empty."

    start_line = max(1, start_line)
    end_line = min(len(lines), end_line)
    if start_line > end_line:
        return None, None

    return _format_excerpt(lines, start_line, end_line), None


def _format_excerpt(lines: list[str], start_line: int, end_line: int) -> dict:
    excerpt_lines = lines[start_line - 1 : end_line]
    text = "\n".join(f"{n}: {content}" for n, content in zip(range(start_line, end_line + 1), excerpt_lines))
    return {"start_line": start_line, "end_line": end_line, "text": text}


# --- context escalation (only reached when the first pass was UNCERTAIN) ---


def _expand_evidence(root: Path, finding: UnifiedFinding, evidence: list[Evidence]) -> tuple[list[Evidence], list[str]]:
    """Widens an uncertain investigation's context with the finding's full
    enclosing function and its real caller sites - symbols.py's existing
    AST analysis, not a new capability. Never a guess: if no enclosing
    function can be identified, or it has no callers elsewhere in the
    project, the ORIGINAL evidence list is returned UNCHANGED (same object,
    checked by identity in investigate()) so a pointless second LLM call
    can be skipped rather than just repeating the first prompt."""
    limitations: list[str] = []
    file, line = finding.location.file, finding.location.line
    if not file or line is None:
        return evidence, limitations

    try:
        enclosing = symbols.enclosing_definition(root, file, line)
    except symbols.SymbolAnalysisError as e:
        return evidence, [f"Could not analyze {file} for its enclosing function: {e}"]
    if enclosing is None:
        return evidence, ["No enclosing function/method could be identified for this finding - no wider context available to escalate with."]

    already_shown = [
        (ev.file, ev.metadata.get("start_line"), ev.metadata.get("end_line"))
        for ev in evidence
        if ev.type == "source_excerpt" and ev.metadata.get("start_line") is not None and ev.metadata.get("end_line") is not None
    ]

    def _already_covers(f: str, start: int, end: int) -> bool:
        # True if [start, end] of file f is already fully covered by some
        # excerpt the first pass already showed the model - e.g. a small
        # function/file whose ±15-line initial window already included the
        # whole thing. Checked against the ACTUAL (post-clamp) range of a
        # freshly read excerpt, not the raw requested window - a caller
        # near a short file's last line would otherwise look "new" purely
        # because the unclamped window ran past end-of-file.
        return any(shown_file == f and shown_start <= start and end <= shown_end for shown_file, shown_start, shown_end in already_shown)

    additions: list[Evidence] = []
    counter = len(evidence)

    def _next_id() -> str:
        nonlocal counter
        counter += 1
        return f"ev-{counter}"

    full_excerpt, full_limitation = _read_line_range(root, file, enclosing["line"], enclosing["end_line"])
    if full_limitation:
        limitations.append(full_limitation)
    if full_excerpt is not None and _already_covers(file, full_excerpt["start_line"], full_excerpt["end_line"]):
        full_excerpt = None
    if full_excerpt is not None:
        additions.append(
            Evidence(
                id=_next_id(),
                type="source_excerpt",
                source="symbols",
                description=f"Full body of {enclosing['type']} '{enclosing['name']}' (lines {full_excerpt['start_line']}-{full_excerpt['end_line']} of {file})",
                file=file,
                line=enclosing["line"],
                metadata={"excerpt": full_excerpt["text"], "start_line": full_excerpt["start_line"], "end_line": full_excerpt["end_line"]},
            )
        )

    try:
        references = symbols.find_references(root, enclosing["name"])
    except symbols.SymbolAnalysisError as e:
        references = []
        limitations.append(f"Could not search for callers of {enclosing['name']}: {e}")

    # Exclude references that fall inside the definition itself (e.g. a
    # recursive call, or another Name node on the def line/decorators).
    callers = [r for r in references if not (r["file"] == file and enclosing["line"] <= r["line"] <= enclosing["end_line"])]
    if not callers:
        limitations.append(f"No callers of {enclosing['name']} were found elsewhere in the project - nothing to widen the context with there.")

    for caller in callers[:MAX_CALLER_SITES]:
        caller_excerpt, caller_limitation = _read_line_range(
            root, caller["file"], caller["line"] - CALLER_CONTEXT_LINES, caller["line"] + CALLER_CONTEXT_LINES
        )
        if caller_limitation:
            limitations.append(caller_limitation)
        if caller_excerpt is not None and _already_covers(caller["file"], caller_excerpt["start_line"], caller_excerpt["end_line"]):
            caller_excerpt = None
        if caller_excerpt is not None:
            additions.append(
                Evidence(
                    id=_next_id(),
                    type="source_excerpt",
                    source="symbols",
                    description=f"Caller of {enclosing['name']} at {caller['file']}:{caller['line']} ({caller['text']})",
                    file=caller["file"],
                    line=caller["line"],
                    metadata={"excerpt": caller_excerpt["text"], "start_line": caller_excerpt["start_line"], "end_line": caller_excerpt["end_line"]},
                )
            )

    if not additions:
        return evidence, limitations
    return evidence + additions, limitations


# --- prompt building ---


def _format_evidence(ev: Evidence) -> str:
    if ev.file and ev.line:
        location = f" @ {ev.file}:{ev.line}"
    elif ev.file:
        location = f" @ {ev.file}"
    else:
        location = ""
    return f"[{ev.id}] ({ev.type}) {ev.description}{location}"


def _build_prompt(finding: UnifiedFinding, evidence: list[Evidence]) -> str:
    evidence_block = "\n".join(_format_evidence(ev) for ev in evidence) or "(none gathered)"
    source_items = [ev for ev in evidence if ev.type == "source_excerpt"]
    # Normally just one (the finding's own excerpt); after _expand_evidence
    # escalates, there can be several (full enclosing function, caller
    # sites) - each gets its own labeled block so the model sees all of
    # them, not just whichever was gathered first.
    if source_items:
        source_block = "\n\n".join(f"[{ev.id}] {ev.description}\n{ev.metadata.get('excerpt', '')}" for ev in source_items)
    else:
        source_block = "(no source excerpt available)"

    context = (
        "You are investigating ONE static-analysis/code-review finding to determine whether it is a "
        "real bug, and why. You are given a FIXED set of evidence below - this is everything known "
        "about this finding; nothing else exists to consult.\n\n"
        f"FINDING\ntitle: {finding.title}\ndescription: {finding.description}\n"
        f"category: {finding.category}\nseverity: {finding.severity}\n"
        f"location: {finding.location.file}:{finding.location.line}\n\n"
        f"EVIDENCE (cite by evidence_id)\n{evidence_block}\n\n"
        f"SOURCE EXCERPT(S) (line numbers are real file line numbers)\n{source_block}"
    )
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "\n... (truncated for length)"

    return context + "\n\n" + _TASK_INSTRUCTIONS


# --- response parsing (hallucination-guarded, same discipline as code_review_scan.parse_findings) ---


def _parse_ai_response(raw_text: str, evidence_by_id: dict[str, Evidence], finding_id: str, investigation_id: str) -> tuple[dict, list[str]]:
    data = _try_parse_json_object(raw_text)
    if data is None:
        return _empty_parsed(), ["could not parse a JSON object from the model's response"]

    is_likely_bug = data.get("is_likely_bug")
    if not isinstance(is_likely_bug, bool):
        is_likely_bug = None

    false_positive_likelihood = data.get("false_positive_likelihood")
    if false_positive_likelihood not in _VALID_FALSE_POSITIVE_LIKELIHOODS:
        false_positive_likelihood = "unknown"

    confidence = data.get("confidence")
    if confidence not in _VALID_CONFIDENCES:
        confidence = "unknown"

    root_cause = data.get("root_cause")
    if not isinstance(root_cause, str) or not root_cause.strip():
        root_cause = None

    facts, fact_limitations = _parse_facts(data.get("facts"), evidence_by_id)
    hypotheses = _parse_hypotheses(data.get("hypotheses"), evidence_by_id, finding_id, investigation_id)
    unknowns = _parse_unknowns(data.get("unknowns"))

    return {
        "is_likely_bug": is_likely_bug,
        "false_positive_likelihood": false_positive_likelihood,
        "root_cause": root_cause[:_MAX_STATEMENT_CHARS] if root_cause else None,
        "confidence": confidence,
        "facts": facts,
        "hypotheses": hypotheses,
        "unknowns": unknowns,
    }, fact_limitations


def _parse_facts(raw, evidence_by_id: dict[str, Evidence]) -> tuple[list[Fact], list[str]]:
    if not isinstance(raw, list):
        return [], []
    facts: list[Fact] = []
    dropped = 0
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("statement"), str) or not item["statement"].strip():
            continue
        cited = item.get("evidence_ids")
        valid_ids = [eid for eid in cited if isinstance(eid, str) and eid in evidence_by_id] if isinstance(cited, list) else []
        if not valid_ids:
            # A "fact" with no real evidence behind it is not a fact by
            # this system's definition - dropped, never trusted as-is.
            dropped += 1
            continue
        facts.append(Fact(statement=item["statement"][:_MAX_STATEMENT_CHARS], evidence_ids=valid_ids))
    limitations = [f"{dropped} claimed fact(s) cited no real evidence_id and were dropped"] if dropped else []
    return facts, limitations


def _parse_hypotheses(raw, evidence_by_id: dict[str, Evidence], finding_id: str, investigation_id: str) -> list[Hypothesis]:
    if not isinstance(raw, list):
        return []
    hypotheses: list[Hypothesis] = []
    for i, item in enumerate(raw, start=1):
        if not isinstance(item, dict) or not isinstance(item.get("statement"), str) or not item["statement"].strip():
            continue
        confidence = item.get("confidence")
        if confidence not in _VALID_CONFIDENCES:
            confidence = "unknown"
        cited = item.get("evidence_ids")
        valid_ids = [eid for eid in cited if isinstance(eid, str) and eid in evidence_by_id] if isinstance(cited, list) else []
        hypotheses.append(
            Hypothesis(
                hypothesis_id=f"{investigation_id}-hyp-{i}",
                finding_ids=[finding_id],
                statement=item["statement"][:_MAX_STATEMENT_CHARS],
                confidence=confidence,
                supporting_evidence=[evidence_by_id[eid] for eid in valid_ids],
                generated_by="ai",
            )
        )
    return hypotheses


def _parse_unknowns(raw) -> list[Unknown]:
    if not isinstance(raw, list):
        return []
    unknowns: list[Unknown] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        question, reason, impact = item.get("question"), item.get("reason"), item.get("impact")
        if not all(isinstance(v, str) and v.strip() for v in (question, reason, impact)):
            continue
        unknowns.append(Unknown(question=question[:_MAX_TEXT_FIELD_CHARS], reason=reason[:_MAX_TEXT_FIELD_CHARS], impact=impact[:_MAX_TEXT_FIELD_CHARS]))
    return unknowns


def _empty_parsed() -> dict:
    return {
        "is_likely_bug": None, "false_positive_likelihood": "unknown", "root_cause": None, "confidence": "unknown",
        "facts": [], "hypotheses": [], "unknowns": [],
    }


def _try_parse_json_object(raw_text: str) -> dict | None:
    text = _strip_fences(raw_text)
    candidates = [text, _outer_object(text)]
    if not text.startswith("{"):
        # Observed in practice (minimax-m3:cloud): the response is
        # otherwise well-formed JSON but is missing its opening `{` (or
        # `{"`) - a truncation artifact, not a content problem. Try
        # reconstructing the two most likely truncation points rather than
        # discarding an otherwise-good, fully-parseable response.
        candidates.append("{" + text)
        candidates.append('{"' + text)
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _strip_fences(text: str) -> str:
    match = _FENCE_RE.search(text)
    return match.group(1).strip() if match else text.strip()


def _outer_object(text: str) -> str | None:
    match = _OBJECT_RE.search(text)
    return match.group(0) if match else None
