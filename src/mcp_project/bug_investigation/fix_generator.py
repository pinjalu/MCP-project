"""Phase 5: FixGenerator - asks the LLM to propose a structured
FixProposal for a VERIFIED_BUG. Reuses llm_client.py exactly as
ai_investigator.py/reproduction_engine.py already do - no new LLM client.

NEVER applies anything - see fix_verification_engine.py for that. This
module's only job is: build a bounded prompt (the finding, the AI
investigation's hypothesis, the VERIFIED reproduction's actual exception,
and the real source), call the LLM, and validate the response defensively
before trusting a single field of it - the same hallucination-guard
discipline code_review_scan.parse_findings/ai_investigator._parse_facts
already established.

Safety-critical detail: a FixProposal is NEVER constructed via
`FixProposal(**raw_llm_json)`. Every field is pulled out of the parsed
JSON dict BY NAME (_parse_proposal below) - so even if a confused or
adversarial LLM response included a "shell_command"/"command"/
"executable_script" key alongside the expected fields, nothing here ever
reads it. There is no code path from an LLM response to a subprocess
call anywhere in this module.
"""

import json
import re

from mcp_project.code_investigation import file_reader
from mcp_project.core import llm_client
from mcp_project.bug_investigation.ai_investigator import AIInvestigationResult
from mcp_project.bug_investigation.fix_models import FixChange, FixProposal
from mcp_project.bug_investigation.reproduction_models import ReproductionResult
from mcp_project.bug_investigation.unified_models import FINDING_CONFIDENCE_LEVELS, UnifiedFinding, Verification

MAX_ATTEMPTS = 3
MAX_SOURCE_CHARS_FOR_PROMPT = 8_000
MAX_CHANGES_ACCEPTED = 10  # generator-level sanity cap; fix_validator.py's MAX_CHANGED_FILES is the AUTHORITATIVE limit applied later

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_GENERATION_INSTRUCTIONS = (
    "TASK\n"
    "This bug has been CONFIRMED by real execution (VERIFIED_BUG, not just an AI guess) - propose a "
    "MINIMAL, targeted fix for it.\n\n"
    "RULES\n"
    "- Describe ONLY file content changes. Do NOT propose running any command, script, package "
    "install, or any other executable action - there is no mechanism to run one; only file changes "
    "you describe here can ever be applied.\n"
    "- Only propose changes to the file shown as SOURCE above - never a file you have not been shown.\n"
    "- Each change must give the EXACT original_content (copied verbatim from the SOURCE shown, "
    "including whitespace and indentation) for the 1-indexed inclusive line range you are replacing, "
    "and the EXACT replacement_content that should take its place.\n"
    "- Keep changes minimal and focused on the root cause - do not refactor unrelated code.\n"
    "- Output ONLY a JSON object, nothing else - no explanation, no markdown fences. Exact shape:\n"
    '{"finding_id": "...", "root_cause": "...", "explanation": "...", '
    '"confidence": "high"|"medium"|"low", "expected_effect": "...", '
    '"changes": [{"file": "...", "start_line": <int>, "end_line": <int>, '
    '"original_content": "...", "replacement_content": "..."}]}'
)


def generate(
    root, finding: UnifiedFinding, ai_result: AIInvestigationResult, verification: Verification, reproduction: ReproductionResult,
    model: str = llm_client.CHAT_MODEL, provider: str = llm_client.CHAT_PROVIDER,
) -> tuple[FixProposal | None, list[str], int]:
    """Returns (proposal_or_None, limitations, attempts_made). Bounded at
    MAX_ATTEMPTS - no infinite retries, same discipline as
    reproduction_engine._generate_spec."""
    source, source_limitation = _read_target_source(root, finding.location.file)
    limitations: list[str] = [source_limitation] if source_limitation else []
    feedback: str | None = None
    attempt = 0

    for attempt in range(1, MAX_ATTEMPTS + 1):
        prompt = _build_prompt(finding, ai_result, verification, reproduction, source, feedback)
        try:
            raw = llm_client.generate_text(prompt, model=model, provider=provider)
        except (ConnectionError, LookupError) as e:
            limitations.append(f"LLM call failed on attempt {attempt}: {e}")
            return None, limitations, attempt

        proposal, reason = _parse_proposal(raw, finding.finding_id)
        if proposal is None:
            limitations.append(f"attempt {attempt}: {reason}")
            feedback = f"Your last response was rejected: {reason}. Follow the exact JSON shape requested, with real, verbatim original_content for every change."
            continue

        return proposal, limitations, attempt

    return None, limitations, attempt


def _read_target_source(root, file: str | None) -> tuple[str | None, str | None]:
    if not file:
        return None, None
    try:
        result = file_reader.read_project_file(root, file)
    except file_reader.FileAccessError as e:
        return None, f"could not read {file} for fix generation context: {e}"
    content = result["content"]
    if len(content) > MAX_SOURCE_CHARS_FOR_PROMPT:
        content = content[:MAX_SOURCE_CHARS_FOR_PROMPT] + "\n... (truncated for length)"
    return content, None


def _build_prompt(
    finding: UnifiedFinding, ai_result: AIInvestigationResult, verification: Verification, reproduction: ReproductionResult,
    source: str | None, feedback: str | None,
) -> str:
    hypothesis_lines = []
    if ai_result.root_cause:
        hypothesis_lines.append(f"root_cause: {ai_result.root_cause}")
    for fact in ai_result.facts[:5]:
        hypothesis_lines.append(f"fact: {fact.statement}")
    hypothesis_block = "\n".join(hypothesis_lines) or "(no AI investigation detail available)"

    context = (
        "You are proposing ONE small source-code fix for a bug that has ALREADY been confirmed by "
        "real test execution. Only the SOURCE shown below is real.\n\n"
        f"FINDING\ntitle: {finding.title}\ndescription: {finding.description}\n"
        f"location: {finding.location.file}:{finding.location.line}\n\n"
        f"AI INVESTIGATION\n{hypothesis_block}\n\n"
        f"VERIFIED REPRODUCTION (this is what CONFIRMED the bug is real)\n"
        f"exception: {reproduction.exception_type}\nmessage: {reproduction.exception_message}\n"
        f"verification: {verification.result_description}\n\n"
        f"SOURCE ({finding.location.file})\n{source or '(source unavailable)'}"
    )
    if feedback:
        context += f"\n\nYOUR PREVIOUS ATTEMPT WAS REJECTED\n{feedback}"

    return context + "\n\n" + _GENERATION_INSTRUCTIONS


def _parse_proposal(raw_text: str, expected_finding_id: str) -> tuple[FixProposal | None, str | None]:
    data = _try_parse_json_object(raw_text)
    if data is None:
        return None, "could not parse a JSON object from the model's response"

    if not isinstance(data.get("finding_id"), str) or not data["finding_id"].strip():
        return None, "response is missing a finding_id"

    changes_raw = data.get("changes")
    if not isinstance(changes_raw, list) or not changes_raw:
        return None, "response has no changes"
    if len(changes_raw) > MAX_CHANGES_ACCEPTED:
        return None, f"response proposed {len(changes_raw)} changes, more than the {MAX_CHANGES_ACCEPTED} accepted"

    changes: list[FixChange] = []
    for item in changes_raw:
        change, reason = _parse_change(item)
        if change is None:
            return None, reason
        changes.append(change)

    confidence = data.get("confidence")
    if confidence not in FINDING_CONFIDENCE_LEVELS:
        confidence = "unknown"

    # finding_id/root_cause/explanation/expected_effect are extracted BY
    # NAME below (never `FixProposal(**data)`) - any other key the
    # response contained (e.g. a hallucinated "shell_command") is simply
    # never read. finding_id itself is still forced to the REAL one
    # (expected_finding_id), never trusted from the LLM even though its
    # presence was required above - same "never trust the LLM for
    # identity" rule reproduction_engine.py already applies to test_file.
    proposal = FixProposal(
        finding_id=expected_finding_id,
        root_cause=_clean_str(data.get("root_cause")) or "",
        explanation=_clean_str(data.get("explanation")) or "",
        changes=changes,
        confidence=confidence,
        expected_effect=_clean_str(data.get("expected_effect")) or "",
    )
    return proposal, None


def _parse_change(item) -> tuple[FixChange | None, str | None]:
    if not isinstance(item, dict):
        return None, "a change was not a JSON object"

    file = item.get("file")
    if not isinstance(file, str) or not file.strip():
        return None, "a change is missing a file"
    if not file.strip().endswith(".py"):
        return None, f"a change targets an unsupported file type: {file!r} (only .py files are supported)"

    original_content = item.get("original_content")
    if not isinstance(original_content, str) or not original_content:
        return None, f"a change to {file} is missing original_content"

    replacement_content = item.get("replacement_content")
    if not isinstance(replacement_content, str):
        return None, f"a change to {file} is missing replacement_content"

    start_line = _coerce_int(item.get("start_line"))
    end_line = _coerce_int(item.get("end_line"))
    if start_line is None or end_line is None or start_line < 1 or end_line < start_line:
        return None, f"a change to {file} has an invalid line range"

    return FixChange(file=file.strip(), start_line=start_line, end_line=end_line, original_content=original_content, replacement_content=replacement_content), None


def _coerce_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _clean_str(value) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _try_parse_json_object(raw_text: str) -> dict | None:
    text = _strip_fences(raw_text)
    for candidate in (text, _outer_object(text)):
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
