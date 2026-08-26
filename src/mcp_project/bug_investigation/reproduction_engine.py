"""Phase 3: BugReproductionEngine - attempts to reproduce ONE
UnifiedFinding's AI-hypothesized bug by generating a small test, safety-
validating it (reproduction_safety.py), running it for real in an
ISOLATED, throwaway copy of the project (never the registered project
itself), and comparing the ACTUAL result against what the hypothesis
predicted.

AI CONFIDENCE IS NOT VERIFICATION. A finding investigate_finding() called
"PROBABLE_BUG" at "high" confidence still only becomes VERIFIED_BUG here
if a REAL pytest run, against REAL project source, actually raises the
predicted exception from a location that corresponds to the finding - see
_build_verification()/_location_corresponds() for the exact, deterministic
rule (mirrors bug_service.assess_root_cause()'s own "the bar for the
strongest verdict is intentionally the hardest to reach" philosophy). A
test that merely fails is not proof; a mismatched exception type or an
unrelated failure is explicitly NOT reproduction (the brief's own
ZeroDivisionError-vs-ImportError example).

Reuses, does not reimplement:
  - file_reader.read_project_file  -> source context for the generation prompt
  - llm_client.generate_text       -> the SAME multi-provider client
    ai_investigator.py/code_review_scan.py already use - no new LLM client
  - reproduction_safety.validate() -> the AST-based safety gate; a test
    that fails this is NEVER written to disk or run, no exceptions
  - test_authoring.write_test_file -> the ONLY write path (already
    enforces path security, the test-filename convention, secret-file
    rejection, size cap) - reused as-is
  - test_executor.run_pytest       -> the ONLY execution path (already
    enforces argument-list subprocess, no shell=True, timeout, output
    truncation) - reused as-is
  - failure_parser.parse_failure   -> turns the raw pytest failure into a
    structured exception/message/frames triple, the same way
    test_service.investigate() already does for a real test failure
  - workspace_isolation.create_workspace/cleanup_workspace/hash_file ->
    the isolated-copy + source-integrity-hash mechanism (originally built
    here, extracted to its own module in Phase 5 so
    fix_verification_engine.py can reuse it too - see that module's
    docstring)

The only genuinely NEW behavior added here: an ISOLATED WORKSPACE (a
throwaway directory copy - see workspace_isolation.create_workspace) so
all of the above always runs against a disposable copy, never the
registered project; a
retry-with-feedback generation loop bounded at MAX_ATTEMPTS; and the
expected-vs-actual comparison that turns a raw test result into a
Verification.
"""

import json
import re
import shutil
from pathlib import Path

from mcp_project.bug_investigation import failure_parser, reproduction_safety, workspace_isolation
from mcp_project.code_investigation import file_reader
from mcp_project.core import llm_client
from mcp_project.testing import test_authoring, test_executor
from mcp_project.bug_investigation.ai_investigator import AIInvestigationResult
from mcp_project.bug_investigation.evidence import Evidence
from mcp_project.bug_investigation.reproduction_models import MAX_ATTEMPTS, MAX_TEST_CODE_CHARS, REPRODUCTION_STATUS_EXECUTION_FAILED, REPRODUCTION_STATUS_NOT_REPRODUCED, REPRODUCTION_STATUS_REPRODUCED, REPRODUCTION_STATUS_TEST_INVALID, REPRODUCTION_STATUS_TIMEOUT, REPRODUCTION_STATUS_UNAVAILABLE, REPRODUCTION_STATUS_UNSAFE, ReproductionResult, ReproductionSpec
from mcp_project.bug_investigation.unified_models import VERIFICATION_STATUS_INCONCLUSIVE, VERIFICATION_STATUS_NOT_REPRODUCED, VERIFICATION_STATUS_VERIFICATION_FAILED, VERIFICATION_STATUS_VERIFIED_BUG, UnifiedFinding, Verification

MAX_SOURCE_CHARS_FOR_PROMPT = 8_000
DEFAULT_EXECUTION_TIMEOUT_SECONDS = 60

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_GENERATION_INSTRUCTIONS = (
    "TASK\n"
    "Write ONE small pytest test function that reproduces this bug by calling the REAL project code "
    "shown above (import it the same way the SOURCE shows it defined) and triggering the failure the "
    "hypothesis describes.\n\n"
    "RULES\n"
    "- Import and call the actual function/class from the source shown - do not redefine it yourself.\n"
    "- The test should be short and focused on ONE reproduction attempt.\n"
    "- Do NOT use subprocess, os.system/os.popen, eval, exec, __import__, network access (socket/"
    "requests/urllib/http), environment variables (os.environ/os.getenv), or any file path outside "
    "the current test file's own directory. Only exercise the project's own code.\n"
    "- Do NOT catch the expected exception yourself with try/except - let it propagate, so pytest "
    "reports the test as FAILED with that exception, which is what proves reproduction.\n"
    "- Output ONLY a JSON object, nothing else - no explanation, no markdown fences. Exact shape:\n"
    '{"test_code": "<the full test file source, as a string>", '
    '"expected_exception": "<exception class name>"|null, '
    '"expected_message": "<expected message substring>"|null, '
    '"expected_behavior": "<plain-text description of the expected failure>", '
    '"target_function": "<name of the function/method under test>"|null}'
)

_STATUS_TO_VERIFICATION = {
    REPRODUCTION_STATUS_NOT_REPRODUCED: VERIFICATION_STATUS_NOT_REPRODUCED,
    REPRODUCTION_STATUS_UNAVAILABLE: VERIFICATION_STATUS_INCONCLUSIVE,
    REPRODUCTION_STATUS_TEST_INVALID: VERIFICATION_STATUS_VERIFICATION_FAILED,
    REPRODUCTION_STATUS_UNSAFE: VERIFICATION_STATUS_VERIFICATION_FAILED,
    REPRODUCTION_STATUS_EXECUTION_FAILED: VERIFICATION_STATUS_VERIFICATION_FAILED,
    REPRODUCTION_STATUS_TIMEOUT: VERIFICATION_STATUS_VERIFICATION_FAILED,
}


class BugReproductionEngine:
    def verify(
        self,
        root: Path,
        project_id: str,
        finding: UnifiedFinding,
        ai_result: AIInvestigationResult | None,
        model: str = llm_client.CHAT_MODEL,
        provider: str = llm_client.CHAT_PROVIDER,
        timeout: int = DEFAULT_EXECUTION_TIMEOUT_SECONDS,
    ) -> tuple[ReproductionResult, Verification]:
        unavailable_reason = _reproduction_unavailable_reason(finding, ai_result)
        if unavailable_reason:
            reproduction = ReproductionResult(
                finding_id=finding.finding_id, status=REPRODUCTION_STATUS_UNAVAILABLE,
                reproduced=False, cleanup_status="not_attempted", limitations=[unavailable_reason],
            )
            return reproduction, _build_verification(finding, reproduction, spec=None)

        source, source_limitation = _read_target_source(root, finding.location.file)
        spec, generation_limitations, attempts = self._generate_spec(finding, ai_result, source, model, provider)

        if spec is None:
            unsafe = any("unsafe" in lim.lower() for lim in generation_limitations)
            status = REPRODUCTION_STATUS_UNSAFE if unsafe else REPRODUCTION_STATUS_TEST_INVALID
            reproduction = ReproductionResult(
                finding_id=finding.finding_id, status=status, reproduced=False,
                cleanup_status="not_attempted", attempts=attempts,
                limitations=([source_limitation] if source_limitation else []) + generation_limitations,
            )
            return reproduction, _build_verification(finding, reproduction, spec=None)

        reproduction = self._execute_in_isolated_workspace(root, finding, spec, timeout)
        reproduction.attempts = attempts
        if source_limitation:
            reproduction.limitations.append(source_limitation)
        reproduction.limitations.extend(generation_limitations)

        verification = _build_verification(finding, reproduction, spec=spec)
        return reproduction, verification

    # --- spec generation: LLM, bounded retries with feedback ---

    def _generate_spec(
        self, finding: UnifiedFinding, ai_result: AIInvestigationResult | None, source: str | None, model: str, provider: str
    ) -> tuple[ReproductionSpec | None, list[str], int]:
        test_file = f"test_repro_{_slug(finding.finding_id)}.py"
        limitations: list[str] = []
        feedback: str | None = None
        attempt = 0

        for attempt in range(1, MAX_ATTEMPTS + 1):
            prompt = _build_generation_prompt(finding, ai_result, source, feedback)
            try:
                raw = llm_client.generate_text(prompt, model=model, provider=provider)
            except (ConnectionError, LookupError) as e:
                limitations.append(f"LLM call failed on attempt {attempt}: {e}")
                return None, limitations, attempt

            data = _try_parse_json_object(raw)
            if data is None or not isinstance(data.get("test_code"), str) or not data["test_code"].strip():
                limitations.append(f"attempt {attempt}: model did not return a valid test_code JSON field")
                feedback = 'Your last response did not contain a valid JSON object with a non-empty "test_code" string field. Follow the exact shape requested.'
                continue

            test_code = data["test_code"]
            if len(test_code) > MAX_TEST_CODE_CHARS:
                limitations.append(f"attempt {attempt}: generated test exceeded {MAX_TEST_CODE_CHARS} characters")
                feedback = f"Your test was too long ({len(test_code)} chars). Write a SHORTER, more focused test under {MAX_TEST_CODE_CHARS} characters."
                continue

            is_safe, reasons = reproduction_safety.validate(test_code)
            if not is_safe:
                limitations.append(f"attempt {attempt}: unsafe generated test rejected - {'; '.join(reasons)}")
                feedback = "Your test was rejected as UNSAFE for these reasons: " + "; ".join(reasons) + ". Rewrite it WITHOUT any of these - only import and exercise the project's own code."
                continue

            spec = ReproductionSpec(
                finding_id=finding.finding_id,
                description=f"{finding.title} - {(ai_result.root_cause if ai_result and ai_result.root_cause else finding.description)}",
                test_file=test_file,
                test_code=test_code,
                expected_exception=_clean_str(data.get("expected_exception")),
                expected_message=_clean_str(data.get("expected_message")),
                expected_behavior=_clean_str(data.get("expected_behavior")),
                target_file=finding.location.file,
                target_function=_clean_str(data.get("target_function")),
            )
            return spec, limitations, attempt

        return None, limitations, attempt

    # --- isolated execution ---

    def _execute_in_isolated_workspace(self, root: Path, finding: UnifiedFinding, spec: ReproductionSpec, timeout: int) -> ReproductionResult:
        target_file = finding.location.file
        original_hash_before = workspace_isolation.hash_file(root, target_file) if target_file else None

        try:
            workspace_root, project_copy = workspace_isolation.create_workspace(root)
        except (OSError, shutil.Error) as e:
            return ReproductionResult(
                finding_id=finding.finding_id, status=REPRODUCTION_STATUS_EXECUTION_FAILED, reproduced=False,
                cleanup_status="not_attempted", limitations=[f"could not create an isolated workspace: {e}"],
            )

        try:
            try:
                test_authoring.write_test_file(project_copy, spec.test_file, spec.test_code)
            except test_authoring.TestFileWriteError as e:
                result = ReproductionResult(
                    finding_id=finding.finding_id, status=REPRODUCTION_STATUS_TEST_INVALID, reproduced=False,
                    test_file=spec.test_file, workspace_id=workspace_root.name,
                    limitations=[f"generated test could not be written: {e}"],
                )
            else:
                try:
                    run_result = test_executor.run_pytest(project_copy, node_target=spec.test_file, timeout=timeout)
                except test_executor.TestExecutionError as e:
                    result = ReproductionResult(
                        finding_id=finding.finding_id, status=REPRODUCTION_STATUS_EXECUTION_FAILED, reproduced=False,
                        test_file=spec.test_file, workspace_id=workspace_root.name,
                        limitations=[f"could not execute the reproduction test: {e}"],
                    )
                else:
                    result = _build_reproduction_result(finding, spec, run_result, workspace_root.name)
        finally:
            cleanup_status = workspace_isolation.cleanup_workspace(workspace_root)

        result.cleanup_status = cleanup_status
        result.source_integrity_verified = (workspace_isolation.hash_file(root, target_file) == original_hash_before) if target_file else None
        result.test_code = spec.test_code
        return result


# --- reproducibility gate ---


def _reproduction_unavailable_reason(finding: UnifiedFinding, ai_result: AIInvestigationResult | None) -> str | None:
    if ai_result is None:
        return "no AI investigation is available for this finding - call investigate_finding first"
    if not finding.location.file:
        return "the finding has no file location - nothing concrete to reproduce"
    if not ai_result.root_cause and not ai_result.facts and not ai_result.hypotheses:
        return "the AI investigation produced no root cause, facts, or hypotheses to reproduce"
    return None


# --- source context ---


def _read_target_source(root: Path, file: str | None) -> tuple[str | None, str | None]:
    if not file:
        return None, None
    try:
        result = file_reader.read_project_file(root, file)
    except file_reader.FileAccessError as e:
        return None, f"could not read {file} for reproduction context: {e}"
    content = result["content"]
    if len(content) > MAX_SOURCE_CHARS_FOR_PROMPT:
        content = content[:MAX_SOURCE_CHARS_FOR_PROMPT] + "\n... (truncated for length)"
    return content, None


# --- prompt building ---


def _build_generation_prompt(finding: UnifiedFinding, ai_result: AIInvestigationResult | None, source: str | None, feedback: str | None) -> str:
    hypothesis_lines = []
    if ai_result:
        if ai_result.root_cause:
            hypothesis_lines.append(f"root_cause: {ai_result.root_cause}")
        for fact in ai_result.facts[:5]:
            hypothesis_lines.append(f"fact: {fact.statement}")
        for hyp in ai_result.hypotheses[:5]:
            hypothesis_lines.append(f"hypothesis ({hyp.confidence}): {hyp.statement}")
    hypothesis_block = "\n".join(hypothesis_lines) or "(no AI investigation detail available)"

    context = (
        "You are writing ONE pytest reproduction test for a specific hypothesized bug in a project's "
        "own source code. Only the SOURCE shown below is real - do not assume any other file/function "
        "exists.\n\n"
        f"FINDING\ntitle: {finding.title}\ndescription: {finding.description}\n"
        f"location: {finding.location.file}:{finding.location.line}\n\n"
        f"AI INVESTIGATION\n{hypothesis_block}\n\n"
        f"SOURCE ({finding.location.file})\n{source or '(source unavailable)'}"
    )
    if feedback:
        context += f"\n\nYOUR PREVIOUS ATTEMPT WAS REJECTED\n{feedback}"

    return context + "\n\n" + _GENERATION_INSTRUCTIONS


# --- result construction: actual-vs-expected comparison ---


def _build_reproduction_result(finding: UnifiedFinding, spec: ReproductionSpec, run_result: dict, workspace_id: str) -> ReproductionResult:
    if run_result["status"] == "timeout":
        return ReproductionResult(
            finding_id=finding.finding_id, status=REPRODUCTION_STATUS_TIMEOUT, reproduced=False,
            test_file=spec.test_file, execution_status="timeout", exit_code=run_result["exit_code"],
            duration=run_result["duration"], stdout=run_result["stdout"], stderr=run_result["stderr"],
            workspace_id=workspace_id,
        )

    cases = run_result.get("cases") or []
    case = cases[0] if cases else None
    limitations = [f"generated test contained {len(cases)} test cases; only the first was evaluated"] if len(cases) > 1 else []

    if case is None or run_result["status"] == "error":
        return ReproductionResult(
            finding_id=finding.finding_id, status=REPRODUCTION_STATUS_EXECUTION_FAILED, reproduced=False,
            test_file=spec.test_file, execution_status=run_result["status"], exit_code=run_result["exit_code"],
            duration=run_result["duration"], stdout=run_result["stdout"], stderr=run_result["stderr"],
            workspace_id=workspace_id, limitations=limitations + ["the test could not be collected/run as expected - see stdout/stderr"],
        )

    if case["status"] == "passed":
        return ReproductionResult(
            finding_id=finding.finding_id, status=REPRODUCTION_STATUS_NOT_REPRODUCED, reproduced=False,
            test_file=spec.test_file, test_case=case["name"], execution_status=run_result["status"],
            exit_code=run_result["exit_code"], duration=run_result["duration"], stdout=run_result["stdout"],
            stderr=run_result["stderr"], workspace_id=workspace_id, failure_type="no_failure", limitations=limitations,
        )

    if case["status"] != "failed":
        return ReproductionResult(
            finding_id=finding.finding_id, status=REPRODUCTION_STATUS_EXECUTION_FAILED, reproduced=False,
            test_file=spec.test_file, test_case=case["name"], execution_status=run_result["status"],
            exit_code=run_result["exit_code"], duration=run_result["duration"], stdout=run_result["stdout"],
            stderr=run_result["stderr"], workspace_id=workspace_id,
            limitations=limitations + [f"test case ended with status '{case['status']}', not a usable pass/fail"],
        )

    parsed = failure_parser.parse_failure("pytest", case.get("failure_message"), case.get("failure_text"))
    exception_type, message, frames = parsed["exception"], parsed["message"], parsed["frames"]

    reproduced, failure_type = _compare_expected_vs_actual(spec, exception_type, message)

    return ReproductionResult(
        finding_id=finding.finding_id,
        status=REPRODUCTION_STATUS_REPRODUCED if reproduced else REPRODUCTION_STATUS_NOT_REPRODUCED,
        test_file=spec.test_file, test_case=case["name"], execution_status=run_result["status"],
        exit_code=run_result["exit_code"], duration=run_result["duration"], stdout=run_result["stdout"],
        stderr=run_result["stderr"], failure_type=failure_type, exception_type=exception_type,
        exception_message=message, stack_trace=frames, reproduced=reproduced, workspace_id=workspace_id,
        limitations=limitations,
    )


def _compare_expected_vs_actual(spec: ReproductionSpec, actual_exception: str | None, actual_message: str | None) -> tuple[bool, str]:
    """Deterministic, conservative comparison - mirrors bug_service.
    assess_root_cause()'s own "the strongest verdict is intentionally the
    hardest to reach" philosophy. Three ways this can fail to count as
    reproduction, each recorded distinctly so _build_verification can
    treat "we know it's NOT this" (exception_mismatch/message_mismatch)
    differently from "we can't tell" (unrelated_failure - no expected
    exception was even given to compare against)."""
    if not spec.expected_exception or not actual_exception:
        return False, "unrelated_failure"
    if actual_exception.strip() != spec.expected_exception.strip():
        return False, "exception_mismatch"
    if spec.expected_message and actual_message and spec.expected_message.strip().lower() not in actual_message.lower():
        return False, "message_mismatch"
    return True, "expected_match"


def _location_corresponds(frames: list[dict], target_file: str | None, target_function: str | None) -> bool:
    if not frames:
        return False
    target_name = Path(target_file).name if target_file else None
    for frame in frames:
        frame_name = Path(frame.get("file", "")).name
        if target_name and frame_name == target_name:
            return True
        if target_function and frame.get("function") == target_function:
            return True
    return False


# --- verification verdict ---


def _build_verification(finding: UnifiedFinding, reproduction: ReproductionResult, spec: ReproductionSpec | None) -> Verification:
    verification_id = f"verification-{finding.finding_id}"

    if reproduction.status == REPRODUCTION_STATUS_REPRODUCED:
        target_function = spec.target_function if spec else None
        location_ok = _location_corresponds(reproduction.stack_trace, finding.location.file, target_function)
        status = VERIFICATION_STATUS_VERIFIED_BUG if location_ok else VERIFICATION_STATUS_INCONCLUSIVE
        description = f"Reproduction test raised {reproduction.exception_type}, matching the AI hypothesis's expected exception."
        description += " The failure location corresponds to the finding." if location_ok else " The failure location does NOT clearly correspond to the finding - treated as inconclusive, not confirmed."
    elif reproduction.status == REPRODUCTION_STATUS_NOT_REPRODUCED and reproduction.failure_type == "unrelated_failure":
        # The test DID fail, but there was no expected_exception to compare
        # against at all - genuinely ambiguous, not a confident "this is
        # NOT the bug" the way an exception/message mismatch is.
        status = VERIFICATION_STATUS_INCONCLUSIVE
        description = f"The reproduction test failed with {reproduction.exception_type or 'an error'}, but no specific exception was hypothesized to compare against - inconclusive, not confirmed."
    else:
        status = _STATUS_TO_VERIFICATION.get(reproduction.status, VERIFICATION_STATUS_VERIFICATION_FAILED)
        description = _describe_non_reproduction(reproduction, spec)

    evidence = [
        Evidence(
            id=f"{verification_id}-ev-1", type="test_execution", source="reproduction_engine",
            description=f"Reproduction test status={reproduction.status}, exception={reproduction.exception_type}",
            file=finding.location.file,
            confidence="likely" if reproduction.status == REPRODUCTION_STATUS_REPRODUCED else "possible",
            metadata={"execution_status": reproduction.execution_status, "exit_code": reproduction.exit_code, "workspace_id": reproduction.workspace_id},
        )
    ]

    if reproduction.source_integrity_verified is False:
        status = VERIFICATION_STATUS_VERIFICATION_FAILED
        description = "Source integrity check failed after the reproduction run - the original project file changed unexpectedly. This result is not trusted."

    return Verification(verification_id=verification_id, finding_id=finding.finding_id, status=status, method="reproduction_test", result_description=description, evidence=evidence)


def _describe_non_reproduction(r: ReproductionResult, spec: ReproductionSpec | None) -> str:
    if r.status == REPRODUCTION_STATUS_NOT_REPRODUCED and r.failure_type == "no_failure":
        return "The reproduction test ran and passed - the hypothesized failure did not occur."
    if r.status == REPRODUCTION_STATUS_NOT_REPRODUCED and r.failure_type == "exception_mismatch":
        expected = spec.expected_exception if spec else None
        return f"The test failed, but raised {r.exception_type}, not the hypothesized {expected}."
    if r.status == REPRODUCTION_STATUS_NOT_REPRODUCED:
        return f"The test failed with {r.exception_type or 'an error'}, but no specific exception was hypothesized to compare against - not treated as confirmation."
    if r.status == REPRODUCTION_STATUS_UNAVAILABLE:
        return "Reproduction was not attempted - " + ("; ".join(r.limitations) if r.limitations else "prerequisites were missing.")
    if r.status in (REPRODUCTION_STATUS_TEST_INVALID, REPRODUCTION_STATUS_UNSAFE):
        return "A safe, valid reproduction test could not be generated within the attempt limit."
    if r.status == REPRODUCTION_STATUS_TIMEOUT:
        return "The reproduction test did not complete within the time limit."
    if r.status == REPRODUCTION_STATUS_EXECUTION_FAILED:
        return "The reproduction test could not be executed as expected."
    return "Reproduction did not confirm the hypothesized bug."


# --- small helpers ---


def _slug(value: str) -> str:
    slug = _SLUG_RE.sub("_", value.lower()).strip("_")
    return slug or "finding"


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
