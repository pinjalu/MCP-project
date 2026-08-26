"""Phase 5: FixVerificationEngine - takes a VERIFIED_BUG, asks the LLM for
a structured fix, and finds out whether that fix actually works, WITHOUT
EVER TOUCHING THE REGISTERED PROJECT.

Bug verification (Phase 3) answers "does the bug actually reproduce?".
This module answers a DIFFERENT question: "did the proposed fix actually
remove the bug without breaking existing behavior?" - see fix_models.py's
own docstring for why FixVerificationResult is a separate model with its
own status vocabulary (FIX_VERIFIED/FIX_FAILED/REGRESSION_INTRODUCED/
FIX_VALIDATION_FAILED/FIX_VERIFICATION_FAILED) rather than an extension of
Verification/VERIFICATION_STATUSES. AI CONFIDENCE IS STILL NOT PROOF here
either: FIX_VERIFIED is only ever reached after the SAME reproduction test
that proved the bug is re-run for real against the patched code and
passes, AND the existing regression suite still passes.

Flow (matches the Phase 5 brief's own ordering exactly):
  1. require a stored Verification with status == VERIFIED_BUG (never AI
     confidence alone - verify_finding() already enforced this the same
     way for the underlying bug)
  2. require the stored ReproductionResult to carry test_code (added in
     Phase 5 - see reproduction_models.py) - nothing to re-run otherwise
  3. generate a FixProposal (fix_generator.py - LLM, bounded retries)
  4. create an ISOLATED WORKSPACE (workspace_isolation.py, extracted from
     reproduction_engine.py this phase specifically so this reuses the
     SAME mechanism, not a second one)
  5. validate the proposal AGAINST THE WORKSPACE COPY (fix_validator.py -
     deterministic, no LLM)
  6. re-confirm original content immediately before applying (belt and
     braces on top of step 5's own content check)
  7. apply the patch - INSIDE THE COPY ONLY, plain file writes scoped by
     security.resolve_within_project, the same path-safety choke point
     every write in this project already goes through
  8. re-run the EXACT SAME reproduction test (test_authoring.write_test_file
     + test_executor.run_pytest, reused as-is) against the patched copy
  9. if the bug no longer reproduces, run the existing regression suite
     (test_service.run_suite, reused as-is)
  10. clean up the workspace (workspace_isolation.cleanup_workspace) -
      ALWAYS, via try/finally, regardless of outcome
  11. re-hash the ORIGINAL file in the ORIGINAL project and confirm it's
      unchanged (workspace_isolation.hash_file) - the same tripwire
      reproduction_engine.py already uses, forcing the result to
      FIX_VERIFICATION_FAILED if it ever fails

No automatic fixing of the real project anywhere: every write in this
module is scoped to the throwaway workspace copy. No Git commit, no Git
push, no patch ever applied outside that copy - this module has no code
path that could do any of those even if asked to.
"""

import time
from pathlib import Path

from mcp_project.bug_investigation import fix_generator, fix_validator, workspace_isolation
from mcp_project.testing import test_authoring, test_executor, test_service
from mcp_project.bug_investigation.ai_investigator import AIInvestigationResult
from mcp_project.bug_investigation.failure_parser import parse_failure
from mcp_project.bug_investigation.fix_models import FIX_STATUS_FAILED, FIX_STATUS_REGRESSION_INTRODUCED, FIX_STATUS_VALIDATION_FAILED, FIX_STATUS_VERIFICATION_FAILED, FIX_STATUS_VERIFIED, FixChange, FixProposal, FixVerificationResult
from mcp_project.bug_investigation.reproduction_models import ReproductionResult
from mcp_project.code_investigation.security import PathSecurityError, resolve_within_project
from mcp_project.testing.test_history import TestRunStore
from mcp_project.bug_investigation.unified_models import VERIFICATION_STATUS_VERIFIED_BUG, UnifiedFinding, Verification

DEFAULT_TIMEOUT_SECONDS = 60


class FixVerificationEngine:
    def verify_fix(
        self,
        root: Path,
        project_id: str,
        finding: UnifiedFinding,
        ai_result: AIInvestigationResult,
        reproduction: ReproductionResult,
        verification: Verification,
        model: str,
        provider: str,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> FixVerificationResult:
        start = time.monotonic()

        if verification.status != VERIFICATION_STATUS_VERIFIED_BUG:
            return self._done(start, FixVerificationResult(
                finding_id=finding.finding_id, status=FIX_STATUS_VERIFICATION_FAILED,
                result_description=f"fix verification requires an actually-VERIFIED_BUG finding (this one is '{verification.status}') - AI confidence alone is never enough",
            ))

        if not reproduction.test_code:
            return self._done(start, FixVerificationResult(
                finding_id=finding.finding_id, status=FIX_STATUS_VERIFICATION_FAILED,
                result_description="no reproduction test source is available to re-run against a fix - call verify_finding again if needed",
            ))

        proposal, gen_limitations, attempts = fix_generator.generate(root, finding, ai_result, verification, reproduction, model=model, provider=provider)
        if proposal is None:
            return self._done(start, FixVerificationResult(
                finding_id=finding.finding_id, status=FIX_STATUS_VALIDATION_FAILED, attempts=attempts,
                limitations=gen_limitations, result_description="could not generate a valid fix proposal within the attempt limit",
            ))

        reproduction_before = {"status": reproduction.status, "reproduced": reproduction.reproduced, "exception_type": reproduction.exception_type}
        result = self._verify_in_isolated_workspace(root, finding, proposal, reproduction, reproduction_before, project_id, timeout)
        result.attempts = attempts
        result.limitations = gen_limitations + result.limitations
        return self._done(start, result)

    def _verify_in_isolated_workspace(
        self, root: Path, finding: UnifiedFinding, proposal: FixProposal, reproduction: ReproductionResult,
        reproduction_before: dict, project_id: str, timeout: int,
    ) -> FixVerificationResult:
        target_file = finding.location.file
        original_hash_before = workspace_isolation.hash_file(root, target_file) if target_file else None

        try:
            workspace_root, project_copy = workspace_isolation.create_workspace(root, prefix="mcp-fix-")
        except Exception as e:  # noqa: BLE001 - workspace creation is the one place a broad catch is warranted, matching reproduction_engine.py's own precedent
            return FixVerificationResult(
                finding_id=finding.finding_id, status=FIX_STATUS_VERIFICATION_FAILED, proposal=proposal,
                cleanup_status="not_attempted", result_description=f"could not create an isolated workspace: {e}",
            )

        try:
            is_valid, reasons = fix_validator.validate(project_copy, finding, proposal)
            if not is_valid:
                result = FixVerificationResult(
                    finding_id=finding.finding_id, status=FIX_STATUS_VALIDATION_FAILED, proposal=proposal,
                    validation_reasons=reasons, workspace_id=workspace_root.name, reproduction_before=reproduction_before,
                    result_description="the proposed fix failed validation and was never applied",
                )
            else:
                mismatch_reasons = _confirm_original_content(project_copy, proposal)
                if mismatch_reasons:
                    result = FixVerificationResult(
                        finding_id=finding.finding_id, status=FIX_STATUS_VALIDATION_FAILED, proposal=proposal,
                        validation_reasons=mismatch_reasons, workspace_id=workspace_root.name, reproduction_before=reproduction_before,
                        result_description="the project's content no longer matches what the fix was based on - not applied",
                    )
                else:
                    result = self._apply_and_verify(project_copy, project_id, proposal, reproduction, reproduction_before, workspace_root.name, timeout)
        finally:
            cleanup_status = workspace_isolation.cleanup_workspace(workspace_root)

        result.cleanup_status = cleanup_status
        integrity_ok = (workspace_isolation.hash_file(root, target_file) == original_hash_before) if target_file else None
        result.source_integrity_verified = integrity_ok
        if integrity_ok is False:
            result.status = FIX_STATUS_VERIFICATION_FAILED
            result.result_description = "source integrity check failed after fix verification - the ORIGINAL project changed unexpectedly. This result is not trusted."
        return result

    def _apply_and_verify(
        self, project_copy: Path, project_id: str, proposal: FixProposal, reproduction: ReproductionResult,
        reproduction_before: dict, workspace_id: str, timeout: int,
    ) -> FixVerificationResult:
        _apply_patch(project_copy, proposal)

        repro_after = _rerun_reproduction_test(project_copy, reproduction, timeout)
        if repro_after.get("reproduced") is True:
            return FixVerificationResult(
                finding_id=proposal.finding_id, status=FIX_STATUS_FAILED, proposal=proposal,
                reproduction_before=reproduction_before, reproduction_after=repro_after, workspace_id=workspace_id,
                result_description="the bug still reproduces after applying the fix",
            )
        if repro_after.get("status") != "passed":
            return FixVerificationResult(
                finding_id=proposal.finding_id, status=FIX_STATUS_VERIFICATION_FAILED, proposal=proposal,
                reproduction_before=reproduction_before, reproduction_after=repro_after, workspace_id=workspace_id,
                result_description="could not determine whether the fix worked - the reproduction test did not run to a clean pass/fail",
            )

        regression = _run_regression_suite(project_copy, project_id, timeout)
        if regression["status"] == "failed":
            return FixVerificationResult(
                finding_id=proposal.finding_id, status=FIX_STATUS_REGRESSION_INTRODUCED, proposal=proposal,
                reproduction_before=reproduction_before, reproduction_after=repro_after, regression_run=regression, workspace_id=workspace_id,
                result_description="the fix resolves the bug but breaks other existing tests",
            )
        if regression["status"] in ("error", "timeout"):
            return FixVerificationResult(
                finding_id=proposal.finding_id, status=FIX_STATUS_VERIFICATION_FAILED, proposal=proposal,
                reproduction_before=reproduction_before, reproduction_after=repro_after, regression_run=regression, workspace_id=workspace_id,
                result_description="the fix resolves the bug, but the regression suite could not be run to a clean result",
            )

        return FixVerificationResult(
            finding_id=proposal.finding_id, status=FIX_STATUS_VERIFIED, proposal=proposal,
            reproduction_before=reproduction_before, reproduction_after=repro_after, regression_run=regression, workspace_id=workspace_id,
            result_description="the fix resolves the bug and the existing test suite still passes",
        )

    @staticmethod
    def _done(start: float, result: FixVerificationResult) -> FixVerificationResult:
        result.duration = round(time.monotonic() - start, 3)
        return result


# --- content confirmation (reuses fix_validator's own PUBLIC comparison
# functions - extract_original_content()/content_matches() - rather than
# reaching into that module's private path-resolution helper; the file
# path was already validated by fix_validator.validate() moments ago, so
# only a plain, security-scoped re-read is needed here, not the full
# secret-file/size checks again) ---


def _confirm_original_content(project_copy: Path, proposal: FixProposal) -> list[str]:
    reasons = []
    for change in proposal.changes:
        try:
            target = resolve_within_project(project_copy, change.file)
            text = target.read_text(encoding="utf-8", errors="replace")
        except (PathSecurityError, OSError) as e:
            reasons.append(f"{change.file}: could not re-read file immediately before applying the patch: {e}")
            continue
        actual = fix_validator.extract_original_content(text, change.start_line, change.end_line)
        if actual is None or not fix_validator.content_matches(actual, change.original_content):
            reasons.append(f"{change.file}:{change.start_line}-{change.end_line}: content changed since validation - not applying")
    return reasons


# --- patch application (workspace copy only) ---


def _apply_patch(project_copy: Path, proposal: FixProposal) -> None:
    changes_by_file: dict[str, list[FixChange]] = {}
    for change in proposal.changes:
        changes_by_file.setdefault(change.file, []).append(change)

    for file, changes in changes_by_file.items():
        # Already validated (fix_validator.validate + _confirm_original_content
        # both already routed this exact path through resolve_within_project) -
        # resolved again here anyway, so the actual WRITE never bypasses the
        # same path-safety choke point every write in this project goes through.
        target = resolve_within_project(project_copy, file)
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        # Apply from the BOTTOM of the file upward so an earlier (lower-
        # numbered) edit isn't thrown off by a line-count shift from a
        # LATER (higher-numbered) one already applied - fix_validator.py
        # already rejected any OVERLAPPING ranges, so non-overlapping
        # multi-change files are the only case this needs to handle.
        for change in sorted(changes, key=lambda c: c.start_line, reverse=True):
            replacement_lines = change.replacement_content.splitlines(keepends=True)
            if replacement_lines and not replacement_lines[-1].endswith("\n") and change.end_line < len(lines):
                replacement_lines[-1] += "\n"
            lines[change.start_line - 1 : change.end_line] = replacement_lines
        target.write_text("".join(lines), encoding="utf-8")


# --- re-running the existing reproduction test against the patched copy ---


def _rerun_reproduction_test(project_copy: Path, reproduction: ReproductionResult, timeout: int) -> dict:
    test_file = reproduction.test_file or "test_repro.py"
    try:
        test_authoring.write_test_file(project_copy, test_file, reproduction.test_code)
    except test_authoring.TestFileWriteError as e:
        return {"status": "error", "reproduced": None, "detail": f"could not write the reproduction test: {e}"}

    try:
        run_result = test_executor.run_pytest(project_copy, node_target=test_file, timeout=timeout)
    except test_executor.TestExecutionError as e:
        return {"status": "error", "reproduced": None, "detail": f"could not execute the reproduction test: {e}"}

    if run_result["status"] == "timeout":
        return {"status": "timeout", "reproduced": None}

    cases = run_result.get("cases") or []
    case = cases[0] if cases else None
    if case is None:
        return {"status": run_result["status"], "reproduced": None, "detail": "test did not run to a collectible result"}
    if case["status"] == "passed":
        return {"status": "passed", "reproduced": False}
    if case["status"] == "failed":
        parsed = parse_failure("pytest", case.get("failure_message"), case.get("failure_text"))
        return {"status": "failed", "reproduced": True, "exception_type": parsed["exception"], "exception_message": parsed["message"]}
    return {"status": case["status"], "reproduced": None}


# --- regression suite (reuses test_service.run_suite as-is) ---


def _run_regression_suite(project_copy: Path, project_id: str, timeout: int) -> dict:
    throwaway_store = TestRunStore()  # never the registered project's real TestRunStore - this run is against a throwaway copy
    try:
        summary = test_service.run_suite(project_copy, project_id, throwaway_store, timeout=timeout)
    except Exception as e:  # noqa: BLE001 - any regression-run failure must degrade to a result, never crash fix verification
        return {"status": "error", "detail": str(e)}
    return {
        "status": summary["status"], "total": summary.get("total", 0), "passed": summary.get("passed", 0),
        "failed": summary.get("failed", 0), "skipped": summary.get("skipped", 0),
    }
