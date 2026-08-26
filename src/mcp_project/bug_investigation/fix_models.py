"""Phase 5: data shapes for AI fix generation and safe fix verification
(fix_generator.py, fix_validator.py, fix_verification_engine.py).

FixChange/FixProposal deliberately have NO field that could carry an
executable command (no "shell_command", "command", "executable_script",
"arbitrary_code_to_execute", or anything like them) - the AI can only
describe FILE CONTENT changes (file/start_line/end_line/original_content/
replacement_content). fix_generator.py additionally never constructs a
FixProposal from a blind `FixProposal(**raw_llm_json)` - every field is
extracted BY NAME from the parsed response, so even if a malicious/
confused LLM response included a "shell_command" key, nothing ever reads
it (see fix_generator.py and its own test coverage of this exact case).

FixVerificationResult deliberately does NOT reuse or extend
unified_models.Verification/VERIFICATION_STATUSES. Bug verification
("does the bug actually reproduce?") and fix verification ("did the
proposed fix remove it without breaking anything?") are two different
questions - folding FIX_VERIFIED/FIX_FAILED/etc into the SAME status
field Verification already uses would silently conflate them, exactly
what this phase's own brief warns against. A separate model with its own
status vocabulary keeps the two concepts unambiguous; nothing about
Verification's existing 8 status values changes meaning.
"""

from pydantic import BaseModel, Field

FIX_STATUS_VERIFIED = "FIX_VERIFIED"
FIX_STATUS_FAILED = "FIX_FAILED"
FIX_STATUS_REGRESSION_INTRODUCED = "REGRESSION_INTRODUCED"
FIX_STATUS_VALIDATION_FAILED = "FIX_VALIDATION_FAILED"
FIX_STATUS_VERIFICATION_FAILED = "FIX_VERIFICATION_FAILED"
FIX_STATUSES = (
    FIX_STATUS_VERIFIED,
    FIX_STATUS_FAILED,
    FIX_STATUS_REGRESSION_INTRODUCED,
    FIX_STATUS_VALIDATION_FAILED,
    FIX_STATUS_VERIFICATION_FAILED,
)


class FixChange(BaseModel):
    """One file-content edit. start_line/end_line are 1-indexed, inclusive,
    against the file's CURRENT line numbering - original_content must be
    the EXACT text of that range (verified again, byte-for-byte modulo a
    trailing newline, immediately before the patch is applied - see
    fix_verification_engine._confirm_original_content) so a stale or
    hallucinated patch is never silently applied to the wrong lines."""

    file: str
    start_line: int
    end_line: int
    original_content: str
    replacement_content: str


class FixProposal(BaseModel):
    finding_id: str
    root_cause: str
    explanation: str
    changes: list[FixChange] = Field(default_factory=list)
    confidence: str = "unknown"  # one of unified_models.FINDING_CONFIDENCE_LEVELS
    expected_effect: str = ""


class FixVerificationResult(BaseModel):
    finding_id: str
    status: str = FIX_STATUS_VERIFICATION_FAILED  # one of FIX_STATUSES
    proposal: FixProposal | None = None
    validation_reasons: list[str] = Field(default_factory=list)  # from fix_validator.py, when validation failed
    reproduction_before: dict | None = None  # {"status", "reproduced", "exception_type"} from the PRIOR verify_finding() run - traceability, not a duplicate of ReproductionResult
    reproduction_after: dict | None = None  # same shape, from re-running the SAME test against the patched workspace
    regression_run: dict | None = None  # {"status", "total", "passed", "failed", "skipped"} from test_service.run_suite, reused as-is
    workspace_id: str | None = None
    cleanup_status: str = "not_attempted"  # "cleaned_up" | "cleanup_failed" | "not_attempted"
    source_integrity_verified: bool | None = None
    attempts: int = 0
    duration: float = 0.0
    result_description: str = ""
    limitations: list[str] = Field(default_factory=list)
