"""Phase 3: data shapes for bug reproduction/verification
(reproduction_engine.py).

ReproductionSpec deliberately has NO field that could carry an executable
command string (no "command", "shell", "args" field, nothing a caller
could turn into `subprocess.run(spec.command)`) - the only "executable"
content is test_code, and that always goes through
reproduction_safety.validate() before it's ever written to disk or run.
test_file is never taken from the LLM - reproduction_engine.py computes it
deterministically from finding_id, so a generated spec can't smuggle an
arbitrary write path even indirectly (see reproduction_engine.py).
"""

from pydantic import BaseModel, Field

REPRODUCTION_STATUS_REPRODUCED = "REPRODUCED"
REPRODUCTION_STATUS_NOT_REPRODUCED = "NOT_REPRODUCED"
REPRODUCTION_STATUS_TEST_INVALID = "TEST_INVALID"
REPRODUCTION_STATUS_EXECUTION_FAILED = "EXECUTION_FAILED"
REPRODUCTION_STATUS_TIMEOUT = "TIMEOUT"
REPRODUCTION_STATUS_UNSAFE = "UNSAFE"
REPRODUCTION_STATUS_UNAVAILABLE = "UNAVAILABLE"
REPRODUCTION_STATUSES = (
    REPRODUCTION_STATUS_REPRODUCED,
    REPRODUCTION_STATUS_NOT_REPRODUCED,
    REPRODUCTION_STATUS_TEST_INVALID,
    REPRODUCTION_STATUS_EXECUTION_FAILED,
    REPRODUCTION_STATUS_TIMEOUT,
    REPRODUCTION_STATUS_UNSAFE,
    REPRODUCTION_STATUS_UNAVAILABLE,
)

MAX_TEST_CODE_CHARS = 20_000
MAX_ATTEMPTS = 3


class ReproductionSpec(BaseModel):
    finding_id: str
    description: str
    test_file: str
    test_code: str
    expected_exception: str | None = None
    expected_message: str | None = None
    expected_behavior: str | None = None
    target_file: str | None = None
    target_function: str | None = None


class ReproductionResult(BaseModel):
    finding_id: str
    status: str  # one of REPRODUCTION_STATUSES
    test_file: str | None = None
    test_case: str | None = None
    execution_status: str | None = None  # test_executor.py's own status string ("passed"/"failed"/"error"/"timeout"), passed through unchanged
    exit_code: int | None = None
    duration: float | None = None
    stdout: str = ""
    stderr: str = ""
    failure_type: str | None = None  # "expected_match" | "exception_mismatch" | "unrelated_failure" | "no_failure" | None
    exception_type: str | None = None
    exception_message: str | None = None
    stack_trace: list[dict] = Field(default_factory=list)  # failure_parser.py's own frame shape, unchanged
    test_code: str | None = None  # the actual generated reproduction test source - added in Phase 5 so fix_verification_engine.py can re-run this SAME test against a patched workspace, without regenerating it
    reproduced: bool = False
    workspace_id: str | None = None
    cleanup_status: str = "not_attempted"  # "cleaned_up" | "cleanup_failed" | "not_attempted"
    source_integrity_verified: bool | None = None  # None = not checked (e.g. UNAVAILABLE before a workspace ever existed)
    attempts: int = 0
    limitations: list[str] = Field(default_factory=list)
