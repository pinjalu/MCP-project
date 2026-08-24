from mcp_project.fix_models import FIX_STATUSES, FixChange, FixProposal, FixVerificationResult

_DANGEROUS_FIELD_NAMES = {"shell_command", "command", "executable_script", "arbitrary_code_to_execute", "shell", "cmd", "exec", "script"}


def test_fix_change_has_no_shell_command_capable_field():
    fields = set(FixChange.model_fields.keys())
    assert not (fields & _DANGEROUS_FIELD_NAMES)
    assert fields == {"file", "start_line", "end_line", "original_content", "replacement_content"}


def test_fix_proposal_has_no_shell_command_capable_field():
    fields = set(FixProposal.model_fields.keys())
    assert not (fields & _DANGEROUS_FIELD_NAMES)


def test_fix_statuses_match_the_brief():
    assert FIX_STATUSES == ("FIX_VERIFIED", "FIX_FAILED", "REGRESSION_INTRODUCED", "FIX_VALIDATION_FAILED", "FIX_VERIFICATION_FAILED")


def test_fix_verification_result_defaults_are_conservative():
    result = FixVerificationResult(finding_id="f-1")

    assert result.status == "FIX_VERIFICATION_FAILED"
    assert result.proposal is None
    assert result.cleanup_status == "not_attempted"


def test_fix_proposal_change_construction():
    change = FixChange(file="a.py", start_line=1, end_line=1, original_content="x = 1\n", replacement_content="x = 2\n")
    proposal = FixProposal(finding_id="f-1", root_cause="r", explanation="e", changes=[change])

    assert proposal.changes[0].file == "a.py"
    assert proposal.confidence == "unknown"
