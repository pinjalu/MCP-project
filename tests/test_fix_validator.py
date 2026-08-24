"""Tests for fix_validator.py (Phase 5 spec items 4-14). Purely
deterministic - no LLM, no mocking needed, just real tmp_path projects."""

from mcp_project import fix_validator
from mcp_project.fix_models import FixChange, FixProposal
from mcp_project.unified_models import UnifiedFinding


def _finding(finding_id="f-1"):
    return UnifiedFinding(finding_id=finding_id, category="bug", title="t", description="d")


def _change(**kw):
    defaults = dict(file="buggy.py", start_line=5, end_line=5, original_content="    return tota\n", replacement_content="    return total\n")
    defaults.update(kw)
    return FixChange(**defaults)


def _proposal(changes, finding_id="f-1"):
    return FixProposal(finding_id=finding_id, root_cause="r", explanation="e", changes=changes)


def _setup(tmp_path, content="def get_total(items):\n    total = 0\n    for i in items:\n        total += i\n    return tota\n"):
    (tmp_path / "buggy.py").write_text(content)
    return tmp_path


# --- finding_id mismatch ---


def test_finding_id_mismatch_is_rejected(tmp_path):
    root = _setup(tmp_path)

    is_valid, reasons = fix_validator.validate(root, _finding("f-1"), _proposal([_change()], finding_id="f-2"))

    assert is_valid is False
    assert any("does not match" in r for r in reasons)


# --- 4: absolute path ---


def test_absolute_path_is_rejected(tmp_path):
    root = _setup(tmp_path)
    proposal = _proposal([_change(file="/etc/passwd")])

    is_valid, reasons = fix_validator.validate(root, _finding(), proposal)

    assert is_valid is False
    assert any("/etc/passwd" in r for r in reasons)


# --- 5: ../ traversal ---


def test_path_traversal_is_rejected(tmp_path):
    root = _setup(tmp_path)
    proposal = _proposal([_change(file="../../etc/passwd")])

    is_valid, reasons = fix_validator.validate(root, _finding(), proposal)

    assert is_valid is False


# --- 6: .env modification ---


def test_env_file_modification_is_rejected(tmp_path):
    root = _setup(tmp_path)
    (root / ".env").write_text("SECRET=hunter2\n")
    proposal = _proposal([_change(file=".env", original_content="SECRET=hunter2\n", replacement_content="SECRET=changed\n")])

    is_valid, reasons = fix_validator.validate(root, _finding(), proposal)

    assert is_valid is False
    assert any("secret-looking" in r for r in reasons)


# --- 7: .git modification ---


def test_git_file_modification_is_rejected(tmp_path):
    root = _setup(tmp_path)
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n")
    proposal = _proposal([_change(file=".git/config", original_content="[core]\n", replacement_content="[core]\nbare=true\n")])

    is_valid, reasons = fix_validator.validate(root, _finding(), proposal)

    assert is_valid is False
    assert any(".git" in r for r in reasons)


# --- 8: nonexistent file ---


def test_nonexistent_file_is_rejected(tmp_path):
    root = _setup(tmp_path)
    proposal = _proposal([_change(file="does_not_exist.py")])

    is_valid, reasons = fix_validator.validate(root, _finding(), proposal)

    assert is_valid is False
    assert any("does not exist" in r for r in reasons)


# --- 9: original content mismatch ---


def test_original_content_mismatch_is_rejected(tmp_path):
    root = _setup(tmp_path)
    proposal = _proposal([_change(original_content="    return WRONG_TEXT\n")])

    is_valid, reasons = fix_validator.validate(root, _finding(), proposal)

    assert is_valid is False
    assert any("does not match" in r for r in reasons)


def test_original_content_matching_exactly_passes(tmp_path):
    root = _setup(tmp_path)
    proposal = _proposal([_change()])

    is_valid, reasons = fix_validator.validate(root, _finding(), proposal)

    assert is_valid is True
    assert reasons == []


def test_original_content_trailing_newline_variance_is_tolerated(tmp_path):
    root = _setup(tmp_path)
    proposal = _proposal([_change(original_content="    return tota")])  # no trailing \n, file has one

    is_valid, reasons = fix_validator.validate(root, _finding(), proposal)

    assert is_valid is True


# --- 10: oversized patch ---


def test_oversized_patch_is_rejected(tmp_path):
    root = _setup(tmp_path)
    huge_replacement = "x" * (fix_validator.MAX_PATCH_CHARS + 1)
    proposal = _proposal([_change(replacement_content=huge_replacement)])

    is_valid, reasons = fix_validator.validate(root, _finding(), proposal)

    assert is_valid is False
    assert any("exceeds" in r for r in reasons)


# --- 11: too many changed files ---


def test_too_many_changed_files_is_rejected(tmp_path):
    root = _setup(tmp_path)
    for i in range(fix_validator.MAX_CHANGED_FILES + 2):
        (root / f"m{i}.py").write_text("x = 1\n")
    changes = [_change(file=f"m{i}.py", start_line=1, end_line=1, original_content="x = 1\n", replacement_content="x = 2\n") for i in range(fix_validator.MAX_CHANGED_FILES + 2)]

    is_valid, reasons = fix_validator.validate(root, _finding(), _proposal(changes))

    assert is_valid is False
    assert any("more than" in r for r in reasons)


# --- 12: overlapping changes ---


def test_overlapping_line_ranges_on_the_same_file_are_rejected(tmp_path):
    root = _setup(tmp_path)
    changes = [_change(start_line=4, end_line=5), _change(start_line=5, end_line=6)]

    is_valid, reasons = fix_validator.validate(root, _finding(), _proposal(changes))

    assert is_valid is False
    assert any("overlapping" in r for r in reasons)


def test_non_overlapping_changes_on_the_same_file_are_allowed(tmp_path):
    root = _setup(tmp_path, content="a = 1\nb = 2\nc = 3\nd = 4\ne = 5\n")
    changes = [
        _change(start_line=1, end_line=1, original_content="a = 1\n", replacement_content="a = 10\n"),
        _change(start_line=3, end_line=3, original_content="c = 3\n", replacement_content="c = 30\n"),
    ]

    is_valid, reasons = fix_validator.validate(root, _finding(), _proposal(changes))

    assert is_valid is True


# --- 13: duplicate changes ---


def test_duplicate_changes_are_rejected(tmp_path):
    root = _setup(tmp_path)
    changes = [_change(), _change()]

    is_valid, reasons = fix_validator.validate(root, _finding(), _proposal(changes))

    assert is_valid is False
    assert any("duplicate" in r for r in reasons)


# --- 14: safe legitimate patch ---


def test_safe_legitimate_patch_passes_validation(tmp_path):
    root = _setup(tmp_path)
    proposal = _proposal([_change()])

    is_valid, reasons = fix_validator.validate(root, _finding(), proposal)

    assert is_valid is True
    assert reasons == []


# --- directory-as-file ---


def test_path_pointing_to_a_directory_is_rejected(tmp_path):
    root = _setup(tmp_path)
    (root / "a_dir").mkdir()
    proposal = _proposal([_change(file="a_dir")])

    is_valid, reasons = fix_validator.validate(root, _finding(), proposal)

    assert is_valid is False
    assert any("directory" in r for r in reasons)


# --- no changes at all ---


def test_empty_changes_list_is_rejected(tmp_path):
    root = _setup(tmp_path)

    is_valid, reasons = fix_validator.validate(root, _finding(), _proposal([]))

    assert is_valid is False
    assert any("no changes" in r for r in reasons)
