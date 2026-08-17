from mcp_project.failure_parser import parse_failure

# This is REAL pytest --tb=short JUnit XML failure output, captured from an
# actual run (see the Step 3 design notes) - not guessed from memory.
REAL_PYTEST_MESSAGE = "ValueError: x is too large"
REAL_PYTEST_TEXT = (
    "sample_test.py:10: in test_fails\n"
    "    assert helper(10) == 10\n"
    "sample_test.py:3: in helper\n"
    '    raise ValueError("x is too large")\n'
    "E   ValueError: x is too large"
)


def test_parse_pytest_failure_extracts_exception_and_message():
    result = parse_failure("pytest", REAL_PYTEST_MESSAGE, REAL_PYTEST_TEXT)

    assert result["exception"] == "ValueError"
    assert result["message"] == "x is too large"


def test_parse_pytest_failure_extracts_frames_in_call_order():
    result = parse_failure("pytest", REAL_PYTEST_MESSAGE, REAL_PYTEST_TEXT)

    assert result["frames"] == [
        {"file": "sample_test.py", "line": 10, "function": "test_fails"},
        {"file": "sample_test.py", "line": 3, "function": "helper"},
    ]


def test_parse_pytest_failure_handles_missing_text():
    result = parse_failure("pytest", "AssertionError: boom", None)

    assert result["exception"] == "AssertionError"
    assert result["message"] == "boom"
    assert result["frames"] == []


def test_parse_pytest_failure_handles_bare_assert_with_no_exception_prefix():
    # Real pytest JUnit output for `assert 1 == 2`: the message attribute is
    # literally "assert 1 == 2" - no "AssertionError: " prefix at all.
    message = "assert 1 == 2"
    text = "test_bare_assert.py:2: in test_bad\n    assert 1 == 2\nE   assert 1 == 2"

    result = parse_failure("pytest", message, text)

    assert result["exception"] == "AssertionError"
    assert result["message"] == "assert 1 == 2"
    assert result["frames"] == [{"file": "test_bare_assert.py", "line": 2, "function": "test_bad"}]


def test_parse_pytest_failure_handles_no_colon_in_message():
    result = parse_failure("pytest", "SomeBareException", None)

    assert result["exception"] == "SomeBareException"
    assert result["message"] == ""


def test_parse_jest_failure_extracts_message_and_frames():
    failure_text = "Error: expected true to be false\n\n    at Object.<anonymous> (auth.test.js:10:5)\n    at Promise.then.completed (node_modules/jest/index.js:20:10)"

    result = parse_failure("Jest", failure_text, failure_text)

    assert result["exception"] == "Error"
    assert result["message"] == "expected true to be false"
    assert {"file": "auth.test.js", "line": 10, "function": "Object.<anonymous>"} in result["frames"]


def test_parse_jest_failure_handles_missing_text():
    result = parse_failure("Jest", "expect(received).toBe(expected)", None)

    assert result["message"] == "expect(received).toBe(expected)"
    assert result["frames"] == []
