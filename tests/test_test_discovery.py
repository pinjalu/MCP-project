import pytest

from mcp_project.test_discovery import TestDiscoveryError, discover_tests, get_test_case, list_test_cases, list_test_files


def test_discover_tests_detects_pytest(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_auth.py").write_text("def test_login():\n    assert True\n")

    result = discover_tests(tmp_path)

    assert result["framework"] == "pytest"
    assert result["test_files"] == ["tests/test_auth.py"]
    assert result["test_directories"] == ["tests"]


def test_discover_tests_detects_unittest(tmp_path):
    (tmp_path / "test_auth.py").write_text(
        "import unittest\n\nclass TestAuth(unittest.TestCase):\n    def test_login(self):\n        pass\n"
    )

    result = discover_tests(tmp_path)

    assert result["framework"] == "unittest"


def test_discover_tests_detects_jest(tmp_path):
    (tmp_path / "auth.test.js").write_text("test('logs in', () => { expect(true).toBe(true); });\n")

    result = discover_tests(tmp_path)

    assert result["framework"] == "Jest"
    assert result["test_files"] == ["auth.test.js"]


def test_discover_tests_no_tests_found(tmp_path):
    (tmp_path / "README.md").write_text("hello")

    result = discover_tests(tmp_path)

    assert result["framework"] is None
    assert result["test_files"] == []


def test_discover_tests_raises_for_missing_root(tmp_path):
    with pytest.raises(TestDiscoveryError):
        discover_tests(tmp_path / "does-not-exist")


def test_list_test_files_matches_discover_tests(tmp_path):
    (tmp_path / "test_a.py").write_text("def test_one():\n    pass\n")
    (tmp_path / "b_test.py").write_text("def test_two():\n    pass\n")
    (tmp_path / "helpers.py").write_text("x = 1\n")  # does not match test_*.py or *_test.py

    files = list_test_files(tmp_path)

    assert set(files) == {"test_a.py", "b_test.py"}


def test_list_test_cases_finds_function_based_tests(tmp_path):
    (tmp_path / "test_auth.py").write_text(
        "def test_login_success():\n    pass\n\n\ndef test_login_with_expired_token():\n    pass\n"
    )

    cases = list_test_cases(tmp_path, "test_auth.py")

    assert cases == [
        {"name": "test_login_success", "line": 1, "class": None},
        {"name": "test_login_with_expired_token", "line": 5, "class": None},
    ]


def test_list_test_cases_finds_class_based_tests(tmp_path):
    (tmp_path / "test_auth.py").write_text(
        "class TestAuthentication:\n    def test_login(self):\n        pass\n\n    def test_logout(self):\n        pass\n"
    )

    cases = list_test_cases(tmp_path, "test_auth.py")

    assert cases == [
        {"name": "test_login", "line": 2, "class": "TestAuthentication"},
        {"name": "test_logout", "line": 5, "class": "TestAuthentication"},
    ]


def test_list_test_cases_jest_function_and_describe(tmp_path):
    (tmp_path / "auth.test.js").write_text(
        "\n".join(
            [
                "test('logs in with valid credentials', () => {});",
                "describe('token handling', () => {",
                "  it('rejects an expired token', () => {});",
                "});",
            ]
        )
    )

    cases = list_test_cases(tmp_path, "auth.test.js")

    assert cases == [
        {"name": "logs in with valid credentials", "line": 1, "class": None},
        {"name": "rejects an expired token", "line": 3, "class": "token handling"},
    ]


def test_list_test_cases_raises_for_missing_file(tmp_path):
    with pytest.raises(TestDiscoveryError):
        list_test_cases(tmp_path, "does_not_exist.py")


def test_list_test_cases_rejects_path_traversal(tmp_path):
    with pytest.raises(TestDiscoveryError):
        list_test_cases(tmp_path, "../../.env")


def test_get_test_case_returns_source_and_line(tmp_path):
    (tmp_path / "test_auth.py").write_text(
        "def test_login_with_expired_token():\n    x = 1\n    assert x == 1\n"
    )

    case = get_test_case(tmp_path, "test_auth.py", "test_login_with_expired_token")

    assert case["name"] == "test_login_with_expired_token"
    assert case["line"] == 1
    assert case["class"] is None
    assert "def test_login_with_expired_token" in case["source"]
    assert "assert x == 1" in case["source"]


def test_get_test_case_raises_for_missing_test_name(tmp_path):
    (tmp_path / "test_auth.py").write_text("def test_login():\n    pass\n")

    with pytest.raises(TestDiscoveryError):
        get_test_case(tmp_path, "test_auth.py", "test_does_not_exist")
