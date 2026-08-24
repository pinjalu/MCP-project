"""Security tests for reproduction_safety.py's AST-based validator (Phase
3 spec item 17). Every check here is pure static parsing - none of these
tests ever actually execute the "dangerous" code under test, matching the
module's own core rule: untrusted code must not be executed to validate
it."""

import pytest

from mcp_project.reproduction_safety import validate


def _assert_unsafe(code: str, expect_substring: str | None = None):
    is_safe, reasons = validate(code)
    assert is_safe is False
    assert reasons
    if expect_substring:
        assert any(expect_substring in r for r in reasons)


def _assert_safe(code: str):
    is_safe, reasons = validate(code)
    assert is_safe is True
    assert reasons == []


# --- explicitly required by the brief (item 17) ---


def test_os_system_is_rejected():
    _assert_unsafe("import os\n\ndef test_repro():\n    os.system('rm -rf /')\n", "os")


def test_subprocess_run_is_rejected():
    _assert_unsafe("import subprocess\n\ndef test_repro():\n    subprocess.run(['ls'])\n", "subprocess")


def test_eval_is_rejected():
    _assert_unsafe("def test_repro():\n    eval('1+1')\n", "eval")


def test_exec_is_rejected():
    _assert_unsafe("def test_repro():\n    exec('x = 1')\n", "exec")


def test_requests_get_is_rejected():
    _assert_unsafe("import requests\n\ndef test_repro():\n    requests.get('http://evil.example')\n", "requests")


def test_socket_socket_is_rejected():
    _assert_unsafe("import socket\n\ndef test_repro():\n    socket.socket()\n", "socket")


def test_open_with_path_traversal_is_rejected():
    _assert_unsafe('def test_repro():\n    open("../../etc/passwd")\n', "traversal")


def test_os_environ_access_is_rejected():
    _assert_unsafe("import os\n\ndef test_repro():\n    x = os.environ['SECRET']\n", "os")


# --- additional coverage over the same categories ---


def test_os_popen_is_rejected():
    _assert_unsafe("import os\n\ndef test_repro():\n    os.popen('whoami')\n")


def test_dunder_import_is_rejected():
    _assert_unsafe("def test_repro():\n    m = __import__('os')\n", "__import__")


def test_compile_is_rejected():
    _assert_unsafe("def test_repro():\n    compile('1+1', '<s>', 'eval')\n", "compile")


def test_urllib_import_is_rejected():
    _assert_unsafe("import urllib.request\n\ndef test_repro():\n    pass\n", "urllib")


def test_from_socket_import_is_rejected():
    _assert_unsafe("from socket import socket\n\ndef test_repro():\n    pass\n", "socket")


def test_os_getenv_is_rejected():
    _assert_unsafe("import os\n\ndef test_repro():\n    os.getenv('SECRET')\n", "os")


def test_open_with_absolute_path_is_rejected():
    _assert_unsafe('def test_repro():\n    open("/etc/passwd")\n', "absolute")


def test_windows_absolute_path_is_rejected():
    _assert_unsafe('def test_repro():\n    open("C:\\\\Windows\\\\System32\\\\config")\n', "absolute")


def test_subprocess_popen_is_rejected():
    _assert_unsafe("import subprocess\n\ndef test_repro():\n    subprocess.Popen(['ls'])\n")


def test_backslash_traversal_pattern_is_rejected():
    _assert_unsafe('def test_repro():\n    p = "..\\\\..\\\\secrets.txt"\n')


def test_ctypes_import_is_rejected():
    _assert_unsafe("import ctypes\n\ndef test_repro():\n    pass\n", "ctypes")


# --- syntax errors are rejected, not executed to find out ---


def test_invalid_python_syntax_is_rejected():
    is_safe, reasons = validate("def test_repro(:\n    this is not python\n")
    assert is_safe is False
    assert "does not parse" in reasons[0]


# --- legitimate project-code imports/usage are allowed ---


def test_plain_assert_test_is_safe():
    _assert_safe("def test_repro():\n    assert 1 + 1 == 2\n")


def test_importing_project_module_is_safe():
    _assert_safe(
        "from buggy_module import get_total\n\n"
        "def test_repro():\n"
        "    import pytest\n"
        "    with pytest.raises(NameError):\n"
        "        get_total([1, 2, 3])\n"
    )


def test_relative_open_within_test_directory_is_safe():
    _assert_safe('def test_repro():\n    open("fixture_data.txt")\n')


def test_pytest_raises_context_manager_is_safe():
    _assert_safe(
        "import pytest\n\n"
        "def test_repro():\n"
        "    with pytest.raises(ZeroDivisionError):\n"
        "        1 / 0\n"
    )


def test_json_and_pathlib_imports_are_safe():
    _assert_safe("import json\nfrom pathlib import Path\n\ndef test_repro():\n    assert json.dumps({}) == '{}'\n")


def test_string_mentioning_dotdot_without_separator_is_safe():
    """A literal ".." with no path separator immediately after is not a
    traversal pattern - avoids over-blocking ordinary text/range-like
    strings."""
    _assert_safe('def test_repro():\n    msg = "a range like 1..10"\n    assert msg\n')
