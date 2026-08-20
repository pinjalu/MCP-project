from mcp_project.bug_patterns import (
    PATTERN_DYNAMIC_EXEC,
    PATTERN_HARDCODED_SECRET,
    PATTERN_INNERHTML_SINK,
    PATTERN_PICKLE_LOAD,
    PATTERN_SHELL_EXEC,
    PATTERN_SQL_STRING_BUILDING,
    PATTERN_SWALLOWED_EXCEPTION,
    scan_file,
)


def _ids(findings):
    return {f["pattern_id"] for f in findings}


# --- hardcoded_secret ---


def test_hardcoded_secret_flags_a_literal_password():
    findings = scan_file("main.py", 'ADMIN_PASSWORD = "hunter2-real-value"\n')

    assert PATTERN_HARDCODED_SECRET in _ids(findings)
    assert findings[0]["line"] == 1


def test_hardcoded_secret_ignores_env_lookups():
    findings = scan_file("main.py", 'password = os.environ.get("PASSWORD")\n')

    assert PATTERN_HARDCODED_SECRET not in _ids(findings)


def test_hardcoded_secret_ignores_known_placeholders():
    findings = scan_file("main.py", 'api_key = "changeme"\n')

    assert PATTERN_HARDCODED_SECRET not in _ids(findings)


def test_hardcoded_secret_flags_compound_identifier_via_underscore():
    findings = scan_file("main.py", 'ADMIN_PASSWORD = "hunter2-real-value"\n')

    assert PATTERN_HARDCODED_SECRET in _ids(findings)


def test_hardcoded_secret_flags_compound_identifier_via_camel_case():
    findings = scan_file("main.js", 'const apiKey = "sk-live-abcdef123456";\n')

    assert PATTERN_HARDCODED_SECRET in _ids(findings)


def test_hardcoded_secret_ignores_unrelated_identifier_containing_substring():
    findings = scan_file("main.py", 'tokenizer_model = "bert-base-uncased"\n')

    assert PATTERN_HARDCODED_SECRET not in _ids(findings)


def test_hardcoded_secret_ignores_equality_comparison():
    findings = scan_file("main.py", 'if password == "admin123":\n    pass\n')

    assert PATTERN_HARDCODED_SECRET not in _ids(findings)


# --- dynamic_exec ---


def test_dynamic_exec_flags_eval_call():
    findings = scan_file("main.py", "result = eval(user_input)\n")

    assert PATTERN_DYNAMIC_EXEC in _ids(findings)


def test_dynamic_exec_ignores_method_named_evaluate():
    findings = scan_file("main.py", "result = model.evaluate(data)\n")

    assert PATTERN_DYNAMIC_EXEC not in _ids(findings)


# --- shell_exec ---


def test_shell_exec_flags_shell_true():
    findings = scan_file("main.py", "subprocess.run(cmd, shell=True)\n")

    assert PATTERN_SHELL_EXEC in _ids(findings)


def test_shell_exec_ignores_shell_false():
    findings = scan_file("main.py", "subprocess.run(['ls'], shell=False)\n")

    assert PATTERN_SHELL_EXEC not in _ids(findings)


# --- pickle_load ---


def test_pickle_load_flags_pickle_loads():
    findings = scan_file("main.py", "obj = pickle.loads(raw_bytes)\n")

    assert PATTERN_PICKLE_LOAD in _ids(findings)


def test_pickle_load_ignores_json_loads():
    findings = scan_file("main.py", "obj = json.loads(raw_text)\n")

    assert PATTERN_PICKLE_LOAD not in _ids(findings)


# --- innerhtml_sink ---


def test_innerhtml_sink_flags_assignment():
    findings = scan_file("widget.js", "el.innerHTML = userSuppliedHtml;\n")

    assert PATTERN_INNERHTML_SINK in _ids(findings)


def test_innerhtml_sink_ignores_textcontent():
    findings = scan_file("widget.js", "el.textContent = userSuppliedText;\n")

    assert PATTERN_INNERHTML_SINK not in _ids(findings)


# --- sql_string_building ---


def test_sql_string_building_flags_fstring_query():
    findings = scan_file("db.py", 'query = f"SELECT * FROM users WHERE id = {user_id}"\n')

    assert PATTERN_SQL_STRING_BUILDING in _ids(findings)


def test_sql_string_building_ignores_parameterized_query():
    findings = scan_file("db.py", 'cur.execute("SELECT * FROM users WHERE id = %s", (user_id,))\n')

    assert PATTERN_SQL_STRING_BUILDING not in _ids(findings)


# --- swallowed_exception ---


def test_swallowed_exception_flags_bare_except():
    findings = scan_file("main.py", "try:\n    risky()\nexcept:\n    pass\n")

    assert PATTERN_SWALLOWED_EXCEPTION in _ids(findings)


def test_swallowed_exception_flags_broad_except_with_pass():
    findings = scan_file("main.py", "try:\n    risky()\nexcept Exception:\n    pass\n")

    assert PATTERN_SWALLOWED_EXCEPTION in _ids(findings)


def test_swallowed_exception_ignores_except_that_logs():
    findings = scan_file("main.py", "try:\n    risky()\nexcept Exception as e:\n    log.error(e)\n")

    assert PATTERN_SWALLOWED_EXCEPTION not in _ids(findings)


# --- general shape ---


def test_scan_file_returns_no_findings_for_clean_code():
    findings = scan_file("clean.py", "def add(a, b):\n    return a + b\n")

    assert findings == []


def test_scan_file_reports_correct_line_numbers_for_multiple_hits():
    content = "x = 1\n" 'password = "supersecretvalue"\n' "y = 2\n" "obj = pickle.loads(data)\n"

    findings = scan_file("multi.py", content)

    lines_by_pattern = {f["pattern_id"]: f["line"] for f in findings}
    assert lines_by_pattern[PATTERN_HARDCODED_SECRET] == 2
    assert lines_by_pattern[PATTERN_PICKLE_LOAD] == 4
