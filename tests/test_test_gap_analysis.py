from mcp_project.test_gap_analysis import analyze_gaps


def test_analyze_gaps_finds_untested_function(tmp_path):
    (tmp_path / "discount.py").write_text("def calculate_discount(price, percent):\n    return price\n")

    result = analyze_gaps(tmp_path)

    assert result["tested_count"] == 0
    assert result["untested_count"] == 1
    assert result["gaps"][0]["name"] == "calculate_discount"
    assert result["gaps"][0]["args"] == ["price", "percent"]


def test_analyze_gaps_matches_test_by_naming_convention(tmp_path):
    (tmp_path / "discount.py").write_text("def calculate_discount(price):\n    return price\n")
    (tmp_path / "test_discount.py").write_text("def test_calculate_discount_gives_correct_price():\n    assert True\n")

    result = analyze_gaps(tmp_path)

    assert result["tested_count"] == 1
    assert result["untested_count"] == 0


def test_analyze_gaps_prioritizes_auth_keyword_as_high(tmp_path):
    (tmp_path / "auth.py").write_text("def login(username, password):\n    pass\n")

    result = analyze_gaps(tmp_path)

    assert result["gaps"][0]["priority"] == "high"
    assert any("naming convention" in r for r in result["gaps"][0]["reasons"])


def test_analyze_gaps_prioritizes_route_as_high(tmp_path):
    (tmp_path / "api.py").write_text("@app.get('/status')\ndef status():\n    pass\n")

    result = analyze_gaps(tmp_path)

    assert result["gaps"][0]["priority"] == "high"
    assert result["gaps"][0]["is_route"] is True
    assert "unauthorized access" in result["gaps"][0]["suggested_categories"]


def test_analyze_gaps_no_args_no_docstring_is_low_priority(tmp_path):
    (tmp_path / "constants.py").write_text("def get_version():\n    return 1\n")

    result = analyze_gaps(tmp_path)

    assert result["gaps"][0]["priority"] == "low"


def test_analyze_gaps_with_args_and_no_special_signal_is_medium_priority(tmp_path):
    (tmp_path / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")

    result = analyze_gaps(tmp_path)

    assert result["gaps"][0]["priority"] == "medium"
    assert "invalid input" in result["gaps"][0]["suggested_categories"]
    assert "boundary value" in result["gaps"][0]["suggested_categories"]


def test_analyze_gaps_suggests_duplicate_category_for_create_functions(tmp_path):
    (tmp_path / "users.py").write_text("def create_user(name):\n    pass\n")

    result = analyze_gaps(tmp_path)

    assert "duplicate values" in result["gaps"][0]["suggested_categories"]


def test_analyze_gaps_suggests_missing_target_category_for_delete_functions(tmp_path):
    (tmp_path / "users.py").write_text("def delete_user(user_id):\n    pass\n")

    result = analyze_gaps(tmp_path)

    assert "missing/nonexistent target" in result["gaps"][0]["suggested_categories"]


def test_analyze_gaps_sorts_high_priority_gaps_first(tmp_path):
    (tmp_path / "a.py").write_text("def get_version():\n    return 1\n\n\ndef login(u, p):\n    pass\n")

    result = analyze_gaps(tmp_path)

    assert [g["priority"] for g in result["gaps"]] == ["high", "low"]


def test_analyze_gaps_no_source_no_gaps(tmp_path):
    result = analyze_gaps(tmp_path)

    assert result == {"tested_count": 0, "untested_count": 0, "gaps": []}
