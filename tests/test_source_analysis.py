from mcp_project.source_analysis import detect_web_framework, detect_web_routes, list_testable_definitions


# --- list_testable_definitions ---


def test_list_testable_definitions_excludes_test_files(tmp_path):
    (tmp_path / "discount.py").write_text("def calculate_discount(price):\n    return price\n")
    (tmp_path / "test_discount.py").write_text("def test_calculate_discount():\n    assert True\n")

    definitions = list_testable_definitions(tmp_path)

    assert [d["name"] for d in definitions] == ["calculate_discount"]


def test_list_testable_definitions_excludes_dunder_methods(tmp_path):
    (tmp_path / "a.py").write_text(
        "class Money:\n    def __init__(self, amount):\n        self.amount = amount\n\n    def add(self, other):\n        pass\n"
    )

    names = {d["name"] for d in list_testable_definitions(tmp_path)}

    assert names == {"Money", "add"}


def test_list_testable_definitions_includes_private_helpers(tmp_path):
    (tmp_path / "a.py").write_text("def _round_to_cents(amount):\n    pass\n")

    names = {d["name"] for d in list_testable_definitions(tmp_path)}

    assert names == {"_round_to_cents"}


# --- detect_web_routes ---


def test_detect_web_routes_finds_fastapi_style_decorator(tmp_path):
    (tmp_path / "api.py").write_text("@app.get('/users')\ndef list_users():\n    pass\n")

    routes = detect_web_routes(tmp_path)

    assert routes == [{"file": "api.py", "name": "list_users", "line": 2, "method": "GET", "kind": "route_function"}]


def test_detect_web_routes_finds_flask_route_decorator(tmp_path):
    (tmp_path / "api.py").write_text("@bp.route('/users', methods=['POST'])\ndef create_user():\n    pass\n")

    routes = detect_web_routes(tmp_path)

    assert routes[0]["method"] == "ROUTE"
    assert routes[0]["name"] == "create_user"


def test_detect_web_routes_finds_django_rest_framework_view_class(tmp_path):
    (tmp_path / "views.py").write_text("class UserView(APIView):\n    def get(self, request):\n        pass\n")

    routes = detect_web_routes(tmp_path)

    kinds = {r["kind"] for r in routes}
    assert "view_class" in kinds
    view = next(r for r in routes if r["kind"] == "view_class")
    assert view["name"] == "UserView"


def test_detect_web_routes_ignores_undecorated_functions(tmp_path):
    (tmp_path / "a.py").write_text("def plain_function():\n    pass\n")

    assert detect_web_routes(tmp_path) == []


def test_detect_web_routes_ignores_test_files(tmp_path):
    (tmp_path / "test_api.py").write_text("@app.get('/users')\ndef test_list_users():\n    pass\n")

    assert detect_web_routes(tmp_path) == []


# --- detect_web_framework ---


def test_detect_web_framework_finds_fastapi_dependency(tmp_path):
    (tmp_path / "requirements.txt").write_text("fastapi\nuvicorn\n")

    result = detect_web_framework(tmp_path)

    assert result["frameworks"] == ["fastapi"]
    assert any("fastapi" in e for e in result["evidence"])


def test_detect_web_framework_no_dependency_file_returns_empty(tmp_path):
    result = detect_web_framework(tmp_path)

    assert result == {"frameworks": [], "evidence": []}


def test_detect_web_framework_detects_multiple_frameworks(tmp_path):
    (tmp_path / "requirements.txt").write_text("flask\ndjango\n")

    result = detect_web_framework(tmp_path)

    assert result["frameworks"] == ["django", "flask"]
