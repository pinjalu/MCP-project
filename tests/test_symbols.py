import pytest

from mcp_project.symbols import SymbolAnalysisError, find_references, find_symbol


def test_find_symbol_detects_class(tmp_path):
    (tmp_path / "a.py").write_text("class ProjectRegistry:\n    pass\n")

    matches = find_symbol(tmp_path, "ProjectRegistry")

    assert matches == [{"file": "a.py", "type": "class", "line": 1}]


def test_find_symbol_detects_function(tmp_path):
    (tmp_path / "a.py").write_text("def register_project(path):\n    pass\n")

    matches = find_symbol(tmp_path, "register_project")

    assert matches == [{"file": "a.py", "type": "function", "line": 1}]


def test_find_symbol_detects_method(tmp_path):
    (tmp_path / "a.py").write_text("class ProjectRegistry:\n    def register(self, path):\n        pass\n")

    matches = find_symbol(tmp_path, "register")

    assert matches == [{"file": "a.py", "type": "method", "line": 2}]


def test_find_symbol_missing_symbol_returns_empty(tmp_path):
    (tmp_path / "a.py").write_text("class Foo:\n    pass\n")

    assert find_symbol(tmp_path, "DoesNotExist") == []


def test_find_symbol_multiple_definitions_across_files(tmp_path):
    (tmp_path / "a.py").write_text("class Foo:\n    pass\n")
    (tmp_path / "b.py").write_text("class Foo:\n    pass\n")

    matches = find_symbol(tmp_path, "Foo")

    assert {m["file"] for m in matches} == {"a.py", "b.py"}
    assert all(m["type"] == "class" for m in matches)


def test_find_symbol_nested_function_is_not_a_method(tmp_path):
    (tmp_path / "a.py").write_text(
        "class Foo:\n    def bar(self):\n        def inner():\n            pass\n        return inner\n"
    )

    matches = find_symbol(tmp_path, "inner")

    assert matches == [{"file": "a.py", "type": "function", "line": 3}]


def test_find_symbol_skips_files_with_syntax_errors(tmp_path):
    (tmp_path / "broken.py").write_text("def bad(:\n")
    (tmp_path / "good.py").write_text("class Foo:\n    pass\n")

    matches = find_symbol(tmp_path, "Foo")

    assert matches == [{"file": "good.py", "type": "class", "line": 1}]


def test_find_symbol_raises_for_missing_root(tmp_path):
    with pytest.raises(SymbolAnalysisError):
        find_symbol(tmp_path / "does-not-exist", "Foo")


def test_find_references_finds_instantiation(tmp_path):
    (tmp_path / "a.py").write_text("class Foo:\n    pass\n")
    (tmp_path / "b.py").write_text("x = Foo()\n")

    references = find_references(tmp_path, "Foo")

    assert references == [{"file": "b.py", "line": 1, "text": "x = Foo()"}]


def test_find_references_excludes_the_definition_line(tmp_path):
    (tmp_path / "a.py").write_text("class Foo:\n    pass\n")

    assert find_references(tmp_path, "Foo") == []


def test_find_references_finds_base_class_usage(tmp_path):
    (tmp_path / "a.py").write_text("class Foo:\n    pass\n")
    (tmp_path / "b.py").write_text("class Bar(Foo):\n    pass\n")

    references = find_references(tmp_path, "Foo")

    assert references == [{"file": "b.py", "line": 1, "text": "class Bar(Foo):"}]


def test_find_references_no_references_returns_empty(tmp_path):
    (tmp_path / "a.py").write_text("class Foo:\n    pass\n")

    assert find_references(tmp_path, "NeverUsed") == []


def test_find_references_raises_for_missing_root(tmp_path):
    with pytest.raises(SymbolAnalysisError):
        find_references(tmp_path / "does-not-exist", "Foo")
