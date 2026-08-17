import pytest

from mcp_project.code_search import CodeSearchError, search_code


def test_search_code_finds_existing_text(tmp_path):
    (tmp_path / "a.py").write_text("class ProjectRegistry:\n    pass\n")

    matches = search_code(tmp_path, "ProjectRegistry")

    assert len(matches) == 1
    assert matches[0]["file"] == "a.py"
    assert matches[0]["line"] == 1
    assert "ProjectRegistry" in matches[0]["text"]


def test_search_code_missing_text_returns_empty(tmp_path):
    (tmp_path / "a.py").write_text("print('hello')\n")

    assert search_code(tmp_path, "NothingHere") == []


def test_search_code_finds_matches_across_multiple_files(tmp_path):
    (tmp_path / "a.py").write_text("registry = ProjectRegistry()\n")
    (tmp_path / "b.py").write_text("class ProjectRegistry:\n    pass\n")

    matches = search_code(tmp_path, "ProjectRegistry")

    files = {m["file"] for m in matches}
    assert files == {"a.py", "b.py"}


def test_search_code_respects_max_results(tmp_path):
    lines = "\n".join(f"match {i}" for i in range(20))
    (tmp_path / "big.py").write_text(lines)

    matches = search_code(tmp_path, "match", max_results=5)

    assert len(matches) == 5


def test_search_code_ignores_binary_files(tmp_path):
    (tmp_path / "data.bin").write_bytes(b"ProjectRegistry\x00\x01\x02")

    assert search_code(tmp_path, "ProjectRegistry") == []


def test_search_code_ignores_excluded_directories(tmp_path):
    node_modules = tmp_path / "node_modules" / "some-lib"
    node_modules.mkdir(parents=True)
    (node_modules / "index.js").write_text("ProjectRegistry")
    (tmp_path / "app.py").write_text("no match here")

    assert search_code(tmp_path, "ProjectRegistry") == []


def test_search_code_skips_secret_files(tmp_path):
    (tmp_path / ".env").write_text("API_KEY=ProjectRegistrySecret\n")

    assert search_code(tmp_path, "ProjectRegistrySecret") == []


def test_search_code_raises_for_empty_query(tmp_path):
    with pytest.raises(CodeSearchError):
        search_code(tmp_path, "")


def test_search_code_raises_for_missing_root(tmp_path):
    with pytest.raises(CodeSearchError):
        search_code(tmp_path / "does-not-exist", "query")
