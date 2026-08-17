import pytest

from mcp_project.scanner import (
    MAX_STRUCTURE_ENTRIES_PER_DIR,
    ProjectScanner,
    ProjectScannerError,
)


def test_find_markers_detects_known_files(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "package.json").write_text("{}")
    (tmp_path / "README.md").write_text("hello")

    markers = ProjectScanner().find_markers(tmp_path)

    assert "pyproject.toml" in markers
    assert "package.json" in markers
    assert "README.md" not in markers


def test_find_markers_returns_empty_list_for_plain_folder(tmp_path):
    (tmp_path / "notes.txt").write_text("just some notes")

    markers = ProjectScanner().find_markers(tmp_path)

    assert markers == []


def test_find_markers_detects_git_but_does_not_walk_into_it(tmp_path):
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("[core]\n")
    (git_dir / "package.json").write_text("{}")  # decoy, deep inside .git internals

    markers = ProjectScanner().find_markers(tmp_path)

    assert ".git" in markers
    assert "package.json" not in markers


def test_find_markers_ignores_junk_directories(tmp_path):
    node_modules = tmp_path / "node_modules" / "some-lib"
    node_modules.mkdir(parents=True)
    (node_modules / "pyproject.toml").write_text("[project]\n")  # decoy inside ignored dir
    (tmp_path / "package.json").write_text("{}")  # real, top-level marker

    markers = ProjectScanner().find_markers(tmp_path)

    assert markers == ["package.json"]


def test_find_markers_finds_nested_real_markers(tmp_path):
    backend = tmp_path / "backend"
    backend.mkdir()
    (backend / "requirements.txt").write_text("pytest\n")

    markers = ProjectScanner().find_markers(tmp_path)

    assert "backend/requirements.txt" in markers


def test_find_markers_raises_for_missing_root(tmp_path):
    missing = tmp_path / "does-not-exist"

    with pytest.raises(ProjectScannerError):
        ProjectScanner().find_markers(missing)


def test_build_structure_lists_files_and_directories(tmp_path):
    (tmp_path / "README.md").write_text("hi")
    src = tmp_path / "src"
    src.mkdir()
    (src / "main.py").write_text("print('hi')")

    tree = ProjectScanner().build_structure(tmp_path, max_depth=3)

    assert tree["name"] == tmp_path.name
    assert tree["type"] == "directory"
    names_and_types = {(c["name"], c["type"]) for c in tree["children"]}
    assert ("README.md", "file") in names_and_types
    assert ("src", "directory") in names_and_types

    src_node = next(c for c in tree["children"] if c["name"] == "src")
    assert src_node["children"] == [{"name": "main.py", "type": "file"}]


def test_build_structure_truncates_at_max_depth(tmp_path):
    nested = tmp_path / "a" / "b" / "c"
    nested.mkdir(parents=True)
    (nested / "deep.txt").write_text("hi")

    tree = ProjectScanner().build_structure(tmp_path, max_depth=1)

    a_node = next(c for c in tree["children"] if c["name"] == "a")
    assert a_node.get("truncated") is True
    assert a_node["children"] == []


def test_build_structure_ignores_junk_directories(tmp_path):
    node_modules = tmp_path / "node_modules"
    node_modules.mkdir()
    (node_modules / "some-lib.js").write_text("...")
    (tmp_path / "app.py").write_text("...")

    tree = ProjectScanner().build_structure(tmp_path, max_depth=3)

    names = {c["name"] for c in tree["children"]}
    assert "node_modules" not in names
    assert "app.py" in names


def test_build_structure_caps_entries_per_directory(tmp_path):
    for i in range(MAX_STRUCTURE_ENTRIES_PER_DIR + 10):
        (tmp_path / f"file_{i:03d}.txt").write_text("x")

    tree = ProjectScanner().build_structure(tmp_path, max_depth=3)

    assert len(tree["children"]) == MAX_STRUCTURE_ENTRIES_PER_DIR
    assert tree.get("more_entries_not_shown") is True


def test_build_structure_raises_for_missing_root(tmp_path):
    missing = tmp_path / "does-not-exist"

    with pytest.raises(ProjectScannerError):
        ProjectScanner().build_structure(missing)
