import pytest

from mcp_project.test_authoring import TestFileWriteError, write_test_file


def test_write_creates_new_python_test_file(tmp_path):
    result = write_test_file(tmp_path, "test_new.py", "def test_ok():\n    assert True\n")

    assert result == {"path": "test_new.py", "created": True, "size_bytes": len(b"def test_ok():\n    assert True\n")}
    assert (tmp_path / "test_new.py").read_text() == "def test_ok():\n    assert True\n"


def test_write_creates_nested_directories(tmp_path):
    result = write_test_file(tmp_path, "tests/unit/test_new.py", "def test_ok():\n    pass\n")

    assert result["created"] is True
    assert (tmp_path / "tests" / "unit" / "test_new.py").exists()


def test_write_updates_existing_test_file(tmp_path):
    existing = tmp_path / "test_existing.py"
    existing.write_text("def test_old():\n    pass\n")

    result = write_test_file(tmp_path, "test_existing.py", "def test_new():\n    pass\n")

    assert result["created"] is False
    assert existing.read_text() == "def test_new():\n    pass\n"


@pytest.mark.parametrize(
    "name",
    ["test_foo.py", "foo_test.py", "foo.test.js", "foo.spec.js", "foo.test.ts", "foo.spec.tsx"],
)
def test_write_accepts_recognized_test_file_names(tmp_path, name):
    result = write_test_file(tmp_path, name, "content")
    assert result["created"] is True


@pytest.mark.parametrize("name", ["main.py", "app.js", "utils.py", "readme.md", "test.py", "testing.py"])
def test_write_rejects_names_that_dont_look_like_tests(tmp_path, name):
    with pytest.raises(TestFileWriteError, match="doesn't look like a test file name"):
        write_test_file(tmp_path, name, "content")
    assert not (tmp_path / name).exists()


def test_write_rejects_path_traversal(tmp_path):
    with pytest.raises(TestFileWriteError):
        write_test_file(tmp_path, "../test_escape.py", "content")


def test_write_rejects_absolute_path(tmp_path):
    with pytest.raises(TestFileWriteError):
        write_test_file(tmp_path, "C:/Windows/test_evil.py", "content")


def test_write_rejects_secret_looking_names(tmp_path):
    with pytest.raises(TestFileWriteError, match="secret-looking"):
        write_test_file(tmp_path, ".env_test.py", "content")


def test_write_rejects_writing_over_a_directory(tmp_path):
    (tmp_path / "test_dir.py").mkdir()
    with pytest.raises(TestFileWriteError, match="directory"):
        write_test_file(tmp_path, "test_dir.py", "content")


def test_write_rejects_content_over_size_cap(tmp_path, monkeypatch):
    import mcp_project.test_authoring as test_authoring_module

    monkeypatch.setattr(test_authoring_module, "MAX_WRITE_BYTES", 10)
    with pytest.raises(TestFileWriteError, match="too large"):
        write_test_file(tmp_path, "test_big.py", "x" * 100)
