import pytest

from mcp_project.file_reader import MAX_READ_BYTES, FileAccessError, read_project_file


def test_read_project_file_reads_valid_file(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hello')\n", newline="")

    result = read_project_file(tmp_path, "src/app.py")

    assert result["path"] == "src/app.py"
    assert result["content"] == "print('hello')\n"
    assert result["truncated"] is False


def test_read_project_file_missing_file_raises(tmp_path):
    with pytest.raises(FileAccessError):
        read_project_file(tmp_path, "does_not_exist.py")


def test_read_project_file_directory_raises(tmp_path):
    (tmp_path / "src").mkdir()

    with pytest.raises(FileAccessError):
        read_project_file(tmp_path, "src")


def test_read_project_file_path_traversal_raises(tmp_path):
    with pytest.raises(FileAccessError):
        read_project_file(tmp_path, "../../.env")


def test_read_project_file_outside_project_raises(tmp_path):
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    project_a.mkdir()
    project_b.mkdir()
    (project_b / "secret.txt").write_text("shh")

    with pytest.raises(FileAccessError):
        read_project_file(project_a, "../project-b/secret.txt")


def test_read_project_file_rejects_secret_file(tmp_path):
    (tmp_path / ".env").write_text("API_KEY=xyz")

    with pytest.raises(FileAccessError):
        read_project_file(tmp_path, ".env")


def test_read_project_file_truncates_large_file(tmp_path):
    (tmp_path / "big.txt").write_text("a" * (MAX_READ_BYTES + 500))

    result = read_project_file(tmp_path, "big.txt")

    assert result["truncated"] is True
    assert len(result["content"]) == MAX_READ_BYTES


def test_read_project_file_handles_binary_file(tmp_path):
    (tmp_path / "data.bin").write_bytes(b"\x00\x01\x02\x03")

    with pytest.raises(FileAccessError):
        read_project_file(tmp_path, "data.bin")
