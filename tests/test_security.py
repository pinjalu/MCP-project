import pytest

from mcp_project.security import PathSecurityError, is_secret_file, resolve_within_project


def test_resolve_within_project_allows_valid_relative_path(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hi')")

    resolved = resolve_within_project(tmp_path, "src/app.py")

    assert resolved == (tmp_path / "src" / "app.py").resolve()


def test_resolve_within_project_rejects_absolute_path(tmp_path):
    with pytest.raises(PathSecurityError):
        resolve_within_project(tmp_path, str(tmp_path / "app.py"))


def test_resolve_within_project_rejects_parent_traversal(tmp_path):
    outside = tmp_path.parent / "outside_secret.txt"
    outside.write_text("secret")
    try:
        with pytest.raises(PathSecurityError):
            resolve_within_project(tmp_path, "../outside_secret.txt")
    finally:
        outside.unlink()


def test_resolve_within_project_rejects_traversal_to_sibling_project(tmp_path):
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    project_a.mkdir()
    project_b.mkdir()
    (project_b / "secret.txt").write_text("shh")

    with pytest.raises(PathSecurityError):
        resolve_within_project(project_a, "../project-b/secret.txt")


def test_is_secret_file_detects_env_and_key_files():
    assert is_secret_file(".env")
    assert is_secret_file(".env.production")
    assert is_secret_file("credentials.json")
    assert is_secret_file("id_rsa.pem")
    assert not is_secret_file("README.md")
    assert not is_secret_file("main.py")
