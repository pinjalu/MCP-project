import pytest

from mcp_project import registry as registry_module
from mcp_project.git_clone import GitCloneError
from mcp_project.registry import ProjectRegistry, ProjectRegistryError


def test_register_creates_project(tmp_path):
    registry = ProjectRegistry()
    project = registry.register(str(tmp_path))

    assert project.path == str(tmp_path.resolve())
    assert project.name == tmp_path.name
    assert project.project_id
    assert project.registered_at is not None


def test_register_nonexistent_path_raises():
    registry = ProjectRegistry()
    with pytest.raises(ProjectRegistryError):
        registry.register("/this/path/does/not/exist/hopefully")


def test_register_file_path_raises(tmp_path):
    file_path = tmp_path / "file.txt"
    file_path.write_text("hello")

    registry = ProjectRegistry()
    with pytest.raises(ProjectRegistryError):
        registry.register(str(file_path))


def test_register_duplicate_path_raises(tmp_path):
    registry = ProjectRegistry()
    registry.register(str(tmp_path))

    with pytest.raises(ProjectRegistryError):
        registry.register(str(tmp_path))


def test_register_generates_unique_ids_for_same_dir_name(tmp_path):
    dir_a = tmp_path / "shared-name"
    dir_a.mkdir()
    other_root = tmp_path / "other"
    other_root.mkdir()
    dir_b = other_root / "shared-name"
    dir_b.mkdir()

    registry = ProjectRegistry()
    project_a = registry.register(str(dir_a))
    project_b = registry.register(str(dir_b))

    assert project_a.project_id != project_b.project_id


def test_list_returns_all_registered_projects(tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    registry = ProjectRegistry()
    registry.register(str(dir_a))
    registry.register(str(dir_b))

    ids = {p.project_id for p in registry.list()}
    assert ids == {"a", "b"}


def test_get_returns_registered_project(tmp_path):
    registry = ProjectRegistry()
    registered = registry.register(str(tmp_path))

    fetched = registry.get(registered.project_id)
    assert fetched == registered


def test_get_unknown_id_raises():
    registry = ProjectRegistry()
    with pytest.raises(ProjectRegistryError):
        registry.get("does-not-exist")


def test_remove_deletes_project(tmp_path):
    registry = ProjectRegistry()
    registered = registry.register(str(tmp_path))

    removed = registry.remove(registered.project_id)
    assert removed == registered
    with pytest.raises(ProjectRegistryError):
        registry.get(registered.project_id)


def test_remove_unknown_id_raises():
    registry = ProjectRegistry()
    with pytest.raises(ProjectRegistryError):
        registry.remove("does-not-exist")


def test_register_git_url_clones_and_uses_repo_name(tmp_path, monkeypatch):
    clone_dir = tmp_path / "octocat-hello-world"
    clone_dir.mkdir()
    monkeypatch.setattr(registry_module, "ensure_local_clone", lambda url, **kwargs: clone_dir)

    registry = ProjectRegistry()
    project = registry.register("https://github.com/octocat/Hello-World")

    assert project.path == str(clone_dir)
    assert project.name == "Hello-World"
    assert project.project_id == "hello-world"


def test_register_git_url_propagates_clone_failure(monkeypatch):
    def _raise(url, **kwargs):
        raise GitCloneError("git clone failed: fatal: repository not found")

    monkeypatch.setattr(registry_module, "ensure_local_clone", _raise)

    registry = ProjectRegistry()
    with pytest.raises(ProjectRegistryError, match="repository not found"):
        registry.register("https://github.com/octocat/does-not-exist")


def test_register_git_url_reuses_clone_on_second_call(tmp_path, monkeypatch):
    clone_dir = tmp_path / "octocat-hello-world"
    clone_dir.mkdir()
    monkeypatch.setattr(registry_module, "ensure_local_clone", lambda url, **kwargs: clone_dir)

    registry = ProjectRegistry()
    registry.register("https://github.com/octocat/Hello-World")

    with pytest.raises(ProjectRegistryError, match="already registered"):
        registry.register("https://github.com/octocat/Hello-World")
