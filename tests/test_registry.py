import threading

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


# --- concurrency: ProjectRegistry is read/written from multiple threads in
# practice (a background QA/bug-scan task thread calling registry.get()
# while another request register_project()s/remove_project()s) - these
# regression-test the threading.Lock added to guard every method. Before
# that lock, register()'s duplicate-path check iterated self._projects.
# values() with no protection against a concurrent insert/removal on
# another thread, risking "RuntimeError: dictionary changed size during
# iteration". These tests assert NO exception surfaces from any thread
# under real concurrent load, which the lock guarantees deterministically.


def test_concurrent_register_and_list_does_not_raise(tmp_path):
    registry = ProjectRegistry()
    dirs = []
    for i in range(20):
        d = tmp_path / f"proj-{i}"
        d.mkdir()
        dirs.append(d)

    errors = []

    def _register(d):
        try:
            registry.register(str(d))
        except Exception as e:  # noqa: BLE001 - want to catch ANY unexpected error, not one specific type
            errors.append(e)

    def _list_repeatedly():
        for _ in range(200):
            try:
                registry.list()
            except Exception as e:  # noqa: BLE001
                errors.append(e)

    threads = [threading.Thread(target=_register, args=(d,)) for d in dirs]
    threads += [threading.Thread(target=_list_repeatedly) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(registry.list()) == 20


def test_concurrent_register_remove_get_does_not_raise(tmp_path):
    registry = ProjectRegistry()
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    shared_project = registry.register(str(shared_dir))

    other_dirs = []
    for i in range(20):
        d = tmp_path / f"other-{i}"
        d.mkdir()
        other_dirs.append(d)

    errors = []

    def _churn(d):
        try:
            project = registry.register(str(d))
            registry.get(project.project_id)
            registry.remove(project.project_id)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    def _read_shared():
        for _ in range(200):
            try:
                registry.get(shared_project.project_id)
            except Exception as e:  # noqa: BLE001
                errors.append(e)

    threads = [threading.Thread(target=_churn, args=(d,)) for d in other_dirs]
    threads += [threading.Thread(target=_read_shared) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert registry.get(shared_project.project_id) == shared_project
