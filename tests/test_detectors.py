from mcp_project.detectors import build_profile


def test_build_profile_detects_python_from_pyproject():
    profile = build_profile("proj", ["pyproject.toml"])
    assert profile.languages == ["python"]


def test_build_profile_detects_multiple_languages():
    profile = build_profile("proj", ["pyproject.toml", "package.json", "go.mod"])
    assert profile.languages == ["go", "javascript", "python"]


def test_build_profile_deduplicates_same_language_from_multiple_markers():
    profile = build_profile("proj", ["pyproject.toml", "requirements.txt", "setup.py"])
    assert profile.languages == ["python"]


def test_build_profile_detects_git():
    profile = build_profile("proj", [".git"])
    assert profile.has_git is True


def test_build_profile_detects_docker():
    profile = build_profile("proj", ["Dockerfile"])
    assert profile.uses_docker is True


def test_build_profile_detects_test_frameworks():
    profile = build_profile("proj", ["pytest.ini", "tox.ini"])
    assert profile.test_frameworks == ["pytest", "tox"]


def test_build_profile_detects_ml_tools():
    profile = build_profile("proj", ["mlflow.yml"])
    assert profile.ml_tools == ["mlflow"]


def test_build_profile_handles_no_markers():
    profile = build_profile("proj", [])
    assert profile.languages == []
    assert profile.test_frameworks == []
    assert profile.ml_tools == []
    assert profile.has_git is False
    assert profile.uses_docker is False


def test_build_profile_detects_language_from_nested_marker():
    profile = build_profile("proj", ["backend/requirements.txt"])
    assert profile.languages == ["python"]


def test_build_profile_keeps_the_original_markers_for_reference():
    profile = build_profile("proj", ["pyproject.toml", ".git"])
    assert profile.markers_found == [".git", "pyproject.toml"]
