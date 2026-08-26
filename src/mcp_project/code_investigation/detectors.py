"""Interpret marker files (already collected by ProjectScanner) into meaning.

Detectors never touch the filesystem themselves - they only interpret
data the scanner already gathered. This keeps "collecting evidence"
(ProjectScanner) and "interpreting evidence" (detectors) as separate,
independently testable responsibilities.
"""

from mcp_project.core.models import ProjectProfile

MARKER_LANGUAGES = {
    "pyproject.toml": "python",
    "requirements.txt": "python",
    "setup.py": "python",
    "setup.cfg": "python",
    "package.json": "javascript",
    "pom.xml": "java",
    "build.gradle": "java",
    "go.mod": "go",
    "Cargo.toml": "rust",
    "Gemfile": "ruby",
    "composer.json": "php",
}

MARKER_TEST_FRAMEWORKS = {
    "pytest.ini": "pytest",
    "tox.ini": "tox",
}

MARKER_ML_TOOLS = {
    "mlflow.yml": "mlflow",
    "MLproject": "mlflow",
}


def build_profile(project_id: str, markers: list[str]) -> ProjectProfile:
    """Turn a list of marker file paths (from ProjectScanner.find_markers) into a profile."""
    marker_names = {marker.rsplit("/", 1)[-1] for marker in markers}

    languages = sorted({MARKER_LANGUAGES[name] for name in marker_names if name in MARKER_LANGUAGES})
    test_frameworks = sorted(
        {MARKER_TEST_FRAMEWORKS[name] for name in marker_names if name in MARKER_TEST_FRAMEWORKS}
    )
    ml_tools = sorted({MARKER_ML_TOOLS[name] for name in marker_names if name in MARKER_ML_TOOLS})

    return ProjectProfile(
        project_id=project_id,
        languages=languages,
        test_frameworks=test_frameworks,
        ml_tools=ml_tools,
        has_git=".git" in marker_names,
        uses_docker="Dockerfile" in marker_names,
        markers_found=sorted(markers),
    )
