"""Safe, read-only filesystem discovery for registered projects.

The scanner only reads file and directory *names* - it never opens file
contents and never executes anything. Interpreting marker files into
higher-level facts (language, framework, ...) happens later, in the
project profile step.
"""

from pathlib import Path

# Directories we never walk into: huge, generated, or irrelevant to
# figuring out what a project *is*.
IGNORED_DIR_NAMES = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    ".idea",
    ".vscode",
}

# Filenames that hint at project characteristics. This is *detection*,
# not *execution* - we only ever check whether a name exists.
KNOWN_MARKER_FILES = {
    "pyproject.toml",
    "requirements.txt",
    "setup.py",
    "setup.cfg",
    "package.json",
    "pom.xml",
    "build.gradle",
    "go.mod",
    "Cargo.toml",
    "Gemfile",
    "composer.json",
    "Dockerfile",
    ".git",
    "tox.ini",
    "pytest.ini",
    "mlflow.yml",
    "MLproject",
}

MAX_SCAN_DEPTH = 6
MAX_STRUCTURE_ENTRIES_PER_DIR = 50


class ProjectScannerError(Exception):
    """Raised when a project's registered folder can't be scanned (e.g. missing)."""


class ProjectScanner:
    """Walks a single project's directory tree to find marker files.

    Every method here takes a `root` path that must already be a
    validated, registered project path (see ProjectRegistry). The
    scanner has no idea what a project_id or a registry is - it only
    ever touches the exact directory it is handed.
    """

    def find_markers(self, root: Path) -> list[str]:
        if not root.exists() or not root.is_dir():
            raise ProjectScannerError(f"Cannot scan missing directory: {root}")

        found: list[str] = []
        self._walk(root, root, depth=0, found=found)
        return sorted(found)

    def _walk(self, root: Path, current: Path, depth: int, found: list[str]) -> None:
        if depth > MAX_SCAN_DEPTH:
            return
        try:
            entries = list(current.iterdir())
        except PermissionError:
            return

        for entry in entries:
            if entry.name in KNOWN_MARKER_FILES:
                found.append(entry.relative_to(root).as_posix())
            if entry.is_dir() and entry.name not in IGNORED_DIR_NAMES:
                self._walk(root, entry, depth + 1, found)

    def build_structure(self, root: Path, max_depth: int = 3) -> dict:
        if not root.exists() or not root.is_dir():
            raise ProjectScannerError(f"Cannot read missing directory: {root}")

        return self._build_node(root, name=root.name, depth=0, max_depth=max_depth)

    def _build_node(self, current: Path, name: str, depth: int, max_depth: int) -> dict:
        node = {"name": name, "type": "directory", "children": []}

        if depth >= max_depth:
            node["truncated"] = True
            return node

        try:
            entries = sorted(current.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except PermissionError:
            node["truncated"] = True
            return node

        for shown, entry in enumerate(entries):
            if shown >= MAX_STRUCTURE_ENTRIES_PER_DIR:
                node["more_entries_not_shown"] = True
                break

            if entry.is_dir():
                if entry.name in IGNORED_DIR_NAMES:
                    continue
                node["children"].append(
                    self._build_node(entry, name=entry.name, depth=depth + 1, max_depth=max_depth)
                )
            else:
                node["children"].append({"name": entry.name, "type": "file"})

        return node
