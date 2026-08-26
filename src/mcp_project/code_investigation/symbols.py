"""Python-only, AST-based static analysis: symbol definitions and references.

This is intentionally simple static analysis, not a language server:
- Only understands Python, via the standard library `ast` module.
- Never imports or executes the target code - only parses its text into a
  syntax tree and walks it.
- Finds definitions (class/function/method) and references (uses of a name)
  separately, matching how real Python scoping works.

Known limitations (see find_references docstring for the important ones):
this cannot resolve imports/aliases, attribute chains (self.x.y()), or
cross-file type information. A real language server would be needed for
that - out of scope here by design.
"""

import ast
import os
from pathlib import Path

from mcp_project.code_investigation.scanner import IGNORED_DIR_NAMES
from mcp_project.code_investigation.security import PathSecurityError, resolve_within_project


class SymbolAnalysisError(Exception):
    """Raised when a project can't be analyzed for symbols."""


def find_symbol(root: Path, symbol: str) -> list[dict]:
    """Find class/function/method DEFINITIONS matching `symbol`."""
    if not symbol:
        raise SymbolAnalysisError("symbol must not be empty")
    if not root.exists() or not root.is_dir():
        raise SymbolAnalysisError(f"Cannot analyze missing directory: {root}")

    resolved_root = root.resolve()
    matches: list[dict] = []

    for file_path in _iter_python_files(resolved_root):
        parsed = _parse_file(file_path)
        if parsed is None:
            continue
        tree, _source_lines = parsed
        file_rel = file_path.relative_to(resolved_root).as_posix()
        matches.extend(_find_definitions(tree, symbol, file_rel))

    return sorted(matches, key=lambda m: (m["file"], m["line"]))


def list_definitions(root: Path) -> list[dict]:
    """Every class/function/method DEFINITION in the project, undiscriminated
    by name - the name-agnostic sibling of find_symbol(), built on the exact
    same walk. Each entry also carries decorators/bases/args/docstring, which
    find_symbol() doesn't need but callers doing source analysis (as opposed
    to a lookup) do."""
    if not root.exists() or not root.is_dir():
        raise SymbolAnalysisError(f"Cannot analyze missing directory: {root}")

    resolved_root = root.resolve()
    definitions: list[dict] = []

    for file_path in _iter_python_files(resolved_root):
        parsed = _parse_file(file_path)
        if parsed is None:
            continue
        tree, _source_lines = parsed
        file_rel = file_path.relative_to(resolved_root).as_posix()
        definitions.extend(_find_all_definitions(tree, file_rel))

    return sorted(definitions, key=lambda d: (d["file"], d["line"]))


def find_references(root: Path, symbol: str) -> list[dict]:
    """Find places `symbol` is USED (referenced), not where it's defined.

    Only ast.Name nodes are considered - this catches instantiation
    (`ProjectRegistry()`), plain calls (`register_project(...)`), and use as
    a base class (`class Foo(ProjectRegistry)`). It will NOT catch:
      - import statements that bind the name (`from x import ProjectRegistry`)
      - attribute access through another object (`self.registry.get(...)`
        does not "reference" ProjectRegistry by name)
    A real reference-finder would need import resolution and type inference,
    which is out of scope for this static, single-pass analysis.
    """
    if not symbol:
        raise SymbolAnalysisError("symbol must not be empty")
    if not root.exists() or not root.is_dir():
        raise SymbolAnalysisError(f"Cannot analyze missing directory: {root}")

    resolved_root = root.resolve()
    matches: list[dict] = []

    for file_path in _iter_python_files(resolved_root):
        parsed = _parse_file(file_path)
        if parsed is None:
            continue
        tree, source_lines = parsed
        file_rel = file_path.relative_to(resolved_root).as_posix()

        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == symbol:
                line_text = source_lines[node.lineno - 1].strip() if node.lineno - 1 < len(source_lines) else ""
                matches.append({"file": file_rel, "line": node.lineno, "text": line_text})

    return sorted(matches, key=lambda m: (m["file"], m["line"]))


def enclosing_definition(root: Path, file: str, line: int) -> dict | None:
    """The innermost function/method definition whose body spans `line` in
    `file`, or None if there isn't one (e.g. `line` sits at module level, the
    path escapes `root`, or the file/line don't resolve to real Python
    source).

    Used by ai_investigator.py to widen an uncertain investigation's context
    to "the whole enclosing function, plus its real callers" (via
    find_references() on the returned name) rather than a fixed line window
    that might cut a function in half.
    """
    if not root.exists() or not root.is_dir():
        raise SymbolAnalysisError(f"Cannot analyze missing directory: {root}")

    try:
        target = resolve_within_project(root, file)
    except PathSecurityError:
        return None
    if not target.is_file():
        return None

    parsed = _parse_file(target)
    if parsed is None:
        return None
    tree, _source_lines = parsed
    return _innermost_enclosing(tree, line)


def _innermost_enclosing(tree: ast.AST, line: int) -> dict | None:
    """Same depth-first walk as _find_definitions, but keeps whichever match
    is found LAST (deepest) rather than every match - descending into a
    child after recording its parent as a candidate means a nested function
    containing `line` always overwrites its enclosing one."""
    best: dict | None = None

    def visit(node: ast.AST, enclosing_class: str | None) -> None:
        nonlocal best
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, enclosing_class=child.name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_line = getattr(child, "end_lineno", None) or child.lineno
                if child.lineno <= line <= end_line:
                    best = {
                        "name": child.name,
                        "type": "method" if enclosing_class else "function",
                        "line": child.lineno,
                        "end_line": end_line,
                    }
                visit(child, enclosing_class=None)  # nested defs inside a function are not methods
            else:
                visit(child, enclosing_class=enclosing_class)

    visit(tree, enclosing_class=None)
    return best


def _iter_python_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIR_NAMES]
        for filename in filenames:
            if filename.endswith(".py"):
                yield Path(dirpath) / filename


def _parse_file(file_path: Path):
    try:
        source = file_path.read_text(encoding="utf-8", errors="strict")
    except (UnicodeDecodeError, OSError):
        return None
    try:
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError:
        return None
    return tree, source.splitlines()


def _find_all_definitions(tree: ast.AST, file_rel: str) -> list[dict]:
    """Same shape of walk as _find_definitions, minus the name filter, plus
    the extra metadata (decorators/bases/args/docstring) source analysis
    needs that a plain symbol lookup doesn't."""
    definitions: list[dict] = []

    def visit(node: ast.AST, enclosing_class: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                definitions.append(
                    {
                        "file": file_rel,
                        "type": "class",
                        "name": child.name,
                        "class": None,
                        "line": child.lineno,
                        "decorators": [_decorator_text(d) for d in child.decorator_list],
                        "bases": [b for b in (_base_name(base) for base in child.bases) if b],
                        "args": [],
                        "docstring": _first_docstring_line(child),
                    }
                )
                visit(child, enclosing_class=child.name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                definitions.append(
                    {
                        "file": file_rel,
                        "type": "method" if enclosing_class else "function",
                        "name": child.name,
                        "class": enclosing_class,
                        "line": child.lineno,
                        "decorators": [_decorator_text(d) for d in child.decorator_list],
                        "bases": [],
                        "args": _arg_names(child.args),
                        "docstring": _first_docstring_line(child),
                    }
                )
                visit(child, enclosing_class=None)  # nested defs inside a function are not methods
            else:
                visit(child, enclosing_class=enclosing_class)

    visit(tree, enclosing_class=None)
    return definitions


def _decorator_text(node: ast.expr) -> str:
    """'@app.get(\"/x\")' -> 'app.get', '@staticmethod' -> 'staticmethod' -
    enough to recognize route decorators without a full expression evaluator."""
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Attribute) and isinstance(target.value, (ast.Name, ast.Attribute)):
        return f"{_decorator_text(target.value)}.{target.attr}"
    if isinstance(target, ast.Name):
        return target.id
    return "?"


def _base_name(base: ast.expr) -> str | None:
    if isinstance(base, ast.Attribute):
        return base.attr
    if isinstance(base, ast.Name):
        return base.id
    return None


def _arg_names(args: ast.arguments) -> list[str]:
    names = [a.arg for a in [*args.posonlyargs, *args.args, *args.kwonlyargs] if a.arg not in ("self", "cls")]
    if args.vararg:
        names.append(f"*{args.vararg.arg}")
    if args.kwarg:
        names.append(f"**{args.kwarg.arg}")
    return names


def _first_docstring_line(node: ast.AST) -> str | None:
    doc = ast.get_docstring(node)
    return doc.strip().splitlines()[0] if doc else None


def _find_definitions(tree: ast.AST, symbol: str, file_rel: str) -> list[dict]:
    """Walk the tree once, tracking whether we're directly inside a class body
    so a function can be correctly labeled "method" vs "function"."""
    matches: list[dict] = []

    def visit(node: ast.AST, in_class: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                if child.name == symbol:
                    matches.append({"file": file_rel, "type": "class", "line": child.lineno})
                visit(child, in_class=True)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if child.name == symbol:
                    matches.append(
                        {
                            "file": file_rel,
                            "type": "method" if in_class else "function",
                            "line": child.lineno,
                        }
                    )
                visit(child, in_class=False)  # nested defs inside a function are not methods
            else:
                visit(child, in_class=in_class)

    visit(tree, in_class=False)
    return matches
