"""Synthesizes test file content for an application function/class via the
LLM (llm_client.generate_text), validates it before trusting it, writes it
through the one safe write path (test_authoring.write_test_file) into a
dedicated generated/ subfolder, runs it for real, and - if it fails and
looks like the TEST itself is wrong, not the application - rewrites and
retries once.

Generation is a real, possibly slow network call to a local Ollama
instance. This module fails loudly (the same ConnectionError/LookupError
llm_client already raises) rather than silently if Ollama isn't reachable.
Every write still goes through test_authoring's test-file-name-only guard,
so a bad LLM response can never land on a non-test path - and application
source is NEVER rewritten, no matter what the classifier says (Part 18):
only a TEST_FAILURE on a file THIS module just wrote gets rewritten.
"""

import re
from pathlib import Path

from mcp_project.bug_investigation import failure_classification, failure_parser
from mcp_project.code_investigation import file_reader
from mcp_project.core import llm_client
from mcp_project.testing import test_authoring, test_discovery, test_executor, test_service

MAX_GENERATION_ATTEMPTS = 2  # initial attempt + one self-correction retry
_FENCE_RE = re.compile(r"```(?:python|py|javascript|js|jsx|ts|tsx)?\n(.*?)```", re.DOTALL)


class TestGenerationError(Exception):
    """Raised when a test genuinely cannot be generated (e.g. Ollama unreachable)."""


def generated_test_path(gap: dict, framework: str) -> str:
    """Deterministic destination, always inside GENERATED_SUBDIR - never
    risks colliding with (or being mistaken for) a human-authored test."""
    stem = _safe_stem(gap["name"])
    filename = f"{stem}.generated.test.js" if framework == "Jest" else f"test_{stem}_generated.py"
    return f"{test_authoring.GENERATED_SUBDIR}/{filename}"


def build_prompt(gap: dict, source_snippet: str, style_sample: str | None, framework: str, feedback: str | None = None) -> str:
    categories = ", ".join(gap["suggested_categories"])
    lines = [
        f"Write a {framework} test file for the following function.",
        "Only output the test file's source code, nothing else - no explanation, no markdown fences.",
        f"Cover these categories where they genuinely apply: {categories}.",
        "Only assert behavior you can actually determine from the function's code - never invent behavior.",
        "",
        f"Function under test (from {gap['file']}, line {gap['line']}):",
        "```",
        source_snippet,
        "```",
    ]
    if style_sample:
        lines += ["", "Match this project's existing test style/conventions:", "```", style_sample, "```"]
    if feedback:
        lines += ["", "IMPORTANT - the previous attempt was wrong:", feedback]
    return "\n".join(lines)


def generate_validate_and_run(
    root: Path,
    project_id: str,
    store,
    gap: dict,
    framework: str,
    model: str = llm_client.DEFAULT_MODEL,
    provider: str = llm_client.PROVIDER_OLLAMA,
    timeout: int = 60,
) -> dict:
    """The full generate -> validate -> run -> (self-correct once) loop for
    ONE gap. Returns {"path", "status", "attempts", "classification", "run_id"}."""
    path = generated_test_path(gap, framework)
    source_snippet = _extract_definition_snippet(root, gap)
    style_sample = _existing_style_sample(root)

    attempt_log: list[dict] = []
    feedback: str | None = None

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        prompt = build_prompt(gap, source_snippet, style_sample, framework, feedback)
        raw = llm_client.generate_text(prompt, model=model, provider=provider)
        content = _strip_fences(raw)
        test_authoring.write_test_file(root, path, content)

        validation = _validate(root, path, framework, timeout)
        if not validation["valid"]:
            attempt_log.append({"attempt": attempt, "stage": "validation", "valid": False, "output": validation["output"]})
            feedback = f"The previous attempt failed to even be collected by the test runner:\n{validation['output']}\nFix the syntax/import error."
            continue

        run_result = test_service.run_file(root, project_id, store, path, timeout=timeout)
        attempt_log.append({"attempt": attempt, "stage": "run", "status": run_result["status"]})

        if run_result["status"] != "failed":
            return {"path": path, "status": run_result["status"], "attempts": attempt_log, "classification": None, "run_id": run_result["run_id"]}

        classification = _classify(gap, run_result, path, framework)
        attempt_log[-1]["classification"] = classification["classification"]

        if classification["classification"] != failure_classification.TEST_FAILURE or attempt == MAX_GENERATION_ATTEMPTS:
            return {"path": path, "status": "failed", "attempts": attempt_log, "classification": classification, "run_id": run_result["run_id"]}

        failure_summary = "; ".join(f["failure_message"] or "" for f in run_result["failures"])
        feedback = (
            f"The generated test failed, and the fault looks like it's in the TEST itself (not the "
            f"application): {failure_summary}\nRewrite the test to correctly reflect the function's actual behavior."
        )

    return {"path": path, "status": "failed", "attempts": attempt_log, "classification": None, "run_id": None}


def _validate(root: Path, path: str, framework: str, timeout: int) -> dict:
    if framework == "Jest":
        return test_executor.validate_jest_collection(root, path, timeout)
    return test_executor.validate_pytest_collection(root, path, timeout)


def _classify(gap: dict, run_result: dict, path: str, framework: str) -> dict:
    failing = next(iter(run_result["failures"]), None)
    if failing is None:
        return {"classification": failure_classification.UNKNOWN, "confidence": "low", "evidence": []}
    parsed = failure_parser.parse_failure(framework, failing.get("failure_message"), failing.get("failure_text"))
    sibling_passed = run_result.get("passed", 0)
    sibling_failed = max(run_result.get("failed", 0) - 1, 0)
    return failure_classification.classify_failure(
        exception=parsed["exception"],
        frames=parsed["frames"],
        test_file=path,
        sibling_passed=sibling_passed,
        sibling_failed=sibling_failed,
        app_file_recently_changed=gap.get("regression_risk", False),
        is_generated_test=True,
        has_prior_passing_run=False,
    )


def _extract_definition_snippet(root: Path, gap: dict, max_chars: int = 4000) -> str:
    try:
        source = file_reader.read_project_file(root, gap["file"])["content"]
    except file_reader.FileAccessError:
        return ""
    lines = source.splitlines()
    start = max(gap["line"] - 1, 0)
    snippet = "\n".join(lines[start : start + 60])  # a generous, bounded window around the definition
    return snippet[:max_chars]


def _existing_style_sample(root: Path, max_chars: int = 1500) -> str | None:
    try:
        test_files = test_discovery.list_test_files(root)
    except test_discovery.TestDiscoveryError:
        return None
    candidate = next((f for f in test_files if test_authoring.GENERATED_SUBDIR not in Path(f).parts), None)
    if candidate is None:
        return None
    try:
        return file_reader.read_project_file(root, candidate)["content"][:max_chars]
    except file_reader.FileAccessError:
        return None


def _strip_fences(text: str) -> str:
    match = _FENCE_RE.search(text)
    return (match.group(1).strip() if match else text.strip()) + "\n"


def _safe_stem(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", name).strip("_").lower() or "generated"
