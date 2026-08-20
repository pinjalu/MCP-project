from mcp_project import test_generation
from mcp_project.test_history import TestRunStore


def _gap(name="add", file="math_utils.py", line=1, regression_risk=False):
    return {
        "name": name,
        "file": file,
        "line": line,
        "suggested_categories": ["happy path", "invalid input"],
        "regression_risk": regression_risk,
    }


# --- generated_test_path ---


def test_generated_test_path_pytest_convention():
    assert test_generation.generated_test_path(_gap(), "pytest") == "generated/test_add_generated.py"


def test_generated_test_path_jest_convention():
    assert test_generation.generated_test_path(_gap(name="calculateTotal"), "Jest") == "generated/calculatetotal.generated.test.js"


# --- build_prompt ---


def test_build_prompt_includes_categories_and_source():
    prompt = test_generation.build_prompt(_gap(), "def add(a, b):\n    return a + b\n", None, "pytest")

    assert "happy path" in prompt
    assert "invalid input" in prompt
    assert "def add(a, b)" in prompt


def test_build_prompt_includes_feedback_when_retrying():
    prompt = test_generation.build_prompt(_gap(), "def add(a, b):\n    return a + b\n", None, "pytest", feedback="fix this")

    assert "fix this" in prompt
    assert "previous attempt was wrong" in prompt


# --- generate_validate_and_run: real subprocess execution, only the LLM boundary is mocked ---


def test_generate_validate_and_run_happy_path(tmp_path, monkeypatch):
    (tmp_path / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")
    monkeypatch.setattr(
        test_generation.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: "from math_utils import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    )

    result = test_generation.generate_validate_and_run(tmp_path, "proj", TestRunStore(), _gap(), "pytest")

    assert result["status"] == "passed"
    assert result["path"] == "generated/test_add_generated.py"
    assert (tmp_path / "generated" / "test_add_generated.py").exists()
    assert len(result["attempts"]) == 1


def test_generate_validate_and_run_passes_provider_through_to_generate_text(tmp_path, monkeypatch):
    (tmp_path / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")
    captured = {}

    def _fake_generate_text(prompt, model=None, provider=None):
        captured["model"] = model
        captured["provider"] = provider
        return "from math_utils import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"

    monkeypatch.setattr(test_generation.llm_client, "generate_text", _fake_generate_text)

    test_generation.generate_validate_and_run(tmp_path, "proj", TestRunStore(), _gap(), "pytest", model="gpt-4o-mini", provider="openai")

    assert captured == {"model": "gpt-4o-mini", "provider": "openai"}


def test_generate_validate_and_run_strips_markdown_fences(tmp_path, monkeypatch):
    (tmp_path / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")
    fenced = "```python\nfrom math_utils import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n```"
    monkeypatch.setattr(test_generation.llm_client, "generate_text", lambda prompt, model=None, provider=None: fenced)

    result = test_generation.generate_validate_and_run(tmp_path, "proj", TestRunStore(), _gap(), "pytest")

    content = (tmp_path / result["path"]).read_text()
    assert "```" not in content
    assert result["status"] == "passed"


def test_generate_validate_and_run_retries_after_a_syntax_error(tmp_path, monkeypatch):
    (tmp_path / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")
    responses = iter([
        "def test_add(:\n    pass\n",
        "from math_utils import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    ])
    monkeypatch.setattr(test_generation.llm_client, "generate_text", lambda prompt, model=None, provider=None: next(responses))

    result = test_generation.generate_validate_and_run(tmp_path, "proj", TestRunStore(), _gap(), "pytest")

    assert result["status"] == "passed"
    assert len(result["attempts"]) == 2
    assert result["attempts"][0]["stage"] == "validation"
    assert result["attempts"][0]["valid"] is False


def test_generate_validate_and_run_self_corrects_a_wrong_generated_assertion(tmp_path, monkeypatch):
    (tmp_path / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")
    responses = iter([
        "from math_utils import add\n\n\ndef test_add():\n    assert add(2, 3) == 999\n",  # wrong on purpose
        "from math_utils import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",  # corrected
    ])
    monkeypatch.setattr(test_generation.llm_client, "generate_text", lambda prompt, model=None, provider=None: next(responses))

    result = test_generation.generate_validate_and_run(tmp_path, "proj", TestRunStore(), _gap(), "pytest")

    assert result["status"] == "passed"
    assert len(result["attempts"]) == 2
    assert result["attempts"][0]["classification"] == "TEST_FAILURE"


def test_generate_validate_and_run_does_not_retry_on_application_failure(tmp_path, monkeypatch):
    (tmp_path / "math_utils.py").write_text("def divide(a, b):\n    return a / b\n")
    gap = _gap(name="divide", regression_risk=True)  # simulates "this file was recently changed"
    monkeypatch.setattr(
        test_generation.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: "from math_utils import divide\n\n\ndef test_divide_by_zero():\n    assert divide(10, 0) == 5\n",
    )

    result = test_generation.generate_validate_and_run(tmp_path, "proj", TestRunStore(), gap, "pytest")

    assert result["status"] == "failed"
    assert result["classification"]["classification"] == "APPLICATION_FAILURE"
    assert len(result["attempts"]) == 1  # never retried - application source is never touched to "fix" this
    assert "return a / b" in (tmp_path / "math_utils.py").read_text()


def test_generate_validate_and_run_never_writes_outside_generated_subdir(tmp_path, monkeypatch):
    (tmp_path / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")
    monkeypatch.setattr(
        test_generation.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: "from math_utils import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    )

    result = test_generation.generate_validate_and_run(tmp_path, "proj", TestRunStore(), _gap(), "pytest")

    assert result["path"].startswith("generated/")
    assert "def add" in (tmp_path / "math_utils.py").read_text()  # untouched original source
