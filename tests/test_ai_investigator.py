"""Tests for ai_investigator.py: evidence gathering (reused existing
services), prompt construction/context limits, and hallucination-guarded
response parsing - the LLM boundary (llm_client.generate_text) is always
mocked, matching test_code_review_scan.py's own convention; nothing here
depends on a real LLM being reachable."""

import json
import subprocess

import pytest

from mcp_project import ai_investigator
from mcp_project.evidence import Evidence
from mcp_project.unified_models import Location, UnifiedFinding


def _run_git(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _init_repo(path):
    _run_git(["init", "-q", "-b", "main"], path)
    _run_git(["config", "user.email", "test@example.com"], path)
    _run_git(["config", "user.name", "Test User"], path)


def _commit_all(path, message):
    _run_git(["add", "-A"], path)
    _run_git(["commit", "-q", "-m", message], path)


def _finding(file="a.py", line=10, evidence=None):
    return UnifiedFinding(
        finding_id="static-ruff-1", category="bug", title="F821: Undefined name `x`", description="Undefined name `x`",
        severity="medium", location=Location(file=file, line=line), evidence=evidence or [], source="static_analysis",
    )


def _valid_llm_json(evidence_id="ev-1"):
    return json.dumps(
        {
            "is_likely_bug": True,
            "false_positive_likelihood": "low",
            "root_cause": "x is referenced before assignment",
            "confidence": "medium",
            "facts": [{"statement": "x is undefined at this line", "evidence_ids": [evidence_id]}],
            "hypotheses": [{"statement": "likely a typo for a similarly-named variable", "confidence": "medium", "evidence_ids": []}],
            "unknowns": [{"question": "was this ever caught by a test?", "reason": "no related tests were found", "impact": "cannot confirm real-world impact"}],
        }
    )


# --- evidence gathering ---


def test_gather_evidence_includes_source_excerpt_around_the_line(tmp_path):
    (tmp_path / "a.py").write_text("\n".join(f"line {i}" for i in range(1, 51)) + "\n")

    evidence, limitations = ai_investigator._gather_evidence(tmp_path, _finding(file="a.py", line=25))

    excerpts = [e for e in evidence if e.type == "source_excerpt"]
    assert len(excerpts) == 1
    assert excerpts[0].metadata["start_line"] == 25 - ai_investigator.MAX_SOURCE_LINES_BEFORE
    assert excerpts[0].metadata["end_line"] == 25 + ai_investigator.MAX_SOURCE_LINES_AFTER
    assert "line 25" in excerpts[0].metadata["excerpt"]
    assert not limitations


def test_gather_evidence_clamps_excerpt_to_file_bounds(tmp_path):
    (tmp_path / "a.py").write_text("line 1\nline 2\nline 3\n")

    evidence, _ = ai_investigator._gather_evidence(tmp_path, _finding(file="a.py", line=2))

    excerpt = next(e for e in evidence if e.type == "source_excerpt")
    assert excerpt.metadata["start_line"] == 1
    assert excerpt.metadata["end_line"] == 3


def test_gather_evidence_includes_finding_own_embedded_evidence_reidded(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    original = Evidence(id="original-id", type="static_analysis", source="ruff", description="[F821] x undefined")

    evidence, _ = ai_investigator._gather_evidence(tmp_path, _finding(file="a.py", line=1, evidence=[original]))

    reidded = [e for e in evidence if e.type == "static_analysis"]
    assert len(reidded) == 1
    assert reidded[0].id != "original-id"  # re-numbered into this investigation's local ids
    assert reidded[0].description == "[F821] x undefined"  # content unchanged


def test_gather_evidence_finds_related_tests_by_filename_stem(tmp_path):
    (tmp_path / "checkout.py").write_text("def total():\n    return 1\n")
    (tmp_path / "test_checkout.py").write_text("def test_total():\n    assert True\n")

    evidence, _ = ai_investigator._gather_evidence(tmp_path, _finding(file="checkout.py", line=1))

    test_refs = [e for e in evidence if e.type == "test_reference"]
    assert len(test_refs) == 1
    assert "test_checkout.py" in test_refs[0].description


def test_gather_evidence_finds_recent_git_commits_touching_the_file(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "a.py").write_text("x = 1\n")
    _commit_all(tmp_path, "add a.py")
    (tmp_path / "a.py").write_text("x = undefined_name\n")
    _commit_all(tmp_path, "introduce bug in a.py")

    evidence, _ = ai_investigator._gather_evidence(tmp_path, _finding(file="a.py", line=1))

    commits = [e for e in evidence if e.type == "git_commit"]
    assert len(commits) == 2
    assert any("introduce bug" in e.description for e in commits)
    assert all(e.commit for e in commits)


def test_gather_evidence_handles_non_git_project_gracefully(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")

    evidence, limitations = ai_investigator._gather_evidence(tmp_path, _finding(file="a.py", line=1))

    assert not any(e.type == "git_commit" for e in evidence)
    # non-git is not itself an error - bug_service.get_recent_code_changes
    # already degrades to [] gracefully, same as bug_service.investigate() relies on.


def test_gather_evidence_with_no_file_location_notes_a_limitation(tmp_path):
    finding = _finding(file=None, line=None)

    evidence, limitations = ai_investigator._gather_evidence(tmp_path, finding)

    assert evidence == []
    assert "no file location" in limitations[0].lower()


def test_gather_evidence_handles_unreadable_secret_file_gracefully(tmp_path):
    (tmp_path / ".env").write_text("SECRET=hunter2\n")
    finding = _finding(file=".env", line=1)

    evidence, limitations = ai_investigator._gather_evidence(tmp_path, finding)

    assert not any(e.type == "source_excerpt" for e in evidence)
    assert any("could not read" in lim.lower() for lim in limitations)


def test_gather_evidence_never_reads_beyond_the_project_root(tmp_path):
    """finding.location.file is always root-relative and already
    sanitized by the upstream adapters (Phase 0/1) - but even if it
    weren't, file_reader.read_project_file's existing path-traversal
    guard applies here too, since that's the ONLY read path used."""
    outside = tmp_path.parent / "secret_outside.txt"
    outside.write_text("should never be read")
    finding = _finding(file="../secret_outside.txt", line=1)

    evidence, limitations = ai_investigator._gather_evidence(tmp_path, finding)

    assert not any(e.type == "source_excerpt" for e in evidence)
    assert limitations


# --- prompt building ---


def test_build_prompt_includes_finding_and_evidence_and_task_instructions(tmp_path):
    finding = _finding()
    evidence = [Evidence(id="ev-1", type="static_analysis", source="ruff", description="[F821] Undefined name `x`", file="a.py", line=10)]

    prompt = ai_investigator._build_prompt(finding, evidence)

    assert "F821: Undefined name" in prompt
    assert "[ev-1]" in prompt
    assert "Output ONLY a JSON object" in prompt
    assert "NEVER invent a file" in prompt


def test_build_prompt_stays_within_the_context_char_limit():
    finding = _finding()
    huge_evidence = [Evidence(id=f"ev-{i}", type="test_reference", source="test_discovery", description="x" * 500) for i in range(200)]

    prompt = ai_investigator._build_prompt(finding, huge_evidence)

    # context is capped at MAX_CONTEXT_CHARS, then the fixed task
    # instructions are appended AFTER truncation - so the trailing
    # instructions always survive intact regardless of evidence volume.
    assert prompt.endswith(ai_investigator._TASK_INSTRUCTIONS)
    assert len(prompt) < ai_investigator.MAX_CONTEXT_CHARS + len(ai_investigator._TASK_INSTRUCTIONS) + 200


def test_build_prompt_never_sends_the_whole_repository():
    """A crude but real proxy: even with an absurdly large amount of
    gathered evidence, the prompt stays bounded to roughly
    MAX_CONTEXT_CHARS + a small fixed instruction block - nowhere near
    what "the whole repository" would imply."""
    finding = _finding()
    massive_evidence = [Evidence(id=f"ev-{i}", type="test_reference", source="x", description="y" * 1000) for i in range(1000)]

    prompt = ai_investigator._build_prompt(finding, massive_evidence)

    assert len(prompt) < 20_000


# --- response parsing: the hallucination guard ---


def test_parse_ai_response_keeps_facts_with_valid_evidence_ids():
    evidence_by_id = {"ev-1": Evidence(id="ev-1", type="static_analysis", source="ruff", description="d")}

    parsed, limitations = ai_investigator._parse_ai_response(_valid_llm_json("ev-1"), evidence_by_id, "f-1", "inv-1")

    assert len(parsed["facts"]) == 1
    assert parsed["facts"][0].evidence_ids == ["ev-1"]
    assert not limitations


def test_parse_ai_response_drops_facts_citing_a_fabricated_evidence_id():
    """The core safety guarantee: an LLM cannot invent a file/line/test/
    commit reference by simply citing an evidence_id that was never
    actually shown to it."""
    evidence_by_id = {"ev-1": Evidence(id="ev-1", type="static_analysis", source="ruff", description="d")}

    parsed, limitations = ai_investigator._parse_ai_response(_valid_llm_json("ev-999-does-not-exist"), evidence_by_id, "f-1", "inv-1")

    assert parsed["facts"] == []
    assert "dropped" in limitations[0]


def test_parse_ai_response_drops_facts_with_no_evidence_ids_at_all():
    raw = json.dumps({"is_likely_bug": True, "facts": [{"statement": "unsupported claim", "evidence_ids": []}]})

    parsed, limitations = ai_investigator._parse_ai_response(raw, {}, "f-1", "inv-1")

    assert parsed["facts"] == []
    assert "1 claimed fact" in limitations[0]


def test_parse_ai_response_hypotheses_do_not_require_evidence():
    raw = json.dumps({"hypotheses": [{"statement": "maybe a typo", "confidence": "low"}]})

    parsed, _ = ai_investigator._parse_ai_response(raw, {}, "f-1", "inv-1")

    assert len(parsed["hypotheses"]) == 1
    assert parsed["hypotheses"][0].confidence == "low"
    assert parsed["hypotheses"][0].finding_ids == ["f-1"]


def test_parse_ai_response_hypothesis_evidence_ids_are_still_validated():
    evidence_by_id = {"ev-1": Evidence(id="ev-1", type="static_analysis", source="ruff", description="d")}
    raw = json.dumps({"hypotheses": [{"statement": "s", "confidence": "medium", "evidence_ids": ["ev-1", "ev-fabricated"]}]})

    parsed, _ = ai_investigator._parse_ai_response(raw, evidence_by_id, "f-1", "inv-1")

    assert len(parsed["hypotheses"][0].supporting_evidence) == 1
    assert parsed["hypotheses"][0].supporting_evidence[0].id == "ev-1"


def test_parse_ai_response_unknowns_require_all_three_fields():
    raw = json.dumps({"unknowns": [{"question": "q"}, {"question": "q2", "reason": "r2", "impact": "i2"}]})

    parsed, _ = ai_investigator._parse_ai_response(raw, {}, "f-1", "inv-1")

    assert len(parsed["unknowns"]) == 1
    assert parsed["unknowns"][0].question == "q2"


def test_parse_ai_response_invalid_confidence_falls_back_to_unknown():
    raw = json.dumps({"confidence": "extremely-sure", "false_positive_likelihood": "definitely-not"})

    parsed, _ = ai_investigator._parse_ai_response(raw, {}, "f-1", "inv-1")

    assert parsed["confidence"] == "unknown"
    assert parsed["false_positive_likelihood"] == "unknown"


def test_parse_ai_response_non_bool_is_likely_bug_becomes_none():
    raw = json.dumps({"is_likely_bug": "yes probably"})

    parsed, _ = ai_investigator._parse_ai_response(raw, {}, "f-1", "inv-1")

    assert parsed["is_likely_bug"] is None


def test_parse_ai_response_malformed_json_degrades_honestly():
    parsed, limitations = ai_investigator._parse_ai_response("not json at all {{{", {}, "f-1", "inv-1")

    assert parsed["is_likely_bug"] is None
    assert parsed["facts"] == []
    assert "could not parse" in limitations[0]


def test_parse_ai_response_strips_markdown_fences():
    fenced = f"```json\n{_valid_llm_json('ev-1')}\n```"
    evidence_by_id = {"ev-1": Evidence(id="ev-1", type="static_analysis", source="ruff", description="d")}

    parsed, _ = ai_investigator._parse_ai_response(fenced, evidence_by_id, "f-1", "inv-1")

    assert parsed["is_likely_bug"] is True


# --- full investigate() flow, LLM mocked ---


def test_investigate_full_flow_with_a_valid_llm_response(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("\n".join(f"line {i}" for i in range(1, 21)) + "\n")
    finding = _finding(file="a.py", line=10, evidence=[Evidence(id="orig", type="static_analysis", source="ruff", description="[F821] x undefined")])

    captured_prompts = []

    def _fake_generate_text(prompt, model=None, provider=None):
        captured_prompts.append(prompt)
        # cite the first evidence item shown, whatever its assigned id turned out to be
        first_id = prompt.split("[", 1)[1].split("]", 1)[0]
        return _valid_llm_json(first_id)

    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", _fake_generate_text)

    result = ai_investigator.investigate(tmp_path, "proj-1", finding, model="test-model", provider="ollama")

    assert result.finding_id == "static-ruff-1"
    assert result.project_id == "proj-1"
    assert result.is_likely_bug is True
    assert result.confidence == "medium"
    assert len(result.facts) == 1
    assert len(result.hypotheses) == 1
    assert len(result.unknowns) == 1
    assert result.model_used == "test-model"
    assert result.provider_used == "ollama"
    assert len(result.evidence_considered) >= 2  # the finding's own evidence + the source excerpt
    assert len(captured_prompts) == 1


def test_investigate_handles_llm_connection_error_gracefully(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1\n")
    finding = _finding(file="a.py", line=1)

    def _raise_connection_error(prompt, model=None, provider=None):
        raise ConnectionError("ollama unreachable")

    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", _raise_connection_error)

    result = ai_investigator.investigate(tmp_path, "proj-1", finding)

    assert result.is_likely_bug is None
    assert result.confidence == "unknown"
    assert len(result.unknowns) == 1
    assert "LLM call failed" in result.limitations[-1]
    assert result.facts == []


def test_investigate_handles_llm_model_not_found_error_gracefully(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1\n")
    finding = _finding(file="a.py", line=1)

    def _raise_lookup_error(prompt, model=None, provider=None):
        raise LookupError("model 'nonexistent' not found")

    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", _raise_lookup_error)

    result = ai_investigator.investigate(tmp_path, "proj-1", finding)

    assert result.is_likely_bug is None
    assert "LLM call failed" in result.limitations[-1]


def test_investigate_never_fabricates_a_fact_the_llm_hallucinated(tmp_path, monkeypatch):
    """End-to-end version of the hallucination-guard tests above: even
    though the LLM confidently cites a fake evidence_id, the returned
    result contains no such fact."""
    (tmp_path / "a.py").write_text("x = 1\n")
    finding = _finding(file="a.py", line=1)

    monkeypatch.setattr(
        ai_investigator.llm_client, "generate_text",
        lambda prompt, model=None, provider=None: json.dumps(
            {"is_likely_bug": True, "facts": [{"statement": "there is a test that already caught this", "evidence_ids": ["ev-fabricated-99"]}]}
        ),
    )

    result = ai_investigator.investigate(tmp_path, "proj-1", finding)

    assert result.facts == []
    assert any("dropped" in lim for lim in result.limitations)


def test_investigate_evidence_considered_is_fully_traceable(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1\n")
    finding = _finding(file="a.py", line=1)
    monkeypatch.setattr(ai_investigator.llm_client, "generate_text", lambda prompt, model=None, provider=None: "{}")

    result = ai_investigator.investigate(tmp_path, "proj-1", finding)

    for ev in result.evidence_considered:
        assert ev.id is not None
        assert ev.source  # every item traces back to a real originating service
