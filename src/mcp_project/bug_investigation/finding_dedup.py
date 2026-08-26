"""Deterministic (non-LLM) deduplication for UnifiedFinding objects
produced by different pipelines' adapters (finding_adapters.py).

Matches on file + line + function + category + a normalized title, per
the Phase 0 brief - deliberately strict. This will NOT recognize that
"Possible swallowed exception" (bug scan), "Exception is ignored" (an AI
code-review finding), and "Authentication failure" (a symptom
investigation) describe the same underlying defect unless they also share
a file/line/category - reconciling differently-worded findings about the
same defect needs semantic judgment, which is an explicit non-goal until
a later AI-investigation phase (see the Phase 0 brief: "Do NOT use an LLM
for deduplication yet"). What this DOES catch: the same fact independently
reported by two pipelines that happened to look at the same location
(e.g. a bare `except: pass` at foo.py:42 flagged by both the pattern
pre-filter and the LLM review pass within one code_review_scan, or the
same file:line surfacing from two different investigation domains).
"""

import re

from mcp_project.bug_investigation.unified_models import UnifiedFinding

_STATUS_ORDER = {
    "CONFIRMED_BUG": 0,
    "PROBABLE_BUG": 1,
    "POTENTIAL_ISSUE": 2,
    "UNCERTAIN": 3,
    "NOT_A_BUG": 4,
}
_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
_WORD_RE = re.compile(r"[a-z0-9]+")


def _normalize_title(title: str) -> str:
    return " ".join(_WORD_RE.findall(title.lower()))


def _dedup_key(finding: UnifiedFinding) -> tuple:
    return (
        finding.location.file,
        finding.location.line,
        finding.location.function,
        finding.category,
        _normalize_title(finding.title),
    )


def deduplicate_findings(findings: list[UnifiedFinding]) -> list[UnifiedFinding]:
    """Groups findings by _dedup_key(); a group of more than one collapses
    into a single UnifiedFinding carrying every contributing finding's
    evidence, related_*, and combined `source`. Never silently drops to a
    weaker status than any contributor claimed - if any pipeline was
    confident enough to call something a PROBABLE_BUG, that signal
    survives the merge even if another pipeline was only UNCERTAIN about
    the same location."""
    groups: dict[tuple, list[UnifiedFinding]] = {}
    order: list[tuple] = []
    for finding in findings:
        key = _dedup_key(finding)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(finding)

    return [_merge_group(groups[key], f"unified-finding-{i}") for i, key in enumerate(order, start=1)]


def _merge_group(group: list[UnifiedFinding], new_id: str) -> UnifiedFinding:
    if len(group) == 1:
        merged = group[0].model_copy(deep=True)
        merged.finding_id = new_id
        return merged

    primary = min(group, key=lambda f: _STATUS_ORDER.get(f.status, 99))
    merged = primary.model_copy(deep=True)
    merged.finding_id = new_id

    seen_evidence_ids = {ev.id for ev in merged.evidence if ev.id}
    sources = [primary.source]
    contributing_ids = [primary.finding_id]

    for other in group:
        if other is primary:
            continue
        contributing_ids.append(other.finding_id)
        if other.source not in sources:
            sources.append(other.source)
        for ev in other.evidence:
            if not ev.id or ev.id not in seen_evidence_ids:
                merged.evidence.append(ev)
                if ev.id:
                    seen_evidence_ids.add(ev.id)
        for f in other.related_files:
            if f not in merged.related_files:
                merged.related_files.append(f)
        for t in other.related_tests:
            if t not in merged.related_tests:
                merged.related_tests.append(t)
        for c in other.related_commits:
            if c not in merged.related_commits:
                merged.related_commits.append(c)
        if _SEVERITY_ORDER.get(other.severity, 9) < _SEVERITY_ORDER.get(merged.severity, 9):
            merged.severity = other.severity

    merged.source = "+".join(sources)
    merged.metadata["merged_from"] = contributing_ids
    return merged
