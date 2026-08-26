"""Deterministic extraction of investigable signals from a free-text bug
description. NOT natural language understanding - no LLM, no ML model.
Just tokenization, a stopword list, and a couple of regexes.

Because this is fundamentally a guess about what a sentence means, every
field this produces is explicitly named "identified_keywords" /
"possible_components" / "possible_endpoints" - never "the" component or
"the" endpoint. Downstream stages (find_related_code, etc.) treat these as
leads to check, not facts to trust.
"""

import re

# Generic English function words, plus generic bug-report filler words
# ("failing", "broken", "error") that carry no information about WHICH
# part of the codebase is affected.
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "why", "what", "when", "where", "how", "who", "which",
    "to", "of", "in", "on", "at", "for", "from", "with", "by", "and", "or", "but",
    "failing", "fails", "fail", "failed", "broken", "wrong", "not", "working",
    "error", "errors", "issue", "issues", "problem", "problems", "bug", "bugs",
    "this", "that", "these", "those", "it", "its", "after", "before", "during",
    "started", "start", "starts", "getting", "get", "users", "user",
}

# Technical words that are too generic to be a "component" name on their own
# (every project has "endpoints" - that's not a lead to a specific file).
_GENERIC_TECH_WORDS = {"api", "http", "https", "endpoint", "endpoints", "service", "services", "route", "routes"}

_PATH_RE = re.compile(r"/[a-zA-Z0-9_\-/]+")
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*")


def extract_context(bug_description: str, error_message: str | None = None, endpoint: str | None = None) -> dict:
    words = [w.lower() for w in _WORD_RE.findall(bug_description)]

    keywords: list[str] = []
    for w in words:
        if w in _STOPWORDS or w in keywords:
            continue
        keywords.append(w)

    possible_endpoints: list[str] = []
    if endpoint:
        possible_endpoints.append(endpoint)
    for path in _PATH_RE.findall(bug_description):
        if path not in possible_endpoints:
            possible_endpoints.append(path)
    if not possible_endpoints and any(w in _GENERIC_TECH_WORDS for w in words):
        # No explicit path given, but the description talks about an
        # API/endpoint/service - guess one path per non-generic keyword.
        possible_endpoints = [f"/{kw}" for kw in keywords if kw not in _GENERIC_TECH_WORDS]

    possible_components = [kw for kw in keywords if kw not in _GENERIC_TECH_WORDS]

    return {
        "bug_description": bug_description,
        "identified_keywords": keywords,
        "possible_components": possible_components,
        "possible_endpoints": possible_endpoints,
        "error_message": error_message,
    }
