"""Low-level Ollama chat-completion HTTP call, with 429 rate-limit retry/
backoff - the one place this project talks to an LLM over the network.

Extracted out of chat_bridge.py (which originally owned this only for its
own interactive tool-calling loop) so a second caller - test_generation.py's
one-shot, synchronous test-content generation, called from inside a plain
(non-async) MCP tool - can reuse the exact same retry/backoff/error-handling
logic instead of duplicating it.

Synchronous by design: chat_bridge's async loop wraps this in
asyncio.to_thread() itself (it must not block its own event loop);
test_generation.py has no event loop to protect and calls this directly.

chat_bridge.py still imports `requests`/`time` itself and re-exports the
constants/helpers its own tests target directly - both are singleton
modules, so monkeypatching `chat_bridge.requests.post` or
`chat_bridge.time.sleep` mutates the same underlying module this file calls
into, and existing tests keep working unchanged.
"""

import time

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
# minimax-m3:cloud was the original default (better quality) but proxies
# through Ollama's hosted service, which rate-limits (HTTP 429) - a real,
# recurring problem in practice, not hypothetical. Switched to qwen2.5:3b
# (local, never rate-limited) at the user's explicit request after hitting
# that repeatedly. Known trade-off, not a free win: qwen2.5:3b previously
# looped calling the same tool with identical arguments instead of
# answering during chat_bridge's multi-tool-calling loop (see chat_bridge.py)
# and is measurably less reliable at test-content generation too (observed
# firsthand - fumbled markdown fences, then wrote an incorrect assertion on
# retry). If either problem resurfaces: the test_project MCP tool takes a
# model parameter per call (pass "minimax-m3:cloud" to opt back in there).
# scripts/chat_with_mcp.py and web/app.py have NO override today - both are
# hardcoded to this constant, so switching it back would require editing
# MODEL in chat_with_mcp.py or adding a model field to web/app.py's
# ChatRequest, not just a runtime flag.
DEFAULT_MODEL = "qwen2.5:3b"

# ":cloud" models proxy through Ollama's hosted service, which rate-limits
# requests - a real 429 hit repeatedly in testing, not hypothetical. A
# purely local model can ALSO return 429 (Ollama itself overloaded by too
# many concurrent requests, or the model still loading) - see
# _rate_limit_message, which reports these two cases differently rather
# than always blaming "the cloud service."
MAX_429_RETRIES = 3
BASE_RETRY_DELAY_SECONDS = 1
MAX_RETRY_DELAY_SECONDS = 30


def chat_completion(messages: list[dict], tools: list[dict], model: str = DEFAULT_MODEL) -> dict:
    """Blocking. Returns the assistant message dict Ollama's /api/chat
    responds with (role/content/tool_calls)."""
    for attempt in range(MAX_429_RETRIES + 1):
        try:
            response = requests.post(
                OLLAMA_URL, json={"model": model, "messages": messages, "tools": tools, "stream": False}, timeout=180
            )
        except requests.exceptions.ConnectionError as e:
            raise ConnectionError(f"Could not reach Ollama at {OLLAMA_URL}. Is it running? (ollama serve). {e}") from e

        if response.status_code == 429 and attempt < MAX_429_RETRIES:
            time.sleep(_retry_delay_seconds(response, attempt))
            continue
        if response.status_code == 429:
            raise ConnectionError(_rate_limit_message(model))
        if response.status_code == 404:
            raise LookupError(f"Ollama doesn't recognize model '{model}'. Pull it with: ollama pull {model}")
        response.raise_for_status()
        return response.json()["message"]


def _rate_limit_message(model: str) -> str:
    """A 429 from Ollama does NOT always mean the cloud proxy is throttling
    - a purely local model can also get a 429 if Ollama itself is
    overloaded (too many concurrent requests - e.g. duplicate/stale server
    processes all calling it at once - or the model still loading). The
    message used to unconditionally blame "the cloud service" even for
    local models, which was actively misleading once qwen2.5:3b (local)
    became the default and someone hit a 429 for an unrelated reason."""
    if model.endswith(":cloud"):
        return (
            f"Ollama's cloud service is rate-limiting requests (HTTP 429) for '{model}' and didn't recover "
            f"after {MAX_429_RETRIES} retries. Wait a bit and try again, or switch to a locally-pulled model "
            "(one without a ':cloud' suffix) to avoid rate limits entirely."
        )
    return (
        f"Ollama returned HTTP 429 for local model '{model}' and didn't recover after {MAX_429_RETRIES} "
        "retries. This isn't the cloud rate limit (that only applies to ':cloud'-suffixed models) - it usually "
        "means Ollama itself is overloaded: too many concurrent requests (check for duplicate/stale server "
        "processes), or the model is still loading. Check `ollama ps` and close any extra processes calling it."
    )


def generate_text(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """One-shot content generation (no tool-calling) - what test_generation.py
    uses to synthesize test file content: a single user message, no tools,
    just the model's raw text reply."""
    message = chat_completion([{"role": "user", "content": prompt}], tools=[], model=model)
    return message.get("content", "") or ""


def _retry_delay_seconds(response: "requests.Response", attempt: int) -> float:
    """Honors the server's Retry-After header if it sent one (parseable as
    seconds - not the HTTP-date form, which is rare for this kind of API
    and not worth the extra parsing), otherwise falls back to exponential
    backoff. Either way, capped so a misbehaving header can't stall a chat
    turn for minutes."""
    retry_after = response.headers.get("Retry-After")
    if retry_after is not None:
        try:
            return min(float(retry_after), MAX_RETRY_DELAY_SECONDS)
        except ValueError:
            pass
    return min(BASE_RETRY_DELAY_SECONDS * (2**attempt), MAX_RETRY_DELAY_SECONDS)
