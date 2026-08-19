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

# DEFAULT_MODEL: one-shot CONTENT generation, no tool-calling involved
# (llm_client.generate_text, used by test_project's test synthesis).
# qwen2.5:3b is a good trade-off here specifically because that whole
# pipeline validates/runs/self-corrects its output - a bad generation gets
# caught, not silently trusted. Local, so it never hits the cloud rate
# limit.
#
# CHAT_MODEL: the interactive tool-calling loop (chat_bridge.run_chat_turn,
# used by scripts/chat_with_mcp.py and web/app.py). qwen2.5:3b was tried
# here multiple times and confirmed unreliable at multi-tool reasoning
# (looping on identical tool calls, picking github_write_file over
# register_project for a plain registration request, empty replies on
# GitHub-issue-creation requests) - back to minimax-m3:cloud, confirmed
# live and working (no rate limit) as of the account/session troubleshooting
# just before this.
DEFAULT_MODEL = "qwen2.5:3b"
CHAT_MODEL = "minimax-m3:cloud"

# ":cloud" models proxy through Ollama's hosted service, which rate-limits
# requests - a real 429 hit repeatedly in testing, not hypothetical. A
# purely local model can ALSO return 429 (Ollama itself overloaded by too
# many concurrent requests, or the model still loading) - see
# _rate_limit_message, which reports these two cases differently rather
# than always blaming "the cloud service."
MAX_429_RETRIES = 3
BASE_RETRY_DELAY_SECONDS = 1
MAX_RETRY_DELAY_SECONDS = 30

# A CPU-only local model (confirmed via `ollama ps` showing "100% CPU", no
# GPU) processing the full tool schema (71 tools in this project) can
# genuinely take minutes, not seconds - this isn't a hang, just slow
# inference. 300s gives that realistic headroom before giving up.
REQUEST_TIMEOUT_SECONDS = 300


def chat_completion(messages: list[dict], tools: list[dict], model: str = DEFAULT_MODEL) -> dict:
    """Blocking. Returns the assistant message dict Ollama's /api/chat
    responds with (role/content/tool_calls)."""
    payload = {"model": model, "messages": messages, "tools": tools, "stream": False}

    for attempt in range(MAX_429_RETRIES + 1):
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.exceptions.ConnectionError as e:
            raise ConnectionError(f"Could not reach Ollama at {OLLAMA_URL}. Is it running? (ollama serve). {e}") from e
        except requests.exceptions.Timeout as e:
            # A real, previously-unhandled bug: ReadTimeout is NOT a
            # ConnectionError subclass in the `requests` library, so this
            # used to propagate as a raw, uncaught exception all the way to
            # the web UI, which rendered it as a silent "(no reply)" - no
            # error shown, no clue what happened. Now it's an honest,
            # explained ConnectionError like every other failure mode here.
            raise ConnectionError(
                f"Ollama didn't respond within {REQUEST_TIMEOUT_SECONDS}s for model '{model}' "
                f"({len(tools)} tool(s) in context). This usually means slow CPU-only inference for a "
                "model this size (check `ollama ps` - if it shows '100% CPU', there's no GPU acceleration "
                "helping here), not a connectivity problem. Wait for the current request to finish before "
                "retrying, or use a smaller/faster model if this keeps happening."
            ) from e

        if response.status_code == 429 and attempt < MAX_429_RETRIES:
            time.sleep(_retry_delay_seconds(response, attempt))
            continue
        if response.status_code == 429:
            raise ConnectionError(_rate_limit_message(model))
        if response.status_code == 404:
            raise LookupError(f"Ollama doesn't recognize model '{model}'. Pull it with: ollama pull {model}")
        if response.status_code >= 400:
            # A real, confirmed bug (same class as the ReadTimeout one
            # above): response.raise_for_status() raises a generic
            # requests.exceptions.HTTPError that isn't caught anywhere up
            # the stack (web/app.py only catches ConnectionError/LookupError),
            # so it used to propagate as a raw 500 in the web UI - hiding
            # Ollama's own, actually useful error message (e.g. "this model
            # requires a subscription, upgrade for access: ...", the real
            # cause of a confirmed 403 for a cloud model this account isn't
            # subscribed to). Surface that message instead of hiding it.
            raise ConnectionError(_http_error_message(model, response))
        return response.json()["message"]


def _http_error_message(model: str, response: "requests.Response") -> str:
    """Ollama returns a JSON {"error": "..."} body for most failures - a
    real, confirmed case: glm-5.2:cloud returned 403 with body
    {"error": "this model requires a subscription, upgrade for access:
    https://ollama.com/upgrade"}. Falls back to raw response text if the
    body isn't the expected JSON shape, so this never raises a LESS
    informative error than what raise_for_status() would have given."""
    try:
        detail = response.json().get("error")
    except (ValueError, AttributeError):
        detail = None
    detail = detail or response.text[:300] or "(no error detail in the response)"
    return f"Ollama returned HTTP {response.status_code} for model '{model}': {detail}"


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
