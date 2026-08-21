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

import os
import time

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"

# Additional providers, alongside Ollama - OpenAI's Chat Completions API
# uses the same tool-calling JSON shape Ollama does (mcp_tools_to_ollama_format's
# output needs no translation), so chat_completion()/generate_text() below
# just dispatch on `provider` rather than needing a parallel call site per
# provider. Picked over provider-specific SDKs to avoid a new dependency
# for what's just a POST - the same "raw requests over an SDK" choice this
# project already made for Ollama itself.
#
# Grok (xAI) is a THIRD provider added the same way, not a new code path:
# xAI documents its API as OpenAI-Chat-Completions-compatible (identical
# request shape, Bearer auth, {"error": {"message","type"}} error body), so
# it shares _openai_compatible_chat_completion below with OpenAI itself
# rather than duplicating the retry/error-handling logic.
#
# Groq is a FOURTH provider, added the same way again - and deliberately
# named PROVIDER_GROQ, distinct from PROVIDER_GROK above, because "Grok"
# (xAI's model) and "Groq" (this one - a separate company hosting OTHER
# vendors' open-weight models, e.g. openai/gpt-oss-120b, at very high
# tokens/sec on their own LPU hardware) are two unrelated services with
# confusingly similar names - confirmed a real source of confusion (an
# XAI_API_KEY got set to a real Groq key, gsk_... prefix, by mistake).
# Groq's API is also OpenAI-Chat-Completions-compatible, so it reuses the
# same shared core as OpenAI/Grok rather than a new implementation.
PROVIDER_OLLAMA = "ollama"
PROVIDER_OPENAI = "openai"
PROVIDER_GROK = "grok"
PROVIDER_GROQ = "groq"
_VALID_PROVIDERS = {PROVIDER_OLLAMA, PROVIDER_OPENAI, PROVIDER_GROK, PROVIDER_GROQ}

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_API_KEY_ENV_VAR = "OPENAI_API_KEY"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"

GROK_CHAT_URL = "https://api.x.ai/v1/chat/completions"
GROK_API_KEY_ENV_VAR = "XAI_API_KEY"
GROK_DEFAULT_MODEL = "grok-4.6"

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_API_KEY_ENV_VAR = "GROQ_API_KEY"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"

# DEFAULT_MODEL: one-shot CONTENT generation, no tool-calling involved
# (llm_client.generate_text, used by test_project's test synthesis).
# qwen2.5:3b is a good trade-off here specifically because that whole
# pipeline validates/runs/self-corrects its output - a bad generation gets
# caught, not silently trusted. Local, so it never hits the cloud rate
# limit. Unaffected by the CHAT_MODEL/CHAT_PROVIDER choice below - test
# generation stays on the free local model by default.
#
# CHAT_MODEL/CHAT_PROVIDER: the interactive tool-calling loop
# (chat_bridge.run_chat_turn, used by scripts/chat_with_mcp.py and
# web/app.py - the model shown in the web UI's header). History: local
# qwen2.5:3b was confirmed unreliable at multi-tool reasoning (looping on
# identical tool calls, wrong-tool selection, empty replies); tried OpenAI
# (gpt-4o-mini) directly, but that account had no billing/credits attached
# (confirmed via a real "insufficient_quota" 429 - see
# llm_client._is_insufficient_quota) - back to Ollama's cloud-proxied
# minimax-m3:cloud, this time after `ollama signin` (its earlier
# persistent rate-limiting was tied to that account not being signed in).
# Needs a working `ollama signin` session on whatever machine runs the
# server, same as any other ':cloud'-suffixed model.
DEFAULT_MODEL = "qwen2.5:3b"
CHAT_MODEL = "minimax-m3:cloud"
CHAT_PROVIDER = PROVIDER_OLLAMA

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


def chat_completion(messages: list[dict], tools: list[dict], model: str = DEFAULT_MODEL, provider: str = PROVIDER_OLLAMA) -> dict:
    """Blocking. Returns the assistant message dict in {role, content,
    tool_calls} shape - the same contract regardless of provider, so
    callers (chat_bridge.py's tool-calling loop, test_generation.py's
    one-shot generation) never need to know which one actually answered."""
    if provider == PROVIDER_OPENAI:
        return _openai_chat_completion(messages, tools, model)
    if provider == PROVIDER_GROK:
        return _grok_chat_completion(messages, tools, model)
    if provider == PROVIDER_GROQ:
        return _groq_chat_completion(messages, tools, model)
    if provider != PROVIDER_OLLAMA:
        raise ValueError(f"Unknown provider '{provider}' - must be one of {sorted(_VALID_PROVIDERS)}")
    return _ollama_chat_completion(messages, tools, model)


def _ollama_chat_completion(messages: list[dict], tools: list[dict], model: str) -> dict:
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

        if response.status_code == 429:
            if attempt < MAX_429_RETRIES and not _is_ollama_quota_exhausted(response):
                time.sleep(_retry_delay_seconds(response, attempt))
                continue
            raise ConnectionError(_rate_limit_message(model, response, attempts_made=attempt))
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


def _ollama_error_detail(response: "requests.Response") -> str | None:
    """Ollama returns a JSON {"error": "..."} body for most failures - a
    real, confirmed case: glm-5.2:cloud returned 403 with body
    {"error": "this model requires a subscription, upgrade for access:
    https://ollama.com/upgrade"}. Returns None if the body isn't that
    expected JSON shape, so callers can fall back to raw response text
    rather than losing the detail."""
    try:
        return response.json().get("error")
    except (ValueError, AttributeError):
        return None


def _http_error_message(model: str, response: "requests.Response") -> str:
    detail = _ollama_error_detail(response) or response.text[:300] or "(no error detail in the response)"
    return f"Ollama returned HTTP {response.status_code} for model '{model}': {detail}"


def _is_ollama_quota_exhausted(response: "requests.Response") -> bool:
    """A hard, non-transient cap - confirmed real body from a genuine
    weekly-limited account: {"error": "you (<user>) have reached your
    weekly usage limit, upgrade for higher limits: https://ollama.com/upgrade"}.
    Unlike a transient overload, retrying can never fix this before the
    limit resets - checked so the retry loop can skip straight to raising
    instead of wasting MAX_429_RETRIES attempts and their backoff delays."""
    detail = (_ollama_error_detail(response) or "").lower()
    return "usage limit" in detail


def _rate_limit_message(model: str, response: "requests.Response | None" = None, attempts_made: int = MAX_429_RETRIES) -> str:
    """A 429 from Ollama does NOT always mean the cloud proxy is throttling
    - a purely local model can also get a 429 if Ollama itself is
    overloaded (too many concurrent requests - e.g. duplicate/stale server
    processes all calling it at once - or the model still loading). The
    message used to unconditionally blame "the cloud service" even for
    local models, which was actively misleading once qwen2.5:3b (local)
    became the default and someone hit a 429 for an unrelated reason.

    `response`, when given, is used to surface Ollama's own real error
    detail (e.g. the weekly-quota message above) instead of a fully generic
    message - and to give accurate quota-specific advice instead of "wait a
    bit and try again", which is actively wrong for a weekly cap."""
    detail = _ollama_error_detail(response) if response is not None else None
    retry_note = f"after {attempts_made} retr{'y' if attempts_made == 1 else 'ies'}" if attempts_made else "on the first attempt"

    if model.endswith(":cloud"):
        base = f"Ollama's cloud service is rate-limiting requests (HTTP 429) for '{model}', {retry_note}"
        if detail:
            base += f": {detail}"
        if response is not None and _is_ollama_quota_exhausted(response):
            return f"{base}\nThis is a hard usage cap, not a transient limit - waiting briefly won't help. Wait for it to reset, upgrade at https://ollama.com/upgrade, or switch to a locally-pulled model (one without a ':cloud' suffix) to avoid it entirely."
        return f"{base}. Wait a bit and try again, or switch to a locally-pulled model (one without a ':cloud' suffix) to avoid rate limits entirely."

    base = f"Ollama returned HTTP 429 for local model '{model}', {retry_note}"
    if detail:
        base += f": {detail}"
    return (
        f"{base}. This isn't the cloud rate limit (that only applies to ':cloud'-suffixed models) - it usually "
        "means Ollama itself is overloaded: too many concurrent requests (check for duplicate/stale server "
        "processes), or the model is still loading. Check `ollama ps` and close any extra processes calling it."
    )


def _openai_chat_completion(messages: list[dict], tools: list[dict], model: str) -> dict:
    return _openai_compatible_chat_completion(
        messages, tools, model,
        provider=PROVIDER_OPENAI, url=OPENAI_CHAT_URL, api_key_env_var=OPENAI_API_KEY_ENV_VAR,
        display_name="OpenAI", signup_url="https://platform.openai.com/api-keys",
        billing_url="https://platform.openai.com/account/billing",
        limits_url="https://platform.openai.com/account/limits",
    )


def _grok_chat_completion(messages: list[dict], tools: list[dict], model: str) -> dict:
    return _openai_compatible_chat_completion(
        messages, tools, model,
        provider=PROVIDER_GROK, url=GROK_CHAT_URL, api_key_env_var=GROK_API_KEY_ENV_VAR,
        display_name="Grok", signup_url="https://console.x.ai",
        billing_url="https://console.x.ai", limits_url="https://console.x.ai",
    )


def _groq_chat_completion(messages: list[dict], tools: list[dict], model: str) -> dict:
    return _openai_compatible_chat_completion(
        messages, tools, model,
        provider=PROVIDER_GROQ, url=GROQ_CHAT_URL, api_key_env_var=GROQ_API_KEY_ENV_VAR,
        display_name="Groq", signup_url="https://console.groq.com/keys",
        billing_url="https://console.groq.com/settings/billing", limits_url="https://console.groq.com/settings/limits",
    )


def _openai_compatible_chat_completion(
    messages: list[dict], tools: list[dict], model: str, *,
    provider: str, url: str, api_key_env_var: str, display_name: str, signup_url: str, billing_url: str, limits_url: str,
) -> dict:
    """Shared retry/error-handling core for any provider whose API is
    OpenAI-Chat-Completions-compatible (OpenAI, Grok/xAI, Groq - all three
    documented as using the identical {"model","messages","tools"} request
    shape, Bearer auth, and {"error": {"message","type"}} error body). A
    future additional provider only needs its own url/key/model constants
    and a thin wrapper like _openai_chat_completion/_grok_chat_completion/
    _groq_chat_completion above, not a new retry implementation."""
    api_key = os.environ.get(api_key_env_var)
    if not api_key:
        raise ConnectionError(
            f"The {api_key_env_var} environment variable is not set. Get an API key from "
            f"{signup_url} and set {api_key_env_var} before using provider='{provider}'."
        )
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {"model": model, "messages": messages}
    if tools:
        payload["tools"] = tools

    for attempt in range(MAX_429_RETRIES + 1):
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.exceptions.ConnectionError as e:
            raise ConnectionError(f"Could not reach {display_name}'s API at {url}. {e}") from e
        except requests.exceptions.Timeout as e:
            raise ConnectionError(f"{display_name} didn't respond within {REQUEST_TIMEOUT_SECONDS}s for model '{model}'.") from e

        if response.status_code == 429:
            if attempt < MAX_429_RETRIES and not _is_insufficient_quota(response):
                time.sleep(_retry_delay_seconds(response, attempt))
                continue
            raise ConnectionError(
                _openai_compatible_429_message(display_name, model, response, attempts_made=attempt, billing_url=billing_url, limits_url=limits_url)
            )
        if response.status_code == 401:
            raise ConnectionError(
                f"{display_name} rejected the {api_key_env_var} (HTTP 401) - check that it's valid and not expired."
            )
        if response.status_code == 404:
            raise LookupError(f"{display_name} doesn't recognize model '{model}'.")
        if response.status_code >= 400:
            raise ConnectionError(_openai_compatible_http_error_message(display_name, model, response))
        return response.json()["choices"][0]["message"]


def _openai_compatible_error_body(response: "requests.Response") -> dict:
    """The shared error shape across OpenAI-compatible providers:
    {"error": {"message": ..., "type": ...}} - different from Ollama's flat
    {"error": "..."}. Returns {} if the body isn't that expected JSON
    shape, so callers never have to special-case a malformed/empty
    response."""
    try:
        error = response.json().get("error")
        return error if isinstance(error, dict) else {}
    except (ValueError, AttributeError):
        return {}


def _openai_compatible_http_error_message(display_name: str, model: str, response: "requests.Response") -> str:
    """Mirrors _http_error_message's "surface the real detail, fall back to
    raw text" pattern rather than reusing it directly, since the body shape
    differs from Ollama's."""
    detail = _openai_compatible_error_body(response).get("message")
    detail = detail or response.text[:300] or "(no error detail in the response)"
    return f"{display_name} returned HTTP {response.status_code} for model '{model}': {detail}"


def _is_insufficient_quota(response: "requests.Response") -> bool:
    """"insufficient_quota" (no credits/payment method on the account) is a
    429 that retrying can NEVER fix, unlike a genuine too-many-requests
    limit - checked so the retry loop can skip straight to raising instead
    of wasting MAX_429_RETRIES attempts (and their backoff delays) on
    something no amount of waiting resolves. Confirmed against OpenAI's own
    documented error shape; Grok's is the same family of API so reuses the
    identical check rather than a provider-specific one."""
    error = _openai_compatible_error_body(response)
    error_type = error.get("type") or error.get("code") or ""
    return "quota" in error_type or "insufficient_quota" in (error.get("message") or "")


def _openai_compatible_429_message(
    display_name: str, model: str, response: "requests.Response", attempts_made: int, billing_url: str, limits_url: str
) -> str:
    """A 429 means two VERY different things depending on error.type/
    error.code, confirmed via OpenAI's own documented error shapes -
    conflating them wastes a user's time chasing the wrong fix:
    - insufficient_quota: no credits/payment method on the account - no
      amount of waiting or retrying fixes this, it needs billing set up.
      Raised immediately, without wasting retries (see _is_insufficient_quota).
    - anything else (e.g. "requests"/"tokens" rate limit types): a genuine
      too-many-requests-per-minute limit - waiting/retrying or a higher
      usage tier fixes this."""
    error = _openai_compatible_error_body(response)
    retry_note = f"after {attempts_made} retr{'y' if attempts_made == 1 else 'ies'}" if attempts_made else "on the first attempt"
    base = f"{display_name} is rate-limiting requests (HTTP 429) for model '{model}', {retry_note}"
    if error.get("message"):
        base += f": {error['message']}"
    if _is_insufficient_quota(response):
        return (
            f"{base}\nThis looks like a BILLING issue, not a rate limit - your {display_name} account has no "
            f"credits/payment method attached. Add one at {billing_url} - waiting and retrying will not fix this."
        )
    return f"{base}\nWait a bit and try again, or check your usage tier/limits at {limits_url}."


def generate_text(prompt: str, model: str = DEFAULT_MODEL, provider: str = PROVIDER_OLLAMA) -> str:
    """One-shot content generation (no tool-calling) - what test_generation.py
    uses to synthesize test file content: a single user message, no tools,
    just the model's raw text reply."""
    message = chat_completion([{"role": "user", "content": prompt}], tools=[], model=model, provider=provider)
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
