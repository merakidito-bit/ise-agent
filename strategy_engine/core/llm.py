"""Single LLM gateway for the whole engine.

Every node that needs the language model calls ``call_llm`` here
and nowhere else. Centralising the calls gives us one place to
attach three layers of accounting (the "3-way log"):

1. Detailed trace -- LangSmith. When a LangSmith key is present
   and tracing is on, every call's prompt, response, token counts,
   latency, and model are captured automatically for debugging and
   audit. This is the rich record the reviewer asked us to keep.
   With no key it is a clean no-op, so local runs cost nothing.
2. Summary line -- returned on each result as ``audit_entry`` so a
   node can append one compact dict (node, purpose, tokens, cost)
   to the run's ``audit_log``. This keeps run lineage in state
   without bloating it with full prompts.
3. Live counter -- a module-level running total of tokens and cost
   for real-time monitoring in the UI via ``get_usage``.

Provider is OpenRouter, reached through the OpenAI SDK by pointing
its ``base_url`` at OpenRouter. The model comes from ``LLM_MODEL``
in the environment unless a call overrides it.

Cost is estimated from a local price table. If a model is not in
the table the token counts are still recorded and cost is left as
``None`` -- cost is advisory and never drives engine behaviour, so
a missing price degrades gracefully rather than failing loud. A
missing API key or a failed API call, by contrast, fails loud.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Local price table, USD per 1,000,000 tokens (input, output).
# Model IDs are the exact OpenRouter slugs (dot notation, e.g.
# "claude-sonnet-4.6", not "claude-sonnet-4-6"). Prices verified
# on OpenRouter 2026-08-17; maintained by hand, so update when
# OpenRouter changes pricing. Unknown models fall through to
# cost = None (tokens still count).
#
# Sprint 3 uses Sonnet 4.6 as the default reasoning model across
# Nodes 1-7 and Haiku 4.5 for cheap utility work. Opus is not used
# in Sprint 3; it is listed only for a possible future escalation
# / second-opinion path, and its slug must be re-verified before
# any real call.
PRICE_PER_1M: dict[str, tuple[float, float]] = {
    "anthropic/claude-sonnet-4.6": (3.00, 15.00),
    "anthropic/claude-haiku-4.5": (1.00, 5.00),
    "anthropic/claude-opus-4.5": (5.00, 25.00),  # future only
}

# -- Module-level live counter (layer 3) ---------------------
_usage_lock = threading.Lock()
_usage_total: dict[str, float] = {
    "calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    "cost_usd": 0.0,
}


def _tracing_enabled() -> bool:
    """True only when LangSmith is keyed and tracing is on.

    Gating on both prevents the "tracing on but no key" case from
    emitting warnings on every call. When False the call runs
    untraced.
    """
    flag = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    keyed = bool(os.getenv("LANGSMITH_API_KEY"))
    return flag and keyed


def _maybe_traceable(fn: Any) -> Any:
    """Wrap ``fn`` with LangSmith tracing when it is enabled.

    Returns the function unchanged when tracing is off, so import
    and calls never depend on LangSmith being installed or keyed.
    """
    if not _tracing_enabled():
        return fn
    try:
        from langsmith import traceable
    except ImportError:
        return fn
    return traceable(name="call_llm")(fn)


def estimate_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float | None:
    """Estimate call cost in USD from the local price table.

    Returns ``None`` for a model absent from the table. Cost is
    advisory only, so an unknown model is not an error.
    """
    price = PRICE_PER_1M.get(model)
    if price is None:
        return None
    in_rate, out_rate = price
    return (
        prompt_tokens / 1_000_000 * in_rate
        + completion_tokens / 1_000_000 * out_rate
    )


@dataclass
class LLMResult:
    """One gateway call's output plus its accounting.

    ``text`` is the model's message content. ``usage`` holds the
    token counts. ``cost_usd`` is the estimate or ``None``. The
    ``audit_entry`` is the compact summary a node appends to the
    run audit log (layer 2).
    """

    text: str
    model: str
    usage: dict[str, int]
    cost_usd: float | None
    audit_entry: dict[str, Any] = field(default_factory=dict)


def get_usage() -> dict[str, float]:
    """Return a copy of the cumulative usage counter (layer 3)."""
    with _usage_lock:
        return dict(_usage_total)


def reset_usage() -> None:
    """Zero the cumulative usage counter (e.g. between runs)."""
    with _usage_lock:
        for key in _usage_total:
            _usage_total[key] = 0 if key != "cost_usd" else 0.0


def format_usage() -> str:
    """One-line human-readable snapshot for UI monitoring."""
    u = get_usage()
    cost = f"${u['cost_usd']:.4f}"
    return (
        f"{int(u['calls'])} calls | "
        f"{int(u['total_tokens'])} tok | {cost}"
    )


def _record_usage(
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float | None,
) -> None:
    """Add one call's counts to the live counter."""
    with _usage_lock:
        _usage_total["calls"] += 1
        _usage_total["prompt_tokens"] += prompt_tokens
        _usage_total["completion_tokens"] += completion_tokens
        _usage_total["total_tokens"] += prompt_tokens + completion_tokens
        if cost_usd is not None:
            _usage_total["cost_usd"] += cost_usd


_client: Any = None


def _get_client() -> Any:
    """Build the OpenRouter client lazily, failing loud on no key.

    The client is created on first use, not at import, so nodes
    can import this module without a key present. A missing key
    when a call is actually made is a hard error.
    """
    global _client
    if _client is not None:
        return _client
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to "
            ".env and fill it in before calling the LLM."
        )
    from openai import OpenAI

    _client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
    return _client


def _call(
    messages: list[dict[str, str]],
    model: str,
    **kwargs: Any,
) -> Any:
    """Make the raw provider call. Wrapped for optional tracing."""
    client = _get_client()
    return client.chat.completions.create(
        model=model, messages=messages, **kwargs
    )


def call_llm(
    messages: list[dict[str, str]],
    *,
    purpose: str,
    node: str = "",
    model: str | None = None,
    **kwargs: Any,
) -> LLMResult:
    """Call the language model through the single gateway.

    This is the one entry point every node uses. ``purpose`` and
    ``node`` are labels that travel into the audit entry so the
    run log says which node called the model and why.

    ``model`` overrides the ``LLM_MODEL`` environment default.
    Extra keyword arguments (temperature, max_tokens, and so on)
    pass straight through to the provider.

    Fails loud: a missing key or a provider error raises rather
    than returning a silent default. Cost estimation, by contrast,
    degrades to ``None`` for an unpriced model.
    """
    chosen = model or os.getenv("LLM_MODEL")
    if not chosen:
        raise RuntimeError(
            "No model given and LLM_MODEL is not set in the "
            "environment."
        )

    traced_call = _maybe_traceable(_call)
    try:
        response = traced_call(messages, chosen, **kwargs)
    except Exception as exc:  # noqa: BLE001 - re-raised loudly
        raise RuntimeError(
            f"LLM call failed (node={node!r}, purpose={purpose!r}, "
            f"model={chosen!r}): {exc}"
        ) from exc

    text = response.choices[0].message.content or ""
    usage_obj = response.usage
    prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0))
    completion_tokens = int(
        getattr(usage_obj, "completion_tokens", 0)
    )
    used_model = getattr(response, "model", chosen)
    cost = estimate_cost(
        used_model, prompt_tokens, completion_tokens
    )
    _record_usage(prompt_tokens, completion_tokens, cost)

    audit_entry = {
        "type": "llm_call",
        "node": node,
        "purpose": purpose,
        "model": used_model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cost_usd": cost,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    return LLMResult(
        text=text,
        model=used_model,
        usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        cost_usd=cost,
        audit_entry=audit_entry,
    )
