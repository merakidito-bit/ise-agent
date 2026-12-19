"""Tests for the LLM gateway (0c).

No network: a fake client is injected so calls are deterministic.
Run with: uv run pytest tests/test_llm.py -v
"""

import types

import pytest

from strategy_engine.core import llm


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Give each test a clean, key-free environment by default."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    llm._client = None
    llm.reset_usage()


def _fake_client(prompt_tokens=100, completion_tokens=50,
                 model="anthropic/claude-sonnet-4.6",
                 content="hello"):
    resp = types.SimpleNamespace(
        choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=content))],
        usage=types.SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens),
        model=model,
    )
    client = types.SimpleNamespace()
    client.chat = types.SimpleNamespace()
    client.chat.completions = types.SimpleNamespace(
        create=lambda **kw: resp)
    return client


def test_missing_api_key_fails_loud():
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        llm.call_llm(
            [{"role": "user", "content": "hi"}],
            purpose="t", model="anthropic/claude-sonnet-4.6",
        )


def test_tracing_disabled_without_key():
    assert llm._tracing_enabled() is False


def test_cost_known_model():
    cost = llm.estimate_cost(
        "anthropic/claude-sonnet-4.6", 30000, 8000)
    assert abs(cost - (30000 / 1e6 * 3.0 + 8000 / 1e6 * 15.0)) < 1e-9


def test_cost_unknown_model_is_none():
    assert llm.estimate_cost("mystery/model", 1000, 1000) is None


def test_wrong_slug_hyphen_is_none():
    """A hyphen slug is not in the table -> cost None (graceful)."""
    assert llm.estimate_cost(
        "anthropic/claude-sonnet-4-6", 1000, 1000) is None


def test_full_call_via_fake_client(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "anthropic/claude-sonnet-4.6")
    llm._client = _fake_client()

    res = llm.call_llm(
        [{"role": "user", "content": "hi"}],
        purpose="classify_input", node="decision_context",
    )

    assert res.text == "hello"
    assert res.usage["total_tokens"] == 150
    assert res.cost_usd == pytest.approx(
        100 / 1e6 * 3.0 + 50 / 1e6 * 15.0)


def test_audit_entry_shape(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "anthropic/claude-sonnet-4.6")
    llm._client = _fake_client()

    res = llm.call_llm(
        [{"role": "user", "content": "hi"}],
        purpose="p", node="n",
    )

    for key in ["type", "node", "purpose", "model",
                "prompt_tokens", "completion_tokens",
                "total_tokens", "cost_usd", "ts"]:
        assert key in res.audit_entry


def test_live_counter_accumulates(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "anthropic/claude-sonnet-4.6")
    llm._client = _fake_client()

    llm.call_llm([{"role": "user", "content": "1"}], purpose="p")
    llm.call_llm([{"role": "user", "content": "2"}], purpose="p")

    usage = llm.get_usage()
    assert usage["calls"] == 2
    assert usage["total_tokens"] == 300


def test_no_model_fails_loud(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    llm._client = _fake_client()
    with pytest.raises(RuntimeError, match="LLM_MODEL"):
        llm.call_llm(
            [{"role": "user", "content": "hi"}], purpose="p")
