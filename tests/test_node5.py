"""Tests for Node 5, research_execution.

Node 5 makes no LLM call, so there is no gateway to fake here.
What is under test is deterministic: the query it builds, the
lineage tags it attaches, which methods it researches on a
loop-back, and the loop counter. The stub fetcher is exercised
directly, and one test proves the fetcher is a clean swap point by
monkeypatching it.
"""

from __future__ import annotations

from typing import Any

import pytest

from strategy_engine.nodes import research_execution as mod
from strategy_engine.nodes.research_execution import research_execution


# -- Helpers --------------------------------------------------


def _chain() -> list[dict[str, Any]]:
    """A realistic Node 4 chain: two spine, one blind spot."""
    return [
        {
            "method_id": "value_chain",
            "name": "Value Chain Analysis",
            "slot": "spine",
            "target_hypothesis_id": "H1",
        },
        {
            "method_id": "jtbd",
            "name": "Jobs-to-be-Done",
            "slot": "spine",
            "target_hypothesis_id": "H1",
        },
        {
            "method_id": "competitive_landscape",
            "name": "Competitive Landscape Mapping",
            "slot": "blind_spot",
            "target_hypothesis_id": "H2",
        },
    ]


def _register() -> list[dict[str, Any]]:
    return [
        {"id": "H1", "text": "price is the main switch driver"},
        {"id": "H2", "text": "cert delay is the real bottleneck"},
    ]


def _state(iteration: int = 0) -> dict[str, Any]:
    return {
        "method_chain": _chain(),
        "hypotheses": _register(),
        "research_plan": {"evidence_threshold": "HIGH"},
        "research_iteration": iteration,
    }


# -- First pass: acquisition and lineage ----------------------


def test_first_pass_researches_all_methods():
    out = research_execution(_state(iteration=0))
    researched = out["audit_log"][0]["methods_researched"]
    assert researched == [
        "value_chain",
        "jtbd",
        "competitive_landscape",
    ]


def test_sources_carry_full_lineage_tags():
    out = research_execution(_state(iteration=0))
    src = out["sources"][0]
    for key in (
        "id",
        "url",
        "title",
        "query",
        "method_id",
        "target_hypothesis_id",
        "slot",
        "research_iteration",
    ):
        assert key in src, f"missing lineage tag {key!r}"


def test_query_is_deterministic_and_hypothesis_focused():
    out1 = research_execution(_state(iteration=0))
    out2 = research_execution(_state(iteration=0))
    q1 = out1["audit_log"][0]["per_method"][0]["query"]
    q2 = out2["audit_log"][0]["per_method"][0]["query"]
    assert q1 == q2  # same input -> same query
    # Query names the method and targets the hypothesis text.
    assert "Value Chain" in q1
    assert "price is the main switch driver" in q1


def test_blind_spot_source_tagged_to_its_own_hypothesis():
    out = research_execution(_state(iteration=0))
    bs = [s for s in out["sources"] if s["slot"] == "blind_spot"]
    assert bs
    # Blind-spot evidence must hang off H2, never H1.
    assert all(s["target_hypothesis_id"] == "H2" for s in bs)


def test_spine_and_blind_spot_evidence_do_not_mix():
    out = research_execution(_state(iteration=0))
    spine = {
        s["target_hypothesis_id"]
        for s in out["sources"]
        if s["slot"] == "spine"
    }
    blind = {
        s["target_hypothesis_id"]
        for s in out["sources"]
        if s["slot"] == "blind_spot"
    }
    assert spine == {"H1"}
    assert blind == {"H2"}
    assert not (spine & blind)


# -- Loop counter and loop-back scope -------------------------


def test_counter_increments_explicitly():
    out = research_execution(_state(iteration=0))
    assert out["research_iteration"] == 1
    out2 = research_execution(_state(iteration=1))
    assert out2["research_iteration"] == 2


def test_loop_back_researches_spine_only():
    # iteration starts at 1 -> this pass is 2 (a loop-back).
    out = research_execution(_state(iteration=1))
    researched = out["audit_log"][0]["methods_researched"]
    assert "competitive_landscape" not in researched
    assert researched == ["value_chain", "jtbd"]
    assert out["audit_log"][0]["first_pass"] is False


def test_source_ids_are_unique_across_a_pass():
    out = research_execution(_state(iteration=0))
    ids = [s["id"] for s in out["sources"]]
    assert len(ids) == len(set(ids))


# -- Fail-loud ------------------------------------------------


def test_no_method_chain_fails_loud():
    state = _state()
    state["method_chain"] = []
    with pytest.raises(RuntimeError, match="no method_chain"):
        research_execution(state)


# -- Swap point: the fetcher is cleanly replaceable -----------


def test_fetcher_is_a_single_swap_point(monkeypatch):
    """A replacement fetcher flows through with no other change.

    Proves Node 5's contract with the fetcher is just the result
    shape: swap in a different source and the loop, tagging, and
    counter all still work, so a real API drops in here.
    """

    def _fake_fetch(query: str):
        return [
            {"url": "https://real.example/x", "title": "Real hit"}
        ]

    monkeypatch.setattr(mod, "_fetch_sources", _fake_fetch)
    out = research_execution(_state(iteration=0))
    assert out["sources"]
    assert all(
        s["url"] == "https://real.example/x" for s in out["sources"]
    )
    # Lineage tagging still applied to the swapped-in results.
    assert all(
        "target_hypothesis_id" in s for s in out["sources"]
    )


def test_fetcher_results_missing_fields_are_dropped(monkeypatch):
    """A result without url/title is skipped, not tagged blank."""

    def _fake_fetch(query: str):
        return [
            {"url": "", "title": "no url"},
            {"url": "https://ok.example", "title": "good"},
        ]

    monkeypatch.setattr(mod, "_fetch_sources", _fake_fetch)
    out = research_execution(_state(iteration=0))
    assert all(s["url"] for s in out["sources"])


# -- Research mode declaration --------------------------------


def test_research_mode_declared_placeholder(monkeypatch):
    # This build fetches stubs, so the node declares the run a
    # PLACEHOLDER: downstream must not treat it as real evidence.
    from strategy_engine.nodes.research_execution import (
        RESEARCH_MODE,
        research_execution,
    )

    out = research_execution(_state())
    assert out["research_mode"] == "PLACEHOLDER"
    assert RESEARCH_MODE == "PLACEHOLDER"
