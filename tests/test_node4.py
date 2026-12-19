"""Tests for Node 4, the analytical method router.

The model call is faked, so these tests exercise the real routing
code -- slot allocation, blind-spot selection, registry
resolution, evidence threshold, and route confidence -- without a
network call. The fake gateway returns a chosen-methods JSON the
test controls, mirroring how Node 3's tests fake their gateway.

Each test builds a realistic Node 3 register (the dict shape Node
3 actually writes to state, via the ledger model's json dump) and
asserts on what the router produces.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from strategy_engine.models.ledger import (
    Hypothesis,
    HypothesisOrigin,
)
from strategy_engine.nodes import analytical_router as mod
from strategy_engine.nodes.analytical_router import analytical_router


# -- Fixtures and helpers -------------------------------------


def _register(
    primary_text: str = "price is the main reason buyers switch",
    n_blind: int = 2,
) -> list[dict[str, Any]]:
    """Build a register dict list exactly as Node 3 writes it."""
    hyps = [
        Hypothesis(
            id="H1",
            run_id="r",
            text=primary_text,
            origin=HypothesisOrigin.FOUNDER,
            is_primary=True,
        )
    ]
    cats = [
        "missing_actor",
        "hidden_weak_link",
        "second_order_effect",
    ]
    for i in range(n_blind):
        hyps.append(
            Hypothesis(
                id=f"H{2 + i}",
                run_id="r",
                text=f"blind spot number {i} about the market",
                origin=HypothesisOrigin.AGENT,
                parent_ref="H1",
                blind_spot_category=cats[i],
            )
        )
    hyps.append(
        Hypothesis(
            id=f"H{2 + n_blind}",
            run_id="r",
            text="trust and traceability drive switching, not price",
            origin=HypothesisOrigin.COUNTER,
            parent_ref="H1",
        )
    )
    return [h.model_dump(mode="json") for h in hyps]


class _FakeResult:
    """Stand-in for llm.LLMResult with just what Node 4 reads."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.text = json.dumps(payload)
        self.audit_entry = {"type": "llm_call", "node": "test"}


@pytest.fixture
def fake_llm(monkeypatch):
    """Patch the gateway to return a controllable chosen-JSON.

    The returned closure lets a test set the payload the fake
    model will "reply" with, so each test drives the router with a
    specific method choice.
    """

    holder: dict[str, Any] = {"payload": {}}

    def _fake_call_llm(*args, **kwargs):
        return _FakeResult(holder["payload"])

    monkeypatch.setattr(mod.llm, "call_llm", _fake_call_llm)

    def _set(payload: dict[str, Any]) -> None:
        holder["payload"] = payload

    return _set


def _state(register: list[dict[str, Any]], ctx=None) -> dict[str, Any]:
    """Wrap a register and framing into the node's input state."""
    return {
        "hypotheses": register,
        "decision_context": ctx or {},
    }


# -- Chain shape and slots ------------------------------------


def test_chain_has_spine_and_blind_spot_slots(fake_llm):
    fake_llm(
        {
            "spine_methods": ["value_chain", "jtbd"],
            "blind_spot_method": "competitive_landscape",
            "why": {
                "value_chain": "maps the switching activity",
                "jtbd": "surfaces the real job",
                "competitive_landscape": "checks rivals",
            },
        }
    )
    out = analytical_router(_state(_register()))
    chain = out["method_chain"]

    assert len(chain) == 3
    slots = [c["slot"] for c in chain]
    assert slots == ["spine", "spine", "blind_spot"]


def test_spine_capped_at_two(fake_llm):
    fake_llm(
        {
            "spine_methods": [
                "value_chain",
                "jtbd",
                "pestle",  # third spine must be dropped
            ],
            "blind_spot_method": "competitive_landscape",
            "why": {},
        }
    )
    out = analytical_router(_state(_register()))
    spine = [c for c in out["method_chain"] if c["slot"] == "spine"]
    assert len(spine) == 2
    assert len(out["method_chain"]) <= mod.MAX_CHAIN


def test_spine_targets_primary_blindspot_targets_investigated(
    fake_llm,
):
    fake_llm(
        {
            "spine_methods": ["value_chain"],
            "blind_spot_method": "competitive_landscape",
            "why": {},
        }
    )
    reg = _register(n_blind=2)
    out = analytical_router(_state(reg))
    spine = [c for c in out["method_chain"] if c["slot"] == "spine"]
    blind = [
        c for c in out["method_chain"] if c["slot"] == "blind_spot"
    ]
    assert spine[0]["target_hypothesis_id"] == "H1"
    # Top-priority blind spot is H2 (first agent in register).
    assert blind[0]["target_hypothesis_id"] == "H2"


# -- Blind-spot selection (Fork 1) ----------------------------


def test_investigates_top_priority_blind_spot_only(fake_llm):
    fake_llm(
        {
            "spine_methods": ["value_chain"],
            "blind_spot_method": "competitive_landscape",
            "why": {},
        }
    )
    reg = _register(n_blind=3)
    out = analytical_router(_state(reg))
    disp = out["audit_log"][1]["blind_spot_disposition"]
    assert disp["investigated"] == "H2"
    assert disp["reported_only"] == ["H3", "H4"]


def test_no_blind_spot_yields_spine_only_chain(fake_llm):
    fake_llm(
        {
            "spine_methods": ["value_chain", "jtbd"],
            "blind_spot_method": None,
            "why": {},
        }
    )
    reg = _register(n_blind=0)
    out = analytical_router(_state(reg))
    slots = [c["slot"] for c in out["method_chain"]]
    assert "blind_spot" not in slots
    disp = out["audit_log"][1]["blind_spot_disposition"]
    assert disp["investigated"] is None
    assert disp["reported_only"] == []


# -- Registry resolution (Fork 2) -----------------------------


def test_chain_item_carries_static_spec_from_registry(fake_llm):
    fake_llm(
        {
            "spine_methods": ["unit_economics"],
            "blind_spot_method": None,
            "why": {"unit_economics": "tests the margin claim"},
        }
    )
    reg = _register(n_blind=0)
    out = analytical_router(_state(reg))
    item = out["method_chain"][0]
    assert item["method_id"] == "unit_economics"
    assert item["execution_mode"] == "quantitative_model"
    assert (
        item["expected_analytical_artifact"]
        == "contribution_margin_table"
    )
    assert item["fallback_if_inputs_insufficient"] == (
        "sensitivity_analysis"
    )
    assert item["why_this_method"] == "tests the margin claim"


def test_unknown_method_fails_loud(fake_llm):
    fake_llm(
        {
            "spine_methods": ["not_a_real_method"],
            "blind_spot_method": None,
            "why": {},
        }
    )
    with pytest.raises(RuntimeError, match="unknown method"):
        analytical_router(_state(_register(n_blind=0)))


def test_missing_spine_fails_loud(fake_llm):
    fake_llm(
        {
            "spine_methods": [],
            "blind_spot_method": None,
            "why": {},
        }
    )
    with pytest.raises(RuntimeError, match="no spine method"):
        analytical_router(_state(_register(n_blind=0)))


def test_blind_spot_selected_but_no_method_fails_loud(fake_llm):
    fake_llm(
        {
            "spine_methods": ["value_chain"],
            "blind_spot_method": None,  # but a blind spot exists
            "why": {},
        }
    )
    with pytest.raises(RuntimeError, match="chose no method"):
        analytical_router(_state(_register(n_blind=2)))


# -- Evidence threshold ---------------------------------------


def test_threshold_high_on_hard_to_reverse(fake_llm):
    fake_llm(
        {
            "spine_methods": ["value_chain"],
            "blind_spot_method": None,
            "why": {},
        }
    )
    ctx = {"impact": "high", "reversibility": "low"}
    out = analytical_router(_state(_register(n_blind=0), ctx))
    assert out["research_plan"]["evidence_threshold"] == "HIGH"


def test_threshold_low_on_minor_reversible(fake_llm):
    fake_llm(
        {
            "spine_methods": ["value_chain"],
            "blind_spot_method": None,
            "why": {},
        }
    )
    ctx = {"impact": "low", "reversibility": "high"}
    out = analytical_router(_state(_register(n_blind=0), ctx))
    assert out["research_plan"]["evidence_threshold"] == "LOW"


# -- Route confidence (Fork 3) --------------------------------


def test_route_confidence_high_on_match_strong(fake_llm):
    # Primary text hits the "economics" kind; spine matches the
    # rule table exactly -> MATCH x STRONG -> HIGH.
    fake_llm(
        {
            "spine_methods": ["unit_economics"],
            "blind_spot_method": None,
            "why": {},
        }
    )
    reg = _register(
        primary_text="the unit price and margin are the problem",
        n_blind=0,
    )
    out = analytical_router(_state(reg))
    assert out["audit_log"][1]["route_confidence"] == "HIGH"


def test_route_confidence_low_on_mismatch_weak(fake_llm):
    # Primary text hits no probe (WEAK); spine has no overlap with
    # any hint -> MISMATCH is impossible without a kind, so kind is
    # None -> PARTIAL x WEAK -> LOW.
    fake_llm(
        {
            "spine_methods": ["horizon_scanning"],
            "blind_spot_method": None,
            "why": {},
        }
    )
    reg = _register(
        primary_text="something entirely unclassifiable here",
        n_blind=0,
    )
    out = analytical_router(_state(reg))
    assert out["audit_log"][1]["route_confidence"] == "LOW"


def test_route_confidence_is_categorical(fake_llm):
    fake_llm(
        {
            "spine_methods": ["value_chain"],
            "blind_spot_method": None,
            "why": {},
        }
    )
    out = analytical_router(_state(_register(n_blind=0)))
    assert out["audit_log"][1]["route_confidence"] in {
        "HIGH",
        "MEDIUM",
        "LOW",
    }


# -- State contract -------------------------------------------


def test_writes_expected_state_keys(fake_llm):
    fake_llm(
        {
            "spine_methods": ["value_chain"],
            "blind_spot_method": "competitive_landscape",
            "why": {},
        }
    )
    out = analytical_router(_state(_register()))
    assert set(out) == {
        "method_chain",
        "research_plan",
        "audit_log",
    }
    # audit_log carries the gateway entry plus the node's own.
    assert len(out["audit_log"]) == 2


def test_bad_register_missing_primary_fails_loud(fake_llm):
    fake_llm(
        {
            "spine_methods": ["value_chain"],
            "blind_spot_method": None,
            "why": {},
        }
    )
    reg = _register(n_blind=0)
    for h in reg:
        h["is_primary"] = False  # break the invariant
    with pytest.raises(RuntimeError, match="exactly one primary"):
        analytical_router(_state(reg))
