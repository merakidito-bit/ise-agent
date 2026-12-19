"""Tests for Node 3 (hypothesis_engine).

Cover the register shape (founder atomics + agent blind spots + one
counter), the collection invariants code owns (one primary, one
counter targeting it, agent cap), lineage (agent/counter
parent_ref), near-duplicate removal, the fail-loud guards, and the
thin observation-first branch. The gateway is faked, so no real
LLM call is made. Node 3 does not interrupt, so it is called
directly with a run config.
"""

from __future__ import annotations

import json

import pytest

from strategy_engine.core.llm import LLMResult
from strategy_engine.models.ledger import Hypothesis
from strategy_engine.nodes import hypothesis_engine as he_mod
from strategy_engine.nodes.hypothesis_engine import (
    AGENT_CAP,
    hypothesis_engine,
)

CFG = {"configurable": {"thread_id": "run-xyz"}}


def _make_fake(*, atomic=None, blind_spots=None, counter=None):
    """Build a fake ``call_llm`` returning canned Node 3 content."""

    def _fake(messages, *, purpose, node="", model=None, **kwargs):
        payload = {
            "atomic_hypotheses": atomic
            if atomic is not None
            else ["premium wins", "buyers will pay a premium"],
            "blind_spots": blind_spots
            if blind_spots is not None
            else [
                {
                    "category": "missing_actor",
                    "text": "real buyers are price-sensitive",
                    "signal": "premium assumes high income only",
                }
            ],
            "counter": counter
            if counter is not None
            else {"text": "accessible mid-tier wins"},
        }
        return LLMResult(
            text=json.dumps(payload),
            model="fake-model",
            usage={
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
            cost_usd=0.0,
            audit_entry={
                "type": "llm_call",
                "node": node,
                "purpose": purpose,
            },
        )

    return _fake


def _patch(monkeypatch, fake):
    monkeypatch.setattr(he_mod.llm, "call_llm", fake)


def _framing_state():
    return {
        "run_id": "run-state-id",
        "decision_context": {
            "affected_party": "SEA organic sellers",
            "problem": "price positioning",
            "assumption": "SEA organic should go premium",
            "context": "choosing a pricing wedge",
        },
        "discovery_route": "hypothesis-first",
    }


def _hyps(out):
    """Rebuild Hypothesis models from the node's dict output."""
    return [Hypothesis.model_validate(h) for h in out["hypotheses"]]


# -- Register shape -------------------------------------------


def test_register_has_all_three_kinds(monkeypatch):
    _patch(monkeypatch, _make_fake())
    hyps = _hyps(hypothesis_engine(_framing_state(), CFG))
    origins = [h.origin.value for h in hyps]
    assert origins.count("FOUNDER") == 2
    assert origins.count("AGENT") == 1
    assert origins.count("COUNTER") == 1


def test_first_atomic_is_primary(monkeypatch):
    _patch(monkeypatch, _make_fake())
    hyps = _hyps(hypothesis_engine(_framing_state(), CFG))
    primaries = [h for h in hyps if h.is_primary]
    assert len(primaries) == 1
    assert primaries[0].id == "H1"
    assert primaries[0].text == "premium wins"


def test_counter_targets_primary(monkeypatch):
    _patch(monkeypatch, _make_fake())
    hyps = _hyps(hypothesis_engine(_framing_state(), CFG))
    primary = next(h for h in hyps if h.is_primary)
    counter = next(h for h in hyps if h.origin.value == "COUNTER")
    assert counter.parent_ref == primary.id


def test_agent_parent_ref_is_primary(monkeypatch):
    _patch(monkeypatch, _make_fake())
    hyps = _hyps(hypothesis_engine(_framing_state(), CFG))
    primary = next(h for h in hyps if h.is_primary)
    agents = [h for h in hyps if h.origin.value == "AGENT"]
    assert all(a.parent_ref == primary.id for a in agents)


def test_new_hypotheses_start_untested(monkeypatch):
    _patch(monkeypatch, _make_fake())
    hyps = _hyps(hypothesis_engine(_framing_state(), CFG))
    assert all(h.status.value == "UNTESTED" for h in hyps)
    assert all(not h.is_investigate_selected for h in hyps)
    assert all(h.hypothesis_confidence is None for h in hyps)


def test_run_id_from_state_not_config(monkeypatch):
    """run_id comes from Node 1's mint in state, not config.

    A deliberately different thread id proves the source is
    state; a regression to reading the config thread would fail
    here.
    """
    _patch(monkeypatch, _make_fake())
    cfg = {"configurable": {"thread_id": "thread-not-run"}}
    hyps = _hyps(hypothesis_engine(_framing_state(), cfg))
    assert all(h.run_id == "run-state-id" for h in hyps)


def test_missing_run_id_fails_loud(monkeypatch):
    """A state without run_id is a Node 1 wiring bug and raises."""
    _patch(monkeypatch, _make_fake())
    state = _framing_state()
    del state["run_id"]
    with pytest.raises(RuntimeError):
        hypothesis_engine(state, CFG)


# -- Cap and dedup --------------------------------------------


def test_blind_spot_cap_promotes_three_logs_rest(monkeypatch):
    five = [
        {"category": c, "text": f"blind spot {i}", "signal": "s"}
        for i, c in enumerate(
            [
                "missing_actor",
                "hidden_constraint",
                "non_consumption",
                "competitor_response",
                "second_order_effect",
            ]
        )
    ]
    _patch(monkeypatch, _make_fake(blind_spots=five))
    out = hypothesis_engine(_framing_state(), CFG)
    agents = [
        h for h in _hyps(out) if h.origin.value == "AGENT"
    ]
    assert len(agents) == AGENT_CAP
    capped = out["audit_log"][-1]["blind_spots_capped"]
    assert len(capped) == 2


def test_duplicate_atomic_is_deduped(monkeypatch):
    _patch(
        monkeypatch,
        _make_fake(
            atomic=["premium wins", "Premium wins", "buyers pay"]
        ),
    )
    hyps = _hyps(hypothesis_engine(_framing_state(), CFG))
    founders = [h for h in hyps if h.origin.value == "FOUNDER"]
    assert len(founders) == 2  # the near-duplicate is dropped


# -- Fail-loud guards -----------------------------------------


def test_unknown_category_fails_loud(monkeypatch):
    _patch(
        monkeypatch,
        _make_fake(
            blind_spots=[
                {"category": "made_up", "text": "x", "signal": "s"}
            ]
        ),
    )
    with pytest.raises(RuntimeError):
        hypothesis_engine(_framing_state(), CFG)


def test_missing_counter_fails_loud(monkeypatch):
    _patch(monkeypatch, _make_fake(counter={}))
    with pytest.raises(RuntimeError):
        hypothesis_engine(_framing_state(), CFG)


def test_no_atomic_fails_loud(monkeypatch):
    _patch(monkeypatch, _make_fake(atomic=[]))
    with pytest.raises(RuntimeError):
        hypothesis_engine(_framing_state(), CFG)


def test_bad_json_fails_loud(monkeypatch):
    def _bad(messages, *, purpose, node="", model=None, **kwargs):
        return LLMResult(
            text="not json",
            model="fake",
            usage={
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            cost_usd=0.0,
            audit_entry={"node": node},
        )

    _patch(monkeypatch, _bad)
    with pytest.raises(RuntimeError):
        hypothesis_engine(_framing_state(), CFG)


# -- No-blind-spot case ---------------------------------------


def test_no_blind_spots_still_valid(monkeypatch):
    _patch(monkeypatch, _make_fake(blind_spots=[]))
    hyps = _hyps(hypothesis_engine(_framing_state(), CFG))
    assert not any(h.origin.value == "AGENT" for h in hyps)
    assert sum(h.is_primary for h in hyps) == 1
    assert sum(h.origin.value == "COUNTER" for h in hyps) == 1


# -- Observation-first thin branch ----------------------------


def test_observation_first_builds_valid_register(monkeypatch):
    _patch(monkeypatch, _make_fake())
    state = {
        "run_id": "run-state-id",
        "discovery_route": "observation-first",
        "observations": [{"text": "buyers cluster on price"}],
    }
    hyps = _hyps(hypothesis_engine(state, CFG))
    assert sum(h.is_primary for h in hyps) == 1
    assert sum(h.origin.value == "COUNTER" for h in hyps) == 1


# -- Numeric grounding guard ----------------------------------


def _run(state, monkeypatch, **fake_kwargs):
    """Patch the gateway and run Node 3, returning its output."""
    _patch(monkeypatch, _make_fake(**fake_kwargs))
    return hypothesis_engine(state, CFG)


def _ungrounded(out):
    """Pull the ungrounded-number flags from the node's audit log."""
    for entry in out["audit_log"]:
        if "ungrounded_numbers" in entry:
            return entry["ungrounded_numbers"]
    return []


def test_invented_number_is_flagged(monkeypatch):
    # Founder gave no number; the model invents a 30-50% premium.
    out = _run(
        _framing_state(),
        monkeypatch,
        atomic=["buyers will pay a 30-50% premium", "premium wins"],
    )
    flags = _ungrounded(out)
    assert [f["value"] for f in flags] == ["30", "50"]
    # The flag names the hypothesis it came from (H1).
    assert flags[0]["field"] == "H1"


def test_founder_number_not_flagged(monkeypatch):
    # Founder states 30% in the assumption, so echoing it is grounded.
    state = _framing_state()
    state["decision_context"]["assumption"] = (
        "SEA organic can command a 30% price premium"
    )
    out = _run(
        state,
        monkeypatch,
        atomic=["buyers accept a 30% premium", "premium wins"],
    )
    assert _ungrounded(out) == []


def test_clean_run_has_no_ungrounded_entry(monkeypatch):
    # No numbers anywhere: the audit carries no ungrounded block.
    out = _run(_framing_state(), monkeypatch)
    assert all(
        "ungrounded_numbers" not in e for e in out["audit_log"]
    )
