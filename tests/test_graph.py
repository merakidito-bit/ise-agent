"""Tests for the nine-node graph wiring (0e).

These prove the skeleton's four decision points and both
interrupts using an in-memory checkpointer. Node bodies are stubs;
what is under test here is the wiring, not the reasoning.

Run with: uv run pytest tests/test_graph.py -v
"""

import json

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from strategy_engine.core.llm import LLMResult
from strategy_engine.graph import build_graph


def _fake_call_llm(messages, *, purpose, node="", model=None, **kwargs):
    """Stand in for the real gateway so wiring tests cost nothing.

    Node 1 is the only real node here, so only its two purposes are
    handled: a thesis run classifies the option choice; a question
    run also returns one candidate framing for the G1 gate.
    """
    if purpose == "node1_frame_question":
        payload = {
            "is_option_choice": True,
            "candidates": [
                {
                    "affected_party": "procurement managers",
                    "problem": "unreliable repeat supply",
                    "assumption": "reliability beats assortment",
                    "label": "Reliability is the core pain",
                }
            ],
        }
    elif purpose == "node3_hypotheses":
        payload = {
            "atomic_hypotheses": [
                "premium positioning wins",
                "buyers will pay a premium",
            ],
            "blind_spots": [
                {
                    "category": "missing_actor",
                    "text": "real buyers are price-sensitive",
                    "signal": "premium assumes high income only",
                }
            ],
            "counter": {"text": "accessible mid-tier wins"},
        }
    elif purpose == "node4_method_chain":
        payload = {
            "spine_methods": ["value_chain", "jtbd"],
            "blind_spot_method": "competitive_landscape",
            "why": {
                "value_chain": "maps the switching activity",
                "jtbd": "surfaces the real job",
                "competitive_landscape": "checks the rivals",
            },
        }
    elif purpose == "node6_extract_claims":
        # No linkable claims from the stub sources: evidence stays
        # empty, so sufficiency never clears the threshold and the
        # enough-gate loops to its research bound before proceeding.
        payload = {"sources": []}
    else:  # node1_option_choice
        payload = {"is_option_choice": False}
    return LLMResult(
        text=json.dumps(payload),
        model="fake-model",
        usage={
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        },
        cost_usd=0.0,
        audit_entry={"type": "llm_call", "node": node, "purpose": purpose},
    )


@pytest.fixture(autouse=True)
def _patch_llm(monkeypatch):
    """Route every Node 1 gateway call in this module to the fake."""
    monkeypatch.setattr(
        "strategy_engine.core.llm.call_llm", _fake_call_llm
    )


def _visited(result):
    return [entry["node"] for entry in result["audit_log"]]


def _fresh(thread_id):
    app = build_graph(MemorySaver())
    return app, {"configurable": {"thread_id": thread_id}}


def test_graph_compiles():
    assert build_graph(MemorySaver()) is not None


def test_thesis_path_skips_node_two():
    app, cfg = _fresh("t1")
    app.invoke({"decision_context": {"raw_input": "x"}}, cfg)
    result = app.invoke(Command(resume="approve"), cfg)
    visited = _visited(result)
    assert "entry_discovery" not in visited
    assert "hypothesis_engine" in visited


def test_thesis_path_reaches_memory():
    app, cfg = _fresh("t2")
    app.invoke({"decision_context": {}}, cfg)
    result = app.invoke(Command(resume="approve"), cfg)
    assert "memory_output" in _visited(result)


def test_observation_first_visits_node_two():
    app, cfg = _fresh("o1")
    app.invoke(
        {"decision_context": {"hint_route": "observation-first"}},
        cfg,
    )
    result = app.invoke(Command(resume="approve"), cfg)
    assert "entry_discovery" in _visited(result)


def test_enough_gate_loops_back():
    app, cfg = _fresh("l1")
    app.invoke({"decision_context": {}}, cfg)
    result = app.invoke(Command(resume="approve"), cfg)
    passes = [n for n in _visited(result) if n == "research_execution"]
    assert len(passes) >= 2


def test_question_pauses_at_g1_interrupt():
    app, cfg = _fresh("q1")
    paused = app.invoke(
        {"decision_context": {"hint_mode": "question"}}, cfg
    )
    assert "__interrupt__" in paused


def test_question_run_has_two_interrupts():
    app, cfg = _fresh("q2")
    app.invoke({"decision_context": {"hint_mode": "question"}}, cfg)
    after_g1 = app.invoke(Command(resume="confirmed thesis"), cfg)
    assert "__interrupt__" in after_g1  # now at HITL
    final = app.invoke(Command(resume="approve"), cfg)
    assert "memory_output" in _visited(final)
    assert any(
        entry.get("g1_resumed") for entry in final["audit_log"]
    )


def test_question_resume_with_dict_reaches_memory():
    """A picked candidate (dict resume) runs through to persist."""
    app, cfg = _fresh("q3")
    app.invoke({"decision_context": {"hint_mode": "question"}}, cfg)
    resume = {
        "affected_party": "procurement managers",
        "problem": "unreliable repeat supply",
        "assumption": "reliability beats assortment",
        "source": "candidate",
    }
    after_g1 = app.invoke(Command(resume=resume), cfg)
    assert "__interrupt__" in after_g1  # now at HITL
    final = app.invoke(Command(resume="approve"), cfg)
    assert "memory_output" in _visited(final)
    assert final["decision_context"]["origin"] == "engine_built_confirmed"


def test_hitl_approve_persists():
    app, cfg = _fresh("a1")
    app.invoke({"decision_context": {}}, cfg)
    result = app.invoke(Command(resume="approve"), cfg)
    assert result["human_decision"]["choice"] == "approve"
    assert "memory_output" in _visited(result)


def test_memory_skips_persist_without_a_ledger():
    """With no ledger wired (this module builds none), Node 9 runs
    but records an explicit skip rather than persisting silently."""
    app, cfg = _fresh("a2")
    app.invoke({"decision_context": {}}, cfg)
    result = app.invoke(Command(resume="approve"), cfg)
    mem = [
        e
        for e in result["audit_log"]
        if e.get("node") == "memory_output"
    ]
    assert mem and mem[-1]["persisted"] is False


def test_hitl_reject_still_persists():
    app, cfg = _fresh("r1")
    app.invoke({"decision_context": {}}, cfg)
    result = app.invoke(Command(resume="reject"), cfg)
    assert result["human_decision"]["choice"] == "reject"
    assert "memory_output" in _visited(result)


def test_hitl_request_more_with_dict_loops_back():
    """A structured request-more (dict resume) loops to research.

    The human sends a target dict rather than a bare choice; the
    run does another research pass and pauses again at the HITL
    gate. The node records that a target was carried.
    """
    app, cfg = _fresh("rm1")
    app.invoke({"decision_context": {}}, cfg)
    resume = {
        "choice": "request_more",
        "request_target": {
            "target_uncertainty": "willingness to pay a premium",
            "needed_evidence": "buyer interviews",
        },
    }
    after = app.invoke(Command(resume=resume), cfg)
    assert "__interrupt__" in after  # back at the HITL gate
    final = app.invoke(Command(resume="approve"), cfg)
    assert final["human_decision"]["choice"] == "approve"
    assert "memory_output" in _visited(final)
    dhr = [
        e
        for e in final["audit_log"]
        if e.get("node") == "decision_human_review"
    ]
    assert any(e.get("has_request_target") for e in dhr)
