"""Tests for Node 1 (decision_context).

Covers the two entry modes, the option-choice flag, the G1 resume
normalisation (dict and legacy string), fail-loud parsing, and the
core invariant the founder asked for: a thesis run and a confirmed
question run hand the same framing shape to the next node, so the
path downstream is identical.

The gateway is faked, so no real LLM call is made. Node-level tests
call the node function directly; the question path (which uses an
``interrupt``) is driven through a one-node graph with a memory
checkpointer, the same way LangGraph runs it in production.
"""

from __future__ import annotations

import json

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from strategy_engine.core.llm import LLMResult
from strategy_engine.nodes import decision_context as dc_mod
from strategy_engine.nodes.decision_context import (
    _parse_json,
    _resolve_g1,
    decision_context,
)


# -- Fake gateway ---------------------------------------------


def _make_fake(*, is_option_choice=False, candidates=None):
    """Build a fake ``call_llm`` returning a canned JSON reply."""

    def _fake(messages, *, purpose, node="", model=None, **kwargs):
        if purpose == "node1_frame_question":
            default = [
                {
                    "affected_party": "procurement managers",
                    "problem": "unreliable repeat supply",
                    "assumption": "reliability beats assortment",
                    "label": "Reliability is the core pain",
                }
            ]
            payload = {
                "is_option_choice": is_option_choice,
                "candidates": (
                    default if candidates is None else candidates
                ),
            }
        else:
            payload = {"is_option_choice": is_option_choice}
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
    monkeypatch.setattr(dc_mod.llm, "call_llm", fake)


def _run_question_via_graph(state, resume):
    """Drive the question path through a one-node graph.

    Node 1 interrupts at G1, so it cannot be called bare. This
    wires only Node 1 with a checkpointer, invokes, then resumes.
    """
    graph = StateGraph(dict)
    graph.add_node("decision_context", decision_context)
    graph.add_edge(START, "decision_context")
    graph.add_edge("decision_context", END)
    app = graph.compile(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "n1"}}
    paused = app.invoke(state, cfg)
    assert "__interrupt__" in paused
    return app.invoke(Command(resume=resume), cfg)


# -- Thesis path ----------------------------------------------


def test_thesis_sets_founder_origin_and_flag(monkeypatch):
    _patch(monkeypatch, _make_fake(is_option_choice=False))
    out = decision_context(
        {
            "decision_context": {
                "hint_mode": "thesis",
                "affected_party": "procurement managers",
                "problem": "unreliable repeat supply",
                "assumption": "reliability beats assortment",
                "context": "picking a first wedge",
                "impact": "HIGH",
                "reversibility": "B",
            }
        }
    )
    dc = out["decision_context"]
    assert out["entry_mode"] == "thesis"
    assert dc["origin"] == "founder"
    assert dc["is_option_choice"] is False
    assert dc["impact"] == "HIGH"  # human-owned, passed through
    assert dc["reversibility"] == "B"


def test_thesis_option_choice_flag_true(monkeypatch):
    _patch(monkeypatch, _make_fake(is_option_choice=True))
    out = decision_context(
        {"decision_context": {"hint_mode": "thesis"}}
    )
    assert out["decision_context"]["is_option_choice"] is True


def test_discovery_route_defaults_and_honours_hint(monkeypatch):
    _patch(monkeypatch, _make_fake())
    default = decision_context(
        {"decision_context": {"hint_mode": "thesis"}}
    )
    assert default["discovery_route"] == "hypothesis-first"
    routed = decision_context(
        {
            "decision_context": {
                "hint_mode": "thesis",
                "hint_route": "observation-first",
            }
        }
    )
    assert routed["discovery_route"] == "observation-first"


# -- Question path --------------------------------------------


def test_question_pick_candidate_sets_confirmed_origin(monkeypatch):
    _patch(monkeypatch, _make_fake(is_option_choice=True))
    resume = {
        "affected_party": "procurement managers",
        "problem": "unreliable repeat supply",
        "assumption": "reliability beats assortment",
        "source": "candidate",
    }
    out = _run_question_via_graph(
        {"decision_context": {"hint_mode": "question",
                              "question": "B2B or D2C first?"}},
        resume,
    )
    dc = out["decision_context"]
    assert out["entry_mode"] == "question"
    assert dc["origin"] == "engine_built_confirmed"
    assert dc["assumption"] == "reliability beats assortment"
    assert dc["is_option_choice"] is True


def test_question_legacy_string_resume_normalises(monkeypatch):
    """A bare string resume (older shell) becomes the assumption."""
    _patch(monkeypatch, _make_fake())
    out = _run_question_via_graph(
        {"decision_context": {"hint_mode": "question",
                              "question": "which segment?"}},
        "trust is the real bottleneck",
    )
    dc = out["decision_context"]
    assert dc["assumption"] == "trust is the real bottleneck"
    assert dc["affected_party"] == ""  # not provided in a string


# -- The core invariant ---------------------------------------


def test_thesis_and_question_share_framing_shape(monkeypatch):
    """Both paths hand the next node the same set of framing keys."""
    _patch(monkeypatch, _make_fake())
    thesis = decision_context(
        {
            "decision_context": {
                "hint_mode": "thesis",
                "affected_party": "a",
                "problem": "b",
                "assumption": "c",
            }
        }
    )["decision_context"]
    question = _run_question_via_graph(
        {"decision_context": {"hint_mode": "question",
                              "question": "q?"}},
        {"assumption": "c", "source": "candidate"},
    )["decision_context"]
    assert set(thesis.keys()) == set(question.keys())


# -- Fail-loud guards -----------------------------------------


def test_bad_json_fails_loud():
    with pytest.raises(RuntimeError):
        _parse_json("not json at all", purpose="node1_option_choice")


def test_fenced_json_is_parsed():
    data = _parse_json(
        '```json\n{"is_option_choice": false}\n```',
        purpose="node1_option_choice",
    )
    assert data["is_option_choice"] is False


def test_empty_g1_resume_fails_loud():
    with pytest.raises(RuntimeError):
        _resolve_g1("")
    with pytest.raises(RuntimeError):
        _resolve_g1({"assumption": "   "})


def test_question_no_candidates_fails_loud(monkeypatch):
    """A question reply with an empty candidate list fails loud."""
    _patch(monkeypatch, _make_fake(candidates=[]))
    with pytest.raises(RuntimeError):
        _run_question_via_graph(
            {"decision_context": {"hint_mode": "question",
                                  "question": "q?"}},
            {"assumption": "c"},
        )
