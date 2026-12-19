"""Tests for Node 8 (decision_human_review).

Two things are under test: the code-owned pieces the node derives
(the request-more candidate targets and the interrupt payload), and
the normalisation of the human's resume value into the canonical
``human_decision``. The interrupt/resume round-trip is exercised
through a one-node graph with an in-memory checkpointer, the same
way the full graph drives it.

Run with: uv run pytest tests/test_node8.py -v
"""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from strategy_engine.nodes.decision_human_review import (
    _build_payload,
    _normalise_decision,
    _request_more_candidates,
    decision_human_review,
)
from strategy_engine.state import EngineState


def _candidate_state() -> dict[str, Any]:
    """A state with one unresolved claim, one resolved, an action.

    Mirrors the shape Node 7 leaves in ``thesis_candidate``: an
    adjudication list keyed by disposition, a next action, and the
    assembled decision foundation.
    """
    return {
        "strategic_options": [
            {"direction": "CONTINUE", "insight_refs": []}
        ],
        "thesis_candidate": {
            "claim_adjudication": [
                {
                    "hypothesis_id": "H1",
                    "claim": "buyers will pay a premium",
                    "status": "NOT_ESTABLISHED",
                    "disposition": "UNRESOLVED",
                    "remaining_uncertainty": (
                        "no pricing evidence gathered"
                    ),
                },
                {
                    "hypothesis_id": "H2",
                    "claim": "reliability is the core pain",
                    "status": "SUPPORTED",
                    "disposition": "SURVIVED",
                    "remaining_uncertainty": "",
                },
            ],
            "next_action": {
                "next_action": "run five buyer pricing interviews",
                "target_uncertainty": "willingness to pay a premium",
            },
            "decision_foundation": {
                "thesis_status": "INCONCLUSIVE",
                "next_action": {
                    "next_action": "run five buyer pricing interviews"
                },
            },
        },
    }


# -- candidate derivation (code-owned) -----------------------


def test_only_unresolved_claims_become_candidates():
    tc = _candidate_state()["thesis_candidate"]
    cands = _request_more_candidates(tc)
    refs = [c["ref"] for c in cands]
    assert "H1" in refs  # UNRESOLVED -> offered
    assert "H2" not in refs  # SURVIVED -> not offered


def test_next_action_is_appended_as_a_candidate():
    tc = _candidate_state()["thesis_candidate"]
    cands = _request_more_candidates(tc)
    last = cands[-1]
    assert last["ref"] == "next_action"
    assert last["target_uncertainty"] == "willingness to pay a premium"


def test_unresolved_candidate_carries_its_uncertainty():
    tc = _candidate_state()["thesis_candidate"]
    h1 = next(
        c for c in _request_more_candidates(tc) if c["ref"] == "H1"
    )
    assert h1["target_uncertainty"] == "no pricing evidence gathered"
    assert h1["status"] == "NOT_ESTABLISHED"


def test_candidates_empty_when_no_adjudication():
    assert _request_more_candidates({}) == []


# -- payload assembly (passthrough + gate) -------------------


def test_payload_is_passthrough_of_node7_output():
    state = _candidate_state()
    payload = _build_payload(state)
    assert payload["gate"] == "HITL"
    assert payload["options"] == ["approve", "request_more", "reject"]
    assert payload["brief"]["thesis_status"] == "INCONCLUSIVE"
    assert payload["directions"] == state["strategic_options"]
    assert payload["request_more_candidates"]  # non-empty


def test_payload_is_null_safe_on_empty_state():
    payload = _build_payload({})
    assert payload["brief"] == {}
    assert payload["directions"] == []
    assert payload["request_more_candidates"] == []


def test_payload_carries_option_comparison_when_present():
    state = _candidate_state()
    state["thesis_candidate"]["competing_option_comparison"] = {
        "winner": "NOT_ESTABLISHED"
    }
    payload = _build_payload(state)
    assert "competing_option_comparison" in payload


# -- decision normalisation (string + dict, fail-loud) -------


def test_string_choice_normalises_with_no_target():
    d = _normalise_decision("approve")
    assert d == {"choice": "approve", "request_target": None}


def test_bare_request_more_has_no_target():
    d = _normalise_decision("request_more")
    assert d["choice"] == "request_more"
    assert d["request_target"] is None


def test_request_more_dict_normalises_the_target():
    d = _normalise_decision(
        {
            "choice": "request_more",
            "request_target": {
                "target_uncertainty": "willingness to pay",
                "needed_evidence": "buyer interviews",
                "why_it_matters": "the whole thesis rests on it",
            },
        }
    )
    t = d["request_target"]
    assert t["target_uncertainty"] == "willingness to pay"
    assert t["needed_evidence"] == "buyer interviews"
    assert t["preferred_method"] == ""  # absent key -> empty, not KeyError


def test_target_dropped_for_non_request_more():
    d = _normalise_decision(
        {"choice": "approve", "request_target": {"x": 1}}
    )
    assert d["request_target"] is None  # only request_more keeps a target


def test_unknown_choice_fails_loud():
    with pytest.raises(RuntimeError):
        _normalise_decision({"choice": "revise"})


def test_bad_resume_type_fails_loud():
    with pytest.raises(RuntimeError):
        _normalise_decision(42)


# -- interrupt / resume round-trip through a one-node graph --


def _one_node_app():
    g = StateGraph(EngineState)
    g.add_node("decision_human_review", decision_human_review)
    g.add_edge(START, "decision_human_review")
    g.add_edge("decision_human_review", END)
    return g.compile(checkpointer=MemorySaver())


def _cfg(tid: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": tid}}


def test_node_interrupts_then_resumes_with_string():
    app = _one_node_app()
    cfg = _cfg("n8-a")
    paused = app.invoke(_candidate_state(), cfg)
    assert "__interrupt__" in paused
    # the surfaced payload carries the derived candidates
    value = paused["__interrupt__"][0].value
    assert value["gate"] == "HITL"
    assert value["request_more_candidates"]
    final = app.invoke(Command(resume="approve"), cfg)
    assert final["human_decision"]["choice"] == "approve"
    assert final["human_decision"]["request_target"] is None


def test_node_resumes_with_a_request_more_target():
    app = _one_node_app()
    cfg = _cfg("n8-b")
    app.invoke(_candidate_state(), cfg)
    resume = {
        "choice": "request_more",
        "request_target": {
            "target_uncertainty": "willingness to pay a premium",
            "needed_evidence": "five buyer pricing interviews",
            "preferred_method": "",
            "why_it_matters": "the premium claim is unvalidated",
        },
    }
    final = app.invoke(Command(resume=resume), cfg)
    hd = final["human_decision"]
    assert hd["choice"] == "request_more"
    assert hd["request_target"]["needed_evidence"] == (
        "five buyer pricing interviews"
    )


def test_node_reject_records_the_choice():
    app = _one_node_app()
    cfg = _cfg("n8-c")
    app.invoke(_candidate_state(), cfg)
    final = app.invoke(Command(resume="reject"), cfg)
    assert final["human_decision"]["choice"] == "reject"


def test_payload_carries_report_inputs():
    # The payload feeds the C-level report: insights, blind spots,
    # the counter, and the executed-method summary must be present.
    state = _candidate_state()
    state["insights"] = [{"id": "INS-1", "statement": "x"}]
    state["hypotheses"] = [
        {"id": "H1", "origin": "FOUNDER", "text": "premium wins"},
        {
            "id": "H4",
            "origin": "AGENT",
            "text": "local sourcing",
            "blind_spot_category": "hidden_constraint",
        },
        {"id": "H5", "origin": "COUNTER", "text": "mid-tier wins"},
    ]
    state["thesis_candidate"]["method_execution_results"] = [
        {"method_id": "jtbd", "status": "EXECUTED"}
    ]
    payload = _build_payload(state)
    assert payload["insights"][0]["id"] == "INS-1"
    assert [b["id"] for b in payload["blind_spots"]] == ["H4"]
    assert payload["counter"] == "mid-tier wins"
    assert payload["methods_used"][0]["method_id"] == "jtbd"


def test_payload_report_inputs_null_safe():
    payload = _build_payload({})
    assert payload["insights"] == []
    assert payload["blind_spots"] == []
    assert payload["counter"] == ""
    assert payload["methods_used"] == []
