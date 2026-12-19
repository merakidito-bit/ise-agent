"""Tests for Node 6 (evidence_validation) and the enough-gate.

The gateway is faked: the fake reads the source ids out of the
extraction prompt and returns one claim per source, with a stance
and context axes the test controls. This keeps the tests offline
and lets each one drive a specific evidence shape into the node.
"""

from __future__ import annotations

import json
import re

import pytest

from strategy_engine.core.llm import LLMResult
from strategy_engine.graph import route_enough
from strategy_engine.nodes.evidence_validation import (
    _detect_dependencies,
    evidence_validation,
)
from strategy_engine.nodes.research_execution import research_execution

RUN_ID = "run-test000001"


# -- Fakes and builders ---------------------------------------


def _result(text, purpose, node=""):
    """Build a full-shape LLMResult, matching the real gateway.

    model, usage and cost_usd are required by the real LLMResult, so
    every fake reply supplies them.
    """
    return LLMResult(
        text=text,
        model="fake-model",
        usage={
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        },
        cost_usd=0.0,
        audit_entry={
            "type": "llm_call", "node": node, "purpose": purpose,
        },
    )


def make_llm(stance_map=None, axes_map=None, contra=None,
             forbid_contra=False):
    """Build a fake call_llm keyed by source id.

    ``stance_map`` and ``axes_map`` map a source id to the stance
    and context axes the extractor should report for it (default
    stance SUPPORT, no axes). ``contra`` is the contradiction
    classifier's reply; ``forbid_contra`` makes any classifier call
    fail, so a test can assert code settled a pair without the model.
    """
    stance_map = stance_map or {}
    axes_map = axes_map or {}

    def fake(messages, *, purpose, node="", model=None, **kwargs):
        if purpose == "node6_extract_claims":
            user = messages[-1]["content"]
            ids = re.findall(r"Source (\S+) \(", user)
            sources = []
            for sid in ids:
                ax = axes_map.get(sid, {})
                sources.append({
                    "source_id": sid,
                    "claims": [{
                        "claim": f"claim from {sid}",
                        "stance": stance_map.get(sid, "SUPPORT"),
                        "geography": ax.get("geography"),
                        "segment": ax.get("segment"),
                        "methodology": ax.get("methodology"),
                    }],
                })
            return _result(
                json.dumps({"sources": sources}), purpose, node
            )
        if purpose == "node6_contradiction":
            if forbid_contra:
                raise AssertionError(
                    "contradiction model was called but the pair "
                    "should have been settled in code"
                )
            return _result(json.dumps(contra or {}), purpose, node)
        raise AssertionError(f"unexpected purpose {purpose!r}")

    return fake


def patch_llm(monkeypatch, fake):
    monkeypatch.setattr(
        "strategy_engine.core.llm.call_llm", fake
    )


def source(sid, target, iteration=1, url="https://stub.local/1"):
    return {
        "id": sid,
        "url": url,
        "title": f"Title {sid}",
        "target_hypothesis_id": target,
        "research_iteration": iteration,
        "raw_snippet": f"snippet {sid}",
    }


def hyps(primary="H1"):
    return [
        {"id": "H1", "text": "premium wins", "is_primary":
         primary == "H1"},
        {"id": "H2", "text": "mid-tier wins", "is_primary":
         primary == "H2"},
    ]


def base_state(sources, iteration=1, threshold="MEDIUM",
               run_id=RUN_ID, hypotheses=None, evidence=None,
               contradictions=None):
    return {
        "run_id": run_id,
        "hypotheses": hypotheses if hypotheses is not None
        else hyps(),
        "sources": sources,
        "research_iteration": iteration,
        "research_plan": {
            "evidence_threshold": threshold,
            "stop_conditions": {"max_research_passes": 2},
        },
        "evidence": evidence or [],
        "contradictions": contradictions or [],
    }


# -- Evidence building and linking ----------------------------


def test_evidence_built_and_linked_to_source_target(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    out = evidence_validation(base_state([source("S1-m-1", "H1")]))
    ev = out["evidence"]
    assert len(ev) == 1
    assert ev[0]["hypothesis_ref"] == "H1"
    assert ev[0]["source_ref"] == "S1-m-1"
    assert ev[0]["evidence_class"] == "SUPPORT"
    assert ev[0]["run_id"] == RUN_ID


def test_run_id_taken_from_state(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    out = evidence_validation(
        base_state([source("S1-m-1", "H1")], run_id="run-abc")
    )
    assert out["evidence"][0]["run_id"] == "run-abc"
    assert out["validation"]["run_id"] == "run-abc"


def test_missing_run_id_fails_loud(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    state = base_state([source("S1-m-1", "H1")], run_id="")
    with pytest.raises(RuntimeError, match="run_id"):
        evidence_validation(state)


def test_missing_hypotheses_fails_loud(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    state = base_state([source("S1-m-1", "H1")], hypotheses=[])
    with pytest.raises(RuntimeError, match="hypotheses"):
        evidence_validation(state)


def test_broken_lineage_fails_loud(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    # Source targets a hypothesis id that is not in the register.
    state = base_state([source("S1-m-1", "H9")])
    with pytest.raises(RuntimeError, match="lineage"):
        evidence_validation(state)


def test_unknown_stance_fails_loud(monkeypatch):
    patch_llm(monkeypatch, make_llm(stance_map={"S1-m-1": "MAYBE"}))
    with pytest.raises(RuntimeError, match="stance"):
        evidence_validation(base_state([source("S1-m-1", "H1")]))


def test_duplicate_claims_deduped(monkeypatch):
    def fake(messages, *, purpose, node="", model=None, **kwargs):
        if purpose == "node6_extract_claims":
            payload = {"sources": [{
                "source_id": "S1-m-1",
                "claims": [
                    {"claim": "same claim", "stance": "SUPPORT"},
                    {"claim": "Same Claim", "stance": "SUPPORT"},
                ],
            }]}
            return _result(json.dumps(payload), purpose, node)
        raise AssertionError(purpose)

    patch_llm(monkeypatch, fake)
    out = evidence_validation(base_state([source("S1-m-1", "H1")]))
    assert len(out["evidence"]) == 1


# -- Source scoring -------------------------------------------


def test_authority_tier_code_derived(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    sources = [
        source("S1-a-1", "H1", url="https://data.cdc.gov/x"),
        source("S1-b-1", "H1", url="https://mit.edu/y"),
        source("S1-c-1", "H1", url="https://stub.local/z"),
    ]
    out = evidence_validation(base_state(sources))
    per = out["validation"]["per_source"]
    assert per["S1-a-1"]["authority_tier"] == "A"
    assert per["S1-b-1"]["authority_tier"] == "B"
    assert per["S1-c-1"]["authority_tier"] == "F"


def test_dependency_swap_point_is_injectable(monkeypatch):
    # The default detector reports no dependency for every source.
    assert _detect_dependencies(
        [{"id": "S1-m-1"}, {"id": "S1-m-2"}]
    ) == {"S1-m-1": None, "S1-m-2": None}

    # Replacing it re-routes independence counting: two supports
    # that trace to one primary source count as one, dropping the
    # verdict from HIGH to MEDIUM.
    def collapse(sources):
        return {s["id"]: "ROOT" for s in sources}

    monkeypatch.setattr(
        "strategy_engine.nodes.evidence_validation."
        "_detect_dependencies", collapse
    )
    patch_llm(monkeypatch, make_llm())
    sources = [source("S1-m-1", "H1"), source("S1-m-2", "H1")]
    out = evidence_validation(base_state(sources))
    assert out["validation"]["overall_verdict"] == "MEDIUM"


# -- Contradiction detection ----------------------------------


def test_context_difference_settled_by_code_no_llm(monkeypatch):
    # Opposing claims on different geographies: code settles it as a
    # geography difference (type 2, not a true contradiction) and
    # never calls the classifier.
    patch_llm(monkeypatch, make_llm(
        stance_map={"S1-m-1": "SUPPORT", "S1-m-2": "CONTRADICT"},
        axes_map={
            "S1-m-1": {"geography": "US"},
            "S1-m-2": {"geography": "EU"},
        },
        forbid_contra=True,
    ))
    out = evidence_validation(base_state(
        [source("S1-m-1", "H1"), source("S1-m-2", "H1")]
    ))
    contra = out["contradictions"]
    assert len(contra) == 1
    assert contra[0]["type"] == 2
    assert contra[0]["is_true"] is False
    assert contra[0]["resolved_by"] == "code"


def test_true_contradiction_escalated_to_llm(monkeypatch):
    # Opposing claims with no recorded context difference: the pair
    # escalates, and the classifier calls it a true contradiction.
    patch_llm(monkeypatch, make_llm(
        stance_map={"S1-m-1": "SUPPORT", "S1-m-2": "CONTRADICT"},
        contra={"0": {"type": 1, "rationale": "genuinely opposed"}},
    ))
    out = evidence_validation(base_state(
        [source("S1-m-1", "H1"), source("S1-m-2", "H1")]
    ))
    contra = out["contradictions"]
    assert len(contra) == 1
    assert contra[0]["type"] == 1
    assert contra[0]["is_true"] is True
    assert contra[0]["resolved_by"] == "llm"


def test_matching_axes_still_escalate(monkeypatch):
    # Same geography on both sides is not a difference: still
    # escalates rather than being silently dismissed.
    patch_llm(monkeypatch, make_llm(
        stance_map={"S1-m-1": "SUPPORT", "S1-m-2": "CONTRADICT"},
        axes_map={
            "S1-m-1": {"geography": "US"},
            "S1-m-2": {"geography": "US"},
        },
        contra={"0": {"type": 1, "rationale": "opposed"}},
    ))
    out = evidence_validation(base_state(
        [source("S1-m-1", "H1"), source("S1-m-2", "H1")]
    ))
    assert out["contradictions"][0]["resolved_by"] == "llm"


# -- Sufficiency rubric ---------------------------------------


def test_verdict_high_two_supports(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    out = evidence_validation(base_state(
        [source("S1-m-1", "H1"), source("S1-m-2", "H1")]
    ))
    assert out["validation"]["overall_verdict"] == "HIGH"


def test_verdict_medium_one_support(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    out = evidence_validation(base_state([source("S1-m-1", "H1")]))
    assert out["validation"]["overall_verdict"] == "MEDIUM"


def test_verdict_low_true_contradiction_dominant(monkeypatch):
    # One support, one true contradiction -> contradiction not less
    # than support -> LOW.
    patch_llm(monkeypatch, make_llm(
        stance_map={"S1-m-1": "SUPPORT", "S1-m-2": "CONTRADICT"},
        contra={"0": {"type": 1, "rationale": "opposed"}},
    ))
    out = evidence_validation(base_state(
        [source("S1-m-1", "H1"), source("S1-m-2", "H1")]
    ))
    assert out["validation"]["overall_verdict"] == "LOW"
    assert out["validation"]["per_hypothesis"]["H1"]["status"] == \
        "REFUTED"


# -- Threshold hint -------------------------------------------


def test_enough_hint_true_when_verdict_meets_threshold(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    out = evidence_validation(
        base_state([source("S1-m-1", "H1")], threshold="MEDIUM")
    )
    assert out["validation"]["overall_verdict"] == "MEDIUM"
    assert out["validation"]["enough_hint"] is True


def test_enough_hint_false_when_below_threshold(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    out = evidence_validation(
        base_state([source("S1-m-1", "H1")], threshold="HIGH")
    )
    assert out["validation"]["overall_verdict"] == "MEDIUM"
    assert out["validation"]["enough_hint"] is False


# -- Loop passes ----------------------------------------------


def test_loopback_extracts_only_new_iteration_sources(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    prior = [{
        "id": "EV-S1-m-1-1", "run_id": RUN_ID,
        "source_ref": "S1-m-1", "hypothesis_ref": "H1",
        "claim": "old", "evidence_class": "SUPPORT",
        "evidence_confidence": "LOW", "geography": None,
        "segment": None, "methodology": None, "notes": None,
    }]
    sources = [
        source("S1-m-1", "H1", iteration=1),
        source("S2-m-1", "H1", iteration=2),
    ]
    state = base_state(sources, iteration=2, evidence=prior)
    out = evidence_validation(state)
    # Only the pass-2 source produces new evidence.
    refs = {e["source_ref"] for e in out["evidence"]}
    assert refs == {"S2-m-1"}
    # Sufficiency still counts the accumulated (old + new) support.
    assert out["validation"]["overall_verdict"] == "HIGH"


# -- The enough-gate ------------------------------------------


def gate_state(enough, iteration, max_passes=2):
    return {
        "validation": {"enough_hint": enough},
        "research_iteration": iteration,
        "research_plan": {
            "stop_conditions": {"max_research_passes": max_passes}
        },
    }


def test_gate_proceeds_when_enough():
    assert route_enough(gate_state(True, 1)) == "thesis_synthesis"


def test_gate_loops_when_not_enough_under_bound():
    assert route_enough(gate_state(False, 1)) == "research_execution"


def test_gate_proceeds_at_bound_even_if_not_enough():
    assert route_enough(gate_state(False, 2)) == "thesis_synthesis"


# -- Integration: Node 5 -> Node 6 -> gate (run_id flow) ------


def test_node5_to_node6_run_id_flow(monkeypatch):
    patch_llm(monkeypatch, make_llm())
    state0 = {
        "run_id": "run-flow0001",
        "hypotheses": hyps(),
        "method_chain": [{
            "method_id": "value_chain", "name": "Value Chain",
            "slot": "spine", "target_hypothesis_id": "H1",
        }],
        "research_plan": {
            "evidence_threshold": "MEDIUM",
            "stop_conditions": {"max_research_passes": 2},
        },
        "research_iteration": 0,
    }
    n5 = research_execution(state0)
    # Node 5 stamped the run id onto every source it acquired.
    assert all(s["run_id"] == "run-flow0001" for s in n5["sources"])

    state1 = {
        **state0,
        "research_iteration": n5["research_iteration"],
        "sources": n5["sources"],
    }
    n6 = evidence_validation(state1)
    # Evidence carries the same run id, end to end.
    assert all(e["run_id"] == "run-flow0001" for e in n6["evidence"])
    # Two independent stub supports clear the MEDIUM threshold.
    assert n6["validation"]["enough_hint"] is True

    state2 = {**state1, **{
        "validation": n6["validation"],
    }}
    assert route_enough(state2) == "thesis_synthesis"
