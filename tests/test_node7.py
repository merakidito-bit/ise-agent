"""Tests for Node 7 stage 7A (method execution).

Cover the per-item mode dispatch (structured executes, quantitative
returns insufficient, decision/scenario defer), the one-result-per
chain-item guarantee and order, the insufficient short-circuit with
no model call, and the fail-loud guards (unresolved evidence ref, a
dropped method, an unknown mode, bad JSON). The gateway is faked so
no real LLM call is made.
"""

from __future__ import annotations

import json

import pytest

from strategy_engine.core.llm import LLMResult
from strategy_engine.nodes import thesis_synthesis as ts_mod
from strategy_engine.nodes.thesis_synthesis import (
    STATUS_DEFERRED,
    STATUS_EXECUTED,
    STATUS_INSUFFICIENT,
    adjudicate_thesis,
    assemble_decision_foundation,
    compare_options,
    decide_direction,
    derive_insights,
    execute_method_chain,
    thesis_synthesis,
)
from strategy_engine.nodes.thesis_synthesis import (
    _decision_confidence,
)


def _make_fake(*, results=None, raise_if_called=False, bad_text=None):
    """Build a fake ``call_llm`` returning canned 7A results."""

    def _fake(messages, *, purpose, node="", model=None, **kwargs):
        if raise_if_called:
            raise AssertionError(
                "gateway must not be called for this case"
            )
        text = (
            bad_text
            if bad_text is not None
            else json.dumps({"results": results or []})
        )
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
                "type": "llm_call",
                "node": node,
                "purpose": purpose,
            },
        )

    return _fake


def _patch(monkeypatch, fake):
    monkeypatch.setattr(ts_mod.llm, "call_llm", fake)


def _obj_fake(payload):
    """Fake gateway returning a JSON object (for C2 stage tests)."""

    def _fake(messages, *, purpose, node="", model=None, **kwargs):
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


def _item(method_id, mode, target, *, slot="spine", artifact="art"):
    return {
        "method_id": method_id,
        "name": method_id.replace("_", " ").title(),
        "slot": slot,
        "target_hypothesis_id": target,
        "execution_mode": mode,
        "expected_analytical_artifact": artifact,
        "fallback_if_inputs_insufficient": "jtbd",
        "why_this_method": "because",
    }


def _ev(eid, hyp, *, cls="SUPPORT", claim="a claim"):
    return {
        "id": eid,
        "run_id": "run-x",
        "source_ref": "S1",
        "hypothesis_ref": hyp,
        "claim": claim,
        "evidence_class": cls,
        "evidence_confidence": "HIGH",
        "geography": None,
        "segment": None,
        "methodology": None,
    }


def _hyp(hid, text="premium wins"):
    return {"id": hid, "text": text, "origin": "FOUNDER",
            "is_primary": True}


def _state(chain, evidence, hyps):
    return {
        "method_chain": chain,
        "evidence": evidence,
        "hypotheses": hyps,
    }


# -- Structured execution -------------------------------------


def test_structured_executes_and_links(monkeypatch):
    _patch(
        monkeypatch,
        _make_fake(
            results=[
                {
                    "method_id": "value_chain",
                    "structure": {"weak_link": "payment step"},
                    "key_findings": ["farmers wait 60 days"],
                    "evidence_refs": ["EV-1"],
                    "limitations": "single geography",
                }
            ]
        ),
    )
    state = _state(
        [_item("value_chain", "structured_analysis", "H1")],
        [_ev("EV-1", "H1")],
        [_hyp("H1")],
    )
    results, audit = execute_method_chain(state)
    assert len(results) == 1
    r = results[0]
    assert r["status"] == STATUS_EXECUTED
    assert r["structure"] == {"weak_link": "payment step"}
    assert r["key_findings"] == ["farmers wait 60 days"]
    assert r["evidence_refs"] == ["EV-1"]
    assert r["artifact_type"] == "art"
    assert audit is not None  # a model call happened


def test_no_evidence_is_insufficient_no_call(monkeypatch):
    _patch(monkeypatch, _make_fake(raise_if_called=True))
    state = _state(
        [_item("value_chain", "structured_analysis", "H1")],
        [],  # no evidence for H1
        [_hyp("H1")],
    )
    results, audit = execute_method_chain(state)
    assert results[0]["status"] == STATUS_INSUFFICIENT
    assert results[0]["structure"] == {}
    assert audit is None  # short-circuit, no model call


# -- Deferred modes -------------------------------------------


def test_decision_and_scenario_defer(monkeypatch):
    _patch(monkeypatch, _make_fake(raise_if_called=True))
    state = _state(
        [
            _item("mcda", "decision_analysis", "H1"),
            _item("horizon_scanning", "scenario_foresight", "H1"),
        ],
        [_ev("EV-1", "H1")],
        [_hyp("H1")],
    )
    results, audit = execute_method_chain(state)
    assert results[0]["status"] == STATUS_DEFERRED
    assert results[0]["deferred_to"] == "decision"
    assert results[1]["status"] == STATUS_DEFERRED
    assert results[1]["deferred_to"] == "foresight"
    assert audit is None  # no structured item, no call


# -- One result per item, order preserved ---------------------


def test_one_result_per_item_in_order(monkeypatch):
    _patch(
        monkeypatch,
        _make_fake(
            results=[
                {
                    "method_id": "value_chain",
                    "structure": {"x": 1},
                    "key_findings": ["f"],
                    "evidence_refs": ["EV-1"],
                    "limitations": "",
                }
            ]
        ),
    )
    state = _state(
        [
            _item("value_chain", "structured_analysis", "H1"),
            _item("mcda", "decision_analysis", "H1"),
            _item("unit_economics", "quantitative_model", "H1"),
        ],
        [_ev("EV-1", "H1")],
        [_hyp("H1")],
    )
    results, _ = execute_method_chain(state)
    assert [r["status"] for r in results] == [
        STATUS_EXECUTED,
        STATUS_DEFERRED,
        STATUS_INSUFFICIENT,
    ]
    assert [r["method_id"] for r in results] == [
        "value_chain",
        "mcda",
        "unit_economics",
    ]


# -- Fail-loud guards -----------------------------------------


def test_unresolved_ref_fails_loud(monkeypatch):
    _patch(
        monkeypatch,
        _make_fake(
            results=[
                {
                    "method_id": "value_chain",
                    "structure": {},
                    "key_findings": [],
                    "evidence_refs": ["EV-999"],  # does not exist
                    "limitations": "",
                }
            ]
        ),
    )
    state = _state(
        [_item("value_chain", "structured_analysis", "H1")],
        [_ev("EV-1", "H1")],
        [_hyp("H1")],
    )
    with pytest.raises(RuntimeError):
        execute_method_chain(state)


def test_dropped_method_fails_loud(monkeypatch):
    # Two structured methods with evidence, model returns only one.
    _patch(
        monkeypatch,
        _make_fake(
            results=[
                {
                    "method_id": "value_chain",
                    "structure": {},
                    "key_findings": [],
                    "evidence_refs": ["EV-1"],
                    "limitations": "",
                }
            ]
        ),
    )
    state = _state(
        [
            _item("value_chain", "structured_analysis", "H1"),
            _item("jtbd", "structured_analysis", "H1"),
        ],
        [_ev("EV-1", "H1")],
        [_hyp("H1")],
    )
    with pytest.raises(RuntimeError):
        execute_method_chain(state)


def test_unknown_mode_fails_loud(monkeypatch):
    _patch(monkeypatch, _make_fake(raise_if_called=True))
    state = _state(
        [_item("value_chain", "bogus_mode", "H1")],
        [_ev("EV-1", "H1")],
        [_hyp("H1")],
    )
    with pytest.raises(RuntimeError):
        execute_method_chain(state)


def test_bad_json_fails_loud(monkeypatch):
    _patch(monkeypatch, _make_fake(bad_text="not json at all"))
    state = _state(
        [_item("value_chain", "structured_analysis", "H1")],
        [_ev("EV-1", "H1")],
        [_hyp("H1")],
    )
    with pytest.raises(RuntimeError):
        execute_method_chain(state)


# =============================================================
# C2 -- insights + reasoning chains + foresight (7B + 7C)
# =============================================================


def _exec_result(method_id, target="H1", *, artifact="art"):
    """A minimal EXECUTED 7A envelope for feeding into 7B."""
    return {
        "method_id": method_id,
        "name": method_id,
        "slot": "spine",
        "target_hypothesis_id": target,
        "execution_mode": "structured_analysis",
        "artifact_type": artifact,
        "status": STATUS_EXECUTED,
        "deferred_to": None,
        "structure": {"weak_link": "payment"},
        "key_findings": ["farmers wait 60 days"],
        "evidence_refs": ["EV-1"],
        "limitations": "",
    }


def _good_insight(itype="STRUCTURAL", method_id="value_chain"):
    return {
        "type": itype,
        "statement": "the payment step is the weak link",
        "method_id": method_id,
        "evidence_refs": ["EV-1"],
        "hypothesis_refs": ["H1"],
        "assumptions": "assumes payment terms are typical",
        "uncertainty": "single geography only",
        "strategic_relevance": "drives the pricing wedge",
        "falsification_signal": "fast payment adoption would refute",
    }


def _insight_state(evidence=None, hyps=None, insights=None):
    return {
        "evidence": evidence
        if evidence is not None
        else [_ev("EV-1", "H1")],
        "hypotheses": hyps if hyps is not None else [_hyp("H1")],
        "insights": insights or [],
    }


def test_insights_built_classified_and_chained(monkeypatch):
    payload = {
        "insights": [
            _good_insight("STRUCTURAL"),
            _good_insight("FORWARD_IMPLICATION"),
        ],
        "reasoning_chains": [
            {
                "insight_index": 0,
                "method_result_ref": "value_chain",
                "hypothesis_ref": "H1",
                "evidence_refs": ["EV-1"],
                "hypothesis_effect": "primary holds",
                "thesis_consequence": "wedge is viable",
            }
        ],
        "foresight": {
            "critical_uncertainties": ["payment reform pace"],
            "base_case": "slow reform",
            "upside_case": "fast reform",
            "downside_case": "no reform",
            "signposts": ["central bank pilot"],
            "thesis_implications": "wedge widens if slow",
            "strategy_robustness": "robust to base and downside",
            "observable_if_true": "distributor churn rises",
            "would_falsify": "churn stays flat",
        },
    }
    _patch(monkeypatch, _obj_fake(payload))
    insights, frag, audit = derive_insights(
        _insight_state(), [_exec_result("value_chain")]
    )
    assert [i["id"] for i in insights] == ["INS-1", "INS-2"]
    assert insights[0]["stage"] == "ANALYTICAL"
    assert insights[1]["stage"] == "FORWARD"
    chain = frag["reasoning_chains"][0]
    assert chain["insight_ref"] == "INS-1"
    assert chain["reasoning_chain_id"] == "RC-1"
    assert frag["foresight"]["mode"] == "strategic"
    assert frag["foresight"]["grounding"] == "GROUNDED"
    assert audit is not None


def test_no_executed_artifacts_short_circuits(monkeypatch):
    _patch(monkeypatch, _make_fake(raise_if_called=True))
    insufficient = {
        "method_id": "value_chain",
        "status": STATUS_INSUFFICIENT,
        "structure": {},
    }
    insights, frag, audit = derive_insights(
        _insight_state(), [insufficient]
    )
    assert insights == []
    assert frag["reasoning_chains"] == []
    assert frag["foresight"]["grounding"] == "NOT_ESTABLISHED"
    assert audit is None


def test_insight_missing_falsification_fails_loud(monkeypatch):
    bad = _good_insight()
    del bad["falsification_signal"]
    _patch(monkeypatch, _obj_fake({"insights": [bad]}))
    with pytest.raises(RuntimeError):
        derive_insights(_insight_state(), [_exec_result("value_chain")])


def test_insight_unknown_type_fails_loud(monkeypatch):
    bad = _good_insight("MADE_UP")
    _patch(monkeypatch, _obj_fake({"insights": [bad]}))
    with pytest.raises(RuntimeError):
        derive_insights(_insight_state(), [_exec_result("value_chain")])


def test_insight_unresolved_evidence_fails_loud(monkeypatch):
    bad = _good_insight()
    bad["evidence_refs"] = ["EV-404"]
    _patch(monkeypatch, _obj_fake({"insights": [bad]}))
    with pytest.raises(RuntimeError):
        derive_insights(_insight_state(), [_exec_result("value_chain")])


def test_insight_non_executed_method_fails_loud(monkeypatch):
    bad = _good_insight(method_id="jtbd")  # not in executed set
    _patch(monkeypatch, _obj_fake({"insights": [bad]}))
    with pytest.raises(RuntimeError):
        derive_insights(_insight_state(), [_exec_result("value_chain")])


def test_chain_bad_insight_index_fails_loud(monkeypatch):
    payload = {
        "insights": [_good_insight()],
        "reasoning_chains": [
            {
                "insight_index": 5,  # out of range
                "method_result_ref": "value_chain",
                "hypothesis_ref": "H1",
                "evidence_refs": ["EV-1"],
                "hypothesis_effect": "x",
                "thesis_consequence": "y",
            }
        ],
    }
    _patch(monkeypatch, _obj_fake(payload))
    with pytest.raises(RuntimeError):
        derive_insights(_insight_state(), [_exec_result("value_chain")])


def test_chain_unresolved_hypothesis_fails_loud(monkeypatch):
    payload = {
        "insights": [_good_insight()],
        "reasoning_chains": [
            {
                "insight_index": 0,
                "method_result_ref": "value_chain",
                "hypothesis_ref": "H999",  # does not resolve
                "evidence_refs": ["EV-1"],
                "hypothesis_effect": "x",
                "thesis_consequence": "y",
            }
        ],
    }
    _patch(monkeypatch, _obj_fake(payload))
    with pytest.raises(RuntimeError):
        derive_insights(_insight_state(), [_exec_result("value_chain")])


def test_chain_descriptive_method_ref_resolves(monkeypatch):
    # The model may echo the whole artifact line as the ref instead
    # of the bare id; a descriptive ref must resolve to the id, not
    # crash the run. Replicates the real Node 7 crash.
    payload = {
        "insights": [_good_insight()],
        "reasoning_chains": [
            {
                "insight_index": 0,
                "method_result_ref": (
                    "value_chain (weak_link_map) on H1"
                ),
                "hypothesis_ref": "H1",
                "evidence_refs": ["EV-1"],
                "hypothesis_effect": "primary holds",
                "thesis_consequence": "wedge is viable",
            }
        ],
    }
    _patch(monkeypatch, _obj_fake(payload))
    _, frag, _ = derive_insights(
        _insight_state(), [_exec_result("value_chain")]
    )
    chain = frag["reasoning_chains"][0]
    assert chain["method_result_ref"] == "value_chain"


def test_chain_nonexistent_method_ref_fails_loud(monkeypatch):
    # A ref naming a method that did not execute still fails loud --
    # resolution normalises formatting, it does not invent a match.
    payload = {
        "insights": [_good_insight()],
        "reasoning_chains": [
            {
                "insight_index": 0,
                "method_result_ref": "jtbd (job_map) on H1",
                "hypothesis_ref": "H1",
                "evidence_refs": ["EV-1"],
                "hypothesis_effect": "x",
                "thesis_consequence": "y",
            }
        ],
    }
    _patch(monkeypatch, _obj_fake(payload))
    with pytest.raises(RuntimeError):
        derive_insights(
            _insight_state(), [_exec_result("value_chain")]
        )


def test_insight_descriptive_method_id_resolves(monkeypatch):
    # The same normalisation applies to an insight's method_id: a
    # descriptive echo resolves to the bare id and is stored as such.
    ins = _good_insight()
    ins["method_id"] = "value_chain (weak_link_map) on H1"
    _patch(monkeypatch, _obj_fake({"insights": [ins]}))
    insights, _, _ = derive_insights(
        _insight_state(), [_exec_result("value_chain")]
    )
    assert insights[0]["method_id"] == "value_chain"


# =============================================================
# C3 -- claim adjudication + thesis transformation (7D + 7E)
# =============================================================


def _ins(iid="INS-1", itype="STRUCTURAL", hyp="H1"):
    """A minimal C2 insight object for feeding into 7D."""
    return {
        "id": iid,
        "stage": "ANALYTICAL",
        "type": itype,
        "statement": "the payment step is the weak link",
        "method_id": "value_chain",
        "evidence_refs": ["EV-1"],
        "hypothesis_refs": [hyp],
        "assumptions": "typical terms",
        "uncertainty": "one geography",
        "strategic_relevance": "pricing wedge",
        "falsification_signal": "fast payment adoption",
    }


def _adj_state(founder=None, validation=None):
    return {
        "hypotheses": founder
        if founder is not None
        else [_hyp("H1")],
        "decision_context": {"assumption": "premium wins"},
        "validation": validation or {},
    }


def _founder(hid, text, *, primary=False):
    return {
        "id": hid,
        "text": text,
        "origin": "FOUNDER",
        "is_primary": primary,
    }


def test_adjudication_builds_and_maps_supported(monkeypatch):
    payload = {
        "claims": [
            {
                "hypothesis_id": "H1",
                "status": "SUPPORTED",
                "supporting_insights": ["INS-1"],
                "contradicting_insights": [],
                "remaining_uncertainty": "one region",
                "thesis_effect": "primary holds",
            }
        ],
        "thesis_after": "Premium wins where payment is the weak link.",
    }
    _patch(monkeypatch, _obj_fake(payload))
    validation = {
        "per_hypothesis": {
            "H1": {
                "status": "SUPPORTED",
                "hypothesis_confidence": "HIGH",
                "true_contradictions": 0,
            }
        }
    }
    frag, audit = adjudicate_thesis(
        _adj_state([_founder("H1", "premium wins", primary=True)],
                   validation),
        [_ins()],
    )
    entry = frag["claim_adjudication"][0]
    assert entry["status"] == "SUPPORTED"
    assert entry["disposition"] == "SURVIVED"
    assert entry["supporting_insights"] == ["INS-1"]
    assert frag["thesis_status"] == "SUPPORTED"
    assert frag["thesis_before"] == "premium wins"
    assert frag["thesis_after"].startswith("Premium wins")
    assert audit is not None


def test_adjudication_no_insights_short_circuits(monkeypatch):
    _patch(monkeypatch, _make_fake(raise_if_called=True))
    frag, audit = adjudicate_thesis(
        _adj_state([_founder("H1", "premium wins", primary=True)]),
        [],
    )
    assert frag["thesis_status"] == "INCONCLUSIVE"
    assert frag["claim_adjudication"][0]["status"] == "NOT_ESTABLISHED"
    assert audit is None


def test_dropped_claim_fails_loud(monkeypatch):
    payload = {
        "claims": [
            {
                "hypothesis_id": "H1",
                "status": "SUPPORTED",
                "supporting_insights": ["INS-1"],
                "contradicting_insights": [],
                "remaining_uncertainty": "",
                "thesis_effect": "",
            }
        ],
        "thesis_after": "x",
    }
    _patch(monkeypatch, _obj_fake(payload))
    founders = [
        _founder("H1", "premium wins", primary=True),
        _founder("H2", "buyers pay premium"),
    ]
    with pytest.raises(RuntimeError):
        adjudicate_thesis(_adj_state(founders), [_ins()])


def test_unknown_status_fails_loud(monkeypatch):
    payload = {
        "claims": [
            {
                "hypothesis_id": "H1",
                "status": "MAYBE",
                "supporting_insights": [],
                "contradicting_insights": [],
                "remaining_uncertainty": "",
                "thesis_effect": "",
            }
        ],
        "thesis_after": "x",
    }
    _patch(monkeypatch, _obj_fake(payload))
    with pytest.raises(RuntimeError):
        adjudicate_thesis(
            _adj_state([_founder("H1", "premium wins", primary=True)]),
            [_ins()],
        )


def test_unresolved_insight_ref_fails_loud(monkeypatch):
    payload = {
        "claims": [
            {
                "hypothesis_id": "H1",
                "status": "SUPPORTED",
                "supporting_insights": ["INS-404"],
                "contradicting_insights": [],
                "remaining_uncertainty": "",
                "thesis_effect": "",
            }
        ],
        "thesis_after": "x",
    }
    _patch(monkeypatch, _obj_fake(payload))
    with pytest.raises(RuntimeError):
        adjudicate_thesis(
            _adj_state([_founder("H1", "premium wins", primary=True)]),
            [_ins()],
        )


def test_refuted_primary_maps_rejected(monkeypatch):
    payload = {
        "claims": [
            {
                "hypothesis_id": "H1",
                "status": "REFUTED",
                "supporting_insights": [],
                "contradicting_insights": ["INS-1"],
                "remaining_uncertainty": "",
                "thesis_effect": "primary fails",
            }
        ],
        "thesis_after": "Premium does not win.",
    }
    _patch(monkeypatch, _obj_fake(payload))
    frag, _ = adjudicate_thesis(
        _adj_state([_founder("H1", "premium wins", primary=True)]),
        [_ins()],
    )
    assert frag["claim_adjudication"][0]["disposition"] == "FAILED"
    assert frag["thesis_status"] == "REJECTED"


def test_supported_low_conf_maps_weak(monkeypatch):
    payload = {
        "claims": [
            {
                "hypothesis_id": "H1",
                "status": "SUPPORTED",
                "supporting_insights": ["INS-1"],
                "contradicting_insights": [],
                "remaining_uncertainty": "",
                "thesis_effect": "",
            }
        ],
        "thesis_after": "Weakly holds.",
    }
    _patch(monkeypatch, _obj_fake(payload))
    validation = {
        "per_hypothesis": {
            "H1": {
                "status": "SUPPORTED",
                "hypothesis_confidence": "LOW",
                "true_contradictions": 0,
            }
        }
    }
    frag, _ = adjudicate_thesis(
        _adj_state([_founder("H1", "premium wins", primary=True)],
                   validation),
        [_ins()],
    )
    assert frag["thesis_status"] == "WEAK"


def test_missing_thesis_after_fails_loud(monkeypatch):
    payload = {
        "claims": [
            {
                "hypothesis_id": "H1",
                "status": "SUPPORTED",
                "supporting_insights": ["INS-1"],
                "contradicting_insights": [],
                "remaining_uncertainty": "",
                "thesis_effect": "",
            }
        ],
        "thesis_after": "",
    }
    _patch(monkeypatch, _obj_fake(payload))
    with pytest.raises(RuntimeError):
        adjudicate_thesis(
            _adj_state([_founder("H1", "premium wins", primary=True)]),
            [_ins()],
        )


# =============================================================
# C4 -- strategic direction + next action (7F + 7G)
# =============================================================


def _adjud(primary_status="SUPPORTED", pid="H1", claim="premium wins"):
    """A minimal C3 adjudication fragment for feeding into 7F."""
    return {
        "thesis_status": "SUPPORTED",
        "thesis_after": "Premium wins where payment is weak.",
        "claim_adjudication": [
            {
                "hypothesis_id": pid,
                "claim": claim,
                "status": primary_status,
                "disposition": "SURVIVED",
                "supporting_insights": ["INS-1"],
                "contradicting_insights": [],
                "remaining_uncertainty": "one geography only",
                "thesis_effect": "primary holds",
            }
        ],
    }


def _dir_state(hyps=None, enough=True, per=None):
    return {
        "hypotheses": hyps
        if hyps is not None
        else [_founder("H1", "premium wins", primary=True)],
        "validation": {
            "enough_hint": enough,
            "per_hypothesis": per or {},
        },
    }


def _good_direction(direction="CONTINUE"):
    return {
        "direction": direction,
        "insight_refs": ["INS-1"],
        "why_this_direction": "the weak link is grounded",
        "when_to_take_this": "before the next research pass",
    }


def _good_next_action():
    return {
        "next_action": "Interview 5 distributors about payment terms",
        "target_uncertainty": "whether 60-day terms hold outside SG",
        "why_this_action": "closes the geography gap",
        "expected_information_gain": "confirms or refutes the weak link",
        "cost_or_effort": "one week of outreach",
        "possible_outcomes": ["terms confirmed", "terms differ"],
        "effect_on_thesis": "widens or narrows the wedge",
    }


def test_direction_and_next_action_built(monkeypatch):
    payload = {
        "directions": [_good_direction("CONTINUE")],
        "next_action": _good_next_action(),
    }
    _patch(monkeypatch, _obj_fake(payload))
    options, next_action, audit = decide_direction(
        _dir_state(), [_ins()], _adjud("SUPPORTED")
    )
    assert options[0]["direction"] == "CONTINUE"
    assert options[0]["insight_refs"] == ["INS-1"]
    assert next_action["target_uncertainty"].startswith("whether")
    assert audit is not None


def test_direction_no_insights_short_circuits(monkeypatch):
    _patch(monkeypatch, _make_fake(raise_if_called=True))
    options, next_action, audit = decide_direction(
        _dir_state(), [], _adjud("NOT_ESTABLISHED")
    )
    assert options[0]["direction"] == "CONTINUE"
    assert "unvalidated" in next_action["target_uncertainty"]
    assert audit is None


def test_direction_outside_allowed_dropped(monkeypatch):
    # SUPPORTED + sufficient -> allowed {CONTINUE, NARROW}; STOP drops.
    payload = {
        "directions": [_good_direction("STOP")],
        "next_action": _good_next_action(),
    }
    _patch(monkeypatch, _obj_fake(payload))
    options, _, _ = decide_direction(
        _dir_state(), [_ins()], _adjud("SUPPORTED")
    )
    assert all(o["direction"] != "STOP" for o in options)
    assert options[0]["direction"] == "CONTINUE"  # safe fallback


def test_pivot_without_blindspot_vetoed(monkeypatch):
    # REFUTED + sufficient + no validated blind-spot -> allowed {STOP}.
    payload = {
        "directions": [_good_direction("PIVOT")],
        "next_action": _good_next_action(),
    }
    _patch(monkeypatch, _obj_fake(payload))
    options, _, _ = decide_direction(
        _dir_state(), [_ins()], _adjud("REFUTED")
    )
    assert all(o["direction"] != "PIVOT" for o in options)
    assert options[0]["direction"] == "STOP"  # forced by allowed set


def test_pivot_with_blindspot_allowed(monkeypatch):
    payload = {
        "directions": [_good_direction("PIVOT")],
        "next_action": _good_next_action(),
    }
    _patch(monkeypatch, _obj_fake(payload))
    hyps = [
        _founder("H1", "premium wins", primary=True),
        {
            "id": "H2",
            "text": "non-consumption is the real market",
            "origin": "AGENT",
            "is_primary": False,
            "is_investigate_selected": True,
        },
    ]
    per = {"H2": {"status": "SUPPORTED"}}
    options, _, _ = decide_direction(
        _dir_state(hyps=hyps, per=per), [_ins()], _adjud("REFUTED")
    )
    assert options[0]["direction"] == "PIVOT"


def test_insufficient_forces_continue(monkeypatch):
    # enough_hint False -> allowed {CONTINUE}; a NARROW proposal drops.
    payload = {
        "directions": [_good_direction("NARROW")],
        "next_action": _good_next_action(),
    }
    _patch(monkeypatch, _obj_fake(payload))
    options, _, _ = decide_direction(
        _dir_state(enough=False), [_ins()], _adjud("SUPPORTED")
    )
    assert options[0]["direction"] == "CONTINUE"


def test_unresolved_direction_ref_fails_loud(monkeypatch):
    bad = _good_direction("CONTINUE")
    bad["insight_refs"] = ["INS-404"]
    payload = {
        "directions": [bad],
        "next_action": _good_next_action(),
    }
    _patch(monkeypatch, _obj_fake(payload))
    with pytest.raises(RuntimeError):
        decide_direction(_dir_state(), [_ins()], _adjud("SUPPORTED"))


def test_generic_next_action_fails_loud(monkeypatch):
    na = _good_next_action()
    na["next_action"] = "Do more research"
    payload = {
        "directions": [_good_direction("CONTINUE")],
        "next_action": na,
    }
    _patch(monkeypatch, _obj_fake(payload))
    with pytest.raises(RuntimeError):
        decide_direction(_dir_state(), [_ins()], _adjud("SUPPORTED"))


def test_next_action_missing_target_fails_loud(monkeypatch):
    na = _good_next_action()
    na["target_uncertainty"] = ""
    payload = {
        "directions": [_good_direction("CONTINUE")],
        "next_action": na,
    }
    _patch(monkeypatch, _obj_fake(payload))
    with pytest.raises(RuntimeError):
        decide_direction(_dir_state(), [_ins()], _adjud("SUPPORTED"))


# =============================================================
# 7H + node orchestrator
# =============================================================


def _router_fake(payloads):
    """Fake gateway routing each purpose to its canned payload."""

    def _fake(messages, *, purpose, node="", model=None, **kwargs):
        if purpose not in payloads:
            raise AssertionError(f"unexpected purpose {purpose!r}")
        return LLMResult(
            text=json.dumps(payloads[purpose]),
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


def _populated_state():
    return {
        "method_chain": [
            _item("value_chain", "structured_analysis", "H1")
        ],
        "evidence": [_ev("EV-1", "H1")],
        "hypotheses": [_founder("H1", "premium wins", primary=True)],
        "decision_context": {
            "assumption": "premium wins",
            "impact": "MED",
            "reversibility": "B",
        },
        "validation": {
            "enough_hint": True,
            "overall_verdict": "HIGH",
            "per_hypothesis": {
                "H1": {
                    "status": "SUPPORTED",
                    "hypothesis_confidence": "HIGH",
                    "independent_supports": 2,
                    "true_contradictions": 0,
                }
            },
        },
        "insights": [],
    }


def _full_payloads():
    return {
        "node7_method_exec": {
            "results": [
                {
                    "method_id": "value_chain",
                    "structure": {"weak_link": "payment"},
                    "key_findings": ["60-day wait"],
                    "evidence_refs": ["EV-1"],
                    "limitations": "one region",
                }
            ]
        },
        "node7_insights": {
            "insights": [_good_insight("STRUCTURAL")],
            "reasoning_chains": [
                {
                    "insight_index": 0,
                    "method_result_ref": "value_chain",
                    "hypothesis_ref": "H1",
                    "evidence_refs": ["EV-1"],
                    "hypothesis_effect": "primary holds",
                    "thesis_consequence": "wedge viable",
                }
            ],
            "foresight": {
                "critical_uncertainties": ["reform pace"],
                "base_case": "slow",
                "upside_case": "fast",
                "downside_case": "none",
                "signposts": ["pilot"],
                "thesis_implications": "widens",
                "strategy_robustness": "robust",
                "observable_if_true": "churn rises",
                "would_falsify": "churn flat",
            },
        },
        "node7_adjudication": {
            "claims": [
                {
                    "hypothesis_id": "H1",
                    "status": "SUPPORTED",
                    "supporting_insights": ["INS-1"],
                    "contradicting_insights": [],
                    "remaining_uncertainty": "one region",
                    "thesis_effect": "holds",
                }
            ],
            "thesis_after": "Premium wins on the payment weak link.",
        },
        "node7_direction": {
            "directions": [_good_direction("CONTINUE")],
            "next_action": _good_next_action(),
        },
    }


def test_node_populated_run_assembles_full_candidate(monkeypatch):
    _patch(monkeypatch, _router_fake(_full_payloads()))
    out = thesis_synthesis(_populated_state())
    tc = out["thesis_candidate"]
    for key in (
        "method_execution_results",
        "reasoning_chains",
        "foresight",
        "thesis_before",
        "claim_adjudication",
        "thesis_after",
        "thesis_status",
        "next_action",
        "decision_foundation",
    ):
        assert key in tc, f"missing {key}"
    assert tc["thesis_status"] == "SUPPORTED"
    assert len(out["insights"]) == 1
    assert out["strategic_options"][0]["direction"] == "CONTINUE"
    df = tc["decision_foundation"]
    assert df["confidences"]["decision"] == "HIGH"
    assert df["confidences"]["evidence"] == "HIGH"
    nodes = [e.get("node") for e in out["audit_log"]]
    assert "thesis_synthesis" in nodes


def test_node_empty_run_short_circuits(monkeypatch):
    _patch(monkeypatch, _make_fake(raise_if_called=True))
    state = _populated_state()
    state["evidence"] = []  # nothing to ground anything on
    out = thesis_synthesis(state)
    tc = out["thesis_candidate"]
    assert tc["thesis_status"] == "INCONCLUSIVE"
    assert "decision_foundation" in tc
    assert out["insights"] == []
    assert out["strategic_options"][0]["direction"] == "CONTINUE"
    # only the node summary entry -- no stage made a model call
    assert len(out["audit_log"]) == 1
    assert out["audit_log"][0]["node"] == "thesis_synthesis"


def test_decision_confidence_downgrades():
    assert _decision_confidence("HIGH", True, False) == "HIGH"
    assert _decision_confidence("HIGH", False, False) == "MEDIUM"
    assert _decision_confidence("HIGH", True, True) == "MEDIUM"
    assert _decision_confidence("HIGH", False, True) == "LOW"
    assert _decision_confidence("MEDIUM", False, False) == "LOW"
    assert _decision_confidence(None, True, False) == "LOW"


def test_cite_sweep_catches_dangling_insight_ref():
    # A chain cites an insight id that was never minted.
    state = {"evidence": [_ev("EV-1", "H1")]}
    tc = {
        "reasoning_chains": [
            {
                "reasoning_chain_id": "RC-1",
                "insight_ref": "INS-99",
                "evidence_refs": ["EV-1"],
            }
        ]
    }
    with pytest.raises(RuntimeError):
        assemble_decision_foundation(state, tc, [], [])


# =============================================================
# Form 2 -- competing-option comparison
# =============================================================


def _oc_hyps():
    """Primary founder + counter, the two rival options."""
    return [
        _founder("H1", "enter B2B first", primary=True),
        {
            "id": "H3",
            "text": "enter D2C first",
            "origin": "COUNTER",
            "parent_ref": "H1",
        },
    ]


def _oc_state(option_choice=True, hyps=None):
    return {
        "decision_context": {"is_option_choice": option_choice},
        "hypotheses": hyps if hyps is not None else _oc_hyps(),
    }


def _criterion(favors, *, grounding="SUFFICIENT", con=True):
    return {
        "criterion": "trust building",
        "option_positions": [
            {
                "option": "enter B2B first",
                "supporting_insights": ["INS-1"],
                "contradicting_insights": ["INS-1"] if con else [],
                "position_grounding": grounding,
            },
            {
                "option": "enter D2C first",
                "supporting_insights": [],
                "contradicting_insights": ["INS-1"],
                "position_grounding": grounding,
            },
        ],
        "favors": favors,
        "why": "grounded in INS-1",
        "residual_uncertainty": "segment mix",
    }


def test_form2_skipped_when_not_option_choice(monkeypatch):
    _patch(monkeypatch, _make_fake(raise_if_called=True))
    comparison, audit = compare_options(
        _oc_state(option_choice=False), [_ins()], _adjud()
    )
    assert comparison is None
    assert audit is None


def test_form2_no_insights_empty_comparison(monkeypatch):
    _patch(monkeypatch, _make_fake(raise_if_called=True))
    comparison, audit = compare_options(_oc_state(), [], _adjud())
    assert comparison["criteria"] == []
    assert "note" in comparison
    assert audit is None


def test_form2_builds_and_keeps_grounded_favor(monkeypatch):
    payload = {
        "criteria": [_criterion("enter B2B first")],
        "ranking": ["enter B2B first", "enter D2C first"],
        "ranking_sensitivity": "trust building",
    }
    _patch(monkeypatch, _obj_fake(payload))
    comparison, audit = compare_options(
        _oc_state(), [_ins()], _adjud()
    )
    crit = comparison["criteria"][0]
    assert crit["favors"] == "enter B2B first"  # grounded + rebutted
    assert comparison["ranking"][0] == "enter B2B first"
    assert comparison["options"] == ["enter B2B first", "enter D2C first"]
    assert audit is not None


def test_form2_insufficient_grounding_coerced(monkeypatch):
    # Confident favor but a NOT_ESTABLISHED cell -> coerced.
    payload = {
        "criteria": [
            _criterion("enter B2B first", grounding="NOT_ESTABLISHED")
        ],
        "ranking": [],
        "ranking_sensitivity": "",
    }
    _patch(monkeypatch, _obj_fake(payload))
    comparison, _ = compare_options(_oc_state(), [_ins()], _adjud())
    assert comparison["criteria"][0]["favors"] == "NOT_ESTABLISHED"


def test_form2_favor_without_rebuttal_coerced(monkeypatch):
    # Confident favor but no contradicting insight anywhere -> coerced.
    payload = {
        "criteria": [_criterion("enter B2B first", con=False)],
        "ranking": [],
        "ranking_sensitivity": "",
    }
    # remove the counter's contradicting ref too
    payload["criteria"][0]["option_positions"][1][
        "contradicting_insights"
    ] = []
    _patch(monkeypatch, _obj_fake(payload))
    comparison, _ = compare_options(_oc_state(), [_ins()], _adjud())
    assert comparison["criteria"][0]["favors"] == "NOT_ESTABLISHED"


def test_form2_unresolved_ref_fails_loud(monkeypatch):
    crit = _criterion("enter B2B first")
    crit["option_positions"][0]["supporting_insights"] = ["INS-404"]
    payload = {
        "criteria": [crit],
        "ranking": [],
        "ranking_sensitivity": "",
    }
    _patch(monkeypatch, _obj_fake(payload))
    with pytest.raises(RuntimeError):
        compare_options(_oc_state(), [_ins()], _adjud())


def test_node_option_choice_run_includes_comparison(monkeypatch):
    payloads = _full_payloads()
    payloads["node7_option_compare"] = {
        "criteria": [_criterion("enter B2B first")],
        "ranking": ["enter B2B first", "enter D2C first"],
        "ranking_sensitivity": "trust building",
    }
    _patch(monkeypatch, _router_fake(payloads))
    state = _populated_state()
    state["decision_context"]["is_option_choice"] = True
    state["hypotheses"] = _oc_hyps()
    # evidence targets H1 (primary), which is fine for method exec
    out = thesis_synthesis(state)
    tc = out["thesis_candidate"]
    assert "competing_option_comparison" in tc
    assert tc["competing_option_comparison"]["options"] == [
        "enter B2B first",
        "enter D2C first",
    ]


# =============================================================
# Four-lens judgment surfaced in the assembled foundation
# =============================================================


def test_populated_run_carries_four_lens_judgment(monkeypatch):
    # The populated run adjudicates SUPPORTED with HIGH confidence,
    # so the four lenses read as a validated, decision-ready thesis.
    _patch(monkeypatch, _router_fake(_full_payloads()))
    out = thesis_synthesis(_populated_state())
    judg = out["thesis_candidate"]["decision_foundation"]["judgment"]
    assert set(judg) == {
        "evidence_verdict",
        "analytical_plausibility",
        "thesis_state",
        "decision_readiness",
    }
    assert judg["evidence_verdict"] == "SUPPORTED"
    assert judg["thesis_state"] == "VALIDATED"


def test_foundation_surfaces_research_mode(monkeypatch):
    # A PLACEHOLDER run must carry that flag into the foundation so
    # the report can label itself a structural demo, not validated.
    _patch(monkeypatch, _router_fake(_full_payloads()))
    state = _populated_state()
    state["research_mode"] = "PLACEHOLDER"
    out = thesis_synthesis(state)
    df = out["thesis_candidate"]["decision_foundation"]
    assert df["research_mode"] == "PLACEHOLDER"


def test_foundation_research_mode_defaults_live(monkeypatch):
    # With no flag set, the foundation defaults to LIVE (no demo
    # banner is shown for a real run).
    _patch(monkeypatch, _router_fake(_full_payloads()))
    out = thesis_synthesis(_populated_state())
    df = out["thesis_candidate"]["decision_foundation"]
    assert df["research_mode"] == "LIVE"


def test_insights_carry_title(monkeypatch):
    # The insight prompt now asks for a short concept title; the
    # builder parses it (optional, defaults empty when absent).
    _patch(monkeypatch, _router_fake(_full_payloads()))
    out = thesis_synthesis(_populated_state())
    for ins in out["insights"]:
        assert "title" in ins


def test_structured_exec_recovers_from_bad_json(monkeypatch):
    # The model returns invalid JSON on the first method-exec call
    # (a real failure mode on long artifacts) and valid JSON on the
    # corrective retry. The run recovers instead of crashing.
    good = _full_payloads()["node7_method_exec"]
    calls = {"exec": 0}

    def _fake(messages, *, purpose, node="", model=None, **kwargs):
        payloads = _full_payloads()
        if purpose == "node7_method_exec":
            calls["exec"] += 1
            text = '{"results": [{"method_id": "value_chain"'  # broken
        elif purpose == "node7_method_exec_retry":
            text = json.dumps(good)  # corrective retry succeeds
        else:
            text = json.dumps(payloads[purpose])
        return LLMResult(
            text=text,
            model="fake-model",
            usage={"prompt_tokens": 1, "completion_tokens": 1,
                   "total_tokens": 2},
            cost_usd=0.0,
            audit_entry={"type": "llm_call", "node": node,
                         "purpose": purpose},
        )

    _patch(monkeypatch, _fake)
    out = thesis_synthesis(_populated_state())
    # It recovered: a real artifact exists and the run assembled.
    results = out["thesis_candidate"]["method_execution_results"]
    assert any(r["status"] == STATUS_EXECUTED for r in results)
    assert calls["exec"] == 1  # first call broke, retry rescued it
