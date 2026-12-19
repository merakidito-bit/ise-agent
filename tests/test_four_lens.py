"""Tests for the four-lens judgment and the evidence clamp.

The single collapsed thesis status is replaced by four separated
lenses -- Evidence Verdict, Analytical Plausibility, Thesis State,
Decision Readiness -- and both the new Thesis State and the legacy
thesis_status are hard-clamped so they never outrun the ledger.
These tests exercise each derivation and reproduce the exact
inconsistency seen in the persisted run (a partially-supported claim
over zero-support evidence).
"""

from __future__ import annotations

from strategy_engine.nodes.thesis_synthesis import (
    STATUS_EXECUTED,
    STATUS_INSUFFICIENT,
    _analytical_plausibility,
    _evidence_verdict,
    _four_lens_judgment,
    _thesis_state,
    _thesis_status_from_primary,
    _uncertainty_level,
)


# -- _uncertainty_level ---------------------------------------


def test_uncertainty_leading_word():
    assert _uncertainty_level("HIGH -- no data") == "HIGH"
    assert _uncertainty_level("LOW, well grounded") == "LOW"
    assert _uncertainty_level("MEDIUM -- some gaps") == "MEDIUM"


def test_uncertainty_medium_high_reads_as_medium():
    # A hyphenated compound keeps only the leading word.
    assert _uncertainty_level("MEDIUM-HIGH causal risk") == "MEDIUM"


def test_uncertainty_unknown_defaults_medium():
    assert _uncertainty_level("") == "MEDIUM"
    assert _uncertainty_level("uncertain") == "MEDIUM"


# -- _evidence_verdict ----------------------------------------


def test_verdict_counts_refuted():
    per = {"independent_supports": 0, "true_contradictions": 2}
    assert _evidence_verdict(per) == "REFUTED"


def test_verdict_counts_supported_and_partial():
    assert (
        _evidence_verdict(
            {"independent_supports": 2, "true_contradictions": 0}
        )
        == "SUPPORTED"
    )
    assert (
        _evidence_verdict(
            {"independent_supports": 1, "true_contradictions": 0}
        )
        == "PARTIALLY_SUPPORTED"
    )


def test_verdict_zero_support_is_inconclusive():
    per = {"independent_supports": 0, "true_contradictions": 0}
    assert _evidence_verdict(per) == "INCONCLUSIVE"


def test_verdict_falls_back_to_confidence_when_no_count():
    # No independent_supports key -> use hypothesis confidence.
    assert (
        _evidence_verdict({"hypothesis_confidence": "HIGH"})
        == "SUPPORTED"
    )
    assert (
        _evidence_verdict({"hypothesis_confidence": "LOW"})
        == "INCONCLUSIVE"
    )


# -- _analytical_plausibility ---------------------------------


def _ins(unc):
    return {"uncertainty": unc}


def test_plausibility_weak_without_execution():
    results = [{"status": STATUS_INSUFFICIENT}]
    assert _analytical_plausibility(results, [_ins("LOW")]) == "WEAK"


def test_plausibility_conditions_when_a_method_could_not_run():
    results = [
        {"status": STATUS_EXECUTED},
        {"status": STATUS_INSUFFICIENT},
    ]
    got = _analytical_plausibility(results, [_ins("LOW")])
    assert got == "PLAUSIBLE_WITH_CONDITIONS"


def test_plausibility_conditions_when_mostly_high_uncertainty():
    results = [{"status": STATUS_EXECUTED}]
    insights = [_ins("HIGH"), _ins("HIGH"), _ins("MEDIUM")]
    got = _analytical_plausibility(results, insights)
    assert got == "PLAUSIBLE_WITH_CONDITIONS"


def test_plausibility_strong_when_low_uncertainty():
    results = [{"status": STATUS_EXECUTED}]
    insights = [_ins("LOW"), _ins("LOW"), _ins("LOW")]
    assert _analytical_plausibility(results, insights) == "STRONG"


def test_plausibility_plausible_when_mixed():
    results = [{"status": STATUS_EXECUTED}]
    insights = [_ins("MEDIUM"), _ins("MEDIUM"), _ins("LOW")]
    assert _analytical_plausibility(results, insights) == "PLAUSIBLE"


# -- _thesis_state (hard clamp) -------------------------------


def test_state_clamped_to_unvalidated_on_inconclusive():
    # Even a partially-supported claim cannot pass the clamp.
    assert _thesis_state("INCONCLUSIVE", "PARTIALLY_SUPPORTED") == (
        "UNVALIDATED"
    )


def test_state_refuted_and_partial():
    assert _thesis_state("REFUTED", "SUPPORTED") == "REFUTED"
    assert _thesis_state("PARTIALLY_SUPPORTED", "SUPPORTED") == (
        "PARTIALLY_VALIDATED"
    )


def test_state_validated_only_on_supported_evidence():
    assert _thesis_state("SUPPORTED", "SUPPORTED") == "VALIDATED"
    assert _thesis_state("SUPPORTED", "PARTIALLY_SUPPORTED") == (
        "PARTIALLY_VALIDATED"
    )


# -- legacy thesis_status clamp -------------------------------


def _val(pid, **per):
    return {"per_hypothesis": {pid: per}}


def test_status_clamp_partial_over_zero_support():
    # The persisted-run bug: claim PARTIALLY_SUPPORTED, evidence has
    # zero independent support -> honest status is INCONCLUSIVE.
    primary = {"id": "H1"}
    adjud = [{"hypothesis_id": "H1", "status": "PARTIALLY_SUPPORTED"}]
    val = _val(
        "H1",
        hypothesis_confidence="LOW",
        independent_supports=0,
        true_contradictions=0,
    )
    assert _thesis_status_from_primary(primary, adjud, val) == (
        "INCONCLUSIVE"
    )


def test_status_partial_survives_with_real_support():
    primary = {"id": "H1"}
    adjud = [{"hypothesis_id": "H1", "status": "PARTIALLY_SUPPORTED"}]
    val = _val(
        "H1",
        hypothesis_confidence="MEDIUM",
        independent_supports=2,
        true_contradictions=0,
    )
    assert _thesis_status_from_primary(primary, adjud, val) == (
        "PARTIALLY_SUPPORTED"
    )


def test_status_supported_unchanged_by_clamp():
    primary = {"id": "H1"}
    adjud = [{"hypothesis_id": "H1", "status": "SUPPORTED"}]
    val = _val(
        "H1", hypothesis_confidence="HIGH", true_contradictions=0
    )
    assert _thesis_status_from_primary(primary, adjud, val) == (
        "SUPPORTED"
    )


# -- full four-lens, persisted-run reproduction ---------------


def test_four_lens_reproduces_persisted_run():
    # Primary H1 as persisted: LOW confidence, zero support, the
    # model adjudicated the claim PARTIALLY_SUPPORTED; two methods
    # executed, one insufficient, insights mostly medium/high.
    p_per = {
        "hypothesis_confidence": "LOW",
        "independent_supports": 0,
        "true_contradictions": 0,
    }
    results = [
        {"status": STATUS_INSUFFICIENT},
        {"status": STATUS_EXECUTED},
        {"status": STATUS_EXECUTED},
    ]
    insights = [_ins("HIGH"), _ins("MEDIUM"), _ins("MEDIUM")]
    judgment = _four_lens_judgment(
        p_per, "PARTIALLY_SUPPORTED", results, insights, "LOW"
    )
    assert judgment["evidence_verdict"] == "INCONCLUSIVE"
    assert judgment["thesis_state"] == "UNVALIDATED"
    assert judgment["analytical_plausibility"] == (
        "PLAUSIBLE_WITH_CONDITIONS"
    )
    assert judgment["decision_readiness"] == "LOW"


# -- Block 5a: foresight honesty + claim-level evidence --------

from strategy_engine.nodes.thesis_synthesis import (  # noqa: E402
    _build_foresight,
)


def test_foresight_grounding_structural_demo_on_placeholder():
    fs = _build_foresight({"base_case": "x"}, "PLACEHOLDER")
    assert fs["grounding"] == "STRUCTURAL_DEMO"


def test_foresight_grounding_grounded_on_live():
    fs = _build_foresight({"base_case": "x"}, "LIVE")
    assert fs["grounding"] == "GROUNDED"


def test_claim_summary_carries_evidence_status(monkeypatch):
    # Claim-level evidence status is derived from the ledger, kept
    # separate from the model's analytical claim status.
    from strategy_engine.nodes.thesis_synthesis import (
        assemble_decision_foundation,
    )

    state = {
        "validation": {
            "per_hypothesis": {
                "H1": {
                    "hypothesis_confidence": "LOW",
                    "independent_supports": 0,
                    "true_contradictions": 0,
                }
            }
        },
        "hypotheses": [
            {"id": "H1", "origin": "FOUNDER", "is_primary": True}
        ],
    }
    tc = {
        "claim_adjudication": [
            {
                "hypothesis_id": "H1",
                "claim": "buyers pay a premium",
                "status": "PARTIALLY_SUPPORTED",
                "disposition": "CHANGED",
            }
        ],
        "next_action": {},
        "foresight": {},
    }
    df = assemble_decision_foundation(state, tc, [], [])
    claim = df["claim_summary"][0]
    # Analytical status kept; ledger-based evidence status added.
    assert claim["status"] == "PARTIALLY_SUPPORTED"
    assert claim["evidence_status"] == "INCONCLUSIVE"
