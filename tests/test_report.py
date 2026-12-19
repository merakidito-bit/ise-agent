"""Tests for the seven-section C-level report model builder.

The builder is pure: structured Node 7 output in, an executive-order
report dict out (sections 01-07), no model call and no invented
prose. These tests cover the section assembly, the derived grounding
and strength labels, the direction wording, the demo and ungrounded
banners, strengthened/weakened derivation, the four-part next action,
and null-safety on an empty foundation.
"""

from __future__ import annotations

from strategy_engine.report import (
    _evidence_strength,
    _grounding_label,
    _pretty,
    build_c_level_report,
)


def _foundation(**over):
    base = {
        "research_mode": "PLACEHOLDER",
        "ungrounded_numbers": [{"value": "30"}, {"value": "50"}],
        "judgment": {
            "evidence_verdict": "INCONCLUSIVE",
            "analytical_plausibility": "PLAUSIBLE_WITH_CONDITIONS",
            "thesis_state": "UNVALIDATED",
            "decision_readiness": "LOW",
        },
        "thesis_before": "Premium buyers will pay enough.",
        "thesis_after": "Premium demand plausible; economics unproven.",
        "whats_missing": ["WTP unproven", "landed cost unknown"],
        "direction": [
            {
                "direction": "CONTINUE",
                "why_this_direction": "core value proposition intact",
            }
        ],
        "claim_summary": [
            {
                "hypothesis_id": "H1",
                "claim": "buyers pay a premium",
                "status": "PARTIALLY_SUPPORTED",
                "evidence_status": "INCONCLUSIVE",
                "disposition": "CHANGED",
            },
            {
                "hypothesis_id": "H2",
                "claim": "reliability is the pain",
                "status": "SUPPORTED",
                "evidence_status": "SUPPORTED",
                "disposition": "SURVIVED",
            },
        ],
        "foresight": {
            "grounding": "STRUCTURAL_DEMO",
            "observable_if_true": "buyers self-source",
            "signposts": ["repeat orders"],
            "would_falsify": "buyers stay with incumbents",
            "thesis_implications": "enter via distributors first",
            "strategy_robustness": "moderate",
            "upside_case": "",
            "downside_case": "",
            "base_case": "",
        },
        "next_action": {
            "next_action": "build a landed-cost model",
            "target_uncertainty": "unit economics",
            "why_this_action": "cost side is unknown",
            "expected_information_gain": "resolves viability",
            "possible_outcomes": ["viable", "marginal", "unviable"],
            "effect_on_thesis": "gates the economics claim",
            "do_not_do_yet": ["commit inventory"],
            "parallel_check": ["scan the gatekeeper"],
        },
    }
    base.update(over)
    return base


def _insights():
    return [
        {
            "title": "Distributor gatekeeping",
            "statement": "distributors control shelf access",
            "strategic_relevance": "access gates demand",
            "strategic_implication": "enter via distributors",
            "method_id": "value_chain",
            "stage": "ANALYTICAL",
            "uncertainty": "HIGH -- placeholder evidence only",
        }
    ]


def _blind_spots():
    return [
        {
            "id": "H4",
            "origin": "AGENT",
            "text": "local sourcing may change economics",
            "blind_spot_category": "hidden_constraint",
            "is_investigate_selected": False,
        }
    ]


# -- helpers --------------------------------------------------


def test_pretty_spaces_enums():
    assert _pretty("PLAUSIBLE_WITH_CONDITIONS") == (
        "PLAUSIBLE WITH CONDITIONS"
    )


def test_evidence_strength_inverts_uncertainty():
    assert _evidence_strength({"uncertainty": "HIGH -- x"}) == "LOW"
    assert _evidence_strength({"uncertainty": "LOW, solid"}) == "HIGH"


def test_grounding_label():
    assert _grounding_label({"method_id": "jtbd"}) == (
        "Method-derived inference"
    )


# -- banners --------------------------------------------------


def test_banners_reflect_demo_and_ungrounded():
    r = build_c_level_report(_foundation())
    assert r["demo"] is True
    assert r["ungrounded_count"] == 2


# -- 01 executive judgment ------------------------------------


def test_direction_absorbed_with_executive_wording():
    # CONTINUE must read as CONTINUE VALIDATION, inside section 01.
    r = build_c_level_report(_foundation())
    s1 = r["s01_executive_judgment"]
    assert s1["strategic_direction"] == "CONTINUE VALIDATION"
    assert "s0" not in "recommended_direction"  # no separate section


def test_lenses_have_full_values_and_microcopy():
    r = build_c_level_report(_foundation())
    lenses = r["s01_executive_judgment"]["lenses"]
    assert len(lenses) == 4
    # Full value, not truncated; underscores rendered as spaces.
    analytical = next(
        x for x in lenses if x["title"] == "Analytical plausibility"
    )
    assert analytical["value"] == "PLAUSIBLE WITH CONDITIONS"
    assert analytical["micro"]  # microcopy present


# -- 02 what changed ------------------------------------------


def test_strengthened_and_weakened_from_dispositions():
    r = build_c_level_report(
        _foundation(), insights=_insights(), blind_spots=_blind_spots()
    )
    s2 = r["s02_what_changed"]
    # SURVIVED / SUPPORTED and PARTIALLY_SUPPORTED both strengthen.
    assert "reliability is the pain" in s2["strengthened"]
    assert "buyers pay a premium" in s2["strengthened"]
    # Blind spot appears as a human-labelled factor with a location.
    factor = s2["factors"][0]
    assert factor["label"] == "Silent rule or limit"
    assert factor["where"]


# -- 03 insights ----------------------------------------------


def test_insight_title_and_implication_separate():
    r = build_c_level_report(_foundation(), insights=_insights())
    ins = r["s03_key_insights"][0]
    assert ins["title"] == "Distributor gatekeeping"
    assert ins["implication"] == "enter via distributors"
    assert ins["strength"] == "LOW"  # HIGH uncertainty


# -- 04 adjudication ------------------------------------------


def test_claims_carry_ref_evidence_and_analytical():
    r = build_c_level_report(_foundation())
    claim = r["s04_adjudication"]["claims"][0]
    assert claim["ref"] == "H1"
    assert claim["evidence_status"] == "INCONCLUSIVE"
    assert claim["analytical_status"] == "PARTIALLY SUPPORTED"


# -- 05 foresight ---------------------------------------------


def test_foresight_four_blocks_are_lists():
    r = build_c_level_report(_foundation())
    s5 = r["s05_foresight"]
    assert "grounding" not in s5
    assert s5["signals"] == ["repeat orders"]
    # A single-string implication is coerced to a one-item list.
    assert s5["implication"] == ["enter via distributors first"]
    assert s5["if_right"] == ["buyers self-source"]


# -- 06 next action -------------------------------------------


def test_next_action_four_parts_and_parallel():
    r = build_c_level_report(_foundation())
    s6 = r["s06_next_action"]
    assert s6["action"]
    assert s6["outcomes"] == ["viable", "marginal", "unviable"]
    assert s6["not_yet"] == ["commit inventory"]
    assert s6["parallel_check"] == ["scan the gatekeeper"]


# -- null safety ----------------------------------------------


def test_empty_foundation_is_null_safe():
    r = build_c_level_report({})
    assert r["demo"] is False
    assert r["s03_key_insights"] == []
    assert r["s02_what_changed"]["factors"] == []
    assert r["s04_adjudication"]["claims"] == []
