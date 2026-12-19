"""Tests for the HTML report renderer.

Pure string-in/string-out checks: the body carries the right sections
and honest labelling, the rating scale maps verdicts to colour tiers,
and the download document is self-contained with placeholder-labelled
citations. No browser, no Streamlit.
"""

from __future__ import annotations

from strategy_engine.report import build_c_level_report
from strategy_engine.report_html import (
    REPORT_CSS,
    build_download_html,
    render_report_html,
)

# A small but complete-enough foundation to exercise every section.
_FOUNDATION = {
    "research_mode": "PLACEHOLDER",
    "thesis_before": "Premium buyers will pay enough to offset import cost.",
    "thesis_after": "Premium demand is plausible; viability not established.",
    "judgment": {
        "evidence_verdict": "LOW",
        "analytical_plausibility": "MEDIUM",
        "thesis_state": "INCONCLUSIVE",
        "decision_readiness": "LOW",
    },
    "whats_missing": ["Willingness to pay is unproven."],
    "claim_summary": [
        {
            "hypothesis_id": "H1",
            "claim": "Premium demand exists",
            "evidence_status": "NOT_ESTABLISHED",
            "status": "PLAUSIBLE",
            "disposition": "CHANGED",
        }
    ],
    "foresight": {
        "observable_if_true": ["Repeat purchase stays strong."],
        "would_falsify": ["Buyers pick cheaper substitutes."],
        "signposts": ["price-premium elasticity"],
        "thesis_implications": ["Enter via trusted partners first."],
    },
    "next_action": {
        "next_action": "Build a landed-cost model for one city.",
        "why_this_action": "Cost side is unknown.",
        "target_uncertainty": "unit economics",
        "possible_outcomes": ["Viable: proceed to WTP."],
        "do_not_do_yet": ["Do not scale acquisition."],
    },
}
_INSIGHTS = [
    {
        "title": "It may be a trust thesis",
        "statement": "Premium may depend on trust, not the label.",
        "strategic_relevance": "Changes the moat.",
        "uncertainty": "HIGH here",
        "method_id": "value_chain",
        "stage": "ANALYTICAL",
    }
]
_BLIND = [
    {
        "blind_spot_category": "missing_actor",
        "text": "The real gatekeeper may be a distributor.",
        "is_investigate_selected": False,
        "origin": "AGENT",
    }
]


def _report():
    return build_c_level_report(
        _FOUNDATION, _INSIGHTS, _BLIND, "Maybe it is status, not organic.",
        [{"method_id": "value_chain", "status": "EXECUTED"}],
    )


def test_body_has_journey_and_all_read_sections():
    html = render_report_html(_report(), problem="How to launch profitably")
    assert "ise-journey" in html
    assert "Executive judgment" in html
    assert "What changed our view" in html
    assert "Thesis adjudication" in html
    assert "Strategic foresight" in html
    assert "Suggested next action" in html
    # Problem statement surfaces when passed.
    assert "How to launch profitably" in html


def test_demo_banner_only_on_placeholder():
    demo = render_report_html(_report())
    assert "not verified evidence" in demo.lower()
    live_foundation = dict(_FOUNDATION, research_mode="LIVE")
    live = render_report_html(
        build_c_level_report(live_foundation, _INSIGHTS, _BLIND, "", [])
    )
    assert "not verified evidence" not in live.lower()


def test_rating_legend_is_present_where_the_scale_shows():
    html = render_report_html(_report())
    # Legend appears (mandatory wherever the scale is used).
    assert "ise-legend" in html
    assert "plausible with conditions" in html.lower()


def test_verdict_maps_to_colour_tier():
    html = render_report_html(_report())
    # INCONCLUSIVE is a strong-negative -> orange tier badge/box.
    assert "ise-judge o" in html
    # A green tier appears somewhere (INVESTIGATED / supported scale).
    assert "ise-badge" in html


def test_html_escapes_engine_text():
    foundation = dict(_FOUNDATION, thesis_before="a <script> & b")
    html = render_report_html(
        build_c_level_report(foundation, [], [], "", [])
    )
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_download_is_self_contained_with_citations():
    sources = [
        {
            "url": "https://stub.local/1",
            "title": "Stub source 1",
            "target_hypothesis_id": "H1",
            "method_id": "value_chain",
            "raw_snippet": "Placeholder result 1.",
        }
    ]
    doc = build_download_html(
        _report(), sources, problem="How to launch",
        run_id="run-abc", created_at="2026-08-22",
    )
    assert doc.startswith("<!DOCTYPE html>")
    # Styles are inlined (self-contained), not linked to an app.
    assert REPORT_CSS.strip()[:20] in doc
    # Citations present and honestly labelled on a placeholder run.
    assert "Sources &amp; citations" in doc
    assert "placeholder" in doc.lower()
    assert "https://stub.local/1" in doc
    assert "run-abc" in doc


def test_download_citations_absent_when_no_sources():
    doc = build_download_html(_report(), [], problem="x")
    assert "Sources &amp; citations" not in doc
