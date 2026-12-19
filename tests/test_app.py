"""Tests for the Streamlit shell (0f).

Uses Streamlit's in-process AppTest harness to run ``app.py`` and
click through both human-in-the-loop paths, proving the
interrupt/resume round-trip works through the guided input panel
and the UI state machine. Widgets are selected by key so the tests
do not depend on element order. The checkpoint database is
redirected to a temporary directory so runs are reproducible.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("ENGINE_DATA_DIR", tempfile.mkdtemp())

from streamlit.testing.v1 import AppTest

from strategy_engine.core.llm import LLMResult

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _fake_call_llm(messages, *, purpose, node="", model=None, **kwargs):
    """Fake gateway so the shell tests never make a real LLM call.

    Node 1 is the only real node exercised here. The question path
    needs a candidate for the G1 panel to render; the thesis path
    only needs the option-choice flag.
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
            "atomic_hypotheses": ["premium positioning wins"],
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
    """Patch the gateway for every shell test in this module."""
    monkeypatch.setattr(
        "strategy_engine.core.llm.call_llm", _fake_call_llm
    )


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    return at


def _textarea(at: AppTest, key: str):
    return next(t for t in at.text_area if t.key == key)


def _click(at: AppTest, label: str) -> AppTest:
    for button in at.button:
        if button.label == label:
            return button.click().run()
    raise AssertionError(f"button {label!r} not found")


def _click_key(at: AppTest, key: str) -> AppTest:
    return next(b for b in at.button if b.key == key).click().run()


def _click_start(at: AppTest) -> AppTest:
    return next(
        b for b in at.button if "Start analysis" in b.label
    ).click().run()


def _start_thesis(at: AppTest) -> AppTest:
    """Switch to thesis mode and fill the three required fields."""
    _click_key(at, "mode_thesis")
    _textarea(at, "t_affected").set_value("procurement managers").run()
    _textarea(at, "t_problem").set_value("unreliable repeat supply").run()
    _textarea(at, "t_assumption").set_value("reliability beats assortment").run()
    return at


def test_boots_at_idle_in_question_mode() -> None:
    at = _fresh_app()
    assert at.session_state["phase"] == "idle"
    # Question mode shows the question field and hides thesis fields.
    assert any(t.key == "q_question" for t in at.text_area)
    assert not any(t.key == "t_assumption" for t in at.text_area)


def test_thesis_mode_swaps_in_the_guided_template() -> None:
    at = _fresh_app()
    _click_key(at, "mode_thesis")
    keys = {t.key for t in at.text_area}
    assert {"t_affected", "t_problem", "t_assumption", "t_context"} <= keys


def test_thesis_path_runs_to_done_on_approve() -> None:
    at = _start_thesis(_fresh_app())
    at = _click_start(at)
    assert at.session_state["phase"] == "awaiting_review"  # thesis skips G1
    at = _click_key(at, "dec_approve")
    assert at.session_state["phase"] == "done"
    assert at.session_state["final_state"]["human_decision"]["choice"] == "approve"


def test_thesis_seeds_decision_context_fields() -> None:
    at = _start_thesis(_fresh_app())
    at = _click_start(at)
    at = _click_key(at, "dec_approve")
    dc = at.session_state["final_state"]["decision_context"]
    # The guided template fields land in decision_context under the new
    # affected_party key (D30/D31 amendment), with the D28 stakes.
    assert dc["affected_party"] == "procurement managers"
    assert dc["assumption"] == "reliability beats assortment"
    assert dc["impact"] in {"LOW", "MED", "HIGH"}
    assert dc["reversibility"] in {"A", "B", "C"}


def test_thesis_run_blocked_when_required_fields_empty() -> None:
    at = _fresh_app()
    _click_key(at, "mode_thesis")
    at = _click_start(at)  # nothing filled
    assert at.session_state["phase"] == "idle"
    assert len(at.error) >= 1


def test_question_path_pick_candidate_then_review() -> None:
    """Question -> G1 shows a candidate -> pick it -> review."""
    at = _fresh_app()
    _textarea(at, "q_question").set_value("B2B or D2C first?").run()
    at = _click_start(at)
    assert at.session_state["phase"] == "awaiting_g1"
    # The engine's candidate is offered at G1 (id C1 assigned by node 1).
    payload = at.session_state["interrupt_payload"]
    assert payload["candidates"][0]["id"] == "C1"

    # The candidate is a selectable card, driven by key (not a radio).
    at = _click_key(at, "g1cand_C1")
    at = _click(at, "Confirm this thesis")
    assert at.session_state["phase"] == "awaiting_review"


def test_question_path_write_own_then_review() -> None:
    """The 'write my own' escape hatch reaches review too."""
    at = _fresh_app()
    _textarea(at, "q_question").set_value("B2B or D2C first?").run()
    at = _click_start(at)
    assert at.session_state["phase"] == "awaiting_g1"

    # Selecting the write-my-own card reveals the free-text fields.
    at = _click_key(at, "g1own_custom")
    _textarea(at, "g1_assumption").set_value(
        "trust is the real bottleneck"
    ).run()
    at = _click(at, "Confirm this thesis")
    assert at.session_state["phase"] == "awaiting_review"


def test_request_more_opens_the_target_panel() -> None:
    """Request more is a two-step: first it opens the target panel."""
    at = _start_thesis(_fresh_app())
    at = _click_start(at)
    at = _click_key(at, "dec_request")
    # It does not resume yet; it pauses on the target-picking panel.
    assert at.session_state["phase"] == "awaiting_request_target"
    # The engine surfaced at least one candidate research target.
    payload = at.session_state["interrupt_payload"]
    assert payload["request_more_candidates"]


def test_request_more_pick_candidate_loops_back_to_review() -> None:
    """Sending the default (engine) candidate loops back to review."""
    at = _start_thesis(_fresh_app())
    at = _click_start(at)
    at = _click_key(at, "dec_request")
    assert at.session_state["phase"] == "awaiting_request_target"
    # The radio defaults to the first engine candidate; send it.
    at = _click(at, "Send request")
    assert at.session_state["phase"] == "awaiting_review"
    at = _click_key(at, "dec_reject")
    assert at.session_state["phase"] == "done"
    assert at.session_state["final_state"]["human_decision"]["choice"] == "reject"


def test_request_more_write_own_target_loops_back() -> None:
    """The free-text target escape hatch reaches review too."""
    at = _start_thesis(_fresh_app())
    at = _click_start(at)
    at = _click_key(at, "dec_request")
    at = _click_key(at, "rtown_custom")
    _textarea(at, "rt_uncertainty").set_value(
        "willingness to pay a premium"
    ).run()
    at = _click(at, "Send request")
    assert at.session_state["phase"] == "awaiting_review"
    at = _click_key(at, "dec_approve")
    assert at.session_state["phase"] == "done"
    assert at.session_state["final_state"]["human_decision"]["choice"] == "approve"


def test_request_target_back_returns_to_review() -> None:
    """Back from the target panel returns without resuming."""
    at = _start_thesis(_fresh_app())
    at = _click_start(at)
    at = _click_key(at, "dec_request")
    at = _click(at, "Back to report")
    assert at.session_state["phase"] == "awaiting_review"


def test_reset_returns_to_idle() -> None:
    at = _start_thesis(_fresh_app())
    at = _click_start(at)
    at = _click_key(at, "dec_approve")
    at = _click(at, "Start over")
    assert at.session_state["phase"] == "idle"


def test_review_panel_renders_c_level_report() -> None:
    """The Node 8 panel shows the C-level report, not a thin brief.

    The report is rendered as styled HTML (design-system layout), so
    the section headings and the demo banner live inside markdown
    element values rather than as native subheader/warning widgets.
    """
    at = _start_thesis(_fresh_app())
    at = _click_start(at)
    assert at.session_state["phase"] == "awaiting_review"
    blob = " ".join(m.value for m in at.markdown)
    assert "Executive judgment" in blob
    assert "Thesis adjudication" in blob
    assert "What changed our view" in blob
    # The three human choices are the decision cards, keyed dec_*.
    keys = {b.key for b in at.button}
    assert {"dec_approve", "dec_request", "dec_reject"} <= keys
    # Placeholder research surfaces the honest demo labelling.
    assert "not verified evidence" in blob.lower()
