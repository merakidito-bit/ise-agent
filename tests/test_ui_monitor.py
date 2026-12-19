"""Tests for the pure sidebar-monitor logic.

These cover the row layout (gate visibility per entry mode) and the
status maths at each stage of a run, with no Streamlit involved.
"""

from __future__ import annotations

from strategy_engine.ui_monitor import (
    DONE,
    G1_KEY,
    HITL_KEY,
    PAUSED,
    PENDING,
    RUNNING,
    derive_statuses,
    gate_of_chunk,
    interrupt_payload,
    monitor_rows,
)


class _FakeInterrupt:
    def __init__(self, value):
        self.value = value


def _keys(entry_mode):
    return [r["key"] for r in monitor_rows(entry_mode)]


def test_question_run_lists_the_confirm_gate():
    keys = _keys("question")
    assert G1_KEY in keys
    assert keys[0] == "decision_context"
    assert keys[-1] == "memory_output"
    assert HITL_KEY in keys


def test_thesis_run_hides_the_confirm_gate():
    keys = _keys("thesis")
    assert G1_KEY not in keys
    # The dormant discovery node is never shown either.
    assert "entry_discovery" not in keys


def test_first_process_runs_before_anything_completes():
    st = derive_statuses("thesis", set(), gate=None, finished=False)
    assert st["decision_context"] == RUNNING
    assert st["hypothesis_engine"] == PENDING


def test_completed_nodes_go_done_and_next_runs():
    completed = {"decision_context", "hypothesis_engine"}
    st = derive_statuses("thesis", completed, gate=None, finished=False)
    assert st["decision_context"] == DONE
    assert st["hypothesis_engine"] == DONE
    assert st["analytical_router"] == RUNNING


def test_g1_pause_shows_framing_done_and_gate_paused():
    st = derive_statuses("question", set(), gate="G1", finished=False)
    # Framing produced the candidate theses; at the confirm gate it
    # reads as done, not running (clearer for the user).
    assert st["decision_context"] == DONE
    assert st[G1_KEY] == PAUSED
    # No later process row runs while paused.
    assert st["hypothesis_engine"] == PENDING


def test_g1_done_once_node1_completes():
    st = derive_statuses(
        "question", {"decision_context"}, gate=None, finished=False
    )
    assert st[G1_KEY] == DONE


def test_hitl_pause_marks_decision_gate_paused():
    completed = {
        "decision_context",
        "hypothesis_engine",
        "analytical_router",
        "research_execution",
        "evidence_validation",
        "thesis_synthesis",
    }
    st = derive_statuses("thesis", completed, gate="HITL", finished=False)
    assert st[HITL_KEY] == PAUSED
    assert st["memory_output"] == PENDING
    # Nothing is "running" during a human pause.
    assert RUNNING not in st.values()


def test_finished_run_marks_everything_resolved():
    completed = set(
        [
            "decision_context",
            "hypothesis_engine",
            "analytical_router",
            "research_execution",
            "evidence_validation",
            "thesis_synthesis",
            "memory_output",
        ]
    )
    st = derive_statuses("thesis", completed, gate=None, finished=True)
    assert st[HITL_KEY] == DONE
    assert st["memory_output"] == DONE
    assert RUNNING not in st.values()


def test_gate_of_chunk_reads_the_discriminator():
    chunk = {"__interrupt__": [_FakeInterrupt({"gate": "HITL"})]}
    assert gate_of_chunk(chunk) == "HITL"
    assert gate_of_chunk({"hypothesis_engine": {}}) is None


def test_interrupt_payload_returns_the_value_dict():
    payload = {"gate": "G1", "candidates": []}
    chunk = {"__interrupt__": [_FakeInterrupt(payload)]}
    assert interrupt_payload(chunk) == payload
    assert interrupt_payload({"analytical_router": {}}) is None
