"""Tests for the two SQLite databases (0d).

Real SQLite against a temp directory (no mocks). Covers the
evidence ledger and, most importantly, checkpoint-backed
interrupt-and-resume -- the mechanism Node 8's HITL relies on.

Run with: uv run pytest tests/test_db.py -v
"""

import pytest
from langgraph.graph import START, END, StateGraph
from langgraph.types import Command, interrupt

from strategy_engine.core import db
from strategy_engine.state import EngineState


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path


def test_ledger_tables_created(data_dir):
    conn = db.get_ledger_connection(data_dir=data_dir)
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    assert {"sources", "evidence", "hypotheses", "runs"} <= tables
    conn.close()


def test_run_record_save_and_load(data_dir):
    conn = db.get_ledger_connection(data_dir=data_dir)
    payload = {
        "run_id": "run-9",
        "created_at": "2026-08-20T00:00:00Z",
        "strategy_payload": {"human_decision": {"choice": "approve"}},
    }
    db.save_run_record(
        conn,
        run_id="run-9",
        created_at="2026-08-20T00:00:00Z",
        payload=payload,
    )
    back = db.load_run_record(conn, "run-9")
    assert back == payload
    conn.close()


def test_load_missing_run_returns_none(data_dir):
    conn = db.get_ledger_connection(data_dir=data_dir)
    assert db.load_run_record(conn, "no-such-run") is None
    conn.close()


def test_save_run_record_overwrites(data_dir):
    conn = db.get_ledger_connection(data_dir=data_dir)
    for choice in ("request_more", "approve"):
        db.save_run_record(
            conn,
            run_id="run-9",
            created_at="2026-08-20T00:00:00Z",
            payload={"run_id": "run-9", "choice": choice},
        )
    assert db.load_run_record(conn, "run-9")["choice"] == "approve"
    count = conn.execute(
        "SELECT COUNT(*) FROM runs WHERE run_id = 'run-9'"
    ).fetchone()[0]
    assert count == 1
    conn.close()


def test_ledger_write_and_read(data_dir):
    conn = db.get_ledger_connection(data_dir=data_dir)
    conn.execute(
        "INSERT INTO hypotheses VALUES (?, ?, ?)",
        ("H1", "run-1", '{"text": "blind spot"}'),
    )
    conn.commit()
    row = conn.execute(
        "SELECT payload FROM hypotheses WHERE id = 'H1'"
    ).fetchone()
    assert row[0] == '{"text": "blind spot"}'
    conn.close()


def test_checkpointer_setup(data_dir):
    saver, conn = db.get_checkpointer(data_dir=data_dir)
    assert saver is not None
    conn.close()


def test_interrupt_and_resume(data_dir):
    """A run pauses at an interrupt and resumes with a decision."""
    saver, conn = db.get_checkpointer(data_dir=data_dir)

    def node_ask(state: EngineState) -> dict:
        decision = interrupt({"question": "approve?"})
        return {
            "human_decision": {"choice": decision},
            "audit_log": [{"node": "ask", "resumed": True}],
        }

    graph = StateGraph(EngineState)
    graph.add_node("ask", node_ask)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", END)
    app = graph.compile(checkpointer=saver)

    cfg = {"configurable": {"thread_id": "t-1"}}
    paused = app.invoke({"decision_context": {"q": "x"}}, cfg)
    assert "__interrupt__" in paused

    resumed = app.invoke(Command(resume="APPROVE"), cfg)
    assert resumed["human_decision"]["choice"] == "APPROVE"
    conn.close()


def test_checkpoint_persists_state(data_dir):
    saver, conn = db.get_checkpointer(data_dir=data_dir)

    def node_ask(state: EngineState) -> dict:
        decision = interrupt({"q": "?"})
        return {"human_decision": {"choice": decision}}

    graph = StateGraph(EngineState)
    graph.add_node("ask", node_ask)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", END)
    app = graph.compile(checkpointer=saver)

    cfg = {"configurable": {"thread_id": "t-2"}}
    app.invoke({}, cfg)
    app.invoke(Command(resume="APPROVE"), cfg)

    snapshot = app.get_state(cfg)
    assert snapshot.values["human_decision"]["choice"] == "APPROVE"
    conn.close()
