"""Tests for the kernel state reducers (0b).

Run with: uv run pytest tests/test_state.py -v
"""

from langgraph.graph import START, END, StateGraph

from strategy_engine.state import (
    EngineState,
    add_entries,
    merge_thesis,
)


def test_add_entries_from_empty():
    assert add_entries(None, [{"a": 1}]) == [{"a": 1}]


def test_add_entries_appends():
    assert add_entries([{"a": 1}], [{"b": 2}]) == [
        {"a": 1},
        {"b": 2},
    ]


def test_add_entries_handles_none_right():
    assert add_entries([{"a": 1}], None) == [{"a": 1}]


def test_merge_thesis_combines_subkeys():
    left = {"method_execution_results": ["m1"]}
    right = {"claim_adjudication": ["c1"]}
    assert merge_thesis(left, right) == {
        "method_execution_results": ["m1"],
        "claim_adjudication": ["c1"],
    }


def test_merge_thesis_same_key_replaced():
    assert merge_thesis({"k": 1}, {"k": 2}) == {"k": 2}


def test_additive_fields_accumulate_across_nodes():
    """Two nodes append; nothing an earlier node wrote is lost."""

    def node_a(state: EngineState) -> dict:
        return {
            "hypotheses": [{"id": "H1"}],
            "insights": [{"id": "I1"}],
            "audit_log": [{"node": "a"}],
            "thesis_candidate": {"method_execution_results": ["m1"]},
            "entry_mode": "thesis",
        }

    def node_b(state: EngineState) -> dict:
        return {
            "hypotheses": [{"id": "H2-blindspot"}],
            "insights": [{"id": "I2"}],
            "audit_log": [{"node": "b"}],
            "thesis_candidate": {"claim_adjudication": ["c1"]},
            "entry_mode": "question",
        }

    graph = StateGraph(EngineState)
    graph.add_node("a", node_a)
    graph.add_node("b", node_b)
    graph.add_edge(START, "a")
    graph.add_edge("a", "b")
    graph.add_edge("b", END)
    app = graph.compile()

    out = app.invoke({})

    assert [h["id"] for h in out["hypotheses"]] == [
        "H1",
        "H2-blindspot",
    ]
    assert [i["id"] for i in out["insights"]] == ["I1", "I2"]
    assert [a["node"] for a in out["audit_log"]] == ["a", "b"]


def test_thesis_container_not_overwritten():
    """A later Node 7 stage must not wipe an earlier stage's keys."""

    def stage_exec(state: EngineState) -> dict:
        return {"thesis_candidate": {"exec": "done"}}

    def stage_adjudicate(state: EngineState) -> dict:
        return {"thesis_candidate": {"adjudication": "done"}}

    graph = StateGraph(EngineState)
    graph.add_node("exec", stage_exec)
    graph.add_node("adjudicate", stage_adjudicate)
    graph.add_edge(START, "exec")
    graph.add_edge("exec", "adjudicate")
    graph.add_edge("adjudicate", END)
    app = graph.compile()

    out = app.invoke({})

    assert out["thesis_candidate"] == {
        "exec": "done",
        "adjudication": "done",
    }


def test_overwrite_field_takes_last_writer():
    def node_a(state: EngineState) -> dict:
        return {"entry_mode": "thesis"}

    def node_b(state: EngineState) -> dict:
        return {"entry_mode": "question"}

    graph = StateGraph(EngineState)
    graph.add_node("a", node_a)
    graph.add_node("b", node_b)
    graph.add_edge(START, "a")
    graph.add_edge("a", "b")
    graph.add_edge("b", END)
    app = graph.compile()

    assert app.invoke({})["entry_mode"] == "question"
