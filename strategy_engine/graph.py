"""Graph wiring for the nine-node strategy engine.

This module assembles the LangGraph ``StateGraph`` that connects
all nine nodes in the order fixed by the v0.3 flow. Nodes 1 and
3-9 are the real implementations, imported from ``nodes``; only
Node 2 (``entry_discovery``) is still a stub that records a visit
and writes a few minimal fields. The wiring is fixed -- every
edge, every branch, and both human-in-the-loop interrupts -- so
filling in the remaining node's body needs no graph change.

Four decision points are wired, matching the flow diagram:

1. G1 confirm (interrupt). Node 1 classifies the input as a
   question or a thesis. On a question it interrupts so a human
   can confirm the working thesis before the run proceeds.
2. Discovery route (conditional edge). After Node 1, an
   observation-first run goes through Node 2 then Node 3; a
   hypothesis-first run skips Node 2 and goes straight to Node 3.
3. Enough-evidence gate (conditional edge). After Node 6, the run
   either loops back to Node 5 for more research or proceeds to
   Node 7. The real sufficiency test is not built yet, so a
   provisional rule caps the loop (see ``route_enough``).
4. Human decision (interrupt + conditional edge). Node 8
   interrupts for an Approve / Request-more / Reject choice;
   request-more loops back to Node 5, the others go to Node 9.

Interrupts require a checkpointer, so ``build_graph`` takes one
and passes it to ``compile``.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from strategy_engine.nodes.analytical_router import analytical_router
from strategy_engine.nodes.decision_context import decision_context
from strategy_engine.nodes.decision_human_review import (
    decision_human_review,
)
from strategy_engine.nodes.evidence_validation import evidence_validation
from strategy_engine.nodes.hypothesis_engine import hypothesis_engine
from strategy_engine.nodes.memory_output import memory_output
from strategy_engine.nodes.research_execution import research_execution
from strategy_engine.nodes.thesis_synthesis import thesis_synthesis
from strategy_engine.state import EngineState

# Provisional loop cap for the enough-evidence gate. Replaced by
# the real sufficiency computation (Node 6) later; kept small so
# the skeleton exercises the research loop-back at least once.
MAX_RESEARCH_PASSES = 2


# -- Node stubs ----------------------------------------------
# Each stub records its visit in the audit log and writes the
# minimal fields downstream wiring needs. Real logic lands per
# node during the build.


def entry_discovery(state: EngineState) -> dict[str, Any]:
    """Node 2 stub: observation-first discovery lens."""
    return {
        "observations": [{"stub": True}],
        "audit_log": [{"node": "entry_discovery"}],
    }


# -- Routing functions ---------------------------------------
# Pure functions that read state and return the name of the next
# node. The names must match the conditional-edge maps below.


def route_after_context(state: EngineState) -> str:
    """Discovery route: observation-first via Node 2, else skip."""
    route = state.get("discovery_route", "hypothesis-first")
    if route == "observation-first":
        return "entry_discovery"
    return "hypothesis_engine"


def route_enough(state: EngineState) -> str:
    """Enough-evidence gate.

    Proceeds to synthesis when Node 6's sufficiency snapshot says
    the evidence clears the run's threshold. Otherwise it loops back
    to acquire more, but only until the research bound: once the
    plan's ``max_research_passes`` have run, it proceeds regardless,
    so a hypothesis that simply cannot be evidenced does not loop
    forever. Node 6 measures; this gate decides.
    """
    validation = state.get("validation") or {}
    if validation.get("enough_hint"):
        return "thesis_synthesis"

    iteration = state.get("research_iteration", 0)
    plan = state.get("research_plan") or {}
    stop = plan.get("stop_conditions") or {}
    max_passes = stop.get("max_research_passes", MAX_RESEARCH_PASSES)
    if iteration >= max_passes:
        return "thesis_synthesis"
    return "research_execution"


def route_human(state: EngineState) -> str:
    """Human decision: request-more loops, approve/reject persist."""
    choice = (state.get("human_decision") or {}).get(
        "choice", "approve"
    )
    if choice == "request_more":
        return "research_execution"
    return "memory_output"


# -- Assembly -------------------------------------------------


def build_graph(
    checkpointer: Any = None,
    ledger_conn: Any = None,
) -> Any:
    """Wire and compile the nine-node graph.

    A checkpointer is required for the interrupts to pause and
    resume; pass one from ``core.db.get_checkpointer`` in the app,
    or an in-memory saver in tests. Without one the structure
    still compiles but interrupts cannot resume.

    The ledger connection is injected the same way, and handed to
    Node 9 (``memory_output``) so it can persist the finished run
    without opening a database itself. Pass one from
    ``core.db.get_ledger_connection`` in the app; leave it ``None``
    in wiring tests, where the node records an explicit skip rather
    than persisting.
    """
    graph = StateGraph(EngineState)

    graph.add_node("decision_context", decision_context)
    graph.add_node("entry_discovery", entry_discovery)
    graph.add_node("hypothesis_engine", hypothesis_engine)
    graph.add_node("analytical_router", analytical_router)
    graph.add_node("research_execution", research_execution)
    graph.add_node("evidence_validation", evidence_validation)
    graph.add_node("thesis_synthesis", thesis_synthesis)
    graph.add_node("decision_human_review", decision_human_review)
    graph.add_node(
        "memory_output",
        partial(memory_output, ledger_conn=ledger_conn),
    )

    graph.add_edge(START, "decision_context")

    # (2) discovery route branch
    graph.add_conditional_edges(
        "decision_context",
        route_after_context,
        {
            "entry_discovery": "entry_discovery",
            "hypothesis_engine": "hypothesis_engine",
        },
    )
    graph.add_edge("entry_discovery", "hypothesis_engine")
    graph.add_edge("hypothesis_engine", "analytical_router")
    graph.add_edge("analytical_router", "research_execution")
    graph.add_edge("research_execution", "evidence_validation")

    # (3) enough-evidence gate
    graph.add_conditional_edges(
        "evidence_validation",
        route_enough,
        {
            "research_execution": "research_execution",
            "thesis_synthesis": "thesis_synthesis",
        },
    )
    graph.add_edge("thesis_synthesis", "decision_human_review")

    # (4) human decision branch
    graph.add_conditional_edges(
        "decision_human_review",
        route_human,
        {
            "research_execution": "research_execution",
            "memory_output": "memory_output",
        },
    )
    graph.add_edge("memory_output", END)

    return graph.compile(checkpointer=checkpointer)
