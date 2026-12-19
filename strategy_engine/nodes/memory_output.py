"""Node 9: bake the finished run into durable strategy memory.

This is the last node. The run is over -- the thesis is
adjudicated, a direction chosen, the human has decided -- and this
node turns the live run state into one durable record for later
retrieval. That record, not the graph state, is the engine's
memory: the graph state dies with the run, but the ``RunRecord``
persists so a future decision can be informed by this one. The
differential value of the engine is exactly this stateful memory
across related decisions, so persistence is not an afterthought.

What persists, and in what shape. The core domain records
(sources, evidence, hypotheses) are stored as typed, validated
objects; the higher-level reasoning (insights, the thesis before
and after, the chosen direction, the human decision) is stored as
a free-form strategy payload. Building the typed objects here
re-validates them a second time, at persistence, so a malformed
record fails loud at the boundary instead of rotting silently in
the database.

Source projection. The research node tags each source in state
with acquisition mechanics -- which slot it filled, which loop
pass fetched it, the raw snippet -- that are not durable facts and
that the strict ``Source`` model forbids. This node projects each
source down to the model's fields before persisting. The one piece
of that mechanics worth keeping is the source text itself: it moves
from ``raw_snippet`` in state to the model's ``excerpt`` field, so
a claim stays verifiable even if the live URL later rots. The URL
is provenance; the excerpt is verifiability, and both survive.

Reject persists too. A rejected thesis is institutional memory as
much as an approved one -- knowing a direction was considered and
turned down is worth keeping -- so this node persists regardless of
the human's choice. The router sends both approve and reject here.

Connection injection. Like the checkpointer, the ledger connection
is passed in at ``build_graph`` time rather than opened inside the
node, so the node stays pure and tests can hand it an in-memory
connection or none at all. With no connection wired the node still
runs and records an explicit, audited skip; it never persists
silently to a database nobody configured.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any

from strategy_engine.core.db import save_run_record
from strategy_engine.models.ledger import (
    Evidence,
    Hypothesis,
    RunRecord,
    Source,
)
from strategy_engine.state import EngineState

# State keys that the research node stamps on a source but that are
# acquisition mechanics, not durable facts. Dropped on projection.
# ``raw_snippet`` is not dropped -- it is remapped to ``excerpt``.
_SOURCE_DROP = ("slot", "research_iteration", "raw_snippet")

# The higher-level reasoning objects kept as a free-form JSON
# payload. The typed core records (sources, evidence, hypotheses)
# live in their own envelope fields and are not repeated here.
_STRATEGY_KEYS = (
    "decision_context",
    "entry_mode",
    "insights",
    "thesis_candidate",
    "strategic_options",
    "contradictions",
    "validation",
    "human_decision",
    "audit_log",
)


def _project_source(raw: dict[str, Any]) -> Source:
    """Project a state source onto the typed ``Source`` model.

    Drops the acquisition mechanics the model forbids and promotes
    the raw snippet to ``excerpt`` (unless an excerpt is already
    set). Building the model here re-validates the record, so a
    source missing a required field fails loud at persistence.
    """
    kept = {k: v for k, v in raw.items() if k not in _SOURCE_DROP}
    if raw.get("raw_snippet") and not kept.get("excerpt"):
        kept["excerpt"] = raw["raw_snippet"]
    return Source(**kept)


def _build_run_record(state: EngineState) -> RunRecord:
    """Assemble the durable run envelope from the finished state.

    Validates the typed core records (projecting sources) and
    gathers the curated strategy payload. The ``RunRecord``
    validator then checks that every held record shares the run id,
    so a cross-run leak fails loud here rather than later.
    """
    run_id = str(state.get("run_id", "")).strip()
    if not run_id:
        raise RuntimeError(
            "memory_output: state has no run_id; a run without an "
            "identity cannot be persisted"
        )

    sources = [_project_source(s) for s in state.get("sources") or []]
    evidence = [Evidence(**e) for e in state.get("evidence") or []]
    hypotheses = [
        Hypothesis(**h) for h in state.get("hypotheses") or []
    ]
    strategy_payload = {
        key: state[key] for key in _STRATEGY_KEYS if key in state
    }

    return RunRecord(
        run_id=run_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        sources=sources,
        evidence=evidence,
        hypotheses=hypotheses,
        strategy_payload=strategy_payload,
    )


def memory_output(
    state: EngineState,
    *,
    ledger_conn: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """Node 9: persist the finished run as durable strategy memory.

    Builds and validates the ``RunRecord`` envelope and writes it to
    the ledger. Persists regardless of the human's choice, so a
    rejected thesis is remembered too. With no ledger connection
    wired (the wiring tests), it records an explicit skip instead of
    persisting silently.
    """
    choice = (state.get("human_decision") or {}).get("choice")

    if ledger_conn is None:
        return {
            "audit_log": [
                {
                    "node": "memory_output",
                    "persisted": False,
                    "reason": "no ledger connection configured",
                    "choice": choice,
                }
            ]
        }

    record = _build_run_record(state)
    save_run_record(
        ledger_conn,
        run_id=record.run_id,
        created_at=record.created_at,
        payload=record.model_dump(mode="json"),
    )
    return {
        "audit_log": [
            {
                "node": "memory_output",
                "persisted": True,
                "run_id": record.run_id,
                "choice": choice,
            }
        ]
    }
