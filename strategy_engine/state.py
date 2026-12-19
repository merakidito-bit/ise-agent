"""Kernel state for the strategy engine graph.

This module defines ``EngineState``, the single shared state that
every node in the LangGraph pipeline reads from and writes to. It
is the design contract for the whole engine: nodes never talk to
each other directly, they only read and update fields here.

Two reducer behaviours matter:

* overwrite -- the field holds one authoritative value. A node
  that sets it replaces whatever was there. Used for values that
  are decided exactly once (framing, routing, the human choice).
* additive -- the field accumulates across nodes and loop passes.
  A node returns only the new items and they are appended, never
  replacing what earlier nodes recorded. Used for the audit trail
  and every ledger that must never lose an entry (hypotheses,
  evidence, insights, and so on).

Picking the wrong reducer is the classic source of lost data or
concurrent-update errors, so each field is annotated explicitly
below and the additive ones use ``add_entries``.

State versus persistence. This state lives for one run only. The
final memory node reads the finished state and bakes a JSON
payload for later retrieval; that payload, not this state, is the
durable record. The nested ``thesis_candidate`` container is laid
out to map one-to-one onto that payload so persistence is a plain
copy with no data loss.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict


def add_entries(
    left: list[Any] | None,
    right: list[Any] | None,
) -> list[Any]:
    """Append new list entries onto an accumulating field.

    This is the additive reducer. LangGraph calls it with the
    current value (``left``) and the value a node just returned
    (``right``); the return value becomes the new field value.

    Either side may be ``None`` before a field is first written,
    so both are normalised to an empty list. Nodes therefore
    return only the entries they add, never the whole list, and
    no earlier entry is ever dropped.
    """
    return (left or []) + (right or [])


def merge_thesis(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
) -> dict[str, Any]:
    """Shallow-merge sub-keys of the thesis container.

    The thesis container is filled in stages by the Node 7 sub
    pipeline (execution, insights, foresight, adjudication,
    transformation, and so on). A plain overwrite would let a
    later stage wipe an earlier stage's keys. This reducer instead
    updates only the keys a stage returns and leaves the rest
    intact, so no sub-result is lost.

    Top-level keys are merged; the values under them are replaced
    as whole objects, which is what each stage owns anyway.
    """
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class EngineState(TypedDict, total=False):
    """The 17-field kernel state shared across all nodes.

    ``total=False`` means every field is optional: the graph
    starts with only the raw input set and each node fills in its
    own fields as the run proceeds. Fields are grouped below by
    the node that owns them.
    """

    # -- Run identity ----------------------------------------
    # Stable id for this run, issued once by Node 1 and read by
    # every node that persists a domain record. Overwrite: it is
    # set once and never changes. A new run -- even in the same UI
    # thread -- gets a new id, so records from different runs never
    # share an id and never mix. It is deliberately kept apart from
    # the LangGraph thread_id: that key belongs to the checkpointer
    # and answers "where do we resume?"; this key is ours and
    # answers "which analytical run owns this record?".
    run_id: str

    # -- Node 1: decision_context ----------------------------
    # One authoritative framing of the decision, set once.
    decision_context: dict[str, Any]
    # "question" or "thesis"; how the raw input was classified.
    entry_mode: str

    # -- Node 2: entry_discovery -----------------------------
    # The discovery lens chosen for this run, set once.
    discovery_route: str
    # Observations gathered while discovering; accumulates.
    observations: Annotated[list[dict[str, Any]], add_entries]

    # -- Node 3: hypothesis_engine ---------------------------
    # Decomposed claims, blind-spot and counter hypotheses.
    # Accumulates; entries are never removed once recorded.
    hypotheses: Annotated[list[dict[str, Any]], add_entries]
    # Derived insights; accumulates across the whole run.
    insights: Annotated[list[dict[str, Any]], add_entries]

    # -- Node 4: analytical_router ---------------------------
    # The executable method chain, fixed once by the router.
    method_chain: list[dict[str, Any]]

    # -- Node 5: research_execution --------------------------
    # The research plan for the current loop pass.
    research_plan: dict[str, Any]
    # Whether this run's sources came from the real fetcher or the
    # placeholder stub. "PLACEHOLDER" means acquired text is not
    # empirical support and the report labels itself a demo.
    # Overwrite: one authoritative value for the run.
    research_mode: str
    # Bounded research loop counter. Node 5 sets the next value
    # explicitly (current + 1); it is never auto-incremented.
    research_iteration: int
    # Acquired sources; accumulates every loop pass.
    sources: Annotated[list[dict[str, Any]], add_entries]

    # -- Node 6: evidence_validation -------------------------
    # Validated evidence entries; accumulates.
    evidence: Annotated[list[dict[str, Any]], add_entries]
    # Detected contradictions; accumulates.
    contradictions: Annotated[list[dict[str, Any]], add_entries]
    # Current validation snapshot (sufficiency, confidence).
    validation: dict[str, Any]

    # -- Node 7: thesis_synthesis ----------------------------
    # Nested container filled in stages by the 7A-7H pipeline.
    # Merged by sub-key so no stage overwrites another. Maps
    # one-to-one onto the Node 9 persistence payload.
    thesis_candidate: Annotated[dict[str, Any], merge_thesis]
    # Competing strategic options built from the adjudication.
    strategic_options: list[dict[str, Any]]

    # -- Node 8: decision_human_review -----------------------
    # The human's Approve / Request More / Reject decision.
    human_decision: dict[str, Any]

    # -- Cross-cutting ---------------------------------------
    # Append-only audit trail written by every node.
    audit_log: Annotated[list[dict[str, Any]], add_entries]
