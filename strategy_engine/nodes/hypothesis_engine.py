"""Node 3: expand the primary framing into a testable register.

This is the densest node. It turns one framed decision into a
small set of hypotheses the rest of the pipeline can test against
evidence. Three kinds of hypothesis are produced:

* founder -- the founder's assumption, decomposed into atomic
  claims (one idea each). The first surviving atomic is the
  primary: the single claim the counter will target.
* agent -- blind spots the founder did not state. A fixed
  ten-category scan runs; only categories with an actual signal
  yield a hypothesis, and at most three are promoted (the rest are
  logged as detected-but-capped).
* counter -- exactly one opposing claim aimed at the primary, so
  the run has a real falsification target rather than a straw man.

Division of labour. The model supplies content only: the atomic
statements, the signal-bearing blind spots, and the one counter.
All structure is owned by code here -- ids, origin, lineage
(parent_ref), primary selection, the promotion cap, near-duplicate
removal, the initial UNTESTED status, and the collection
invariants. Each hypothesis is built through the ledger model, so
a malformed one fails at creation rather than downstream.

Primary selection. When decomposition yields more than one atomic
claim, code takes the first as primary (a lightweight founder
UI-select is deferred). Blind spots and the counter both hang off
that primary id, keeping lineage clean.

Discovery route. A hypothesis-first run decomposes the founder
assumption. An observation-first run has no founder assumption; it
seeds from the recorded observations instead. Observation-first is
not surfaced in the app yet, so its branch here is deliberately
thin: it reuses the same builder with a primary synthesised from
the observations, and full agent-seeded semantics are left for
when that mode is surfaced.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.runnables import RunnableConfig

from strategy_engine.core import llm, numeric_guard, prompt_rules
from strategy_engine.models.ledger import (
    Hypothesis,
    HypothesisOrigin,
)

# The fixed ten blind-spot categories. Scanning is over all ten;
# only signal-bearing ones are returned by the model. A category
# outside this set is a contract violation and fails loud.
BLIND_SPOT_CATEGORIES = frozenset(
    {
        "missing_actor",
        "hidden_weak_link",
        "alternative_bm",
        "adjacent_opportunity",
        "hidden_constraint",
        "second_order_effect",
        "competitor_response",
        "non_consumption",
        "data_opportunity",
        "platform_opportunity",
    }
)

# At most this many agent (blind-spot) hypotheses are promoted; the
# two-cycle research loop could not validate more than a few.
AGENT_CAP = 3

_SYS = (
    "You expand a founder's decision into hypotheses to test. Do "
    "three things and return JSON only, no prose, no code fences.\n"
    "1) Decompose the founder's assumption into atomic testable "
    "claims, one idea each (separate market, product, customer, "
    "and pricing claims). List them most-central first.\n"
    "2) Scan for blind spots the founder did not state, across "
    "these ten categories: missing_actor, hidden_weak_link, "
    "alternative_bm, adjacent_opportunity, hidden_constraint, "
    "second_order_effect, competitor_response, non_consumption, "
    "data_opportunity, platform_opportunity. Return only the ones "
    "with a real signal, most important first; for each give the "
    "category, a one-sentence hypothesis, and the signal you saw.\n"
    "3) Write exactly one counter-hypothesis that opposes the most "
    "central atomic claim.\n"
    'Shape: {"atomic_hypotheses": ["..."], "blind_spots": '
    '[{"category": "...", "text": "...", "signal": "..."}], '
    '"counter": {"text": "..."}}\n'
    + prompt_rules.REGION_RULE
    + "\n"
    + numeric_guard.PROMPT_RULE
)


def hypothesis_engine(
    state: dict[str, Any], config: RunnableConfig = None
) -> dict[str, Any]:
    """Build the hypothesis register for this run.

    Reads the Node 1 framing (and, in observation-first, the
    recorded observations), calls the model once for content, then
    assembles and validates the register in code. Always routes on
    to the analytical router; there is no branch here.
    """
    ctx = dict(state.get("decision_context") or {})
    route = state.get("discovery_route", "hypothesis-first")
    run_id = _run_id(state)

    result = llm.call_llm(
        [
            {"role": "system", "content": _SYS},
            {"role": "user", "content": _user_message(ctx, route, state)},
        ],
        purpose="node3_hypotheses",
        node="hypothesis_engine",
        temperature=0,
    )
    data = _parse_json(result.text)

    hyps, capped = _build_register(
        run_id,
        _require_list(data, "atomic_hypotheses"),
        data.get("blind_spots") or [],
        data.get("counter") or {},
    )
    _validate_collection(hyps)

    audit: dict[str, Any] = {
        "node": "hypothesis_engine",
        "counts": _counts(hyps),
    }
    if capped:
        audit["blind_spots_capped"] = capped

    # Numeric grounding: flag any figure in a generated hypothesis
    # that is absent from the founder input. Only the founder text is
    # grounded at this stage; no research has run yet. Flags are
    # recorded, never blocking, so the run stays deterministic.
    grounded = numeric_guard.grounded_numbers(
        ctx.get("assumption", ""),
        ctx.get("problem", ""),
        ctx.get("question", ""),
        ctx.get("context", ""),
        ctx.get("affected_party", ""),
    )
    ungrounded = numeric_guard.scan_fields(
        {h.id: h.text for h in hyps}, grounded
    )
    if ungrounded:
        audit["ungrounded_numbers"] = ungrounded

    return {
        "hypotheses": [h.model_dump(mode="json") for h in hyps],
        "audit_log": [result.audit_entry, audit],
    }


# -- Register assembly ----------------------------------------


def _build_register(
    run_id: str,
    atomic: list[Any],
    blind_spots: list[Any],
    counter: dict[str, Any],
) -> tuple[list[Hypothesis], list[dict[str, str]]]:
    """Turn model content into typed, deduped, lineage-tagged rows.

    Returns the hypotheses and the list of blind spots detected but
    dropped by the cap (for the audit log).
    """
    hyps: list[Hypothesis] = []
    seen: set[str] = set()
    next_index = 1
    primary_id: str | None = None

    # Founder atomics; the first survivor becomes the primary.
    for raw in atomic:
        text = str(raw).strip()
        if not text or _norm(text) in seen:
            continue
        seen.add(_norm(text))
        hid = f"H{next_index}"
        next_index += 1
        is_primary = primary_id is None
        hyps.append(
            Hypothesis(
                id=hid,
                run_id=run_id,
                text=text,
                origin=HypothesisOrigin.FOUNDER,
                is_primary=is_primary,
            )
        )
        if is_primary:
            primary_id = hid

    if primary_id is None:
        raise RuntimeError(
            "Node 3: no usable atomic hypothesis to seed a primary"
        )

    # Agent blind spots, priority order, capped.
    promoted = 0
    capped: list[dict[str, str]] = []
    for raw in blind_spots:
        item = raw or {}
        category = str(item.get("category", "")).strip()
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        if category not in BLIND_SPOT_CATEGORIES:
            raise RuntimeError(
                f"Node 3: unknown blind_spot category {category!r}"
            )
        if _norm(text) in seen:
            continue
        if promoted >= AGENT_CAP:
            capped.append({"category": category, "text": text})
            continue
        seen.add(_norm(text))
        hid = f"H{next_index}"
        next_index += 1
        hyps.append(
            Hypothesis(
                id=hid,
                run_id=run_id,
                text=text,
                origin=HypothesisOrigin.AGENT,
                parent_ref=primary_id,
                blind_spot_category=category,
            )
        )
        promoted += 1

    # Exactly one counter, targeting the primary.
    counter_text = str((counter or {}).get("text", "")).strip()
    if not counter_text:
        raise RuntimeError("Node 3: counter hypothesis is missing")
    hyps.append(
        Hypothesis(
            id=f"H{next_index}",
            run_id=run_id,
            text=counter_text,
            origin=HypothesisOrigin.COUNTER,
            parent_ref=primary_id,
        )
    )
    return hyps, capped


def _validate_collection(hyps: list[Hypothesis]) -> None:
    """Enforce the collection invariants code owns (per D82/D39).

    The per-object invariants (lineage, agent-only category,
    UNTESTED default) are already enforced by the ledger model;
    what remains are the whole-list rules checked here.
    """
    primaries = [h for h in hyps if h.is_primary]
    if len(primaries) != 1:
        raise RuntimeError(
            f"Node 3: expected exactly one primary, got "
            f"{len(primaries)}"
        )
    counters = [
        h for h in hyps if h.origin is HypothesisOrigin.COUNTER
    ]
    if len(counters) != 1:
        raise RuntimeError(
            f"Node 3: expected exactly one counter, got "
            f"{len(counters)}"
        )
    agents = [h for h in hyps if h.origin is HypothesisOrigin.AGENT]
    if len(agents) > AGENT_CAP:
        raise RuntimeError(
            f"Node 3: agent cap exceeded ({len(agents)})"
        )
    if counters[0].parent_ref != primaries[0].id:
        raise RuntimeError(
            "Node 3: the counter must target the primary hypothesis"
        )


# -- Small helpers --------------------------------------------


def _user_message(
    ctx: dict[str, Any], route: str, state: dict[str, Any]
) -> str:
    """Build the model prompt for the active discovery route."""
    if route == "observation-first":
        obs = state.get("observations") or []
        joined = "; ".join(
            str(o.get("text", o)) if isinstance(o, dict) else str(o)
            for o in obs
        )
        return (
            "Discovery mode: observation-first. There is no founder "
            "assumption; seed the most central claim from these "
            "observations, then scan blind spots and add one "
            f"counter.\nObservations: {joined or '(none recorded)'}"
        )
    return (
        f"Affected party: {ctx.get('affected_party', '')}\n"
        f"Problem: {ctx.get('problem', '')}\n"
        f"Founder assumption to decompose: "
        f"{ctx.get('assumption', '')}\n"
        f"Context: {ctx.get('context', '')}"
    )


def _run_id(state: dict[str, Any]) -> str:
    """Read the run's ledger id from state.

    Node 1 mints ``run_id`` and every record-building node reads
    it from state, so the ledger key stays independent of the
    LangGraph checkpointer thread id. A missing id is a wiring bug
    and fails loud rather than silently minting a stray id.
    """
    run_id = state.get("run_id")
    if not run_id:
        raise RuntimeError(
            "Node 3: state is missing run_id (minted by Node 1)"
        )
    return str(run_id)


def _norm(text: str) -> str:
    """Normalise text for near-duplicate detection."""
    return " ".join(text.lower().split())


def _counts(hyps: list[Hypothesis]) -> dict[str, int]:
    """Per-origin counts for the audit log."""
    return {
        "total": len(hyps),
        "founder": sum(
            h.origin is HypothesisOrigin.FOUNDER for h in hyps
        ),
        "agent": sum(
            h.origin is HypothesisOrigin.AGENT for h in hyps
        ),
        "counter": sum(
            h.origin is HypothesisOrigin.COUNTER for h in hyps
        ),
    }


def _strip_fences(text: str) -> str:
    """Drop a leading ```/```json fence and trailing ``` if any."""
    t = text.strip()
    if not t.startswith("```"):
        return t
    lines = t.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_json(text: str) -> dict[str, Any]:
    """Parse the model's JSON reply or fail loud."""
    cleaned = _strip_fences(text)
    try:
        data = json.loads(cleaned)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(
            f"Node 3 could not parse LLM JSON: {exc}. "
            f"Raw text: {text!r}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError(
            "Node 3 expected a JSON object, got "
            f"{type(data).__name__}"
        )
    return data


def _require_list(data: dict[str, Any], key: str) -> list[Any]:
    """Return a required non-empty list field or fail loud."""
    val = data.get(key)
    if not isinstance(val, list) or not val:
        raise RuntimeError(
            f"Node 3 expected a non-empty list {key!r} in the LLM "
            f"JSON, got {val!r}"
        )
    return val
