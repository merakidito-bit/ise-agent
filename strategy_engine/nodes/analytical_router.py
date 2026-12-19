"""Node 4: choose the method chain that will test the register.

This is the "how do we test it?" router, kept strictly separate
from the earlier discovery router (which asks "what should we look
at?"). It reads the hypothesis register from Node 3 and decides
which analytical methods to run against it, producing an
executable plan for the research and synthesis nodes downstream.

What the chain looks like. At most three methods, organised as
fixed slots:

* up to two spine slots -- methods that discriminate the primary
  hypothesis against its counter. The same evidence a spine method
  gathers bears on both, so the counter is tested without a slot
  of its own.
* one dedicated blind-spot slot -- always reserved, never consumed
  by the spine. It investigates exactly one promoted blind spot:
  the top-priority one from Node 3 (the model already ranked them,
  so code just takes the first). The others are reported as
  detected-but-not-investigated and can be picked up later through
  the human "request more evidence" gate.

Reserving the blind-spot slot instead of filling it only when a
spine slot is left over is deliberate: it makes blind-spot
investigation happen on every run rather than depending on how big
the spine turned out, so validation criteria do not drift run to
run.

Division of labour. Code owns the structure: which hypotheses fill
which slots, the method_id and its static spec pulled from the
registry, the evidence threshold derived from decision impact and
reversibility, and the route confidence. The model owns the
reasoning: which registered method best fits each hypothesis, in
what order, and why. The model never invents a method_id, a mode,
or a confidence score -- those are resolved against the registry
and computed in code, so the plan is reproducible.

Route confidence. Categorical (HIGH/MEDIUM/LOW), computed by code
from two axes: how well the model's chosen methods agree with the
code's rule-based expectation, and how strong a routing signal the
decision framing carries. It is not a claim that the chain is
correct -- evidence decides that later -- but a record of how solid
the routing decision itself was, carried in the audit log so the
synthesis node can weigh it.
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from strategy_engine.core import llm
from strategy_engine.methods.registry import (
    METHOD_REGISTRY,
    get_method,
    is_known_method,
)

# Chain shape (D40): at most two spine slots plus one dedicated
# blind-spot slot, three methods total at most.
MAX_SPINE = 2
MAX_CHAIN = 3

# Rule-based hint table. Code maps a coarse hypothesis "kind" to
# the methods it would expect for that kind. This is compared with
# what the model actually chose to compute routing agreement; it is
# not the final chain (the model assembles that within the slots).
# Keys are simple keyword probes over the primary hypothesis text.
_KIND_HINTS: dict[str, tuple[str, ...]] = {
    "economics": ("unit_economics", "sensitivity_analysis"),
    "competition": ("competitive_landscape",),
    "macro": ("pestle", "horizon_scanning"),
    "customer": ("value_chain", "jtbd"),
    "decision": ("mcda",),
}

# Keyword probes that suggest a hypothesis kind. First match wins;
# order matters, most specific first. Used only for the rule side
# of the agreement axis, never as the chain itself.
_KIND_PROBES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("economics", ("price", "cost", "margin", "unit", "revenue",
                    "economics", "profit")),
    ("competition", ("competitor", "competition", "rival",
                     "incumbent", "market share")),
    ("macro", ("regulation", "policy", "regulatory", "compliance",
               "macro", "trend")),
    ("decision", ("option", "choose", "versus", " vs ", "select",
                  "alternative")),
    ("customer", ("customer", "buyer", "farmer", "user", "switch",
                  "journey", "pain", "adopt")),
)


def analytical_router(
    state: dict[str, Any], config: RunnableConfig = None
) -> dict[str, Any]:
    """Build the executable method chain for this run.

    Reads the Node 3 register, asks the model to assemble a chain
    within the fixed slots, resolves every chosen method against
    the registry, tags each to the hypothesis it tests, computes
    the route confidence, and writes the chain plus a minimal
    research plan. Always routes on to research; no branch here.
    """
    hyps = list(state.get("hypotheses") or [])
    primary = _find_primary(hyps)
    counter = _find_counter(hyps)
    blind_spots = _agent_blind_spots(hyps)
    ctx = dict(state.get("decision_context") or {})

    investigated = blind_spots[0] if blind_spots else None
    reported_only = blind_spots[1:]

    result = llm.call_llm(
        [
            {"role": "system", "content": _SYS},
            {
                "role": "user",
                "content": _user_message(
                    primary, counter, investigated, ctx
                ),
            },
        ],
        purpose="node4_method_chain",
        node="analytical_router",
        temperature=0,
    )
    chosen = _parse_chosen(result.text)

    chain = _build_chain(primary, investigated, chosen)
    threshold = _evidence_threshold(ctx)
    confidence = _route_confidence(primary, chosen, chain)

    disposition = {
        "investigated": (
            investigated["id"] if investigated else None
        ),
        "reported_only": [b["id"] for b in reported_only],
    }
    research_plan = {
        "evidence_threshold": threshold,
        "stop_conditions": {
            "max_research_passes": 2,
            "stop_when": "threshold_met_or_passes_exhausted",
        },
    }
    audit = {
        "node": "analytical_router",
        "route_confidence": confidence,
        "blind_spot_disposition": disposition,
        "chain_len": len(chain),
    }

    return {
        "method_chain": chain,
        "research_plan": research_plan,
        "audit_log": [result.audit_entry, audit],
    }


# -- Register reads -------------------------------------------


def _find_primary(hyps: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the single primary hypothesis or fail loud."""
    primaries = [h for h in hyps if h.get("is_primary")]
    if len(primaries) != 1:
        raise RuntimeError(
            f"Node 4: expected exactly one primary hypothesis, "
            f"got {len(primaries)}"
        )
    return primaries[0]


def _find_counter(hyps: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the single counter hypothesis or fail loud."""
    counters = [h for h in hyps if h.get("origin") == "COUNTER"]
    if len(counters) != 1:
        raise RuntimeError(
            f"Node 4: expected exactly one counter hypothesis, "
            f"got {len(counters)}"
        )
    return counters[0]


def _agent_blind_spots(
    hyps: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return agent blind spots in register (priority) order.

    Node 3 emits them most-important first and code preserves that
    order, so the first element is the top-priority blind spot --
    the one the blind-spot slot investigates.
    """
    return [h for h in hyps if h.get("origin") == "AGENT"]


# -- Chain assembly -------------------------------------------


def _build_chain(
    primary: dict[str, Any],
    investigated: dict[str, Any] | None,
    chosen: dict[str, Any],
) -> list[dict[str, Any]]:
    """Assemble the slot-structured chain from model choices.

    Spine items target the primary; the blind-spot item targets
    the one investigated blind spot. Every method_id is resolved
    against the registry (fail loud on unknown), and the static
    spec (mode, artifact, fallback) is copied onto the item so the
    downstream nodes need no second lookup.
    """
    chain: list[dict[str, Any]] = []

    spine = _clean_ids(chosen.get("spine_methods"))
    if not spine:
        raise RuntimeError(
            "Node 4: the model returned no spine method for the "
            "primary hypothesis"
        )
    for method_id in spine[:MAX_SPINE]:
        chain.append(
            _chain_item(
                method_id=method_id,
                target=primary,
                slot="spine",
                why=chosen.get("why", {}).get(method_id, ""),
            )
        )

    if investigated is not None:
        bs_method = _clean_ids(
            chosen.get("blind_spot_method")
        )
        if not bs_method:
            raise RuntimeError(
                "Node 4: a blind spot was selected for "
                "investigation but the model chose no method for it"
            )
        chain.append(
            _chain_item(
                method_id=bs_method[0],
                target=investigated,
                slot="blind_spot",
                why=chosen.get("why", {}).get(bs_method[0], ""),
            )
        )

    if len(chain) > MAX_CHAIN:
        raise RuntimeError(
            f"Node 4: chain exceeds the cap of {MAX_CHAIN} "
            f"(got {len(chain)})"
        )
    return chain


def _chain_item(
    method_id: str,
    target: dict[str, Any],
    slot: str,
    why: str,
) -> dict[str, Any]:
    """Build one chain item, resolving its static spec.

    The item carries both the per-run reasoning (why this method,
    for which hypothesis) and the static spec from the registry
    (mode, artifact, fallback), so a downstream node has an
    executable description without touching the registry again.
    """
    if not is_known_method(method_id):
        known = ", ".join(sorted(METHOD_REGISTRY))
        raise RuntimeError(
            f"Node 4: model chose unknown method {method_id!r}; "
            f"registered methods are: {known}"
        )
    spec = get_method(method_id)
    return {
        "method_id": method_id,
        "name": spec["name"],
        "slot": slot,
        "target_hypothesis_id": target["id"],
        "target_origin": target.get("origin"),
        "execution_mode": spec["execution_mode"],
        "expected_analytical_artifact": spec["expected_artifact"],
        "fallback_if_inputs_insufficient": spec["fallback"],
        "why_this_method": str(why).strip(),
    }


def _clean_ids(value: Any) -> list[str]:
    """Normalise a model-supplied method list to clean id strings.

    Accepts a list or a single string, lowercases and trims each,
    and drops blanks. Whatever survives is validated against the
    registry by the caller.
    """
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    out: list[str] = []
    for item in value:
        mid = str(item).strip().lower().replace(" ", "_")
        if mid:
            out.append(mid)
    return out


# -- Evidence threshold ---------------------------------------


def _evidence_threshold(ctx: dict[str, Any]) -> str:
    """Derive the evidence bar from impact and reversibility.

    A high-impact or hard-to-reverse decision needs stronger
    evidence before the thesis is trusted, so the bar rises. This
    is a code-owned categorical value (HIGH/MEDIUM/LOW), not a
    model output, so it is reproducible for a given framing.
    """
    impact = str(ctx.get("impact", "")).strip().lower()
    reversibility = str(ctx.get("reversibility", "")).strip().lower()

    high_impact = impact in {"high", "critical", "major"}
    hard_reverse = reversibility in {
        "low",
        "irreversible",
        "hard",
        "one_way",
        "one-way",
    }
    if high_impact or hard_reverse:
        return "HIGH"
    if impact in {"low", "minor"} and reversibility in {
        "high",
        "reversible",
        "easy",
        "two_way",
        "two-way",
    }:
        return "LOW"
    return "MEDIUM"


# -- Route confidence -----------------------------------------


def _route_confidence(
    primary: dict[str, Any],
    chosen: dict[str, Any],
    chain: list[dict[str, Any]],
) -> str:
    """Compute categorical route confidence from two axes.

    Axis 1, agreement: does the model's spine match what the rule
    table would expect for the primary's kind (MATCH / PARTIAL /
    MISMATCH)? Axis 2, signal: how clearly does the primary text
    fall into a known kind (STRONG / MEDIUM / WEAK)? The two axes
    index a fixed matrix. Thresholds may be tuned after the first
    live run; the structure is fixed.
    """
    kind = _classify_kind(primary.get("text", ""))
    signal = _signal_strength(kind)
    agreement = _agreement(kind, chain)
    return _MATRIX[agreement][signal]


def _classify_kind(text: str) -> str | None:
    """Map a hypothesis text to a coarse kind, or None if unclear.

    Runs the keyword probes in order and returns the first kind
    whose probe hits. None means no probe matched -- a weak routing
    signal, handled by the caller.
    """
    low = f" {text.lower()} "
    for kind, probes in _KIND_PROBES:
        if any(p in low for p in probes):
            return kind
    return None


def _signal_strength(kind: str | None) -> str:
    """Signal axis from the classified kind.

    A matched kind is a clear routing signal; no match is a weak
    one. A MEDIUM band is reserved for future finer classification
    (e.g. multiple probes hitting different kinds); the stub maps
    the two clear cases and leaves MEDIUM for that later step.
    """
    if kind is None:
        return "WEAK"
    return "STRONG"


def _agreement(kind: str | None, chain: list[dict[str, Any]]) -> str:
    """Agreement axis: model spine vs the rule table's expectation.

    Compares the spine method ids against the hint set for the
    classified kind. Full overlap is MATCH, some overlap PARTIAL,
    none MISMATCH. With no classifiable kind there is nothing to
    agree with, so it is PARTIAL (neither confirmed nor denied).
    """
    spine_ids = {
        item["method_id"]
        for item in chain
        if item["slot"] == "spine"
    }
    if kind is None or kind not in _KIND_HINTS:
        return "PARTIAL"
    expected = set(_KIND_HINTS[kind])
    hit = spine_ids & expected
    if hit == spine_ids and hit:
        return "MATCH"
    if hit:
        return "PARTIAL"
    return "MISMATCH"


# Route-confidence matrix (D43). Rows: agreement. Cols: signal.
# Conservative: only clear agreement with a strong signal earns
# HIGH; a mismatch or a weak signal pulls the confidence down.
_MATRIX: dict[str, dict[str, str]] = {
    "MATCH": {"STRONG": "HIGH", "MEDIUM": "HIGH", "WEAK": "MEDIUM"},
    "PARTIAL": {"STRONG": "HIGH", "MEDIUM": "MEDIUM", "WEAK": "LOW"},
    "MISMATCH": {"STRONG": "MEDIUM", "MEDIUM": "LOW", "WEAK": "LOW"},
}


# -- Model prompt ---------------------------------------------

_SYS = (
    "You are the analytical method router for a strategy engine. "
    "Given a primary hypothesis, its counter, and optionally one "
    "blind-spot hypothesis, choose which analytical methods should "
    "test them. Return JSON only, no prose, no code fences.\n"
    "Rules:\n"
    "- Choose ONLY from this method set (use the exact ids): "
    "value_chain, jtbd, pestle, horizon_scanning, "
    "competitive_landscape, unit_economics, sensitivity_analysis, "
    "mcda.\n"
    "- spine_methods: one or two methods that discriminate the "
    "primary hypothesis from its counter (the same evidence tests "
    "both). Most decisive first.\n"
    "- blind_spot_method: exactly one method for the blind-spot "
    "hypothesis, or null if none was given.\n"
    "- why: an object mapping each chosen method_id to one short "
    "sentence on why it fits.\n"
    'Shape: {"spine_methods": ["..."], "blind_spot_method": '
    '"..." , "why": {"method_id": "..."}}'
)


def _user_message(
    primary: dict[str, Any],
    counter: dict[str, Any],
    investigated: dict[str, Any] | None,
    ctx: dict[str, Any],
) -> str:
    """Build the model prompt from the register and framing."""
    lines = [
        f"Primary hypothesis: {primary.get('text', '')}",
        f"Counter hypothesis: {counter.get('text', '')}",
    ]
    if investigated is not None:
        lines.append(
            "Blind-spot hypothesis to investigate "
            f"({investigated.get('blind_spot_category', '')}): "
            f"{investigated.get('text', '')}"
        )
    else:
        lines.append("Blind-spot hypothesis to investigate: none")
    lines.append(
        f"Decision impact: {ctx.get('impact', '')}; "
        f"reversibility: {ctx.get('reversibility', '')}"
    )
    return "\n".join(lines)


# -- JSON parsing ---------------------------------------------


def _parse_chosen(text: str) -> dict[str, Any]:
    """Parse the model's chain JSON or fail loud."""
    import json

    cleaned = _strip_fences(text)
    try:
        data = json.loads(cleaned)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(
            f"Node 4 could not parse LLM JSON: {exc}. "
            f"Raw text: {text!r}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError(
            "Node 4 expected a JSON object, got "
            f"{type(data).__name__}"
        )
    return data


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
