"""Node 8: pause for the human's Approve / Request-more / Reject call.

This is the human-in-the-loop governance gate. The engine has done
all it can -- executed the methods, adjudicated the thesis, chosen a
direction -- and now the decision is handed to a person. The node
surfaces a decision-ready brief, pauses the graph with a native
``interrupt``, and records the human's answer. It writes no new
facts and makes no model call: everything it shows is a passthrough
of what Node 7 already assembled.

Two layers, split by what each is allowed to own:

* The engine owns the candidate targets. When the human wants more
  evidence, they should not start from a blank box. Code reads the
  adjudication and offers every claim that is still unresolved
  (INCONCLUSIVE or NOT_ESTABLISHED), plus the engine's own next
  action, as ready-made research targets. This derivation is
  deterministic, so it lives here in code, not in the UI.
* The human owns the decision. The choice, and (for a
  request-more) the specific target, arrive from the person via the
  resume value. The transformed thesis body is never editable here;
  editing is allowed only where it is safe -- the research target.

The interrupt surfaces a payload the UI renders; the human's reply
comes back as the resume value. That reply may be a bare string
(``"approve"``) for the two one-click choices, or, for a
request-more, a structured dict carrying the target. Both shapes
normalise to one canonical ``human_decision`` so the router and the
downstream nodes see a single stable contract. An unknown choice
fails loud rather than silently defaulting to approve.

Routing (in ``graph.route_human``) is unchanged by this node:
request-more loops back to research; approve and reject both go to
memory, because a rejected thesis is persisted too -- rejection is
institutional memory.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from strategy_engine.state import EngineState

# The three governance choices. Anything else is a bug in the caller
# or the UI, so it fails loud rather than routing somewhere by
# default.
_CHOICES = frozenset({"approve", "request_more", "reject"})

# The structured research target a request-more may carry. The human
# either picks an engine-derived candidate or writes their own; both
# normalise to these keys. ``preferred_method`` may be empty -- the
# engine then re-uses or fills the plan.
_TARGET_KEYS = (
    "target_uncertainty",
    "needed_evidence",
    "preferred_method",
    "why_it_matters",
)

# A claim is still open (a valid research target) when its
# adjudication disposition is UNRESOLVED, which the adjudicator
# assigns to exactly the INCONCLUSIVE and NOT_ESTABLISHED statuses.
_UNRESOLVED = "UNRESOLVED"


def _request_more_candidates(
    thesis_candidate: dict[str, Any],
) -> list[dict[str, Any]]:
    """Derive the ready-made research targets for a request-more.

    Every unresolved founder claim becomes one candidate, carrying
    its remaining uncertainty as the target. The engine's own next
    action is appended as a final candidate. The human sees these as
    selectable options plus a free-text slot, so they never start
    from blank yet can override what the engine missed.
    """
    out: list[dict[str, Any]] = []
    for a in thesis_candidate.get("claim_adjudication") or []:
        if a.get("disposition") != _UNRESOLVED:
            continue
        out.append(
            {
                "ref": a.get("hypothesis_id", ""),
                "claim": a.get("claim", ""),
                "status": a.get("status", ""),
                "target_uncertainty": a.get(
                    "remaining_uncertainty", ""
                ),
            }
        )
    na = thesis_candidate.get("next_action") or {}
    if na.get("target_uncertainty"):
        out.append(
            {
                "ref": "next_action",
                "source": "next_action",
                "action": na.get("next_action", ""),
                "target_uncertainty": na.get("target_uncertainty", ""),
            }
        )
    return out


def _build_payload(state: EngineState) -> dict[str, Any]:
    """Assemble the decision-ready surface the interrupt carries.

    Everything here is a passthrough of Node 7 output. The brief is
    the decision foundation (7H); directions and the next action are
    surfaced alongside for the review panel; the request-more
    candidates are the code-derived targets. The ``gate``
    discriminator lets the shell route this to its review panel.
    """
    tc = state.get("thesis_candidate") or {}
    hyps = state.get("hypotheses") or []
    blind_spots = [h for h in hyps if h.get("origin") == "AGENT"]
    counter = next(
        (
            h.get("text", "")
            for h in hyps
            if h.get("origin") == "COUNTER"
        ),
        "",
    )
    methods_used = [
        {"method_id": r.get("method_id"), "status": r.get("status")}
        for r in (tc.get("method_execution_results") or [])
    ]
    payload: dict[str, Any] = {
        "gate": "HITL",
        "options": ["approve", "request_more", "reject"],
        "brief": tc.get("decision_foundation") or {},
        "directions": state.get("strategic_options") or [],
        "next_action": tc.get("next_action") or {},
        "request_more_candidates": _request_more_candidates(tc),
        # Passthrough for the C-level report the shell renders.
        "insights": state.get("insights") or [],
        "blind_spots": blind_spots,
        "counter": counter,
        "methods_used": methods_used,
    }
    comparison = tc.get("competing_option_comparison")
    if comparison:
        payload["competing_option_comparison"] = comparison
    return payload


def _normalise_target(raw: Any) -> dict[str, str]:
    """Coerce a request target to the four canonical string keys."""
    t = raw or {}
    return {k: str(t.get(k, "")).strip() for k in _TARGET_KEYS}


def _normalise_decision(raw: Any) -> dict[str, Any]:
    """Fold a string or dict resume into the canonical decision.

    A bare string is the choice itself (the two one-click paths). A
    dict carries the choice and, for a request-more, a target. The
    canonical shape is always ``{"choice", "request_target"}`` so the
    router reads one field and the persistence layer stores one
    shape. A request_target is kept only for a request-more; an empty
    one stays ``None`` so the engine re-uses the existing plan. An
    unknown choice fails loud.
    """
    if isinstance(raw, str):
        decision: dict[str, Any] = {"choice": raw}
    elif isinstance(raw, dict):
        decision = dict(raw)
    else:
        raise RuntimeError(
            "Node 8 decision: resume value must be a string or a "
            f"dict, got {type(raw).__name__}"
        )

    choice = decision.get("choice")
    if choice not in _CHOICES:
        raise RuntimeError(
            f"Node 8 decision: unknown choice {choice!r}; expected "
            "one of approve / request_more / reject"
        )

    target = None
    if choice == "request_more" and decision.get("request_target"):
        target = _normalise_target(decision.get("request_target"))
    return {"choice": choice, "request_target": target}


def decision_human_review(state: EngineState) -> dict[str, Any]:
    """Node 8: surface the brief, pause, and record the decision.

    Builds the decision-ready payload from Node 7 output, interrupts
    so a human can choose, then normalises the resume value into the
    canonical ``human_decision``. Makes no model call and writes no
    new facts. Routing on the result is handled by ``route_human``.
    """
    payload = _build_payload(state)
    raw = interrupt(payload)
    decision = _normalise_decision(raw)
    return {
        "human_decision": decision,
        "audit_log": [
            {
                "node": "decision_human_review",
                "choice": decision["choice"],
                "has_request_target": (
                    decision["request_target"] is not None
                ),
            }
        ],
    }
