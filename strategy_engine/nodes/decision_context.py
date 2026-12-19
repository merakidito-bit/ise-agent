"""Node 1: frame the decision and, on a question, run the G1 gate.

This is the first real node. Its job is narrow on purpose: decide
nothing the human should own, and hand a clean, uniform framing to
the rest of the pipeline no matter how the run started.

Two entry modes, chosen by the UI (never by the model):

* thesis -- the founder already stated affected party, problem,
  and assumption in the guided template. The node calls the model
  once, only to judge whether the decision is a choice between two
  or more named options (a flag a later synthesis stage reads).
  No gate; the framing is passed straight on.
* question -- the founder gave only a question. The node calls the
  model to reframe it into one to three candidate working theses
  (each naming affected party, problem, assumption, and a one-line
  label) and to judge the same option-choice flag, then interrupts
  at the G1 gate so a human either picks a candidate or writes
  their own. Only after that human confirmation does the run go on.

The whole point of the question path is that once G1 is confirmed,
its output has the exact same shape as a thesis run: the same
framing keys reach the next node, so everything downstream is
identical and needs no special case.

Human-owned values. Impact and reversibility come from the UI and
are copied through untouched; the model never proposes or edits
them. The model's only outputs here are the option-choice flag and
the question-mode candidates.

Resume shape. On G1 the app returns either a dict (a picked
candidate or a written-out one, with affected party / problem /
assumption / source) or, for backward compatibility with the older
shell, a bare string that is read as the assumption. Both are
normalised to the same framing.

Failing loud. A model reply that is not the expected JSON, or a
question reply with no candidates, raises rather than letting a
half-formed framing travel downstream. Cost accounting rides along
through the gateway's audit entry.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from langgraph.types import interrupt

from strategy_engine.core import llm

# System prompts. Both demand JSON only; temperature is pinned to 0
# at the call site so the classification is as stable as possible.

_OPTION_CHOICE_SYS = (
    "You judge whether a founder's decision is a choice between two "
    "or more named, mutually exclusive options (for example "
    "'enter market A or market B', or 'build versus buy'). Reply "
    "with ONLY a JSON object and nothing else, no code fences: "
    '{"is_option_choice": true} or {"is_option_choice": false}.'
)

_FRAME_SYS = (
    "You turn a founder's open question into 1 to 3 candidate "
    "working theses to test. Each candidate must name: "
    "affected_party (who feels the problem), problem (their core "
    "problem), assumption (the belief the founder holds but has "
    "not verified), and label (a one-line summary). Also judge "
    "whether the question is a choice between two or more named "
    "options (is_option_choice). Reply with ONLY a JSON object and "
    "nothing else, no code fences: "
    '{"is_option_choice": <bool>, "candidates": [{"affected_party": '
    '"...", "problem": "...", "assumption": "...", "label": '
    '"..."}]}'
)


def decision_context(state: dict[str, Any]) -> dict[str, Any]:
    """Frame the decision; interrupt at G1 on a question input.

    Reads the raw ``decision_context`` the UI seeded (its
    ``hint_mode`` selects the path, ``hint_route`` optionally
    selects the discovery route). Returns the framed
    ``decision_context`` plus the ``entry_mode`` and
    ``discovery_route`` state fields and the audit entries.
    """
    run_id = str(state.get("run_id") or "").strip() or _new_run_id()
    ctx_in = dict(state.get("decision_context") or {})
    mode = ctx_in.get("hint_mode", "thesis")
    route = ctx_in.get("hint_route", "hypothesis-first")

    if mode == "question":
        out = _run_question(ctx_in, route)
    else:
        out = _run_thesis(ctx_in, route)
    out["run_id"] = run_id
    return out


def _new_run_id() -> str:
    """Mint a fresh, unique id for one run.

    A run gets exactly one id, minted the first time this node runs
    and preserved for the rest of the run. Because it is minted per
    run and not derived from the thread, a second run in the same
    UI thread mints a new id, so records from different runs never
    share an id. If an orchestrator seeds a run_id into the initial
    state, that value is honoured instead of a new one, so the
    minting point can move upstream later without changing callers.
    """
    return f"run-{uuid.uuid4().hex[:12]}"


# -- Thesis path ----------------------------------------------


def _run_thesis(ctx_in: dict[str, Any], route: str) -> dict[str, Any]:
    """Framing is already given; only classify the option choice."""
    result = llm.call_llm(
        [
            {"role": "system", "content": _OPTION_CHOICE_SYS},
            {"role": "user", "content": _thesis_user_msg(ctx_in)},
        ],
        purpose="node1_option_choice",
        node="decision_context",
        temperature=0,
    )
    data = _parse_json(result.text, purpose="node1_option_choice")
    is_option_choice = _require_bool(data, "is_option_choice")

    framing = _framing(
        affected_party=ctx_in.get("affected_party", ""),
        problem=ctx_in.get("problem", ""),
        assumption=ctx_in.get("assumption", ""),
        context=ctx_in.get("context", ""),
        impact=ctx_in.get("impact"),
        reversibility=ctx_in.get("reversibility"),
        is_option_choice=is_option_choice,
        origin="founder",
    )
    return {
        "decision_context": framing,
        "entry_mode": "thesis",
        "discovery_route": route,
        "audit_log": [
            result.audit_entry,
            {
                "node": "decision_context",
                "entry_mode": "thesis",
                "is_option_choice": is_option_choice,
            },
        ],
    }


# -- Question path (with G1 gate) -----------------------------


def _run_question(
    ctx_in: dict[str, Any], route: str
) -> dict[str, Any]:
    """Reframe into candidates, gate at G1, then normalise.

    The model call sits before the interrupt, so on resume the
    node re-runs from the top and calls the model again. That is
    accepted: the resumed value carries the confirmed fields
    outright, so a second (temperature-0) candidate draft cannot
    change the outcome.
    """
    question = ctx_in.get("question", "")
    context = ctx_in.get("context", "")

    result = llm.call_llm(
        [
            {"role": "system", "content": _FRAME_SYS},
            {
                "role": "user",
                "content": _question_user_msg(question, context),
            },
        ],
        purpose="node1_frame_question",
        node="decision_context",
        temperature=0,
    )
    data = _parse_json(result.text, purpose="node1_frame_question")
    is_option_choice = _require_bool(data, "is_option_choice")
    candidates = _normalise_candidates(data.get("candidates"))

    resolved = interrupt(
        {
            "gate": "G1",
            "prompt": (
                "We reframed your question into candidate theses. "
                "Pick one or write your own."
            ),
            "question": question,
            "is_option_choice": is_option_choice,
            "candidates": candidates,
        }
    )
    fields = _resolve_g1(resolved)

    framing = _framing(
        affected_party=fields["affected_party"],
        problem=fields["problem"],
        assumption=fields["assumption"],
        context=context,
        impact=ctx_in.get("impact"),
        reversibility=ctx_in.get("reversibility"),
        is_option_choice=is_option_choice,
        origin="engine_built_confirmed",
    )
    return {
        "decision_context": framing,
        "entry_mode": "question",
        "discovery_route": route,
        "audit_log": [
            result.audit_entry,
            {
                "node": "decision_context",
                "entry_mode": "question",
                "is_option_choice": is_option_choice,
                "g1_resumed": True,
                "resume_source": fields["source"],
            },
        ],
    }


# -- Shared helpers -------------------------------------------


def _framing(
    *,
    affected_party: str,
    problem: str,
    assumption: str,
    context: str,
    impact: Any,
    reversibility: Any,
    is_option_choice: bool,
    origin: str,
) -> dict[str, Any]:
    """Build the uniform framing both paths hand downstream.

    The key set is identical for thesis and question runs; only
    the values (and ``origin``) differ. This sameness is what lets
    every later node ignore how the run started.
    """
    return {
        "affected_party": affected_party,
        "problem": problem,
        "assumption": assumption,
        "context": context,
        "impact": impact,
        "reversibility": reversibility,
        "is_option_choice": is_option_choice,
        "origin": origin,
    }


def _thesis_user_msg(ctx: dict[str, Any]) -> str:
    return (
        f"Affected party: {ctx.get('affected_party', '')}\n"
        f"Problem: {ctx.get('problem', '')}\n"
        f"Assumption: {ctx.get('assumption', '')}\n"
        f"Context: {ctx.get('context', '')}"
    )


def _question_user_msg(question: str, context: str) -> str:
    return f"Question: {question}\nContext: {context}"


def _strip_fences(text: str) -> str:
    """Drop a leading ```/```json fence and trailing ``` if present."""
    t = text.strip()
    if not t.startswith("```"):
        return t
    lines = t.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_json(text: str, *, purpose: str) -> dict[str, Any]:
    """Parse the model's JSON reply or fail loud with context."""
    cleaned = _strip_fences(text)
    try:
        data = json.loads(cleaned)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(
            f"Node 1 could not parse LLM JSON (purpose={purpose!r}): "
            f"{exc}. Raw text: {text!r}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError(
            f"Node 1 expected a JSON object (purpose={purpose!r}), "
            f"got {type(data).__name__}"
        )
    return data


def _require_bool(data: dict[str, Any], key: str) -> bool:
    """Return a required boolean field or fail loud."""
    val = data.get(key)
    if not isinstance(val, bool):
        raise RuntimeError(
            f"Node 1 expected boolean {key!r} in the LLM JSON, "
            f"got {val!r}"
        )
    return val


def _normalise_candidates(raw: Any) -> list[dict[str, str]]:
    """Validate candidates and stamp stable ids (C1, C2, ...).

    Ids are assigned here, not asked of the model, so the UI has a
    reliable key to send back on resume. A question reply with no
    usable candidate fails loud.
    """
    if not isinstance(raw, list) or not raw:
        raise RuntimeError(
            "Node 1 question framing returned no candidates"
        )
    out: list[dict[str, str]] = []
    for i, cand in enumerate(raw, start=1):
        if not isinstance(cand, dict):
            raise RuntimeError(
                f"Node 1 candidate {i} is not a JSON object"
            )
        assumption = str(cand.get("assumption", "")).strip()
        if not assumption:
            raise RuntimeError(
                f"Node 1 candidate {i} has no assumption"
            )
        out.append(
            {
                "id": f"C{i}",
                "affected_party": str(
                    cand.get("affected_party", "")
                ).strip(),
                "problem": str(cand.get("problem", "")).strip(),
                "assumption": assumption,
                "label": str(
                    cand.get("label", "") or assumption
                ).strip(),
            }
        )
    return out


def _resolve_g1(resolved: Any) -> dict[str, str]:
    """Normalise the G1 resume value to a framing fragment.

    A dict (picked or written candidate) is taken as-is; a bare
    string (older shell) becomes the assumption. Either way an
    empty assumption fails loud, since it is the one field the
    downstream pipeline cannot proceed without.
    """
    if isinstance(resolved, dict):
        assumption = str(resolved.get("assumption", "")).strip()
        if not assumption:
            raise RuntimeError(
                "G1 resume dict is missing a non-empty 'assumption'"
            )
        return {
            "affected_party": str(
                resolved.get("affected_party", "")
            ).strip(),
            "problem": str(resolved.get("problem", "")).strip(),
            "assumption": assumption,
            "source": str(resolved.get("source", "") or "candidate"),
        }
    if isinstance(resolved, str):
        assumption = resolved.strip()
        if not assumption:
            raise RuntimeError("G1 resume string is empty")
        return {
            "affected_party": "",
            "problem": "",
            "assumption": assumption,
            "source": "free_text",
        }
    raise RuntimeError(
        f"G1 resume has an unexpected type: {type(resolved).__name__}"
    )
