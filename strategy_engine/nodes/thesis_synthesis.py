"""Node 7: thesis synthesis -- built stage by stage.

Node 7 turns validated evidence into a strategic judgement and the
founder-facing decision foundation. It is one graph node whose body
runs a staged pipeline:

  7A  method execution      -> analytical artifacts (this file)
  7B  insights + chains     -> derived insights, reasoning chains
  7C  foresight             -> forward expectations
  7D  claim adjudication    -> claim-by-claim verdicts
  7E  thesis transformation -> thesis before -> after
  7F  strategic direction   -> up to two grounded directions
  7G  next action           -> highest information-gain action
  7H  report assembly       -> the decision-foundation skeleton

The stages are added one at a time; this file currently implements
method execution, insight / foresight derivation, claim
adjudication with thesis transformation, the strategic direction
with the next action, and the assembled decision foundation. The
node orchestrator runs the stages in order and returns the merged
state update. Each stage's model work is one call, and code checks
the result at the call boundary before the next stage runs.

Method execution. The analytical router fixed a chain of methods,
each tagged with the hypothesis it tests and the execution mode it
runs in. This stage executes every method in the chain -- a method
selected but never executed leaves the run incomplete -- and records
one result envelope per method, so the adjudication stage always has
a resolvable artifact for each.

Division of labour, as elsewhere: code owns the envelope (which
method, which hypothesis, which mode, whether it executed) and the
integrity check (every evidence reference the model cites must
resolve to real evidence); the model owns only the analytical
content inside a structured artifact. The model never invents an
evidence id, a source, or a number.

Execution modes dispatch to the depth each is built to this sprint:

* structured_analysis (value chain, JTBD, PESTLE, competitive) --
  the model applies the framework to the target hypothesis's
  evidence and returns a structured artifact. Several structured
  methods in one chain run in a single batched call.
* quantitative_model (unit economics, sensitivity) -- runs only on
  numeric inputs, which the current evidence does not carry, so it
  returns an honest insufficient-data result, never a fabricated
  number.
* decision_analysis (MCDA) and scenario_foresight (horizon) --
  their artifacts are produced by the later decision and foresight
  stages; this stage records a deferred envelope the later stage
  fills, so the chain still has one entry per method here.

A structured method whose target hypothesis has no evidence yet
short-circuits to insufficient-data with no model call: there is
nothing to analyse, and inventing an analysis would be the failure
this whole engine guards against.
"""

from __future__ import annotations

import json
from typing import Any

from strategy_engine.core import llm, numeric_guard, prompt_rules

# Statuses a method-execution envelope can carry. EXECUTED: a real
# artifact was produced. INSUFFICIENT_DATA: the method could not run
# on the evidence available and says so. DEFERRED: the artifact is
# produced by a later stage that fills this envelope in place.
STATUS_EXECUTED = "EXECUTED"
STATUS_INSUFFICIENT = "INSUFFICIENT_DATA"
STATUS_DEFERRED = "DEFERRED"

# Non-structured modes whose artifact a later stage produces, mapped
# to the stage that fills the deferred envelope.
_DEFERRED_STAGE = {
    "scenario_foresight": "foresight",
    "decision_analysis": "decision",
}


def execute_method_chain(
    state: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Execute the method chain; return results and an audit entry.

    Reads the router's chain and the validation node's evidence from
    state, runs each method to the depth its mode allows, and returns
    one result envelope per chain item plus the gateway audit entry
    (or None when no model call was needed). The envelopes are
    code-owned; the analytical content inside executed ones is the
    model's, and every evidence reference it cites is checked here.
    """
    chain = list(state.get("method_chain") or [])
    evidence = list(state.get("evidence") or [])
    hyp_text = {
        h["id"]: str(h.get("text", ""))
        for h in state.get("hypotheses") or []
    }
    evidence_ids = {e["id"] for e in evidence}
    by_hyp: dict[str, list[dict[str, Any]]] = {}
    for e in evidence:
        by_hyp.setdefault(e["hypothesis_ref"], []).append(e)

    results: list[dict[str, Any] | None] = [None] * len(chain)
    batch: list[tuple[int, dict[str, Any], list[dict[str, Any]]]] = []

    for i, item in enumerate(chain):
        mode = item.get("execution_mode", "")
        target = item.get("target_hypothesis_id", "")
        ev_for = by_hyp.get(target, [])
        if mode == "structured_analysis":
            if ev_for:
                batch.append((i, item, ev_for))
            else:
                results[i] = _insufficient(item)
        elif mode == "quantitative_model":
            results[i] = _insufficient(item)
        elif mode in _DEFERRED_STAGE:
            results[i] = _deferred(item, _DEFERRED_STAGE[mode])
        else:
            raise RuntimeError(
                "Node 7 method execution: chain item "
                f"{item.get('method_id')!r} has unknown "
                f"execution_mode {mode!r}"
            )

    audit: dict[str, Any] | None = None
    if batch:
        executed, audit = _run_structured(
            batch, hyp_text, evidence_ids
        )
        for idx, envelope in executed.items():
            results[idx] = envelope

    final = [r for r in results if r is not None]
    if len(final) != len(chain):
        raise RuntimeError(
            "Node 7 method execution: a chain item produced no "
            "result envelope"
        )
    return final, audit


# -- Envelope builders (code-owned) ---------------------------


def _envelope(
    item: dict[str, Any],
    *,
    status: str,
    structure: dict[str, Any],
    findings: list[str],
    evidence_refs: list[str],
    limitations: str,
    deferred_to: str | None = None,
) -> dict[str, Any]:
    """Build one method-execution result envelope.

    The code-owned fields identify the method, its target, its mode,
    and its outcome; the content fields (structure, findings, refs,
    limitations) hold the model's artifact when one was produced.
    """
    return {
        "method_id": item.get("method_id", ""),
        "name": item.get("name", ""),
        "slot": item.get("slot", ""),
        "target_hypothesis_id": item.get("target_hypothesis_id", ""),
        "execution_mode": item.get("execution_mode", ""),
        "artifact_type": item.get(
            "expected_analytical_artifact", ""
        ),
        "status": status,
        "deferred_to": deferred_to,
        "structure": structure,
        "key_findings": findings,
        "evidence_refs": evidence_refs,
        "limitations": limitations,
    }


def _insufficient(item: dict[str, Any]) -> dict[str, Any]:
    """Envelope for a method that could not run on the evidence."""
    return _envelope(
        item,
        status=STATUS_INSUFFICIENT,
        structure={},
        findings=[],
        evidence_refs=[],
        limitations=(
            "No usable evidence for the target hypothesis; the "
            "method did not execute."
        ),
    )


def _deferred(item: dict[str, Any], stage: str) -> dict[str, Any]:
    """Envelope a later stage will fill (foresight / decision)."""
    return _envelope(
        item,
        status=STATUS_DEFERRED,
        structure={},
        findings=[],
        evidence_refs=[],
        limitations="",
        deferred_to=stage,
    )


# -- Structured execution (model applies the framework) -------


def _run_structured(
    batch: list[tuple[int, dict[str, Any], list[dict[str, Any]]]],
    hyp_text: dict[str, str],
    evidence_ids: set[str],
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Run all structured methods in one call and build envelopes.

    Asks the model to apply each framework to its evidence, then
    checks every cited evidence ref resolves before accepting the
    artifact. A batched method the model drops fails loud: a selected
    method with no artifact is an incomplete run.
    """
    result = llm.call_llm(
        [
            {"role": "system", "content": _EXEC_SYS},
            {
                "role": "user",
                "content": _exec_user_msg(batch, hyp_text),
            },
        ],
        purpose="node7_method_exec",
        node="thesis_synthesis",
        temperature=0,
    )
    parsed, audit_entry = _parse_results_with_retry(
        result, _EXEC_SYS, _exec_user_msg(batch, hyp_text)
    )
    by_method = {str(r.get("method_id", "")): r for r in parsed}

    out: dict[int, dict[str, Any]] = {}
    for idx, item, _ev in batch:
        mid = item.get("method_id", "")
        r = by_method.get(mid)
        if r is None:
            raise RuntimeError(
                "Node 7 method execution: model returned no "
                f"artifact for selected method {mid!r}; the run is "
                "incomplete"
            )
        refs = [
            str(x).strip()
            for x in (r.get("evidence_refs") or [])
            if str(x).strip()
        ]
        _check_refs(mid, refs, evidence_ids)
        out[idx] = _envelope(
            item,
            status=STATUS_EXECUTED,
            structure=r.get("structure") or {},
            findings=[
                str(f).strip()
                for f in (r.get("key_findings") or [])
                if str(f).strip()
            ],
            evidence_refs=refs,
            limitations=str(r.get("limitations", "")).strip(),
        )
    return out, audit_entry


def _parse_results_with_retry(
    result: Any, system: str, user: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse the execution JSON, retrying once before failing loud.

    Long structured artifacts occasionally return invalid JSON -- a
    dropped comma or an unescaped quote in a big single-line object.
    The first call is deterministic; on a parse failure one retry is
    made at a small temperature, told to return compact valid JSON,
    which recovers the slip without masking a real failure. If the
    retry is still unparseable, the run fails loud as before.
    """
    try:
        return _parse_results(result.text), result.audit_entry
    except RuntimeError:
        retry = llm.call_llm(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": result.text},
                {
                    "role": "user",
                    "content": (
                        "That was not valid JSON. Return the same "
                        "content as ONE compact valid JSON object "
                        "only -- no code fences, no prose, every "
                        "string quote escaped."
                    ),
                },
            ],
            purpose="node7_method_exec_retry",
            node="thesis_synthesis",
            temperature=0.2,
        )
        return _parse_results(retry.text), retry.audit_entry


def _check_refs(
    method_id: str, refs: list[str], evidence_ids: set[str]
) -> None:
    """Fail loud if any cited evidence ref does not resolve.

    This is the inference-integrity guard for method execution: an
    artifact may only cite evidence that exists in the run, so a
    fabricated or mistyped reference is caught here, not downstream.
    """
    unknown = [r for r in refs if r not in evidence_ids]
    if unknown:
        raise RuntimeError(
            f"Node 7 method execution: method {method_id!r} cites "
            f"evidence that does not resolve: {unknown}"
        )


# -- Model prompt and parsing ---------------------------------

_EXEC_SYS = (
    "You execute analytical methods over validated evidence for a "
    "strategy engine. For each method given, apply that analytical "
    "framework to the evidence listed for it and return a "
    "structured artifact. Ground every finding in the evidence ids "
    "provided and cite them in evidence_refs. Do not invent facts, "
    "sources, numbers, or evidence ids that were not given. Be "
    "compact: when evidence is UNSUPPORTED or a placeholder, use "
    "short markers, not full-sentence prose for every cell. Reply "
    "with ONLY one valid, compact JSON object -- no prose, no code "
    "fences, every string quote escaped: "
    '{"results": [{"method_id": "...", "structure": {}, '
    '"key_findings": ["..."], "evidence_refs": ["EV-..."], '
    '"limitations": "..."}]}'
)


def _exec_user_msg(
    batch: list[tuple[int, dict[str, Any], list[dict[str, Any]]]],
    hyp_text: dict[str, str],
) -> str:
    """Build the batched execution prompt from chain and evidence."""
    lines: list[str] = []
    for _idx, item, ev_for in batch:
        target = item.get("target_hypothesis_id", "")
        lines.append(
            f"Method {item.get('method_id')} "
            f"({item.get('name', '')}) -> produce artifact "
            f"{item.get('expected_analytical_artifact', '')}"
        )
        lines.append(
            f"  Target hypothesis: {hyp_text.get(target, '')}"
        )
        lines.append("  Evidence:")
        for e in ev_for:
            lines.append(
                f"    {e['id']} [{e['evidence_class']}] {e['claim']}"
            )
    return "\n".join(lines)


def _parse_results(text: str) -> list[dict[str, Any]]:
    """Parse the execution JSON or fail loud."""
    cleaned = _strip_fences(text)
    try:
        data = json.loads(cleaned)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(
            f"Node 7 method execution could not parse LLM JSON: "
            f"{exc}. Raw text: {text!r}"
        ) from exc
    results = data.get("results") if isinstance(data, dict) else data
    if not isinstance(results, list):
        raise RuntimeError(
            "Node 7 method execution: expected a 'results' list in "
            "the LLM JSON"
        )
    return results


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


# =============================================================
# 7B insights + reasoning chains, 7C foresight
# =============================================================
#
# From the executed artifacts and the evidence they cite, one call
# derives three things: typed insights (the business inferences),
# the inductive reasoning chains that trace each material
# conclusion, and the strategic foresight. Code owns the ids, the
# stage split, and the inference-permission gate; the model owns the
# analytical content. With no executed artifact there is nothing to
# ground an inference on, so the stage short-circuits to no insights
# and a not-established foresight, making no model call.

# The insight type vocabulary. DISCOVERY-stage insights are Node 2's;
# Node 7 emits ANALYTICAL and FORWARD ones. FORWARD_IMPLICATION is
# the only type that maps to the FORWARD stage.
_INSIGHT_TYPES = frozenset(
    {
        "STRUCTURAL",
        "TREND",
        "CAUSAL_CANDIDATE",
        "WEAK_SIGNAL",
        "RISK",
        "OPPORTUNITY",
        "CONSTRAINT",
        "FORWARD_IMPLICATION",
    }
)
_FORWARD_TYPE = "FORWARD_IMPLICATION"


def derive_insights(
    state: dict[str, Any],
    method_results: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    """Derive insights, reasoning chains, and foresight (7B + 7C).

    Takes the executed method results from 7A and the run's evidence
    and hypotheses, and returns the new insight objects (for the
    additive ``insights`` field), a ``thesis_candidate`` fragment
    holding the reasoning chains and the foresight object, and the
    gateway audit entry. With no executed artifact it short-circuits
    to no insights and a not-established foresight, making no call --
    inventing an inference off no analysis is the failure the engine
    guards against.
    """
    executed = [
        r for r in method_results if r.get("status") == STATUS_EXECUTED
    ]
    if not executed:
        return (
            [],
            {"reasoning_chains": [], "foresight": _empty_foresight()},
            None,
        )

    evidence = list(state.get("evidence") or [])
    evidence_ids = {e["id"] for e in evidence}
    hyp_ids = {h["id"] for h in state.get("hypotheses") or []}
    executed_ids = {r["method_id"] for r in executed}
    id_start = len(state.get("insights") or [])
    hypotheses = state.get("hypotheses") or []
    research_mode = str(state.get("research_mode") or "LIVE")

    def _call_and_build(corrective: str, temperature: float):
        """One insight call + integrity build. Raises loud on a bad
        response so the caller can retry once, then propagate."""
        result = llm.call_llm(
            [
                {"role": "system", "content": _INSIGHT_SYS + corrective},
                {
                    "role": "user",
                    "content": _insight_user_msg(
                        executed, evidence, hypotheses
                    ),
                },
            ],
            purpose="node7_insights",
            node="thesis_synthesis",
            temperature=temperature,
        )
        payload = _parse_obj(result.text)
        built = _build_insights(
            payload.get("insights"), executed_ids, evidence_ids, id_start
        )
        chained = _build_chains(
            payload.get("reasoning_chains"),
            built,
            executed_ids,
            evidence_ids,
            hyp_ids,
        )
        fore = _build_foresight(payload.get("foresight"), research_mode)
        return built, chained, fore, result.audit_entry

    # Retry once on a recoverable model slip (a missing required field
    # or an unresolvable ref), then fail loud -- the same prompt-plus-
    # code-safety-net pattern used for method execution. A second Node 7
    # pass (request-more) can otherwise crash the run when the model
    # drops a field it included first time.
    try:
        insights, chains, foresight, audit = _call_and_build("", 0)
    except RuntimeError:
        insights, chains, foresight, audit = _call_and_build(
            _INSIGHT_RETRY_NUDGE, 0.2
        )
    return (
        insights,
        {"reasoning_chains": chains, "foresight": foresight},
        audit,
    )


# -- Method reference resolution ------------------------------


def _resolve_method_id(
    ref: str, executed_ids: set[str]
) -> str | None:
    """Map a model method reference to an executed method_id.

    The model is shown each artifact as ``<id> (<artifact>) on
    <hyp>`` and sometimes echoes that whole line instead of the bare
    id. An exact id passes straight through; otherwise, if exactly
    one executed method_id appears as a whitespace token in the ref,
    it resolves to that id. A ref that matches no executed method, or
    matches more than one, returns None so the caller fails loud on a
    genuine mismatch.
    """
    ref = ref.strip()
    if ref in executed_ids:
        return ref
    tokens = set(ref.replace("(", " ").replace(")", " ").split())
    matches = [m for m in executed_ids if m in tokens]
    return matches[0] if len(matches) == 1 else None


# -- Insight objects (D64 inference-permission gate) ----------


def _build_insights(
    raw: Any,
    executed_ids: set[str],
    evidence_ids: set[str],
    id_start: int,
) -> list[dict[str, Any]]:
    """Type, id, stage, and integrity-check each insight.

    Every insight must be a permitted inference: a known type, a
    method that actually executed, resolvable evidence, and the full
    attribution set (evidence, assumptions, uncertainty,
    falsification signal). Anything short of that fails loud.
    """
    out: list[dict[str, Any]] = []
    for i, item in enumerate(raw or []):
        item = item or {}
        itype = str(item.get("type", "")).strip()
        if itype not in _INSIGHT_TYPES:
            raise RuntimeError(
                f"Node 7 insights: unknown insight type {itype!r}"
            )
        raw_mid = str(item.get("method_id", "")).strip()
        method_id = _resolve_method_id(raw_mid, executed_ids)
        if method_id is None:
            raise RuntimeError(
                f"Node 7 insights: insight cites method "
                f"{raw_mid!r} that did not execute"
            )
        refs = [
            str(x).strip()
            for x in (item.get("evidence_refs") or [])
            if str(x).strip()
        ]
        _check_inference(item, refs)
        unknown = [r for r in refs if r not in evidence_ids]
        if unknown:
            raise RuntimeError(
                f"Node 7 insights: insight cites evidence that does "
                f"not resolve: {unknown}"
            )
        stage = "FORWARD" if itype == _FORWARD_TYPE else "ANALYTICAL"
        out.append(
            {
                "id": f"INS-{id_start + i + 1}",
                "title": str(item.get("title", "")).strip(),
                "stage": stage,
                "type": itype,
                "statement": str(item.get("statement", "")).strip(),
                "method_id": method_id,
                "evidence_refs": refs,
                "hypothesis_refs": [
                    str(x).strip()
                    for x in (item.get("hypothesis_refs") or [])
                    if str(x).strip()
                ],
                "assumptions": str(item.get("assumptions", "")).strip(),
                "uncertainty": str(item.get("uncertainty", "")).strip(),
                "strategic_relevance": str(
                    item.get("strategic_relevance", "")
                ).strip(),
                "strategic_implication": str(
                    item.get("strategic_implication", "")
                ).strip(),
                "falsification_signal": str(
                    item.get("falsification_signal", "")
                ).strip(),
            }
        )
    return out


def _check_inference(item: dict[str, Any], refs: list[str]) -> None:
    """Enforce the inference-permission gate on one insight.

    An inference is permitted only when fully attributed: it must
    cite evidence and carry a statement, assumptions, an uncertainty,
    and a falsification signal. A bare assertion is not an insight.
    """
    if not refs:
        raise RuntimeError(
            "Node 7 insights: an insight without evidence_refs is "
            "not a permitted inference"
        )
    required = (
        "statement",
        "assumptions",
        "uncertainty",
        "falsification_signal",
    )
    for name in required:
        if not str(item.get(name, "")).strip():
            raise RuntimeError(
                f"Node 7 insights: insight missing required field "
                f"{name!r}"
            )


# -- Inductive reasoning chains -------------------------------


def _build_chains(
    raw: Any,
    insights: list[dict[str, Any]],
    executed_ids: set[str],
    evidence_ids: set[str],
    hyp_ids: set[str],
) -> list[dict[str, Any]]:
    """Resolve and integrity-check each reasoning chain.

    The model names its insight by index into the insights it just
    produced; code converts that to the minted insight id and checks
    that the method result, hypothesis, and evidence all resolve.
    """
    out: list[dict[str, Any]] = []
    n = len(insights)
    for i, item in enumerate(raw or []):
        item = item or {}
        idx = item.get("insight_index")
        if not isinstance(idx, int) or idx < 0 or idx >= n:
            raise RuntimeError(
                f"Node 7 chains: invalid insight_index {idx!r}"
            )
        raw_mrr = str(item.get("method_result_ref", "")).strip()
        mrr = _resolve_method_id(raw_mrr, executed_ids)
        if mrr is None:
            raise RuntimeError(
                f"Node 7 chains: method_result_ref {raw_mrr!r} did "
                f"not execute"
            )
        hyp_ref = str(item.get("hypothesis_ref", "")).strip()
        if hyp_ref not in hyp_ids:
            raise RuntimeError(
                f"Node 7 chains: hypothesis_ref {hyp_ref!r} does not "
                f"resolve"
            )
        refs = [
            str(x).strip()
            for x in (item.get("evidence_refs") or [])
            if str(x).strip()
        ]
        unknown = [r for r in refs if r not in evidence_ids]
        if unknown:
            raise RuntimeError(
                f"Node 7 chains: chain cites evidence that does not "
                f"resolve: {unknown}"
            )
        out.append(
            {
                "reasoning_chain_id": f"RC-{i + 1}",
                "evidence_refs": refs,
                "method_result_ref": mrr,
                "insight_ref": insights[idx]["id"],
                "hypothesis_ref": hyp_ref,
                "hypothesis_effect": str(
                    item.get("hypothesis_effect", "")
                ).strip(),
                "thesis_consequence": str(
                    item.get("thesis_consequence", "")
                ).strip(),
            }
        )
    return out


# -- Foresight (strategic mode only this sprint) --------------


def _build_foresight(
    raw: Any, research_mode: str = "LIVE"
) -> dict[str, Any]:
    """Build the strategic foresight object; mode is code-fixed.

    Grounding is honest about the research behind it: a placeholder
    run yields structural foresight, not grounded foresight, so it
    is never read as an empirically supported forecast.
    """
    raw = raw or {}
    grounding = (
        "STRUCTURAL_DEMO"
        if research_mode == "PLACEHOLDER"
        else "GROUNDED"
    )
    return {
        "mode": "strategic",
        "grounding": grounding,
        "critical_uncertainties": _str_list(
            raw.get("critical_uncertainties")
        ),
        "base_case": str(raw.get("base_case", "")).strip(),
        "upside_case": str(raw.get("upside_case", "")).strip(),
        "downside_case": str(raw.get("downside_case", "")).strip(),
        "signposts": _str_list(raw.get("signposts")),
        "thesis_implications": _as_list(
            raw.get("thesis_implications")
        ),
        "strategy_robustness": str(
            raw.get("strategy_robustness", "")
        ).strip(),
        "observable_if_true": _as_list(
            raw.get("observable_if_true")
        ),
        "would_falsify": _as_list(raw.get("would_falsify")),
    }


def _empty_foresight() -> dict[str, Any]:
    """Foresight object for a run with no grounded analysis."""
    return {
        "mode": "strategic",
        "grounding": "NOT_ESTABLISHED",
        "critical_uncertainties": [],
        "base_case": "",
        "upside_case": "",
        "downside_case": "",
        "signposts": [],
        "thesis_implications": [],
        "strategy_robustness": "",
        "observable_if_true": [],
        "would_falsify": [],
    }


def _as_list(value: Any) -> list[str]:
    """Coerce a model field to a clean list whether string or list.

    Foresight fields such as observable_if_true come back as either a
    single sentence or a list of them; both normalise to a list so
    the report renders bullets, never a stringified list.
    """
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    text = str(value or "").strip()
    return [text] if text else []


def _str_list(value: Any) -> list[str]:
    """Coerce a model list field into a clean list of strings."""
    if not isinstance(value, list):
        return []
    return [str(x).strip() for x in value if str(x).strip()]


# -- Model prompt and parsing (7B + 7C) -----------------------

_INSIGHT_SYS = (
    "You reason over the analytical artifacts of a strategy engine. "
    "From the executed method artifacts and the evidence they cite, "
    "produce three things and return JSON only, no prose, no code "
    "fences.\n"
    "1) insights: business inferences. Each has title (a two- to "
    "four-word concept name), type (one of "
    "STRUCTURAL, TREND, CAUSAL_CANDIDATE, WEAK_SIGNAL, RISK, "
    "OPPORTUNITY, CONSTRAINT, FORWARD_IMPLICATION), statement, "
    "method_id (the exact snake_case id of a method that executed, "
    "e.g. pestle -- the id token only, not the full artifact line), "
    "evidence_refs (evidence "
    "ids you were given), hypothesis_refs, assumptions, uncertainty, "
    "strategic_relevance, strategic_implication (the concrete "
    "business move it points to), falsification_signal. Every "
    "insight MUST "
    "carry evidence_refs, assumptions, uncertainty, and "
    "falsification_signal -- an inference with no attribution is not "
    "allowed. Do not invent evidence ids, facts, or numbers.\n"
    "2) reasoning_chains: for each material conclusion, link one "
    "insight (by insight_index into your insights array) through "
    "method_result_ref (the exact snake_case method_id that "
    "executed, e.g. pestle -- the id token only), hypothesis_ref, "
    "and "
    "evidence_refs to a hypothesis_effect and a thesis_consequence.\n"
    "3) foresight: forward-looking and hypothetical, never stated as "
    "fact. Give critical_uncertainties, base_case, upside_case, "
    "downside_case, signposts, thesis_implications, "
    "strategy_robustness, observable_if_true, would_falsify.\n"
    'Shape: {"insights": [{"title": "...", ...}], '
    '"reasoning_chains": [...], "foresight": {...}}\n'
    + prompt_rules.NO_IDS_RULE
    + "\n"
    + prompt_rules.REGION_RULE
    + "\n"
    + prompt_rules.TENTATIVENESS_RULE
    + "\n"
    + numeric_guard.PROMPT_RULE
)

# Appended only on the one corrective retry (D109-style): the first
# response was rejected by the integrity gate, so restate the hard
# requirement plainly before trying once more.
_INSIGHT_RETRY_NUDGE = (
    "\nYour previous response was rejected. EVERY insight object MUST "
    "include non-empty statement, assumptions, uncertainty, and "
    "falsification_signal fields, and MUST list evidence_refs drawn "
    "only from the evidence ids you were given. Every method_id and "
    "method_result_ref MUST be the bare snake_case id of a method that "
    "executed. Return one valid JSON object only."
)


def _insight_user_msg(
    executed: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    hypotheses: list[dict[str, Any]],
) -> str:
    """Build the insight prompt from artifacts, evidence, hypotheses."""
    lines: list[str] = ["Executed method artifacts:"]
    for r in executed:
        lines.append(
            f"  method_id={r['method_id']} "
            f"(artifact {r.get('artifact_type', '')}, "
            f"target {r.get('target_hypothesis_id', '')})"
        )
        lines.append(f"    structure: {json.dumps(r.get('structure', {}))}")
        findings = r.get("key_findings") or []
        if findings:
            lines.append(f"    findings: {'; '.join(findings)}")
        lines.append(
            f"    evidence_refs: {', '.join(r.get('evidence_refs', []))}"
        )
    lines.append("Evidence:")
    for e in evidence:
        lines.append(
            f"  {e['id']} [{e['evidence_class']}] "
            f"(H={e['hypothesis_ref']}) {e['claim']}"
        )
    lines.append("Hypotheses:")
    for h in hypotheses:
        lines.append(
            f"  {h['id']} [{h.get('origin', '')}] {h.get('text', '')}"
        )
    return "\n".join(lines)


def _parse_obj(text: str) -> dict[str, Any]:
    """Parse a JSON object reply or fail loud."""
    cleaned = _strip_fences(text)
    try:
        data = json.loads(cleaned)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(
            f"Node 7 insights could not parse LLM JSON: {exc}. "
            f"Raw text: {text!r}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError(
            "Node 7 insights: expected a JSON object, got "
            f"{type(data).__name__}"
        )
    return data


# =============================================================
# 7D claim adjudication + 7E thesis transformation
# =============================================================
#
# The founder thesis is judged claim by claim, never collapsed to a
# single verdict before showing which claim survived. Each founder
# claim gets a status and the insights that support and contradict
# it (both sides always considered); code then maps the primary
# claim to an overall thesis status and records THESIS BEFORE -> the
# claim dispositions -> THESIS AFTER. With no insights there is
# nothing to adjudicate on, so every claim is honestly
# NOT_ESTABLISHED and no model call is made.

# Claim-level status vocabulary (D67, lean set).
CLAIM_STATUS = frozenset(
    {
        "SUPPORTED",
        "PARTIALLY_SUPPORTED",
        "INCONCLUSIVE",
        "NOT_ESTABLISHED",
        "REFUTED",
    }
)

# Per-claim disposition in the before -> after story, code-derived
# from the claim status.
_DISPOSITION = {
    "SUPPORTED": "SURVIVED",
    "PARTIALLY_SUPPORTED": "CHANGED",
    "REFUTED": "FAILED",
    "INCONCLUSIVE": "UNRESOLVED",
    "NOT_ESTABLISHED": "UNRESOLVED",
}

_NOT_ESTABLISHED_AFTER = (
    "The thesis could not be established from the available "
    "evidence; no claim cleared its grounding threshold."
)


def adjudicate_thesis(
    state: dict[str, Any],
    insights: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Adjudicate the founder thesis and transform it (7D + 7E).

    Returns a ``thesis_candidate`` fragment holding the before
    thesis, the per-claim adjudication, the after thesis, and the
    code-mapped overall thesis status, plus the gateway audit entry.
    With no insights the adjudication is built as NOT_ESTABLISHED for
    every founder claim and no model call is made.
    """
    hyps = state.get("hypotheses") or []
    founder = [h for h in hyps if h.get("origin") == "FOUNDER"]
    dc = state.get("decision_context") or {}
    thesis_before = str(dc.get("assumption", "")).strip() or (
        str(founder[0].get("text", "")).strip() if founder else ""
    )
    primary = next(
        (h for h in founder if h.get("is_primary")),
        founder[0] if founder else None,
    )

    if not insights:
        adjudication = _empty_adjudication(founder)
        return (
            {
                "thesis_before": thesis_before,
                "claim_adjudication": adjudication,
                "thesis_after": _NOT_ESTABLISHED_AFTER,
                "thesis_status": "INCONCLUSIVE",
            },
            None,
        )

    insight_ids = {i["id"] for i in insights}
    result = llm.call_llm(
        [
            {"role": "system", "content": _ADJ_SYS},
            {
                "role": "user",
                "content": _adj_user_msg(
                    founder, insights, thesis_before,
                    state.get("validation") or {},
                ),
            },
        ],
        purpose="node7_adjudication",
        node="thesis_synthesis",
        temperature=0,
    )
    payload = _parse_obj(result.text)
    adjudication = _build_adjudication(
        payload.get("claims"), founder, insight_ids
    )
    thesis_after = str(payload.get("thesis_after", "")).strip()
    if not thesis_after:
        raise RuntimeError(
            "Node 7 adjudication: model returned no thesis_after"
        )
    status = _thesis_status_from_primary(
        primary, adjudication, state.get("validation") or {}
    )
    return (
        {
            "thesis_before": thesis_before,
            "claim_adjudication": adjudication,
            "thesis_after": thesis_after,
            "thesis_status": status,
        },
        result.audit_entry,
    )


def _build_adjudication(
    raw_claims: Any,
    founder: list[dict[str, Any]],
    insight_ids: set[str],
) -> list[dict[str, Any]]:
    """Build one adjudication entry per founder claim, integrity-checked.

    Every founder claim must be adjudicated (a dropped claim fails
    loud), the status must be known, and every cited insight must
    resolve. Code attaches the claim text and the code-derived
    disposition; the model owns the verdict and its grounding.
    """
    by_id = {
        str(c.get("hypothesis_id", "")).strip(): c
        for c in (raw_claims or [])
    }
    out: list[dict[str, Any]] = []
    for h in founder:
        hid = h["id"]
        c = by_id.get(hid)
        if c is None:
            raise RuntimeError(
                "Node 7 adjudication: no verdict for founder claim "
                f"{hid!r}; the run is incomplete"
            )
        status = str(c.get("status", "")).strip()
        if status not in CLAIM_STATUS:
            raise RuntimeError(
                f"Node 7 adjudication: unknown claim status "
                f"{status!r} for {hid!r}"
            )
        out.append(
            {
                "hypothesis_id": hid,
                "claim": str(h.get("text", "")).strip(),
                "status": status,
                "disposition": _DISPOSITION[status],
                "supporting_insights": _resolve_refs(
                    c.get("supporting_insights"),
                    insight_ids,
                    hid,
                    "supporting",
                ),
                "contradicting_insights": _resolve_refs(
                    c.get("contradicting_insights"),
                    insight_ids,
                    hid,
                    "contradicting",
                ),
                "remaining_uncertainty": str(
                    c.get("remaining_uncertainty", "")
                ).strip(),
                "thesis_effect": str(
                    c.get("thesis_effect", "")
                ).strip(),
            }
        )
    return out


def _resolve_refs(
    raw: Any, insight_ids: set[str], hid: str, side: str
) -> list[str]:
    """Return cited insight refs, failing loud on any that miss."""
    refs = [str(x).strip() for x in (raw or []) if str(x).strip()]
    unknown = [r for r in refs if r not in insight_ids]
    if unknown:
        raise RuntimeError(
            f"Node 7 adjudication: claim {hid!r} cites {side} "
            f"insights that do not resolve: {unknown}"
        )
    return refs


def _empty_adjudication(
    founder: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """NOT_ESTABLISHED entry for each founder claim (no evidence)."""
    return [
        {
            "hypothesis_id": h["id"],
            "claim": str(h.get("text", "")).strip(),
            "status": "NOT_ESTABLISHED",
            "disposition": _DISPOSITION["NOT_ESTABLISHED"],
            "supporting_insights": [],
            "contradicting_insights": [],
            "remaining_uncertainty": (
                "No evidence was gathered for this claim."
            ),
            "thesis_effect": "Could not be established.",
        }
        for h in founder
    ]


def _thesis_status_from_primary(
    primary: dict[str, Any] | None,
    adjudication: list[dict[str, Any]],
    validation: dict[str, Any],
) -> str:
    """Map the primary claim to the overall thesis status (code).

    The overall status summarises the primary claim's verdict and its
    validation confidence; it never substitutes for the claim-by-
    claim adjudication, only summarises it.
    """
    if primary is None:
        return "INCONCLUSIVE"
    pid = primary["id"]
    pstatus = next(
        (a["status"] for a in adjudication if a["hypothesis_id"] == pid),
        "NOT_ESTABLISHED",
    )
    per = (validation.get("per_hypothesis") or {}).get(pid) or {}
    conf = per.get("hypothesis_confidence")
    true_contra = int(per.get("true_contradictions", 0) or 0)
    supports = int(per.get("independent_supports", 0) or 0)

    if pstatus == "REFUTED":
        return "REJECTED"
    if pstatus in ("INCONCLUSIVE", "NOT_ESTABLISHED"):
        return "INCONCLUSIVE"
    if pstatus == "PARTIALLY_SUPPORTED":
        # Clamp to the evidence: a claim the model calls partially
        # supported cannot outrank the ledger. With no independent
        # support behind it, or only LOW confidence, the honest
        # overall status is inconclusive, not partial support.
        if supports == 0 or conf == "LOW":
            return "INCONCLUSIVE"
        return "PARTIALLY_SUPPORTED"
    # SUPPORTED
    if conf == "LOW":
        return "WEAK"
    if true_contra > 0:
        return "PARTIALLY_SUPPORTED"
    return "SUPPORTED"


# -- Model prompt and parsing (7D + 7E) -----------------------

_ADJ_SYS = (
    "You adjudicate a founder's thesis claim by claim for a "
    "strategy engine. Judge each claim only from the insights "
    "given, citing them by insight id (INS-...). Return JSON only, "
    "no prose, no code fences.\n"
    "For each claim give: hypothesis_id, status (one of SUPPORTED, "
    "PARTIALLY_SUPPORTED, INCONCLUSIVE, NOT_ESTABLISHED, REFUTED), "
    "supporting_insights (insight ids), contradicting_insights "
    "(insight ids), remaining_uncertainty, thesis_effect. Always "
    "consider both sides; if grounding is thin, use NOT_ESTABLISHED "
    "rather than a confident verdict. Do not invent insight ids.\n"
    "Then write thesis_after: the transformed thesis reflecting "
    "which claims survived, changed, or failed -- the primary "
    "learning artifact of the run.\n"
    'Shape: {"claims": [{"hypothesis_id": "H1", "status": "...", '
    '"supporting_insights": ["INS-1"], "contradicting_insights": '
    '[], "remaining_uncertainty": "...", "thesis_effect": "..."}], '
    '"thesis_after": "..."}\n'
    "Keep thesis_after to at most three sentences: one coherent "
    "revised strategic statement. Do not list which claims "
    "survived, changed, or failed in it -- the claim table already "
    "carries that.\n"
    + prompt_rules.NO_IDS_RULE
    + "\n"
    + prompt_rules.TENTATIVENESS_RULE
    + "\n"
    + numeric_guard.PROMPT_RULE
)


def _adj_user_msg(
    founder: list[dict[str, Any]],
    insights: list[dict[str, Any]],
    thesis_before: str,
    validation: dict[str, Any],
) -> str:
    """Build the adjudication prompt from claims, insights, status."""
    per = validation.get("per_hypothesis") or {}
    lines: list[str] = [f"Thesis before: {thesis_before}", "Claims:"]
    for h in founder:
        v = per.get(h["id"]) or {}
        lines.append(
            f"  {h['id']} {h.get('text', '')} "
            f"(validation: {v.get('status', 'UNTESTED')}, "
            f"conf {v.get('hypothesis_confidence')})"
        )
    lines.append("Insights:")
    for i in insights:
        h_refs = ",".join(i.get("hypothesis_refs", []))
        lines.append(
            f"  {i['id']} [{i['type']}] (H={h_refs}) "
            f"{i['statement']}"
        )
    return "\n".join(lines)


# =============================================================
# 7F strategic direction + 7G next action
# =============================================================
#
# The direction (CONTINUE / NARROW / MODIFY / PIVOT / STOP) is the
# report's structural recommendation and the next action is its
# actionable payload. The model proposes; code enforces. Code owns
# the allowed set (from the primary claim's verdict and the
# evidence sufficiency) and two safety vetoes; the model owns the
# rationale prose and picks within the allowed set. With no insights
# the only honest direction is CONTINUE -- keep validating a thesis
# that has no grounding yet -- so the stage emits that in code with
# no model call.

_DIRECTIONS = frozenset(
    {"CONTINUE", "NARROW", "MODIFY", "PIVOT", "STOP"}
)

# Generic non-actions the next action may never be (D70): naming no
# specific uncertainty is a summary, not a decision step.
_GENERIC_ACTIONS = (
    "do more research",
    "conduct more research",
    "interview customers",
    "gather more data",
    "talk to customers",
)


def decide_direction(
    state: dict[str, Any],
    insights: list[dict[str, Any]],
    adjudication: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    """Choose the strategic direction and next action (7F + 7G).

    Returns the strategic options (up to two, for the overwrite
    ``strategic_options`` field), the next-action object (for
    ``thesis_candidate``), and the gateway audit entry. With no
    insights it emits a code-authored CONTINUE and a grounding-first
    next action, making no model call.
    """
    hyps = state.get("hypotheses") or []
    primary = next(
        (
            h
            for h in hyps
            if h.get("origin") == "FOUNDER" and h.get("is_primary")
        ),
        None,
    )
    primary_text = str(primary.get("text", "")).strip() if primary else ""

    if not insights:
        options = [_continue_fallback(reason="no evidence gathered yet")]
        return options, _empty_next_action(primary_text), None

    validation = state.get("validation") or {}
    sufficient = bool(validation.get("enough_hint"))
    has_bs = _has_validated_blind_spot(hyps, validation)
    primary_status = _primary_claim_status(primary, adjudication)
    allowed = _allowed_directions(primary_status, sufficient, has_bs)
    insight_ids = {i["id"] for i in insights}

    result = llm.call_llm(
        [
            {"role": "system", "content": _DIR_SYS},
            {
                "role": "user",
                "content": _dir_user_msg(
                    adjudication, insights, allowed, has_bs
                ),
            },
        ],
        purpose="node7_direction",
        node="thesis_synthesis",
        temperature=0,
    )
    payload = _parse_obj(result.text)
    options = _build_directions(
        payload.get("directions"), allowed, insight_ids, has_bs
    )
    if not options:
        options = [_continue_fallback(reason="no grounded direction")]
        _pick_fallback(options, allowed)
    next_action = _build_next_action(payload.get("next_action"))
    return options, next_action, result.audit_entry


# -- Allowed set (D55 table) + safety vetoes (D69) ------------


def _allowed_directions(
    primary_status: str, sufficient: bool, has_bs: bool
) -> set[str]:
    """The D55 allowed direction set for this run's state.

    Insufficient evidence forces CONTINUE (thesis kept alive, not
    committed). Otherwise the primary claim's verdict sets the set,
    and a refuted primary may PIVOT only when a validated blind-spot
    gives it an evidence-backed target, else it STOPs.
    """
    if not sufficient:
        return {"CONTINUE"}
    if primary_status == "SUPPORTED":
        return {"CONTINUE", "NARROW"}
    if primary_status in ("PARTIALLY_SUPPORTED", "INCONCLUSIVE"):
        return {"NARROW", "MODIFY"}
    if primary_status == "REFUTED":
        return {"PIVOT"} if has_bs else {"STOP"}
    return {"CONTINUE"}  # NOT_ESTABLISHED


def _has_validated_blind_spot(
    hyps: list[dict[str, Any]], validation: dict[str, Any]
) -> bool:
    """True when an investigated blind-spot survived as SUPPORTED.

    Only such a blind-spot is an evidence-backed pivot target; a
    reported-only or un-investigated one is never auto-selected.
    """
    per = validation.get("per_hypothesis") or {}
    for h in hyps:
        if (
            h.get("origin") == "AGENT"
            and h.get("is_investigate_selected")
            and (per.get(h["id"]) or {}).get("status") == "SUPPORTED"
        ):
            return True
    return False


def _primary_claim_status(
    primary: dict[str, Any] | None, adjudication: dict[str, Any]
) -> str:
    """The adjudicated status of the primary claim (or NOT_ESTABLISHED)."""
    if primary is None:
        return "NOT_ESTABLISHED"
    pid = primary["id"]
    for a in adjudication.get("claim_adjudication") or []:
        if a.get("hypothesis_id") == pid:
            return a.get("status", "NOT_ESTABLISHED")
    return "NOT_ESTABLISHED"


def _build_directions(
    raw: Any,
    allowed: set[str],
    insight_ids: set[str],
    has_bs: bool,
) -> list[dict[str, Any]]:
    """Keep proposed directions that pass the allowed set and vetoes.

    A direction outside the allowed set, a PIVOT with no validated
    blind-spot, or one missing its grounding or rationale is dropped;
    a cited insight that does not resolve is a hard integrity failure.
    At most two survive.
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for d in raw or []:
        d = d or {}
        direction = str(d.get("direction", "")).strip().upper()
        if direction not in _DIRECTIONS or direction in seen:
            continue
        if direction not in allowed:
            continue
        if direction == "PIVOT" and not has_bs:
            continue
        refs = [
            str(x).strip()
            for x in (d.get("insight_refs") or [])
            if str(x).strip()
        ]
        if not refs:
            continue
        unknown = [r for r in refs if r not in insight_ids]
        if unknown:
            raise RuntimeError(
                f"Node 7 direction: {direction} cites insights that "
                f"do not resolve: {unknown}"
            )
        why = str(d.get("why_this_direction", "")).strip()
        when = str(d.get("when_to_take_this", "")).strip()
        if not why or not when:
            continue
        out.append(
            {
                "direction": direction,
                "insight_refs": refs,
                "why_this_direction": why,
                "when_to_take_this": when,
            }
        )
        seen.add(direction)
        if len(out) == 2:
            break
    return out


def _continue_fallback(*, reason: str) -> dict[str, Any]:
    """A code-authored safe CONTINUE for the forced-HITL case."""
    return {
        "direction": "CONTINUE",
        "insight_refs": [],
        "why_this_direction": (
            f"Kept validating the current thesis ({reason}); no "
            "grounded alternative direction is warranted."
        ),
        "when_to_take_this": (
            "Now -- the thesis is not yet committed and goes to human "
            "review."
        ),
    }


def _pick_fallback(
    options: list[dict[str, Any]], allowed: set[str]
) -> None:
    """Set the fallback's direction to the allowed one when forced.

    When the allowed set is a single non-CONTINUE direction (a
    sufficient + refuted STOP, say), the safe fallback takes that
    direction rather than an out-of-set CONTINUE.
    """
    if "CONTINUE" in allowed:
        return
    only = sorted(allowed)[0]
    options[0]["direction"] = only


# -- Next action (D70) ----------------------------------------


def _build_next_action(raw: Any) -> dict[str, Any]:
    """Build and integrity-check the next action.

    It must name a specific target uncertainty and a concrete step;
    a generic 'do more research' with no target is not a decision
    step and fails loud.
    """
    na = raw or {}
    action = str(na.get("next_action", "")).strip()
    target = str(na.get("target_uncertainty", "")).strip()
    if not action:
        raise RuntimeError("Node 7 next_action: no action given")
    if not target:
        raise RuntimeError(
            "Node 7 next_action: no target_uncertainty given"
        )
    low = action.lower()
    if any(low == g or low.startswith(g) for g in _GENERIC_ACTIONS):
        raise RuntimeError(
            "Node 7 next_action: action is generic and names no "
            f"specific uncertainty: {action!r}"
        )
    return {
        "next_action": action,
        "target_uncertainty": target,
        "why_this_action": str(na.get("why_this_action", "")).strip(),
        "expected_information_gain": str(
            na.get("expected_information_gain", "")
        ).strip(),
        "cost_or_effort": str(na.get("cost_or_effort", "")).strip(),
        "possible_outcomes": _str_list(na.get("possible_outcomes")),
        "effect_on_thesis": str(
            na.get("effect_on_thesis", "")
        ).strip(),
        "do_not_do_yet": _str_list(na.get("do_not_do_yet")),
        "parallel_check": _str_list(na.get("parallel_check")),
    }


def _empty_next_action(primary_text: str) -> dict[str, Any]:
    """Grounding-first next action for a run with no evidence."""
    target = (
        "The primary claim is entirely unvalidated; no evidence "
        "exists yet."
    )
    action = (
        "Gather first-hand evidence testing the primary claim"
        + (f": {primary_text}" if primary_text else "")
    )
    return {
        "next_action": action,
        "target_uncertainty": target,
        "why_this_action": (
            "Nothing has been established; the thesis needs grounding "
            "before any direction can be committed."
        ),
        "expected_information_gain": (
            "Moves the primary claim from NOT_ESTABLISHED toward a "
            "verdict."
        ),
        "cost_or_effort": (
            "Low to moderate: initial desk research and source "
            "acquisition."
        ),
        "possible_outcomes": [
            "evidence supports the claim",
            "evidence contradicts the claim",
            "evidence remains thin",
        ],
        "effect_on_thesis": (
            "Determines whether the thesis can be established at all."
        ),
        "do_not_do_yet": [
            "commit capital or inventory",
            "select a permanent entry market",
            "scale acquisition before the claim is grounded",
        ],
        "parallel_check": [
            "a light-touch scan of any overlooked intermediary or "
            "gatekeeper, to size the channel before committing"
        ],
    }


# -- Model prompt and parsing (7F + 7G) -----------------------

_DIR_SYS = (
    "You recommend a strategic direction and the single best next "
    "action for a strategy engine, from the adjudicated thesis and "
    "its insights. Return JSON only, no prose, no code fences.\n"
    "directions: propose one or two, each chosen only from the "
    "allowed set you are given. Each has direction, insight_refs "
    "(insight ids grounding it), why_this_direction, "
    "when_to_take_this. Offer a second only when the evidence "
    "supports a genuinely divergent path; never filler. Do not "
    "invent insight ids.\n"
    "next_action: the one action that attacks the largest decision-"
    "relevant uncertainty the adjudication surfaced. Give "
    "next_action, target_uncertainty, why_this_action, "
    "expected_information_gain, cost_or_effort, possible_outcomes, "
    "effect_on_thesis, do_not_do_yet (commitments that are "
    "premature until this action resolves), and parallel_check (a "
    "short list of low-cost, light-touch checks worth running "
    "alongside -- for example a brief scan of an overlooked "
    "gatekeeper to size a channel -- which are not full "
    "commitments). A generic 'do more "
    "research' or 'interview "
    "customers' that names no specific uncertainty is not "
    "acceptable.\n"
    'Shape: {"directions": [{"direction": "...", "insight_refs": '
    '["INS-1"], "why_this_direction": "...", "when_to_take_this": '
    '"..."}], "next_action": {"next_action": "...", '
    '"target_uncertainty": "...", "why_this_action": "...", '
    '"expected_information_gain": "...", "cost_or_effort": "...", '
    '"possible_outcomes": ["..."], "effect_on_thesis": "...", '
    '"do_not_do_yet": ["..."], "parallel_check": ["..."]}}\n'
    + prompt_rules.NO_IDS_RULE
    + "\n"
    + prompt_rules.TENTATIVENESS_RULE
    + "\n"
    + numeric_guard.PROMPT_RULE
)


def _dir_user_msg(
    adjudication: dict[str, Any],
    insights: list[dict[str, Any]],
    allowed: set[str],
    has_bs: bool,
) -> str:
    """Build the direction prompt from the adjudication and insights."""
    lines: list[str] = [
        f"Thesis status: {adjudication.get('thesis_status', '')}",
        f"Thesis after: {adjudication.get('thesis_after', '')}",
        f"Allowed directions: {', '.join(sorted(allowed))}",
        f"Validated blind-spot available for PIVOT: {has_bs}",
        "Adjudicated claims:",
    ]
    for a in adjudication.get("claim_adjudication") or []:
        lines.append(
            f"  {a.get('hypothesis_id')} [{a.get('status')}] "
            f"{a.get('claim', '')} -- uncertainty: "
            f"{a.get('remaining_uncertainty', '')}"
        )
    lines.append("Insights:")
    for i in insights:
        lines.append(f"  {i['id']} [{i['type']}] {i['statement']}")
    return "\n".join(lines)


# =============================================================
# 7H decision foundation + node orchestrator
# =============================================================
#
# 7H assembles the machine-readable decision foundation from the
# pieces the earlier stages already produced -- no new model call,
# since the prose was composed in 7B-7G. Code computes the third
# confidence (Decision Confidence), passes the other two through
# from validation, and runs a final cite-integrity sweep so nothing
# in the foundation references a fact the ledger does not hold. The
# human-readable HTML report renders from this foundation in a later
# step; this stage produces the data it renders from.

_CONF_ORDER = ["LOW", "MEDIUM", "HIGH"]


def assemble_decision_foundation(
    state: dict[str, Any],
    thesis_candidate: dict[str, Any],
    insights: list[dict[str, Any]],
    strategic_options: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the decision foundation (7H); no model call.

    Gathers the transformed thesis, the claim summary, the three
    confidences (Decision computed in code, the other two passed
    through from validation), the direction, the next action, and
    the honest gap blocks. Runs a final cite-integrity sweep before
    returning, so every reference in the foundation resolves.
    """
    _cite_integrity_sweep(
        state, thesis_candidate, insights, strategic_options
    )

    validation = state.get("validation") or {}
    dc = state.get("decision_context") or {}
    hyps = state.get("hypotheses") or []
    primary = next(
        (
            h
            for h in hyps
            if h.get("origin") == "FOUNDER" and h.get("is_primary")
        ),
        None,
    )
    per = validation.get("per_hypothesis") or {}
    p_per = (per.get(primary["id"]) if primary else {}) or {}

    hyp_conf = p_per.get("hypothesis_confidence")
    sufficient = bool(validation.get("enough_hint"))
    high_stakes = (
        str(dc.get("impact", "")).upper() == "HIGH"
        and str(dc.get("reversibility", "")).upper() == "C"
    )
    decision_conf = _decision_confidence(
        hyp_conf, sufficient, high_stakes
    )

    adjud = thesis_candidate.get("claim_adjudication") or []
    claim_summary = [
        {
            "hypothesis_id": a["hypothesis_id"],
            "claim": a["claim"],
            "status": a["status"],
            "disposition": a["disposition"],
            "evidence_status": _evidence_verdict(
                (per.get(a["hypothesis_id"]) or {})
            ),
        }
        for a in adjud
    ]
    whats_missing = [
        a["remaining_uncertainty"]
        for a in adjud
        if a.get("remaining_uncertainty")
    ]
    for r in thesis_candidate.get("method_execution_results") or []:
        if r.get("status") == STATUS_INSUFFICIENT:
            whats_missing.append(
                f"{r['method_id']} could not be executed on the "
                "evidence available"
            )
    na = thesis_candidate.get("next_action") or {}
    raise_conf = [na["next_action"]] if na.get("next_action") else []

    # Consolidated numeric grounding sweep. By this stage evidence
    # exists, so the grounded set is the founder input plus every
    # evidence claim and source excerpt. Scan the founder-facing
    # text (transformed thesis, next action, each claim, each
    # insight) and record -- never block -- any ungrounded figure so
    # the report can flag it honestly.
    grounded = numeric_guard.grounded_numbers(
        dc.get("assumption", ""),
        dc.get("problem", ""),
        dc.get("question", ""),
        dc.get("context", ""),
        dc.get("affected_party", ""),
        *[e.get("claim", "") for e in (state.get("evidence") or [])],
        *[s.get("excerpt", "") for s in (state.get("sources") or [])],
    )
    scan_targets = {
        "thesis_after": thesis_candidate.get("thesis_after", ""),
        "next_action": na.get("next_action", ""),
        "target_uncertainty": na.get("target_uncertainty", ""),
    }
    for a in adjud:
        scan_targets[f"claim:{a['hypothesis_id']}"] = a.get("claim", "")
    for ins in insights:
        scan_targets[f"insight:{ins.get('id', '?')}"] = ins.get(
            "statement", ""
        )
    fs = thesis_candidate.get("foresight") or {}
    for fkey in (
        "base_case",
        "upside_case",
        "downside_case",
        "thesis_implications",
        "strategy_robustness",
        "observable_if_true",
        "would_falsify",
    ):
        scan_targets[f"foresight:{fkey}"] = str(fs.get(fkey, ""))
    ungrounded_numbers = numeric_guard.scan_fields(
        scan_targets, grounded
    )

    # Four separated judgment lenses (code-owned, evidence-clamped).
    primary_claim_status = next(
        (
            a["status"]
            for a in adjud
            if a.get("hypothesis_id") == (primary or {}).get("id")
        ),
        "NOT_ESTABLISHED",
    )
    judgment = _four_lens_judgment(
        p_per,
        primary_claim_status,
        thesis_candidate.get("method_execution_results") or [],
        insights,
        decision_conf,
    )

    return {
        "thesis_before": thesis_candidate.get("thesis_before", ""),
        "thesis_after": thesis_candidate.get("thesis_after", ""),
        "thesis_status": thesis_candidate.get("thesis_status", ""),
        "research_mode": state.get("research_mode", "LIVE"),
        "judgment": judgment,
        "claim_summary": claim_summary,
        "ungrounded_numbers": ungrounded_numbers,
        "confidences": {
            "evidence": validation.get("overall_verdict"),
            "hypothesis": hyp_conf,
            "decision": decision_conf,
            "primary_independent_supports": p_per.get(
                "independent_supports"
            ),
            "sufficient": sufficient,
        },
        "direction": strategic_options,
        "next_action": na,
        "foresight": thesis_candidate.get("foresight", {}),
        "whats_missing": whats_missing,
        "what_would_raise_confidence": raise_conf,
    }


def _decision_confidence(
    base: Any, sufficient: bool, high_stakes: bool
) -> str:
    """Decision Confidence by downgrade-from-ceiling (D58, code).

    Base is the primary's Hypothesis Confidence; drop a level when
    the primary is not sufficient and again when stakes are high and
    irreversible; floor at LOW. No number is ever emitted.
    """
    if base not in _CONF_ORDER:
        return "LOW"
    idx = _CONF_ORDER.index(base)
    if not sufficient:
        idx -= 1
    if high_stakes:
        idx -= 1
    return _CONF_ORDER[max(0, idx)]


# -- Four-lens judgment (code-owned, no model call) -----------
#
# The report separates four questions the single old status
# collapsed together. Evidence Verdict reads only the ledger;
# Analytical Plausibility reads only method execution; Thesis State
# is the institutional read, hard-clamped so it never outruns the
# evidence; Decision Readiness is the downgrade-from-ceiling
# confidence. Each lens draws from a fixed vocabulary, so the report
# never invents a label.


def _uncertainty_level(text: Any) -> str:
    """Read an insight's leading uncertainty word.

    Insights record uncertainty as a level word followed by prose,
    e.g. "HIGH -- no empirical data". Returns HIGH, LOW, or MEDIUM
    (the default when the leading word is neither).
    """
    token = ""
    for ch in str(text).strip():
        if ch.isalpha():
            token += ch
        else:
            break
    token = token.upper()
    if token.startswith("HIGH"):
        return "HIGH"
    if token.startswith("LOW"):
        return "LOW"
    return "MEDIUM"


def _evidence_verdict(p_per: dict[str, Any]) -> str:
    """Evidence Verdict from the primary's ledger counts only.

    When independent supports were recorded, the verdict follows the
    counts: real contradictions with no support refute; two or more
    uncontradicted independent supports support; one supports in
    part; none is inconclusive. When the count was not recorded (a
    thin caller), fall back to the recorded hypothesis confidence.
    """
    contra = int(p_per.get("true_contradictions", 0) or 0)
    supports_raw = p_per.get("independent_supports")
    conf = p_per.get("hypothesis_confidence")
    if supports_raw is None:
        if contra > 0:
            return "REFUTED"
        if conf == "HIGH":
            return "SUPPORTED"
        if conf == "MEDIUM":
            return "PARTIALLY_SUPPORTED"
        return "INCONCLUSIVE"
    supports = int(supports_raw or 0)
    if contra > 0 and supports == 0:
        return "REFUTED"
    if supports >= 2 and contra == 0:
        return "SUPPORTED"
    if supports >= 1:
        return "PARTIALLY_SUPPORTED"
    return "INCONCLUSIVE"


def _analytical_plausibility(
    results: list[dict[str, Any]],
    insights: list[dict[str, Any]],
) -> str:
    """Analytical Plausibility from method execution and insights.

    Reflects how far the analysis got, independent of evidence
    support. No executed method or no insight is weak. A method that
    could not run, or a majority of high-uncertainty insights, means
    the analysis holds only with conditions; insights that are
    mostly low-uncertainty with none high are strong; the rest are
    plausible.
    """
    executed = [
        r for r in results if r.get("status") == STATUS_EXECUTED
    ]
    if not executed or not insights:
        return "WEAK"
    has_insufficient = any(
        r.get("status") == STATUS_INSUFFICIENT for r in results
    )
    n = len(insights)
    n_high = sum(
        _uncertainty_level(i.get("uncertainty")) == "HIGH"
        for i in insights
    )
    n_low = sum(
        _uncertainty_level(i.get("uncertainty")) == "LOW"
        for i in insights
    )
    high_frac = n_high / n
    low_frac = n_low / n
    if has_insufficient or high_frac > 0.5:
        return "PLAUSIBLE_WITH_CONDITIONS"
    if high_frac == 0 and low_frac >= 0.6:
        return "STRONG"
    return "PLAUSIBLE"


def _thesis_state(evidence_verdict: str, claim_status: str) -> str:
    """Institutional Thesis State, hard-clamped to the evidence.

    The state never outruns what the ledger supports: inconclusive
    evidence leaves the thesis unvalidated however the model
    adjudicated the claim, and partial evidence caps it at partially
    validated. Only genuine supporting evidence lets the claim's own
    verdict raise it to validated.
    """
    if evidence_verdict == "REFUTED":
        return "REFUTED"
    if evidence_verdict == "INCONCLUSIVE":
        return "UNVALIDATED"
    if evidence_verdict == "PARTIALLY_SUPPORTED":
        return "PARTIALLY_VALIDATED"
    # evidence SUPPORTED -- let the claim's own status refine it
    if claim_status == "SUPPORTED":
        return "VALIDATED"
    if claim_status == "PARTIALLY_SUPPORTED":
        return "PARTIALLY_VALIDATED"
    return "UNVALIDATED"


def _four_lens_judgment(
    p_per: dict[str, Any],
    claim_status: str,
    results: list[dict[str, Any]],
    insights: list[dict[str, Any]],
    decision_readiness: str,
) -> dict[str, str]:
    """Assemble the four separated judgment lenses (code-owned).

    Evidence Verdict and Thesis State come from the ledger (the
    latter clamped to the former); Analytical Plausibility from
    method execution; Decision Readiness is passed through from the
    downgrade-from-ceiling confidence already computed.
    """
    verdict = _evidence_verdict(p_per)
    return {
        "evidence_verdict": verdict,
        "analytical_plausibility": _analytical_plausibility(
            results, insights
        ),
        "thesis_state": _thesis_state(verdict, claim_status),
        "decision_readiness": decision_readiness,
    }


def _cite_integrity_sweep(
    state: dict[str, Any],
    thesis_candidate: dict[str, Any],
    insights: list[dict[str, Any]],
    strategic_options: list[dict[str, Any]],
) -> None:
    """Final fail-loud check that every reference resolves.

    The per-stage checks already guard their own output; this sweep
    is the report-level guarantee (no cite in the hand-off points at
    a fact the ledger does not hold).
    """
    evidence_ids = {e["id"] for e in state.get("evidence") or []}
    insight_ids = {i["id"] for i in insights}

    for i in insights:
        _refs_resolve(
            i.get("evidence_refs"), evidence_ids, f"insight {i['id']}"
        )
    for c in thesis_candidate.get("reasoning_chains") or []:
        if c.get("insight_ref") not in insight_ids:
            raise RuntimeError(
                f"cite-integrity: chain {c.get('reasoning_chain_id')} "
                f"cites missing insight {c.get('insight_ref')!r}"
            )
        _refs_resolve(
            c.get("evidence_refs"),
            evidence_ids,
            f"chain {c.get('reasoning_chain_id')}",
        )
    for a in thesis_candidate.get("claim_adjudication") or []:
        for side in ("supporting_insights", "contradicting_insights"):
            _refs_resolve(
                a.get(side),
                insight_ids,
                f"claim {a.get('hypothesis_id')} {side}",
            )
    for o in strategic_options or []:
        _refs_resolve(
            o.get("insight_refs"),
            insight_ids,
            f"direction {o.get('direction')}",
        )
    comparison = thesis_candidate.get("competing_option_comparison")
    for c in (comparison or {}).get("criteria") or []:
        for p in c.get("option_positions") or []:
            for side in (
                "supporting_insights",
                "contradicting_insights",
            ):
                _refs_resolve(
                    p.get(side),
                    insight_ids,
                    f"comparison {c.get('criterion')} {side}",
                )


def _refs_resolve(refs: Any, known: set[str], where: str) -> None:
    """Fail loud if any ref in ``refs`` is not in ``known``."""
    missing = [
        r for r in (refs or []) if str(r).strip() not in known
    ]
    if missing:
        raise RuntimeError(
            f"cite-integrity: {where} references that do not "
            f"resolve: {missing}"
        )


def thesis_synthesis(
    state: dict[str, Any]
) -> dict[str, Any]:
    """Node 7: run the synthesis pipeline and return a state update.

    Executes the method chain, derives insights / reasoning chains /
    foresight, adjudicates the thesis and transforms it, chooses the
    direction and next action, and assembles the decision foundation.
    Returns the merged ``thesis_candidate``, the new insights, the
    strategic options, and the audit trail. Routing is unconditional
    to the human review node, so no branch is taken here.
    """
    results, a_exec = execute_method_chain(state)
    insights, frag_ins, a_ins = derive_insights(state, results)
    frag_adj, a_adj = adjudicate_thesis(state, insights)
    options, next_action, a_dir = decide_direction(
        state, insights, frag_adj
    )
    comparison, a_cmp = compare_options(state, insights, frag_adj)

    thesis_candidate: dict[str, Any] = {
        "method_execution_results": results,
        "next_action": next_action,
    }
    thesis_candidate.update(frag_ins)  # reasoning_chains, foresight
    thesis_candidate.update(frag_adj)  # before/after/adjud/status
    if comparison is not None:
        thesis_candidate["competing_option_comparison"] = comparison
    thesis_candidate["decision_foundation"] = (
        assemble_decision_foundation(
            state, thesis_candidate, insights, options
        )
    )

    audit: list[dict[str, Any]] = [
        e
        for e in (a_exec, a_ins, a_adj, a_dir, a_cmp)
        if e is not None
    ]
    foundation = thesis_candidate["decision_foundation"]
    audit.append(
        {
            "node": "thesis_synthesis",
            "thesis_status": frag_adj.get("thesis_status"),
            "n_insights": len(insights),
            "n_directions": len(options),
            "n_ungrounded_numbers": len(
                foundation.get("ungrounded_numbers") or []
            ),
        }
    )

    return {
        "thesis_candidate": thesis_candidate,
        "insights": insights,
        "strategic_options": options,
        "audit_log": audit,
    }


# =============================================================
# Form 2 -- competing-option comparison (D67, option-choice only)
# =============================================================
#
# When Node 1 flagged the input as an option choice, the primary and
# counter claims are two rival options, and the run must compare them
# instead of validating one thesis in isolation. This is a thin
# structuring layer over the insights already produced -- no new
# executor, no new research. It is falsification-first at the cell
# level: every criterion shows both what supports and what rebuts
# each option, and a criterion whose grounding is thin is marked
# NOT_ESTABLISHED rather than given a confident winner. Code enforces
# those rules; the model structures the criteria.

_GROUNDING = frozenset({"SUFFICIENT", "NOT_ESTABLISHED"})


def compare_options(
    state: dict[str, Any],
    insights: list[dict[str, Any]],
    adjudication: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Structure the competing-option comparison (Form 2).

    Runs only when the decision was flagged an option choice. Returns
    the comparison object and the gateway audit entry, or (None, None)
    when Form 2 does not apply. With no insights, or fewer than two
    rival options, it returns an honest empty comparison and makes no
    model call.
    """
    dc = state.get("decision_context") or {}
    if not dc.get("is_option_choice"):
        return None, None

    hyps = state.get("hypotheses") or []
    primary = next(
        (
            h
            for h in hyps
            if h.get("origin") == "FOUNDER" and h.get("is_primary")
        ),
        None,
    )
    counter = next(
        (h for h in hyps if h.get("origin") == "COUNTER"), None
    )
    options = [
        o
        for o in (
            str(primary.get("text", "")).strip() if primary else "",
            str(counter.get("text", "")).strip() if counter else "",
        )
        if o
    ]

    if not insights or len(options) < 2:
        return _empty_comparison(options), None

    insight_ids = {i["id"] for i in insights}
    result = llm.call_llm(
        [
            {"role": "system", "content": _FORM2_SYS},
            {
                "role": "user",
                "content": _form2_user_msg(options, insights),
            },
        ],
        purpose="node7_option_compare",
        node="thesis_synthesis",
        temperature=0,
    )
    payload = _parse_obj(result.text)
    criteria = _build_criteria(
        payload.get("criteria"), options, insight_ids
    )
    ranking = [
        o for o in (payload.get("ranking") or []) if o in options
    ]
    return (
        {
            "options": options,
            "criteria": criteria,
            "ranking": ranking,
            "ranking_sensitivity": str(
                payload.get("ranking_sensitivity", "")
            ).strip(),
        },
        result.audit_entry,
    )


def _build_criteria(
    raw: Any, options: list[str], insight_ids: set[str]
) -> list[dict[str, Any]]:
    """Build each comparison criterion under the Form 2 hard rules.

    Code enforces that a favor is only kept when the criterion is
    fully grounded and a rebuttal was actually considered; otherwise
    the criterion is honestly NOT_ESTABLISHED. Every cited insight
    must resolve.
    """
    out: list[dict[str, Any]] = []
    for c in raw or []:
        c = c or {}
        criterion = str(c.get("criterion", "")).strip()
        positions: list[dict[str, Any]] = []
        all_sufficient = True
        any_contradicting = False
        for p in c.get("option_positions") or []:
            p = p or {}
            grounding = str(
                p.get("position_grounding", "")
            ).strip().upper()
            if grounding not in _GROUNDING:
                raise RuntimeError(
                    "Form 2: unknown position_grounding "
                    f"{grounding!r}"
                )
            sup = _resolve_refs(
                p.get("supporting_insights"),
                insight_ids,
                criterion,
                "supporting",
            )
            con = _resolve_refs(
                p.get("contradicting_insights"),
                insight_ids,
                criterion,
                "contradicting",
            )
            if grounding != "SUFFICIENT":
                all_sufficient = False
            if con:
                any_contradicting = True
            positions.append(
                {
                    "option": str(p.get("option", "")).strip(),
                    "supporting_insights": sup,
                    "contradicting_insights": con,
                    "position_grounding": grounding,
                }
            )
        favors = str(c.get("favors", "")).strip()
        if favors not in options and favors not in (
            "TIE",
            "NOT_ESTABLISHED",
        ):
            favors = "NOT_ESTABLISHED"
        # Rule: an ungrounded criterion never carries a confident
        # favor, and a favor with no rebuttal considered is not clean.
        if favors in options and (
            not all_sufficient or not any_contradicting
        ):
            favors = "NOT_ESTABLISHED"
        if favors == "TIE" and not all_sufficient:
            favors = "NOT_ESTABLISHED"
        out.append(
            {
                "criterion": criterion,
                "option_positions": positions,
                "favors": favors,
                "why": str(c.get("why", "")).strip(),
                "residual_uncertainty": str(
                    c.get("residual_uncertainty", "")
                ).strip(),
            }
        )
    return out


def _empty_comparison(options: list[str]) -> dict[str, Any]:
    """Comparison object for an option choice with no evidence."""
    return {
        "options": options,
        "criteria": [],
        "ranking": [],
        "ranking_sensitivity": "",
        "note": (
            "No evidence was gathered; the options could not be "
            "compared."
        ),
    }


# -- Model prompt and parsing (Form 2) ------------------------

_FORM2_SYS = (
    "You compare two rival options for a strategy engine, using only "
    "the insights given. This is falsification-first: for every "
    "criterion, position each option with BOTH its supporting and "
    "its contradicting insights (cite insight ids, INS-...), never "
    "just the favourable side. Return JSON only, no prose, no code "
    "fences.\n"
    "Per criterion give: criterion, option_positions (each: option, "
    "supporting_insights, contradicting_insights, position_grounding "
    "= SUFFICIENT or NOT_ESTABLISHED), favors (an option, TIE, or "
    "NOT_ESTABLISHED), why (cite insight ids), residual_uncertainty. "
    "Never favour an option on thin grounding or without showing its "
    "rebuttal; mark such a criterion NOT_ESTABLISHED. Do not invent "
    "insight ids.\n"
    "Then give ranking (from sufficient criteria only) and "
    "ranking_sensitivity (the criterion whose flip would reorder "
    "it).\n"
    'Shape: {"criteria": [{"criterion": "...", "option_positions": '
    '[{"option": "...", "supporting_insights": ["INS-1"], '
    '"contradicting_insights": ["INS-2"], "position_grounding": '
    '"..."}], "favors": "...", "why": "...", "residual_uncertainty": '
    '"..."}], "ranking": ["..."], "ranking_sensitivity": "..."}'
)


def _form2_user_msg(
    options: list[str], insights: list[dict[str, Any]]
) -> str:
    """Build the Form 2 prompt from the options and insights."""
    lines: list[str] = ["Options to compare:"]
    for o in options:
        lines.append(f"  - {o}")
    lines.append("Insights:")
    for i in insights:
        h_refs = ",".join(i.get("hypothesis_refs", []))
        lines.append(
            f"  {i['id']} [{i['type']}] (H={h_refs}) {i['statement']}"
        )
    return "\n".join(lines)
