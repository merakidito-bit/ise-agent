"""Node 6: turn acquired sources into validated evidence.

This node is the evaluation counterpart to Node 5's acquire-only
boundary. Node 5 fetches sources and stops; this node reads those
sources, extracts the claims in them, links each claim to the
hypothesis the source was fetched to test, scores the source, and
folds the result into a sufficiency snapshot the enough-gate then
reads. A fetched page is not evidence: a claim from it becomes
evidence only once it bears on a specific hypothesis, so the
source -> claim -> hypothesis link is built here, in code.

Division of labour. The model does one semantic job: read a source
and state the claims in it, each with a stance (does it support,
contradict, or neither its target hypothesis?) and the context it
was measured in (geography, segment, methodology). Everything
structural is code: which hypothesis a claim links to (taken from
the source's own lineage tag, never guessed), evidence ids,
de-duplication, source authority, the confidence aggregate, and
the sufficiency verdict. The model never invents a source tier, a
count, or a numeric score.

Contradiction, cheaply. Two claims that disagree are not
automatically a contradiction: they may describe different places,
segments, or methods. Code checks the recorded context axes first
-- if two opposing claims differ on a recorded axis, the
difference is explained structurally and no model call is spent. A
model call is made only for the genuinely ambiguous pairs (same
recorded context, still opposing) and skipped entirely when there
are none. A missing axis counts as unknown, not as a difference,
so a real contradiction is never silently dismissed.

Loop passes. On a loop-back the additive source list already holds
earlier passes, so this node extracts claims only from the sources
acquired on the current pass -- no duplicate evidence, no repeated
model cost -- while it computes sufficiency over all evidence
gathered so far.

Sufficiency, not the loop decision. This node measures how strong
the evidence is against the spine hypothesis and records that in
the validation snapshot; it does not decide whether to loop. The
enough-gate after this node owns that decision, comparing the
snapshot against the code-derived evidence threshold and the loop
bound.
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from typing import Any
from urllib.parse import urlparse

from strategy_engine.core import llm
from strategy_engine.models.ledger import (
    AuthorityTier,
    Confidence,
    Evidence,
    EvidenceClass,
    HypothesisStatus,
)

# Ordering of the categorical confidence bands, so a verdict can be
# compared against a threshold without inventing a number.
_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}

# Context axes recorded on evidence, mapped to the contradiction
# type code assigns when two opposing claims differ on that axis.
# These are the differences code can settle from stored fields; the
# rest are left to the model.
_AXIS_TYPE: dict[str, tuple[int, str]] = {
    "geography": (2, "different geography"),
    "segment": (3, "different customer segment"),
    "methodology": (7, "methodological difference"),
}


def evidence_validation(state: dict[str, Any]) -> dict[str, Any]:
    """Validate this pass's sources and snapshot sufficiency.

    Scores every source acquired so far, extracts evidence from the
    sources new this pass, detects contradictions among pairs new
    this pass, and records a sufficiency snapshot over all evidence.
    Returns only the newly created records (the evidence and
    contradiction fields accumulate) plus the overwritten snapshot.
    """
    run_id = str(state.get("run_id") or "").strip()
    if not run_id:
        raise RuntimeError(
            "Node 6: no run_id in state; Node 1 must issue one "
            "before any record is built"
        )

    hyps = list(state.get("hypotheses") or [])
    if not hyps:
        raise RuntimeError(
            "Node 6: no hypotheses in state to validate against"
        )
    hyp_ids = {h["id"] for h in hyps if h.get("id")}

    all_sources = list(state.get("sources") or [])
    iteration = state.get("research_iteration", 0)
    new_sources = [
        s
        for s in all_sources
        if s.get("research_iteration") == iteration
    ]

    # Source scoring is code-owned and needs no model call.
    per_source = _score_sources(all_sources)

    # Claim extraction runs on this pass's sources only.
    new_evidence, extract_audit = _extract_evidence(
        new_sources, hyps, hyp_ids, per_source, run_id
    )
    all_evidence = list(state.get("evidence") or []) + new_evidence

    # Contradiction detection considers pairs new to this pass.
    new_contra, contra_audit = _detect_contradictions(
        all_evidence, new_evidence
    )
    all_contra = list(state.get("contradictions") or []) + new_contra

    threshold = str(
        (state.get("research_plan") or {}).get(
            "evidence_threshold", "MEDIUM"
        )
    ).strip().upper()
    validation = _validation_snapshot(
        hyps, all_evidence, all_contra, per_source,
        threshold, iteration, run_id,
    )

    node_audit = {
        "node": "evidence_validation",
        "iteration": iteration,
        "sources_scored": len(all_sources),
        "new_evidence": len(new_evidence),
        "new_contradictions": len(new_contra),
        "overall_verdict": validation["overall_verdict"],
        "enough_hint": validation["enough_hint"],
    }
    audit_log = [a for a in (extract_audit, contra_audit) if a]
    audit_log.append(node_audit)

    return {
        "evidence": new_evidence,
        "contradictions": new_contra,
        "validation": validation,
        "audit_log": audit_log,
    }


# -- Source scoring (code-owned) ------------------------------


def _score_sources(
    sources: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Return per-source enrichment keyed by source id.

    Authority tier and re-citation reference are computed in code
    (the model is never allowed to invent a source tier), plus the
    evidence confidence the tier implies. The result is kept in the
    validation snapshot rather than written back onto the additive
    source list, so the memory node can merge it onto the source at
    persistence time without the source being appended twice.
    """
    deps = _detect_dependencies(sources)
    out: dict[str, dict[str, Any]] = {}
    for src in sources:
        sid = src["id"]
        tier = _authority_tier(str(src.get("url", "")))
        out[sid] = {
            "authority_tier": tier.value,
            "published_date": src.get("published_date"),
            "primary_source_ref": deps.get(sid),
            "evidence_confidence": _evidence_confidence(tier).value,
        }
    return out


def _detect_dependencies(
    sources: list[dict[str, Any]],
) -> dict[str, str | None]:
    """Return each source id's primary-source reference, if any.

    THIS IS THE SINGLE SWAP POINT for re-citation detection. Twenty
    articles re-citing one report are not twenty independent
    sources; a real detector would trace each source back to the
    original it depends on and return that original's id here. In
    this build there is no source text to trace, so it reports no
    dependency for every source (each stands alone). Replacing it
    is a one-function change: the independence count downstream
    reads only the mapping this returns.
    """
    return {s["id"]: None for s in sources}


def _authority_tier(url: str) -> AuthorityTier:
    """Derive a source's authority band from its host, in code.

    The rule is deliberately coarse and conservative: a recognised
    government, academic, or non-profit host earns a higher band,
    and anything unrecognised lands at the lowest band rather than
    being flattered. The real fetcher's richer metadata can refine
    this later without changing the caller.
    """
    host = _host(url)
    if host.endswith(".gov") or ".gov." in host:
        return AuthorityTier.A
    if host.endswith(".edu") or ".ac." in host:
        return AuthorityTier.B
    if host.endswith(".org"):
        return AuthorityTier.C
    return AuthorityTier.F


def _host(url: str) -> str:
    """Return the lowercased host of a url, or an empty string."""
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def _evidence_confidence(tier: AuthorityTier) -> Confidence:
    """Map a source's authority band to its evidence confidence."""
    if tier in (AuthorityTier.A, AuthorityTier.B):
        return Confidence.HIGH
    if tier in (AuthorityTier.C, AuthorityTier.D):
        return Confidence.MEDIUM
    return Confidence.LOW


# -- Claim extraction (model reads; code links and validates) --


def _extract_evidence(
    new_sources: list[dict[str, Any]],
    hyps: list[dict[str, Any]],
    hyp_ids: set[str],
    per_source: dict[str, dict[str, Any]],
    run_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Ask the model for claims, then build evidence in code.

    The model states the claims in each source with a stance and
    the context they were measured in. Code owns the link: each
    claim's hypothesis is the one the source was fetched to test
    (its lineage tag), never a value the model chooses, so the
    source -> claim -> hypothesis relation cannot drift. Returns the
    new evidence dicts and the gateway's audit entry, or no audit
    when there was nothing to extract.
    """
    if not new_sources:
        return [], None

    hyp_text = {h["id"]: str(h.get("text", "")) for h in hyps}
    result = llm.call_llm(
        [
            {"role": "system", "content": _EXTRACT_SYS},
            {
                "role": "user",
                "content": _extract_user_msg(new_sources, hyp_text),
            },
        ],
        purpose="node6_extract_claims",
        node="evidence_validation",
        temperature=0,
    )
    parsed = _parse_claims(result.text)
    evidence = _build_evidence(
        parsed, new_sources, hyp_ids, per_source, run_id
    )
    return evidence, result.audit_entry


def _build_evidence(
    parsed: list[dict[str, Any]],
    new_sources: list[dict[str, Any]],
    hyp_ids: set[str],
    per_source: dict[str, dict[str, Any]],
    run_id: str,
) -> list[dict[str, Any]]:
    """Build validated evidence records from the parsed claims.

    Each claim is linked to its source's target hypothesis, checked
    against the register (a broken lineage fails loud), stanced into
    an evidence class, and de-duplicated on source, hypothesis, and
    claim text so the same claim is not counted twice. Confidence
    comes from the source's authority band, not the model.
    """
    by_id = {s["id"]: s for s in new_sources}
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []
    counter = 0
    for entry in parsed:
        sid = str(entry.get("source_id", "")).strip()
        src = by_id.get(sid)
        if src is None:
            # A claim for a source not in this batch is ignored
            # rather than fabricated onto an unknown source.
            continue
        target = str(src.get("target_hypothesis_id", "")).strip()
        if target not in hyp_ids:
            raise RuntimeError(
                f"Node 6: source {sid!r} targets unknown "
                f"hypothesis {target!r}; lineage is broken"
            )
        conf = per_source.get(sid, {}).get("evidence_confidence")
        for claim in entry.get("claims", []) or []:
            text = str(claim.get("claim", "")).strip()
            if not text:
                continue
            stance = _stance(claim.get("stance"))
            key = (sid, target, text.lower())
            if key in seen:
                continue
            seen.add(key)
            counter += 1
            model = Evidence(
                id=f"EV-{sid}-{counter}",
                run_id=run_id,
                source_ref=sid,
                hypothesis_ref=target,
                claim=text,
                evidence_class=stance,
                evidence_confidence=(
                    Confidence(conf) if conf else None
                ),
                geography=_axis(claim.get("geography")),
                segment=_axis(claim.get("segment")),
                methodology=_axis(claim.get("methodology")),
            )
            out.append(model.model_dump(mode="json"))
    return out


def _stance(value: Any) -> EvidenceClass:
    """Normalise a model stance to an evidence class or fail loud."""
    raw = str(value or "").strip().upper()
    try:
        return EvidenceClass(raw)
    except ValueError as exc:
        raise RuntimeError(
            f"Node 6: unknown claim stance {value!r}; expected "
            f"SUPPORT, CONTRADICT, or NEUTRAL"
        ) from exc


def _axis(value: Any) -> str | None:
    """Normalise a context-axis value; blank or missing is None."""
    text = str(value or "").strip()
    return text or None


# -- Contradiction detection (code pre-filter, model on doubt) --


def _detect_contradictions(
    all_evidence: list[dict[str, Any]],
    new_evidence: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Find contradictions among opposing claims on one hypothesis.

    Only pairs that involve at least one claim new to this pass are
    considered, so a loop-back does not re-record earlier pairs. A
    pair whose opposing claims differ on a recorded context axis is
    settled in code as that kind of difference. A pair with matching
    or unknown context is escalated to the model, which alone can
    tell a true contradiction from a subtler difference. If nothing
    escalates, no model call is made.
    """
    new_ids = {e["id"] for e in new_evidence}
    by_hyp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in all_evidence:
        by_hyp[ev["hypothesis_ref"]].append(ev)

    settled: list[dict[str, Any]] = []
    escalate: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for hyp_ref, items in by_hyp.items():
        for a, b in itertools.combinations(items, 2):
            if a["id"] not in new_ids and b["id"] not in new_ids:
                continue
            if not _opposing(a, b):
                continue
            axis = _differing_axis(a, b)
            if axis is not None:
                settled.append(
                    _contradiction(
                        hyp_ref, a, b, axis["type"],
                        axis["reason"], False, "code",
                    )
                )
            else:
                escalate.append((hyp_ref, a, b))

    judged, audit = _classify_escalated(escalate)
    return settled + judged, audit


def _opposing(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True when one claim supports and the other contradicts."""
    classes = {a["evidence_class"], b["evidence_class"]}
    return classes == {"SUPPORT", "CONTRADICT"}


def _differing_axis(
    a: dict[str, Any], b: dict[str, Any]
) -> dict[str, Any] | None:
    """Return the first recorded axis on which the pair differs.

    An axis counts only when both claims record it and the values
    differ. A missing value is unknown, not a difference, so it does
    not settle the pair -- it is left for the model to judge.
    """
    for axis, (type_code, label) in _AXIS_TYPE.items():
        va, vb = a.get(axis), b.get(axis)
        if va and vb and va.strip().lower() != vb.strip().lower():
            return {"type": type_code, "reason": label}
    return None


def _classify_escalated(
    escalate: list[tuple[str, dict[str, Any], dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Ask the model to type each ambiguous pair, or skip if none.

    The model classifies each escalated pair as a true
    contradiction or a subtler difference it can name. A pair typed
    as a true contradiction is the only kind that counts against
    sufficiency; everything else is recorded as an explained
    difference.
    """
    if not escalate:
        return [], None

    result = llm.call_llm(
        [
            {"role": "system", "content": _CONTRA_SYS},
            {"role": "user", "content": _contra_user_msg(escalate)},
        ],
        purpose="node6_contradiction",
        node="evidence_validation",
        temperature=0,
    )
    verdicts = _parse_contradictions(result.text)

    out: list[dict[str, Any]] = []
    for i, (hyp_ref, a, b) in enumerate(escalate):
        verdict = verdicts.get(str(i), {})
        type_code = _contra_type(verdict.get("type"))
        reason = str(verdict.get("rationale", "")).strip()
        out.append(
            _contradiction(
                hyp_ref, a, b, type_code, reason,
                type_code == 1, "llm",
            )
        )
    return out, result.audit_entry


def _contra_type(value: Any) -> int:
    """Coerce a model contradiction type to a known code (1-9)."""
    try:
        code = int(value)
    except (TypeError, ValueError):
        return 1
    return code if 1 <= code <= 9 else 1


def _contradiction(
    hyp_ref: str,
    a: dict[str, Any],
    b: dict[str, Any],
    type_code: int,
    rationale: str,
    is_true: bool,
    resolved_by: str,
) -> dict[str, Any]:
    """Build one contradiction record between two evidence items."""
    return {
        "hypothesis_ref": hyp_ref,
        "evidence_a": a["id"],
        "evidence_b": b["id"],
        "type": type_code,
        "is_true": is_true,
        "rationale": rationale,
        "resolved_by": resolved_by,
    }


# -- Sufficiency snapshot (code-owned rubric) -----------------


def _validation_snapshot(
    hyps: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    contradictions: list[dict[str, Any]],
    per_source: dict[str, dict[str, Any]],
    threshold: str,
    iteration: int,
    run_id: str,
) -> dict[str, Any]:
    """Compute the sufficiency snapshot the enough-gate reads.

    Each hypothesis gets a verdict from the same simple, reproducible
    rubric; the overall verdict is the primary hypothesis's, since
    the spine drives the decision. The snapshot also carries the
    per-source enrichment and a hint of whether the overall verdict
    clears the threshold -- a hint only: the gate makes the call.
    """
    primary = next(
        (h for h in hyps if h.get("is_primary")), None
    )
    per_hyp: dict[str, dict[str, Any]] = {}
    for h in hyps:
        hid = h["id"]
        verdict, supports, true_contra = _verdict_for(
            hid, evidence, contradictions, per_source
        )
        per_hyp[hid] = {
            "verdict": verdict.value,
            "hypothesis_confidence": verdict.value,
            "status": _status_for(verdict, true_contra).value,
            "independent_supports": supports,
            "true_contradictions": true_contra,
        }

    overall = (
        per_hyp[primary["id"]]["verdict"] if primary else "LOW"
    )
    return {
        "run_id": run_id,
        "iteration": iteration,
        "threshold": threshold,
        "overall_verdict": overall,
        "enough_hint": _meets(overall, threshold),
        "per_hypothesis": per_hyp,
        "per_source": per_source,
    }


def _verdict_for(
    hid: str,
    evidence: list[dict[str, Any]],
    contradictions: list[dict[str, Any]],
    per_source: dict[str, dict[str, Any]],
) -> tuple[Confidence, int, int]:
    """Return a hypothesis's verdict, independent supports, contras.

    Independent supports collapse re-citations: two supporting
    claims tracing to the same primary source count once. True
    contradictions are only those the detector marked as genuine.
    """
    support_roots: set[str] = set()
    for ev in evidence:
        if ev["hypothesis_ref"] != hid:
            continue
        if ev["evidence_class"] != "SUPPORT":
            continue
        sid = ev["source_ref"]
        root = (
            per_source.get(sid, {}).get("primary_source_ref")
            or sid
        )
        support_roots.add(root)
    supports = len(support_roots)
    true_contra = sum(
        1
        for c in contradictions
        if c["hypothesis_ref"] == hid and c.get("is_true")
    )
    return _rubric(supports, true_contra), supports, true_contra


def _rubric(supports: int, true_contra: int) -> Confidence:
    """Sprint 3 sufficiency rubric, computed in code.

    Two or more independent supports with no true contradiction is
    HIGH; some support and no contradiction is MEDIUM; support that
    is outweighed by contradiction, or no support at all, is LOW.
    Detail may be tuned later; the location (code) is fixed.
    """
    if supports == 0:
        return Confidence.LOW
    if true_contra == 0:
        return Confidence.HIGH if supports >= 2 else Confidence.MEDIUM
    if true_contra < supports:
        return Confidence.MEDIUM
    return Confidence.LOW


def _status_for(
    verdict: Confidence, true_contra: int
) -> HypothesisStatus:
    """Map a verdict to a hypothesis lifecycle status.

    A strongly supported hypothesis is SUPPORTED; one dragged to LOW
    by a true contradiction is REFUTED; anything still in between is
    INCONCLUSIVE and keeps testing.
    """
    if verdict is Confidence.HIGH:
        return HypothesisStatus.SUPPORTED
    if verdict is Confidence.LOW and true_contra > 0:
        return HypothesisStatus.REFUTED
    return HypothesisStatus.INCONCLUSIVE


def _meets(verdict: str, threshold: str) -> bool:
    """True when the verdict band reaches the threshold band."""
    return _RANK.get(verdict, 0) >= _RANK.get(threshold, 1)


# -- Model prompts and parsing --------------------------------

_EXTRACT_SYS = (
    "You extract claims from research sources for a strategy "
    "engine. For each source given, list the claims it makes that "
    "bear on the hypothesis it was gathered to test. For every "
    "claim give a stance toward that hypothesis: SUPPORT, "
    "CONTRADICT, or NEUTRAL. When the source states the context a "
    "claim was measured in, record it as geography, segment, and "
    "methodology; use null when it is not stated. Do not judge "
    "which hypothesis a claim belongs to and do not invent source "
    "quality or numbers. Reply with ONLY a JSON object, no prose, "
    "no code fences: "
    '{"sources": [{"source_id": "...", "claims": [{"claim": "...", '
    '"stance": "SUPPORT|CONTRADICT|NEUTRAL", "geography": null, '
    '"segment": null, "methodology": null}]}]}'
)

_CONTRA_SYS = (
    "You classify pairs of opposing research claims about the same "
    "hypothesis. For each numbered pair, decide whether it is a "
    "true contradiction or a difference explained by context. Reply "
    "with ONLY a JSON object mapping each pair index to its type "
    "and a short rationale, no prose, no code fences. Types: 1 true "
    "contradiction, 4 different time period, 5 different definition, "
    "6 measurement difference, 8 different causal mechanism, 9 data "
    'quality issue. Shape: {"0": {"type": 1, "rationale": "..."}}'
)


def _extract_user_msg(
    new_sources: list[dict[str, Any]],
    hyp_text: dict[str, str],
) -> str:
    """Build the claim-extraction prompt from the new sources."""
    lines: list[str] = []
    for src in new_sources:
        target = src.get("target_hypothesis_id", "")
        lines.append(
            f"Source {src['id']} (tests hypothesis: "
            f"{hyp_text.get(target, '')}):"
        )
        lines.append(f"  Title: {src.get('title', '')}")
        snippet = str(src.get("raw_snippet", "")).strip()
        if snippet:
            lines.append(f"  Text: {snippet}")
    return "\n".join(lines)


def _contra_user_msg(
    escalate: list[tuple[str, dict[str, Any], dict[str, Any]]],
) -> str:
    """Build the contradiction-classification prompt."""
    lines: list[str] = []
    for i, (_hyp_ref, a, b) in enumerate(escalate):
        lines.append(f"Pair {i}:")
        lines.append(f"  A ({a['evidence_class']}): {a['claim']}")
        lines.append(f"  B ({b['evidence_class']}): {b['claim']}")
    return "\n".join(lines)


def _parse_claims(text: str) -> list[dict[str, Any]]:
    """Parse the claim-extraction JSON or fail loud.

    Accepts either the documented object with a ``sources`` list or
    a bare list of source entries, so a slightly loose model reply
    still lands.
    """
    data = _load_json(text, purpose="node6_extract_claims")
    if isinstance(data, dict):
        sources = data.get("sources", [])
    elif isinstance(data, list):
        sources = data
    else:
        raise RuntimeError(
            "Node 6 claim reply was neither an object nor a list"
        )
    if not isinstance(sources, list):
        raise RuntimeError(
            "Node 6 claim reply 'sources' was not a list"
        )
    return sources


def _parse_contradictions(text: str) -> dict[str, Any]:
    """Parse the contradiction-classification JSON or fail loud."""
    data = _load_json(text, purpose="node6_contradiction")
    if not isinstance(data, dict):
        raise RuntimeError(
            "Node 6 contradiction reply was not a JSON object"
        )
    return data


def _load_json(text: str, *, purpose: str) -> Any:
    """Strip any code fence and parse JSON, failing loud on error."""
    cleaned = _strip_fences(text)
    try:
        return json.loads(cleaned)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(
            f"Node 6 could not parse LLM JSON (purpose={purpose!r}): "
            f"{exc}. Raw text: {text!r}"
        ) from exc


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
