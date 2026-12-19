"""Deterministic C-level report model.

Node 7 already assembled every judgement this report shows: the four
lens verdicts, the claim adjudication, the transformed thesis, the
strategic direction, the foresight, and the next action. This module
does not think -- it selects and labels that structured output into
the seven-section executive order a founder reads to choose Approve /
Request more / Reject. No model call, no new prose: every string here
comes straight from the engine's fields, reorganised.

Keeping the model pure (plain dict in, plain dict out) means it is
tested without a UI, and a later HTML view can reuse it unchanged.
The Streamlit shell draws whatever this returns.
"""

from __future__ import annotations

import re
from typing import Any

# How many insights the summary surfaces; the rest stay in audit.
_MAX_INSIGHTS = 5

# Human-readable lens labels for each blind-spot category. The label
# says what kind of risk or opening the blind spot probes, so a
# reader is not left staring at an internal taxonomy key.
_BLIND_SPOT_LABELS = {
    "hidden_weak_link": "Fragile link in the delivery chain",
    "missing_actor": "Unaccounted player",
    "competitor_response": "Incumbent's likely counter-move",
    "hidden_constraint": "Silent rule or limit",
    "alternative_bm": "A different way to make money",
    "adjacent_opportunity": "Nearby opening we're not chasing",
    "second_order_effect": "Knock-on consequence",
    "non_consumption": "People currently priced or locked out",
    "data_opportunity": "A signal we could measure but aren't",
    "platform_opportunity": "Room to become the layer others "
    "build on",
}

# Token shapes for internal lineage ids that must not read as prose.
_ID_TOKEN_RE = re.compile(
    r"\b(?:INS-\d+|EV-[\w-]+|WL-\d+|S\d+|H\d+)\b"
)

# Executive-facing wording for the strategic direction, so a CEO does
# not read a bare "CONTINUE" as "keep running the business".
_DIRECTION_LABELS = {
    "CONTINUE": "CONTINUE VALIDATION",
    "NARROW": "NARROW SCOPE",
    "MODIFY": "MODIFY THESIS",
    "PIVOT": "PIVOT",
    "STOP": "STOP",
}

# Plain-language gloss for each judgment lens, shown as microcopy so
# the report never assumes the reader knows the engine's schema.
_LENS_MICRO = {
    "evidence_verdict": "How strongly the evidence supports the "
    "thesis.",
    "analytical_plausibility": "How plausible the thesis is from the "
    "methods executed.",
    "thesis_state": "Current validation state of the working "
    "thesis.",
    "decision_readiness": "How ready the analysis is to support a "
    "commitment.",
}

_LENS_TITLES = {
    "evidence_verdict": "Evidence verdict",
    "analytical_plausibility": "Analytical plausibility",
    "thesis_state": "Thesis state",
    "decision_readiness": "Decision readiness",
}


def _pretty(value: Any) -> str:
    """Enum to human text: PLAUSIBLE_WITH_CONDITIONS -> words."""
    return str(value or "-").replace("_", " ")


def _uncertainty_level(text: Any) -> str:
    """Read an insight's leading uncertainty word (HIGH/MEDIUM/LOW)."""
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


def _evidence_strength(insight: dict[str, Any]) -> str:
    """Turn an insight's uncertainty into an evidence-strength word."""
    level = _uncertainty_level(insight.get("uncertainty"))
    return {"HIGH": "LOW", "MEDIUM": "MEDIUM", "LOW": "HIGH"}[level]


def _grounding_label(insight: dict[str, Any]) -> str:
    """Label where an insight came from, for honest reading."""
    if str(insight.get("stage", "")).upper() == "FORWARD":
        return "Forward implication"
    if insight.get("method_id"):
        return "Method-derived inference"
    return "Structural hypothesis"


def _blind_spot_status(h: dict[str, Any]) -> str:
    """Whether a blind spot was investigated this run."""
    if h.get("is_investigate_selected"):
        return "INVESTIGATED"
    return "DETECTED - NOT INVESTIGATED"


def _short(text: str, words: int = 9) -> str:
    """A short readable stand-in taken from the start of a claim."""
    parts = str(text).replace("\n", " ").split()
    head = " ".join(parts[:words])
    return head + ("..." if len(parts) > words else "")


def _alias_map(
    claims: list[dict[str, Any]], insights: list[dict[str, Any]]
) -> dict[str, str]:
    """Map internal ids to short human phrases for prose.

    A hypothesis id becomes 'the claim that <first words>'; an
    insight id becomes its concept title (or first words). Used only
    to keep reader-facing prose free of raw ids; the adjudication
    table still shows the ids for cross-reference.
    """
    out: dict[str, str] = {}
    for c in claims:
        hid = c.get("hypothesis_id")
        if hid:
            out[hid] = f"the claim that {_short(c.get('claim', ''))}"
    for ins in insights:
        iid = ins.get("id")
        if iid:
            out[iid] = (
                ins.get("title")
                or _short(ins.get("statement", ""), 6)
            )
    return out


def _humanize(text: str, alias: dict[str, str]) -> str:
    """Replace internal id tokens in prose with human phrases."""
    if not text:
        return text

    def _sub(m: re.Match[str]) -> str:
        return alias.get(m.group(0), m.group(0))

    return _ID_TOKEN_RE.sub(_sub, str(text))


def _as_list(value: Any) -> list[str]:
    """Coerce a foresight field to a list whether string or list."""
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    text = str(value or "").strip()
    return [text] if text else []


def _section_01(foundation: dict[str, Any]) -> dict[str, Any]:
    """01 Executive Judgment: the answer first, with the lenses."""
    judgment = foundation.get("judgment") or {}
    lenses = [
        {
            "title": _LENS_TITLES[key],
            "value": _pretty(judgment.get(key)),
            "micro": _LENS_MICRO[key],
        }
        for key in (
            "evidence_verdict",
            "analytical_plausibility",
            "thesis_state",
            "decision_readiness",
        )
    ]
    current = _pretty(judgment.get("thesis_state"))
    plaus = _pretty(judgment.get("analytical_plausibility"))
    ready = _pretty(judgment.get("decision_readiness"))
    current_judgment = (
        f"{current} - {plaus.lower()}, "
        f"decision readiness {ready.lower()}."
    )
    directions = foundation.get("direction") or []
    strategic_direction = ""
    direction_rationale = ""
    if directions:
        raw = str(directions[0].get("direction", "")).upper()
        strategic_direction = _DIRECTION_LABELS.get(raw, raw)
        direction_rationale = directions[0].get(
            "why_this_direction", ""
        )
    return {
        "thesis_under_review": foundation.get("thesis_before", ""),
        "current_judgment": current_judgment,
        "strategic_direction": strategic_direction,
        "direction_rationale": direction_rationale,
        "lenses": lenses,
        "why": (foundation.get("whats_missing") or [])[:4],
    }


def _section_02(
    foundation: dict[str, Any],
    insights: list[dict[str, Any]],
    blind_spots: list[dict[str, Any]],
    counter: str,
    methods: list[dict[str, Any]],
) -> dict[str, Any]:
    """02 What Changed Our View: strengthened / weakened / factors."""
    claims = foundation.get("claim_summary") or []
    strengthened = []
    weakened = []
    for c in claims:
        claim = c.get("claim", "")
        disp = c.get("disposition")
        status = c.get("status")
        if disp == "SURVIVED" or status in (
            "SUPPORTED",
            "PARTIALLY_SUPPORTED",
        ):
            strengthened.append(claim)
        elif disp in ("CHANGED", "REFUTED") or status in (
            "REFUTED",
            "NOT_ESTABLISHED",
        ):
            weakened.append(claim)
    # New factors: each blind spot as a human lens label, its one-line
    # content, and where the reader can follow it up.
    factors = []
    for h in blind_spots:
        cat = h.get("blind_spot_category", "")
        investigated = bool(h.get("is_investigate_selected"))
        where = (
            "reflected in the insights and claim table above"
            if investigated
            else "flagged as an open risk to test (see 06 Next "
            "Action)"
        )
        factors.append(
            {
                "label": _BLIND_SPOT_LABELS.get(cat, cat or "Factor"),
                "note": h.get("text", ""),
                "status": _blind_spot_status(h),
                "where": where,
            }
        )
    methods_line = ", ".join(
        f"{m.get('method_id')} ({str(m.get('status', '')).lower()})"
        for m in methods
    )
    return {
        "strengthened": strengthened,
        "weakened": weakened,
        "factors": factors,
        "counter": counter or "",
        "methods_line": methods_line,
    }


def _section_03(
    insights: list[dict[str, Any]],
    alias: dict[str, str],
) -> list[dict[str, Any]]:
    """03 Key Strategic Insights: concept-first, implication split."""
    out: list[dict[str, Any]] = []
    for i, ins in enumerate(insights[:_MAX_INSIGHTS], start=1):
        out.append(
            {
                "label": f"Insight {i}",
                "title": ins.get("title", ""),
                "statement": _humanize(
                    ins.get("statement", ""), alias
                ),
                "why": _humanize(
                    ins.get("strategic_relevance", ""), alias
                ),
                "implication": _humanize(
                    ins.get("strategic_implication", ""), alias
                ),
                "grounding": _grounding_label(ins),
                "strength": _evidence_strength(ins),
            }
        )
    return out


def _section_04(foundation: dict[str, Any]) -> dict[str, Any]:
    """04 Adjudication and revised thesis: evidence vs analytical."""
    claims = [
        {
            "ref": c.get("hypothesis_id", ""),
            "claim": c.get("claim", ""),
            "evidence_status": _pretty(c.get("evidence_status")),
            "analytical_status": _pretty(c.get("status")),
            "disposition": c.get("disposition", ""),
        }
        for c in (foundation.get("claim_summary") or [])
    ]
    return {
        "claims": claims,
        "thesis_before": foundation.get("thesis_before", ""),
        "revised_thesis": foundation.get("thesis_after", ""),
    }


def _section_05(foundation: dict[str, Any]) -> dict[str, Any]:
    """05 Strategic Foresight: four blocks, each a clean bullet list.

    Scenario narrative (base / upside / downside) and robustness are
    left in the foundation for the audit layer; the executive view is
    the four questions only. Every field is coerced to a list so a
    stringified list never leaks to the screen.
    """
    fs = foundation.get("foresight") or {}
    return {
        "if_right": _as_list(fs.get("observable_if_true")),
        "signals": _as_list(fs.get("signposts")),
        "what_breaks": _as_list(fs.get("would_falsify")),
        "implication": _as_list(fs.get("thesis_implications")),
    }


def _section_06(
    foundation: dict[str, Any], alias: dict[str, str]
) -> dict[str, Any]:
    """06 Suggested Next Action: the four-part contract + parallel."""
    na = foundation.get("next_action") or {}
    return {
        "action": _humanize(na.get("next_action", ""), alias),
        "why": _humanize(na.get("why_this_action", ""), alias),
        "attacks": _humanize(na.get("target_uncertainty", ""), alias),
        "info_gain": _humanize(
            na.get("expected_information_gain", ""), alias
        ),
        "outcomes": [
            _humanize(x, alias) for x in (na.get("possible_outcomes")
                                          or [])
        ],
        "effect": _humanize(na.get("effect_on_thesis", ""), alias),
        "not_yet": na.get("do_not_do_yet") or [],
        "parallel_check": na.get("parallel_check") or [],
    }


def build_c_level_report(
    foundation: dict[str, Any],
    insights: list[dict[str, Any]] | None = None,
    blind_spots: list[dict[str, Any]] | None = None,
    counter: str = "",
    methods: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the seven-section C-level report from the foundation.

    ``foundation`` is the decision foundation (7H). The other inputs
    are the run's insights, its blind-spot hypotheses, the counter
    hypothesis text, and the executed-method summary -- all
    passthrough from state. Returns a plain dict the shell draws in
    executive order 01-07. Null-safe: an empty foundation yields an
    empty but well-formed report.
    """
    foundation = foundation or {}
    insights = insights or []
    blind_spots = blind_spots or []
    methods = methods or []
    alias = _alias_map(
        foundation.get("claim_summary") or [], insights
    )

    return {
        "demo": foundation.get("research_mode") == "PLACEHOLDER",
        "ungrounded_count": len(
            foundation.get("ungrounded_numbers") or []
        ),
        "s01_executive_judgment": _section_01(foundation),
        "s02_what_changed": _section_02(
            foundation, insights, blind_spots, counter, methods
        ),
        "s03_key_insights": _section_03(insights, alias),
        "s04_adjudication": _section_04(foundation),
        "s05_foresight": _section_05(foundation),
        "s06_next_action": _section_06(foundation, alias),
    }
