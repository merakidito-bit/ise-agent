"""Numeric grounding guard.

A deterministic check that no numeric figure appears in generated
text unless that figure is present in the founder's own input or in
grounded evidence. The model is told not to invent numbers, but
instructions leak; this guard is the code-side safety net. It never
edits or blocks text -- it only reports ungrounded figures so the
report can flag them honestly. That keeps runs deterministic and
avoids failing a run on model non-determinism.

What counts as a number. Any run of digits, with an optional decimal
point and thousands commas, is a numeric token: 30, 1,200, 4.5.
Marks around it such as %, $, or x are not part of the token, so
"30-50%" yields two tokens, 30 and 50, each checked on its own.
Number words spelled out ("three") are out of scope for this version.

Reference ids are not numbers. Tokens like H1, INS-1, EV-S1-...,
S2, or BS-03 carry digits but are lineage ids, not figures, so they
are removed before scanning to avoid false flags.

Grounded set. The allowed figures are every numeric token found in
the grounding texts passed in: the founder's decision context and,
once research has run, the evidence claims and source excerpts. A
figure absent from that set is ungrounded and reported.
"""

from __future__ import annotations

import re
from typing import Any

# The instruction handed to every generative node -- the prompt-side
# half of this guard. Kept here so the wording that tells the model
# what not to do lives beside the code that detects when it did.
PROMPT_RULE = (
    "Never introduce a numeric figure -- a count, percentage, "
    "range, threshold, price, or time horizon -- that is not "
    "present in the founder input or the grounded evidence. Preserve "
    "the founder's own numbers exactly. If magnitude matters but no "
    "number is grounded, use qualitative language and leave the "
    "exact figure to be discovered later."
)

# Lineage id shapes that carry digits but are not figures. Removed
# from text before number scanning so ids never read as ungrounded
# numbers. Examples: H1, INS-1, EV-S1-jtbd-2-4, S2, BS-03, D58.
_ID_RE = re.compile(
    r"\b(?:H|INS|EV|S|BS|D|Q|G|N|C|H)-?\d[\w-]*\b",
    re.IGNORECASE,
)

# A numeric token: a run of digits with optional thousands commas
# and one optional decimal part. Surrounding %, $, x are excluded
# by construction, so ranges and percentages split into endpoints.
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")

# How many characters of context to keep around a flagged figure.
_SNIPPET_PAD = 24


def _canon(token: str) -> str:
    """Normalise a raw numeric token to a comparable form.

    Removes thousands commas and, for decimals, drops trailing
    zeros and a bare trailing point so 30, 30.0, and 30.00 all
    compare equal. Non-numeric input returns unchanged.
    """
    cleaned = token.replace(",", "")
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned or "0"


def _strip_ids(text: str) -> str:
    """Blank out lineage ids so their digits are not scanned."""
    return _ID_RE.sub(" ", text)


def extract_numbers(text: str) -> set[str]:
    """Return the set of canonical numeric tokens in one text.

    Reference ids are stripped first, then every remaining digit
    run is normalised. An empty or number-free text returns an
    empty set.
    """
    if not text:
        return set()
    scrubbed = _strip_ids(str(text))
    return {_canon(m.group()) for m in _NUM_RE.finditer(scrubbed)}


def grounded_numbers(*texts: str) -> set[str]:
    """Union the numeric tokens found across all grounding texts.

    Pass the founder's decision-context fields and, once research
    has run, evidence claims and source excerpts. The result is the
    allowed set every generated figure is checked against.
    """
    allowed: set[str] = set()
    for text in texts:
        allowed |= extract_numbers(text)
    return allowed


def find_ungrounded(
    text: str, grounded: set[str]
) -> list[dict[str, Any]]:
    """List numeric figures in text that are not in the grounded set.

    Each entry carries the canonical ``value``, the ``raw`` token as
    written, and a short ``snippet`` of surrounding context. Ids are
    stripped before scanning. A grounded or number-free text yields
    an empty list.
    """
    if not text:
        return []
    scrubbed = _strip_ids(str(text))
    flags: list[dict[str, Any]] = []
    for match in _NUM_RE.finditer(scrubbed):
        value = _canon(match.group())
        if value in grounded:
            continue
        start = max(0, match.start() - _SNIPPET_PAD)
        end = min(len(scrubbed), match.end() + _SNIPPET_PAD)
        flags.append(
            {
                "value": value,
                "raw": match.group(),
                "snippet": scrubbed[start:end].strip(),
            }
        )
    return flags


def scan_fields(
    fields: dict[str, str], grounded: set[str]
) -> list[dict[str, Any]]:
    """Scan several named text fields against the grounded set.

    ``fields`` maps a field label to its text (for example
    ``{"thesis_after": "...", "next_action": "..."}``). Each flag is
    tagged with the ``field`` it came from so the report can point
    to where an ungrounded figure appeared. Returns a flat list.
    """
    flags: list[dict[str, Any]] = []
    for label, text in fields.items():
        for flag in find_ungrounded(text, grounded):
            flags.append({"field": label, **flag})
    return flags
