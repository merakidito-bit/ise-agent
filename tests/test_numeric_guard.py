"""Tests for the numeric grounding guard.

Cover token extraction (integers, decimals, commas, percentages,
ranges), the grounded-set union, ungrounded detection, the flag
shape, multi-field scanning, and the edge cases that must not
misfire: reference ids carrying digits, and a founder-provided
number staying grounded. The guard reports; it never blocks.
"""

from __future__ import annotations

from strategy_engine.core.numeric_guard import (
    PROMPT_RULE,
    extract_numbers,
    find_ungrounded,
    grounded_numbers,
    scan_fields,
)


# -- extract_numbers ------------------------------------------


def test_extract_plain_and_percent():
    assert extract_numbers("pay 30% more") == {"30"}


def test_extract_range_hyphen_and_endash():
    assert extract_numbers("a 30-50% band") == {"30", "50"}
    assert extract_numbers("a 30\u201350% band") == {"30", "50"}


def test_extract_commas_and_decimal_normalise():
    # 1,200.50 -> 1200.5 ; trailing zeros dropped.
    assert extract_numbers("costs $1,200.50 total") == {"1200.5"}
    assert extract_numbers("value 30.00 here") == {"30"}


def test_extract_empty_is_empty():
    assert extract_numbers("") == set()
    assert extract_numbers("no digits at all") == set()


def test_reference_ids_are_not_numbers():
    # H1, INS-1, EV-S1-..., S2, BS-03 carry digits but are ids.
    text = "H1 supports INS-1 via EV-S1-jtbd-2-4 and S2, see BS-03"
    assert extract_numbers(text) == set()


# -- grounded_numbers -----------------------------------------


def test_grounded_union_across_texts():
    g = grounded_numbers("within 3 months", "up to 5 sellers")
    assert g == {"3", "5"}


# -- find_ungrounded ------------------------------------------


def test_founder_number_stays_grounded():
    g = grounded_numbers("must pick within 3 months")
    # "3 scenarios" reuses the grounded 3, so nothing is flagged.
    assert find_ungrounded("build 3 scenarios", g) == []


def test_invented_range_is_flagged():
    g = grounded_numbers("premium organic thesis with no numbers")
    flags = find_ungrounded("pay a 30-50% premium", g)
    assert [f["value"] for f in flags] == ["30", "50"]
    assert flags[0]["raw"] == "30"
    assert "premium" in flags[0]["snippet"]


def test_real_leak_reproduction():
    # The exact leak from the persisted run: founder gave no number,
    # evidence was placeholder, yet the next action invented 30/50/40.
    grounded = grounded_numbers(
        "customers have sufficient willingness to pay",
        "Placeholder result 1. Real fetcher replaces this function.",
    )
    na = "gross margin at the 30% and 50% thresholds (>40% target)"
    values = [f["value"] for f in find_ungrounded(na, grounded)]
    assert values == ["30", "50", "40"]


def test_no_flags_when_all_grounded():
    g = grounded_numbers("target is 30% and horizon 12 months")
    assert find_ungrounded("hold the 30% over 12 months", g) == []


# -- scan_fields ----------------------------------------------


def test_scan_fields_tags_field():
    g = grounded_numbers("no numbers in founder input")
    flags = scan_fields(
        {"thesis_after": "24-36 month horizon", "next_action": ""},
        g,
    )
    assert {f["field"] for f in flags} == {"thesis_after"}
    assert [f["value"] for f in flags] == ["24", "36"]


def test_scan_fields_empty_when_grounded():
    g = grounded_numbers("founder said 24-36 months explicitly")
    flags = scan_fields({"thesis_after": "24-36 month plan"}, g)
    assert flags == []


# -- prompt rule ----------------------------------------------


def test_prompt_rule_is_nonempty_text():
    assert isinstance(PROMPT_RULE, str)
    assert "numeric" in PROMPT_RULE.lower()
