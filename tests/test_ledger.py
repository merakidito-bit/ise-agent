"""Tests for the typed evidence-ledger models.

These verify the two jobs the models exist to do: accept a
well-formed record, and reject a malformed one loudly at build
time. They also check the JSON round-trip used for persistence
(model -> json -> model) and the run-envelope invariants.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from strategy_engine.models.ledger import (
    AuthorityTier,
    Confidence,
    Evidence,
    EvidenceClass,
    Hypothesis,
    HypothesisOrigin,
    HypothesisStatus,
    RunRecord,
    Source,
)

RUN = "run-001"


# -- Source ---------------------------------------------------


def _source_stub(**over):
    """A minimal research-node source (no enrichment yet)."""
    base = dict(
        id="S1",
        run_id=RUN,
        url="https://example.com/a",
        title="A report",
        query="organic b2b procurement pain",
        method_id="value_chain",
        target_hypothesis_id="H1",
    )
    base.update(over)
    return base


def test_source_stub_builds():
    """A source with only acquisition + lineage fields is valid."""
    src = Source(**_source_stub())
    assert src.authority_tier is None
    assert src.published_date is None


def test_source_enriched_builds():
    """The same model accepts the later validation-node fields."""
    src = Source(
        **_source_stub(),
        authority_tier=AuthorityTier.B,
        published_date="2026-01-15",
        primary_source_ref="S0",
    )
    assert src.authority_tier is AuthorityTier.B
    assert src.primary_source_ref == "S0"


def test_source_missing_required_fails():
    """A missing lineage tag fails loud rather than defaulting."""
    bad = _source_stub()
    del bad["target_hypothesis_id"]
    with pytest.raises(ValidationError):
        Source(**bad)


def test_source_empty_id_fails():
    """An empty id is rejected (min_length=1)."""
    with pytest.raises(ValidationError):
        Source(**_source_stub(id=""))


def test_source_bad_authority_tier_fails():
    """An out-of-band authority tier is rejected by the enum."""
    with pytest.raises(ValidationError):
        Source(**_source_stub(), authority_tier="Z")


def test_source_extra_field_fails():
    """An unexpected field fails loud instead of being dropped."""
    with pytest.raises(ValidationError):
        Source(**_source_stub(), tier="B")


# -- Evidence -------------------------------------------------


def _evidence(**over):
    base = dict(
        id="E1",
        run_id=RUN,
        source_ref="S1",
        hypothesis_ref="H1",
        claim="Buyers cite payment delays as the top pain.",
        evidence_class=EvidenceClass.SUPPORT,
    )
    base.update(over)
    return base


def test_evidence_builds_without_confidence():
    """Confidence is unset until the validation node scores it."""
    ev = Evidence(**_evidence())
    assert ev.evidence_confidence is None
    assert ev.evidence_class is EvidenceClass.SUPPORT


def test_evidence_with_confidence_and_axes():
    ev = Evidence(
        **_evidence(evidence_class=EvidenceClass.CONTRADICT),
        evidence_confidence=Confidence.MEDIUM,
        geography="SG",
        segment="organic B2B",
    )
    assert ev.evidence_confidence is Confidence.MEDIUM
    assert ev.geography == "SG"


def test_evidence_bad_class_fails():
    """A class outside support/contradict/neutral is rejected."""
    with pytest.raises(ValidationError):
        Evidence(**_evidence(evidence_class="MAYBE"))


def test_evidence_missing_link_fails():
    """Evidence with no hypothesis link is not evidence."""
    bad = _evidence()
    del bad["hypothesis_ref"]
    with pytest.raises(ValidationError):
        Evidence(**bad)


# -- Hypothesis -----------------------------------------------


def test_hypothesis_founder_defaults_untested():
    """A founder hypothesis needs no parent and starts UNTESTED."""
    h = Hypothesis(
        id="H1", run_id=RUN, text="X drives Y.",
        origin=HypothesisOrigin.FOUNDER,
    )
    assert h.status is HypothesisStatus.UNTESTED
    assert h.parent_ref is None
    assert h.is_primary is False


def test_hypothesis_agent_requires_parent():
    """An agent hypothesis with no parent fails loud."""
    with pytest.raises(ValidationError):
        Hypothesis(
            id="H2", run_id=RUN, text="Missed actor Z.",
            origin=HypothesisOrigin.AGENT,
        )


def test_hypothesis_counter_requires_parent():
    """A counter hypothesis with no parent fails loud."""
    with pytest.raises(ValidationError):
        Hypothesis(
            id="H3", run_id=RUN, text="Not X but W.",
            origin=HypothesisOrigin.COUNTER,
        )


def test_hypothesis_agent_with_parent_builds():
    h = Hypothesis(
        id="H2", run_id=RUN, text="Missed actor Z.",
        origin=HypothesisOrigin.AGENT, parent_ref="H1",
        blind_spot_category="missing_actor",
    )
    assert h.parent_ref == "H1"
    assert h.blind_spot_category == "missing_actor"


def test_blind_spot_on_founder_fails():
    """A blind-spot category is only valid for an agent origin."""
    with pytest.raises(ValidationError):
        Hypothesis(
            id="H1", run_id=RUN, text="X drives Y.",
            origin=HypothesisOrigin.FOUNDER,
            blind_spot_category="missing_actor",
        )


def test_hypothesis_status_transition_allowed():
    """The model allows a later status than UNTESTED (node 6)."""
    h = Hypothesis(
        id="H1", run_id=RUN, text="X drives Y.",
        origin=HypothesisOrigin.FOUNDER,
        status=HypothesisStatus.SUPPORTED,
        hypothesis_confidence=Confidence.HIGH,
    )
    assert h.status is HypothesisStatus.SUPPORTED


# -- JSON round-trip (persistence path) -----------------------


def test_source_json_round_trip():
    """model -> json -> model survives with enums intact."""
    src = Source(**_source_stub(), authority_tier=AuthorityTier.A)
    dumped = src.model_dump(mode="json")
    # mode="json" turns enums into plain strings for storage.
    assert dumped["authority_tier"] == "A"
    text = json.dumps(dumped)
    back = Source.model_validate(json.loads(text))
    assert back == src


# -- RunRecord envelope ---------------------------------------


def test_run_record_builds_and_round_trips():
    rec = RunRecord(
        run_id=RUN,
        created_at="2026-08-18T00:00:00Z",
        sources=[Source(**_source_stub())],
        evidence=[Evidence(**_evidence())],
        hypotheses=[
            Hypothesis(
                id="H1", run_id=RUN, text="X drives Y.",
                origin=HypothesisOrigin.FOUNDER, is_primary=True,
            )
        ],
        strategy_payload={"insights": [{"id": "I1"}]},
    )
    text = json.dumps(rec.model_dump(mode="json"))
    back = RunRecord.model_validate(json.loads(text))
    assert back == rec
    assert back.strategy_payload["insights"][0]["id"] == "I1"


def test_run_record_rejects_mismatched_run_id():
    """A record carrying a different run_id fails the envelope."""
    with pytest.raises(ValidationError):
        RunRecord(
            run_id=RUN,
            created_at="2026-08-18T00:00:00Z",
            hypotheses=[
                Hypothesis(
                    id="H1", run_id="other-run", text="X.",
                    origin=HypothesisOrigin.FOUNDER,
                )
            ],
        )


def test_run_record_empty_is_valid():
    """A run with no records yet is a valid envelope."""
    rec = RunRecord(run_id=RUN, created_at="2026-08-18T00:00:00Z")
    assert rec.sources == []
    assert rec.strategy_payload == {}
