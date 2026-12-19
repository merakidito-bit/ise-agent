"""Typed models for the evidence-ledger records.

The engine keeps its durable domain records -- sources, evidence,
and hypotheses -- in the evidence-ledger database. Those records
are stored as JSON payloads (see ``core/db.py``), so nothing at
the database layer checks their shape. These Pydantic models are
that check. A node builds a record through the matching model, so
a malformed record fails when it is created, not many nodes later
when it is finally read back.

Validation happens twice by design: once at build time, when a
node constructs the object, and once at persistence time, when
the memory node re-validates before writing. Building at the
source is the cheaper of the two -- the offending node is named in
the traceback instead of a bad record travelling the whole
pipeline before it is caught.

Partial-fill fields. A source is created by the research node with
only acquisition data (url, title, lineage tags) and enriched
later by the validation node (authority tier, date, re-citation
reference). Fields the later node fills are optional, so the same
model validates a record at both stages.

State versus these models. The graph state carries these records
as plain dicts, not model instances. A node validates with a
model, then calls ``model_dump`` to store a dict in state; the
kernel state schema is unchanged. The run envelope ``RunRecord``
is what the memory node serialises to JSON.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Confidence(str, Enum):
    """Categorical confidence. No numeric scores anywhere."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class EvidenceClass(str, Enum):
    """How a claim bears on its target hypothesis."""

    SUPPORT = "SUPPORT"
    CONTRADICT = "CONTRADICT"
    NEUTRAL = "NEUTRAL"


class HypothesisStatus(str, Enum):
    """Lifecycle of a hypothesis, kept apart from confidence.

    New hypotheses start UNTESTED; the validation node moves them
    to one of the other three based on evidence.
    """

    UNTESTED = "UNTESTED"
    SUPPORTED = "SUPPORTED"
    REFUTED = "REFUTED"
    INCONCLUSIVE = "INCONCLUSIVE"


class HypothesisOrigin(str, Enum):
    """Where a hypothesis came from; drives adjudication.

    A founder hypothesis is a belief to falsify; an agent one is a
    working hypothesis to refine; a counter targets the primary.
    """

    FOUNDER = "FOUNDER"
    AGENT = "AGENT"
    COUNTER = "COUNTER"


class AuthorityTier(str, Enum):
    """Source authority band, A (highest) to F (lowest)."""

    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"
    F = "F"


# Shared strictness: reject unknown fields so a typo in a record
# fails loud instead of being silently dropped. Enum members are
# kept as enums in memory; ``model_dump(mode="json")`` turns them
# into their string values for storage.
_STRICT = ConfigDict(extra="forbid", use_enum_values=False)


class Source(BaseModel):
    """One acquired source, tagged with its research lineage.

    Created by the research node with acquisition and lineage
    fields. The enrichment fields (authority tier, date,
    re-citation reference) are filled later by the validation
    node, so they are optional here.
    """

    model_config = _STRICT

    id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    # Acquisition, set by the research node.
    url: str = Field(min_length=1)
    title: str = Field(min_length=1)
    # Lineage tags, set by the research node: why this was fetched.
    query: str = Field(min_length=1)
    method_id: str = Field(min_length=1)
    target_hypothesis_id: str = Field(min_length=1)
    # Enrichment, set later by the validation node.
    authority_tier: AuthorityTier | None = None
    published_date: str | None = None
    primary_source_ref: str | None = None
    # The source text itself, captured at acquisition. Preserved so
    # a claim stays verifiable even if the live URL later changes or
    # disappears (link rot); provenance is the URL, verifiability is
    # this excerpt.
    excerpt: str | None = None
    notes: str | None = None


class Evidence(BaseModel):
    """A claim linking one source to one hypothesis.

    This link is the unit that turns a source into evidence: a
    source becomes evidence only once a claim from it supports or
    contradicts a specific hypothesis.
    """

    model_config = _STRICT

    id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    source_ref: str = Field(min_length=1)
    hypothesis_ref: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    evidence_class: EvidenceClass
    # Set by the validation node when it scores the source.
    evidence_confidence: Confidence | None = None
    # Context axes used to tell contradiction from difference.
    geography: str | None = None
    segment: str | None = None
    methodology: str | None = None
    notes: str | None = None


class Hypothesis(BaseModel):
    """A single testable claim tracked through the run.

    Derived hypotheses (agent, counter) must record the parent
    they came from, so their lineage is never lost. A blind-spot
    category only makes sense for an agent hypothesis.
    """

    model_config = _STRICT

    id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    origin: HypothesisOrigin
    parent_ref: str | None = None
    status: HypothesisStatus = HypothesisStatus.UNTESTED
    is_primary: bool = False
    blind_spot_category: str | None = None
    is_investigate_selected: bool = False
    # Set by the validation node.
    hypothesis_confidence: Confidence | None = None

    @model_validator(mode="after")
    def _check_lineage(self) -> "Hypothesis":
        """Enforce per-object lineage rules at build time.

        Agent and counter hypotheses must name a parent; a
        blind-spot category belongs only to an agent hypothesis.
        """
        derived = {HypothesisOrigin.AGENT, HypothesisOrigin.COUNTER}
        if self.origin in derived and not (self.parent_ref or ""):
            raise ValueError(
                f"{self.origin.value} hypothesis requires a "
                f"non-empty parent_ref"
            )
        if (
            self.blind_spot_category is not None
            and self.origin is not HypothesisOrigin.AGENT
        ):
            raise ValueError(
                "blind_spot_category is only valid for an AGENT "
                "hypothesis"
            )
        return self


class RunRecord(BaseModel):
    """The per-run envelope the memory node persists.

    Holds the typed core records for one run plus a free-form
    strategy payload for the higher-level objects (insights,
    reasoning chains, thesis before/after, next action) that are
    kept as JSON for now and typed later. The validator enforces
    the minimum needed for later retrieval: every held record
    shares the envelope's run_id and carries a stable id (the
    model already requires a non-empty id).
    """

    model_config = _STRICT

    run_id: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    sources: list[Source] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    strategy_payload: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_run_ids(self) -> "RunRecord":
        """Every held record must share the envelope's run_id."""
        groups = (
            ("sources", self.sources),
            ("evidence", self.evidence),
            ("hypotheses", self.hypotheses),
        )
        for name, group in groups:
            for rec in group:
                if rec.run_id != self.run_id:
                    raise ValueError(
                        f"{name} record {rec.id!r} has run_id "
                        f"{rec.run_id!r}, expected {self.run_id!r}"
                    )
        return self
