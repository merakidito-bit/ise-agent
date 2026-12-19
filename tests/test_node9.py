"""Tests for Node 9 (memory_output).

Three things are under test: the source projection (dropping
acquisition mechanics, promoting the raw snippet to a durable
excerpt), the run-envelope assembly and its fail-loud guarantees,
and the persist / skip behaviour of the node against a real ledger
connection and against none.

Run with: uv run pytest tests/test_node9.py -v
"""

from __future__ import annotations

from typing import Any

import pytest

from strategy_engine.core import db
from strategy_engine.models.ledger import RunRecord
from strategy_engine.nodes.memory_output import (
    _build_run_record,
    _project_source,
    memory_output,
)

RUN = "run-node9-001"


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path


def _raw_source(**over: Any) -> dict[str, Any]:
    """A state source as the research node leaves it (with mechanics)."""
    base = dict(
        id="S1",
        run_id=RUN,
        url="https://example.com/a",
        title="A report on premium pricing",
        query="premium pricing evidence",
        method_id="value_chain",
        target_hypothesis_id="H1",
        # acquisition mechanics the strict model forbids:
        slot="spine",
        research_iteration=1,
        raw_snippet="Buyers in this segment paid a 20% premium.",
    )
    base.update(over)
    return base


def _founder_hypothesis() -> dict[str, Any]:
    return {
        "id": "H1",
        "run_id": RUN,
        "text": "buyers will pay a premium",
        "origin": "FOUNDER",
        "is_primary": True,
    }


def _finished_state(**over: Any) -> dict[str, Any]:
    state = {
        "run_id": RUN,
        "sources": [_raw_source()],
        "evidence": [],
        "hypotheses": [_founder_hypothesis()],
        "human_decision": {"choice": "approve", "request_target": None},
        "decision_context": {"assumption": "premium wins"},
        "entry_mode": "thesis",
        "insights": [{"id": "I1", "text": "some insight"}],
        "thesis_candidate": {"thesis_status": "INCONCLUSIVE"},
        "strategic_options": [{"direction": "CONTINUE"}],
        "contradictions": [],
        "validation": {"enough_hint": False},
        "audit_log": [{"node": "decision_human_review"}],
    }
    state.update(over)
    return state


# -- source projection ---------------------------------------


def test_projection_drops_acquisition_mechanics():
    src = _project_source(_raw_source())
    dumped = src.model_dump()
    assert "slot" not in dumped
    assert "research_iteration" not in dumped
    assert "raw_snippet" not in dumped


def test_projection_promotes_snippet_to_excerpt():
    src = _project_source(_raw_source())
    assert src.excerpt == "Buyers in this segment paid a 20% premium."


def test_projection_keeps_provenance_fields():
    src = _project_source(_raw_source())
    assert src.url == "https://example.com/a"
    assert src.query == "premium pricing evidence"
    assert src.target_hypothesis_id == "H1"


def test_projection_does_not_overwrite_existing_excerpt():
    raw = _raw_source(excerpt="curated excerpt")
    src = _project_source(raw)
    assert src.excerpt == "curated excerpt"


def test_projection_fails_loud_on_missing_url():
    raw = _raw_source()
    del raw["url"]
    with pytest.raises(Exception):  # pydantic ValidationError
        _project_source(raw)


# -- run-record assembly -------------------------------------


def test_run_record_curates_the_strategy_payload():
    rec = _build_run_record(_finished_state())
    payload = rec.strategy_payload
    # curated reasoning objects are in the payload
    assert "insights" in payload
    assert "human_decision" in payload
    assert "thesis_candidate" in payload
    # typed core records are NOT duplicated into the payload
    assert "sources" not in payload
    assert "evidence" not in payload
    assert "hypotheses" not in payload


def test_run_record_carries_typed_core_records():
    rec = _build_run_record(_finished_state())
    assert len(rec.sources) == 1
    assert len(rec.hypotheses) == 1
    assert rec.sources[0].excerpt  # snippet survived as excerpt


def test_run_record_fails_loud_without_run_id():
    state = _finished_state(run_id="")
    with pytest.raises(RuntimeError):
        _build_run_record(state)


def test_run_record_fails_loud_on_cross_run_source():
    # a source stamped with a different run_id must not slip in
    bad = _raw_source(run_id="run-OTHER")
    state = _finished_state(sources=[bad])
    with pytest.raises(Exception):  # RunRecord validator
        _build_run_record(state)


# -- persist / skip behaviour --------------------------------


def test_skips_persist_with_no_ledger():
    out = memory_output(_finished_state(), ledger_conn=None)
    entry = out["audit_log"][0]
    assert entry["persisted"] is False
    assert entry["choice"] == "approve"


def test_persists_and_round_trips(data_dir):
    conn = db.get_ledger_connection(data_dir=data_dir)
    out = memory_output(_finished_state(), ledger_conn=conn)
    assert out["audit_log"][0]["persisted"] is True

    stored = db.load_run_record(conn, RUN)
    assert stored is not None
    # the stored envelope re-validates as a RunRecord
    rec = RunRecord.model_validate(stored)
    assert rec.run_id == RUN
    assert rec.sources[0].excerpt  # excerpt persisted durably
    conn.close()


def test_reject_persists_too(data_dir):
    conn = db.get_ledger_connection(data_dir=data_dir)
    state = _finished_state(
        human_decision={"choice": "reject", "request_target": None}
    )
    out = memory_output(state, ledger_conn=conn)
    assert out["audit_log"][0]["persisted"] is True
    assert out["audit_log"][0]["choice"] == "reject"
    assert db.load_run_record(conn, RUN) is not None
    conn.close()


def test_persisting_same_run_twice_overwrites(data_dir):
    conn = db.get_ledger_connection(data_dir=data_dir)
    memory_output(_finished_state(), ledger_conn=conn)
    # a request-more loop can re-persist the same run; must not raise
    memory_output(_finished_state(), ledger_conn=conn)
    rows = conn.execute(
        "SELECT COUNT(*) FROM runs WHERE run_id = ?", (RUN,)
    ).fetchone()
    assert rows[0] == 1
    conn.close()
