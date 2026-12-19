"""Pure logic for the left-sidebar run monitor.

The Streamlit shell streams the graph and drives a read-only monitor
on the left: a vertical list of the pipeline steps, each showing
done / running / pending / paused. This module owns the mapping and
the status maths so the shell only draws what these functions return.

Two things live here, both pure and testable without Streamlit:

* ``monitor_rows`` -- the ordered display rows a run shows. Internal
  node ids never surface; each row carries a plain-language label.
  The dormant discovery node is hidden, and the first human gate
  (confirm-the-thesis) appears only on a question run, since a
  thesis run never pauses there.
* ``derive_statuses`` -- given which nodes have completed, whether a
  gate is paused, and whether the run has finished, it returns the
  status of every row. The shell re-renders from this on each stream
  chunk and on each rerun, so the monitor is always consistent.

Keeping this out of the shell means the monitor's behaviour is
covered by plain unit tests, not by driving the whole app.
"""

from __future__ import annotations

from typing import Any

# Plain-language display labels for the visible pipeline nodes, in
# run order. The dormant discovery node is intentionally absent. Two
# gate rows are inserted by ``monitor_rows`` at their real positions.
_PROCESS_LABELS: dict[str, str] = {
    "decision_context": "Framing your question",
    "hypothesis_engine": "Building hypotheses & challenges",
    "analytical_router": "Choosing analysis methods",
    "research_execution": "Gathering evidence",
    "evidence_validation": "Validating evidence",
    "thesis_synthesis": "Synthesizing the strategy",
    "memory_output": "Saving to memory",
}

# Gate row keys are sentinels, not node ids: the first gate lives
# inside Node 1 (confirm the working thesis) and the second is the
# real human-review node surfaced as a decision gate.
G1_KEY = "__g1__"
HITL_KEY = "__hitl__"

_G1_LABEL = "Confirm what we're testing"
_HITL_LABEL = "Your decision"

# One-line "what this step is doing", shown under the running node so a
# long step never reads as a frozen screen. Plain language, no ids.
STEP_DESCRIPTIONS: dict[str, str] = {
    "decision_context": "Turning your question into a precise, "
    "testable decision frame.",
    "hypothesis_engine": "Generating hypotheses, counter-hypotheses, "
    "and blind spots to test.",
    "analytical_router": "Selecting the analytical methods that fit "
    "each hypothesis.",
    "research_execution": "Acquiring and scoring sources for each "
    "hypothesis, collapsing repeats.",
    "evidence_validation": "Checking each claim against the evidence "
    "and flagging contradictions.",
    "thesis_synthesis": "Turning validated evidence into insights and "
    "a revised thesis.",
    "memory_output": "Saving the run, its lineage, and your decision "
    "to durable memory.",
}


def step_description(key: str) -> str:
    """Return the plain-language 'what it's doing' line for a node."""
    return STEP_DESCRIPTIONS.get(key, "")

# Status vocabulary the shell maps to dot + card styling.
DONE = "done"
RUNNING = "running"
PENDING = "pending"
PAUSED = "paused"


def monitor_rows(entry_mode: str) -> list[dict[str, str]]:
    """Return the ordered monitor rows for a run.

    Each row is ``{"key", "label", "kind"}`` where ``kind`` is
    ``"process"`` or ``"gate"``. The confirm-the-thesis gate is
    included only when ``entry_mode`` is ``"question"``; a thesis run
    never pauses there, so listing it would show a step that never
    activates.
    """
    rows: list[dict[str, str]] = [
        {
            "key": "decision_context",
            "label": _PROCESS_LABELS["decision_context"],
            "kind": "process",
        }
    ]
    if entry_mode == "question":
        rows.append(
            {"key": G1_KEY, "label": _G1_LABEL, "kind": "gate"}
        )
    for key in (
        "hypothesis_engine",
        "analytical_router",
        "research_execution",
        "evidence_validation",
        "thesis_synthesis",
    ):
        rows.append(
            {"key": key, "label": _PROCESS_LABELS[key], "kind": "process"}
        )
    rows.append({"key": HITL_KEY, "label": _HITL_LABEL, "kind": "gate"})
    rows.append(
        {
            "key": "memory_output",
            "label": _PROCESS_LABELS["memory_output"],
            "kind": "process",
        }
    )
    return rows


def derive_statuses(
    entry_mode: str,
    completed: set[str] | list[str],
    gate: str | None,
    finished: bool,
) -> dict[str, str]:
    """Compute the status of every monitor row.

    ``completed`` is the set of internal node names whose stream
    update has arrived. ``gate`` is ``None`` while the engine runs,
    ``"G1"`` when paused to confirm the thesis, or ``"HITL"`` when
    paused for the human decision. ``finished`` is true once the run
    reaches the end (memory saved).

    Rules, in one place so the sidebar never contradicts itself:

    * a process row is ``done`` once its node has streamed; the first
      not-yet-done process row is ``running`` while the engine is
      moving (no gate, not finished), everything after it ``pending``;
    * the confirm gate is ``done`` once Node 1 completes (it only
      completes after the human confirms), ``paused`` while at G1,
      else ``pending``;
    * the decision gate is ``paused`` at HITL, ``done`` once the run
      finishes, else ``pending``;
    * while paused at G1, the framing row shows ``running`` because
      Node 1 is mid-flight (paused inside itself), not finished.
    """
    completed = set(completed)
    rows = monitor_rows(entry_mode)
    proc_keys = [r["key"] for r in rows if r["kind"] == "process"]

    running_key: str | None = None
    if gate is None and not finished:
        for key in proc_keys:
            if key not in completed:
                running_key = key
                break

    status: dict[str, str] = {}
    for row in rows:
        key, kind = row["key"], row["kind"]
        if kind == "gate":
            if key == G1_KEY:
                if "decision_context" in completed:
                    status[key] = DONE
                elif gate == "G1":
                    status[key] = PAUSED
                else:
                    status[key] = PENDING
            else:  # HITL gate
                if gate == "HITL":
                    status[key] = PAUSED
                elif finished or "memory_output" in completed:
                    status[key] = DONE
                else:
                    status[key] = PENDING
        else:  # process row
            if key in completed:
                status[key] = DONE
            elif gate == "G1" and key == "decision_context":
                # Framing produced the candidate theses; while the human
                # confirms at the gate, framing reads as done, not running.
                status[key] = DONE
            elif key == running_key:
                status[key] = RUNNING
            else:
                status[key] = PENDING
    return status


def gate_of_chunk(chunk: dict[str, Any]) -> str | None:
    """Return the gate a stream chunk pauses at, or ``None``.

    An ``updates`` stream yields ``{"__interrupt__": [Interrupt,...]}``
    at a pause; the first interrupt's ``value`` is the payload dict the
    node passed, carrying a ``gate`` discriminator (``"G1"`` /
    ``"HITL"``). A normal node chunk has no ``__interrupt__`` key and
    returns ``None``.
    """
    pending = chunk.get("__interrupt__")
    if not pending:
        return None
    first = pending[0]
    value = getattr(first, "value", first)
    if isinstance(value, dict):
        return value.get("gate")
    return None


def interrupt_payload(chunk: dict[str, Any]) -> dict[str, Any] | None:
    """Return the payload dict an interrupt chunk carries, else None."""
    pending = chunk.get("__interrupt__")
    if not pending:
        return None
    first = pending[0]
    value = getattr(first, "value", first)
    return value if isinstance(value, dict) else None
