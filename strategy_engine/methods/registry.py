"""Lightweight method registry: the static spec of each method.

The analytical router (Node 4) selects a small chain of methods to
test the registered hypotheses. Every method it can choose is
described here once, as static data. This is the "sheet before the
prompt" idea applied to methods: the fixed properties of a method
-- how it runs, what artifact it produces, what to fall back to --
belong to the method itself, not to any single run, so they live
in code and never come from the model.

Division of labour. Code owns everything in this file: the stable
method_id, its family, its execution mode, the shape of artifact
it yields, and its fallback. The model owns only the per-run
reasoning the router writes around these facts (why this method
fits this hypothesis, what evidence and data it will need). That
split keeps the choice explainable and the static facts
reproducible: the same method_id always resolves to the same mode
and artifact, so a downstream node can rely on them.

Scope. This is the Sprint 3 stub: a handful of methods with just
the fields the router needs to build an executable chain. The full
registry interface (input requirements, output schema, confidence
rules, executor binding, and the rest) and the method executors
themselves are a later batch. This file is designed to grow into
that: fields are added, none are renamed.

Execution modes. A small closed vocabulary describing how a method
runs, so a later executor batch can dispatch on it:

* structured_analysis -- a framework applied to evidence to yield
  a structured artifact (Value Chain, JTBD, PESTLE, Competition).
* quantitative_model -- a numeric model over inputs (Unit
  Economics).
* decision_analysis -- a multi-option scoring method (MCDA).
* forecast_lite -- a bounded, baseline-first projection.
* scenario_foresight -- structured what-if scenarios, no point
  prediction.

forecast_lite and scenario_foresight are registered so the router
can route forward-looking hypotheses without inventing a mode; the
executors for them arrive with the later batch.
"""

from __future__ import annotations

from typing import Any

# Closed vocabulary of execution modes. A method's mode must be one
# of these; the router validates against this set and fails loud on
# anything else, so a typo cannot reach a downstream executor.
EXECUTION_MODES = frozenset(
    {
        "structured_analysis",
        "quantitative_model",
        "decision_analysis",
        "forecast_lite",
        "scenario_foresight",
    }
)


# The stub registry. Each entry is the static spec of one method.
# Keys are stable method_ids in snake_case; a downstream node
# resolves a chain item back to this spec by its method_id.
#
# fallback is the method_id to try when this method's inputs are
# insufficient. It must itself be a key in this registry; the
# module check below enforces that at import time.
METHOD_REGISTRY: dict[str, dict[str, Any]] = {
    "value_chain": {
        "name": "Value Chain Analysis",
        "family": "customer_value",
        "execution_mode": "structured_analysis",
        "expected_artifact": "weak_link_map",
        "fallback": "jtbd",
    },
    "jtbd": {
        "name": "Jobs-to-be-Done",
        "family": "customer_value",
        "execution_mode": "structured_analysis",
        "expected_artifact": "job_map",
        "fallback": "value_chain",
    },
    "pestle": {
        "name": "PESTLE Analysis",
        "family": "macro_environment",
        "execution_mode": "structured_analysis",
        "expected_artifact": "macro_factor_grid",
        "fallback": "horizon_scanning",
    },
    "horizon_scanning": {
        "name": "Horizon Scanning",
        "family": "foresight",
        "execution_mode": "scenario_foresight",
        "expected_artifact": "signal_scan",
        "fallback": "pestle",
    },
    "competitive_landscape": {
        "name": "Competitive Landscape Mapping",
        "family": "competition",
        "execution_mode": "structured_analysis",
        "expected_artifact": "competitor_map",
        "fallback": "value_chain",
    },
    "unit_economics": {
        "name": "Unit Economics",
        "family": "economics",
        "execution_mode": "quantitative_model",
        "expected_artifact": "contribution_margin_table",
        "fallback": "sensitivity_analysis",
    },
    "sensitivity_analysis": {
        "name": "Sensitivity Analysis",
        "family": "economics",
        "execution_mode": "quantitative_model",
        "expected_artifact": "sensitivity_table",
        "fallback": "unit_economics",
    },
    "mcda": {
        "name": "Multi-Criteria Decision Analysis",
        "family": "decision",
        "execution_mode": "decision_analysis",
        "expected_artifact": "weighted_option_matrix",
        "fallback": "sensitivity_analysis",
    },
}


def get_method(method_id: str) -> dict[str, Any]:
    """Return one method's static spec or fail loud.

    A router that asks for an unknown method_id has a bug -- the id
    should come from this registry in the first place -- so a miss
    raises rather than returning a default.
    """
    spec = METHOD_REGISTRY.get(method_id)
    if spec is None:
        known = ", ".join(sorted(METHOD_REGISTRY))
        raise KeyError(
            f"unknown method_id {method_id!r}; known: {known}"
        )
    return spec


def is_known_method(method_id: str) -> bool:
    """True when method_id is registered."""
    return method_id in METHOD_REGISTRY


def _check_registry_integrity() -> None:
    """Validate the table at import time, so a bad edit fails loud.

    Every method must declare a mode in the closed vocabulary and a
    fallback that is itself a registered method. Catching this at
    import means a typo in this file surfaces immediately, not on
    the first run that happens to route through the bad entry.
    """
    for method_id, spec in METHOD_REGISTRY.items():
        mode = spec.get("execution_mode")
        if mode not in EXECUTION_MODES:
            allowed = ", ".join(sorted(EXECUTION_MODES))
            raise ValueError(
                f"method {method_id!r} has execution_mode "
                f"{mode!r}; must be one of: {allowed}"
            )
        fallback = spec.get("fallback")
        if fallback is not None and fallback not in METHOD_REGISTRY:
            raise ValueError(
                f"method {method_id!r} has fallback {fallback!r} "
                f"which is not a registered method"
            )
        for required in ("name", "family", "expected_artifact"):
            if not str(spec.get(required, "")).strip():
                raise ValueError(
                    f"method {method_id!r} is missing required "
                    f"field {required!r}"
                )


_check_registry_integrity()
