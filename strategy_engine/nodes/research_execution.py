"""Node 5: acquire sources for the method chain, nothing more.

This node runs the bounded research loop. For each method in the
chain it builds a query from the method and its target hypothesis,
fetches candidate sources, and writes them to state tagged with
their lineage -- the query, the method, and the hypothesis they
were fetched to test. It stops there. It does not score sources,
detect re-citation, extract claims, or decide sufficiency; all of
that is Node 6. Keeping acquisition and evaluation in separate
nodes is what lets a source become evidence only once a claim from
it bears on a hypothesis, instead of a fetched page counting as
evidence by itself.

The fetcher is a single swap point. ``_fetch_sources`` is the one
function that produces raw results for a query. In this build it
returns deterministic stubs so the loop, the bound, and the
lineage tagging can be tested without a network call or an API
key. Replacing it with a real search call (Tavily, Bing, and so
on) is a one-function change: the rest of the node -- query
building, lineage tagging, the loop counter, spine-versus-blind-
spot handling -- is unchanged, because it only ever sees the
normalised result shape the fetcher returns.

Loop bound and what re-runs. The research plan caps the loop at a
small number of passes; the graph's enough-gate loops back here
until Node 6 is satisfied or the cap is hit. On a loop-back only
the spine methods are re-researched: the spine drives the
decision, and the one blind spot is investigated once on the first
pass, so re-fetching it would spend the bounded budget on a
hypothesis that does not move the decision. The loop counter is
set explicitly to ``current + 1`` and never auto-incremented, so
the gate can read it to bound the loop.
"""

from __future__ import annotations

from typing import Any

# How many stub sources to emit per query in this build. Small on
# purpose: enough to exercise the source->claim->hypothesis
# mapping in Node 6 without bloating state. The real fetcher will
# set its own count.
_STUB_SOURCES_PER_QUERY = 2


def research_execution(state: dict[str, Any]) -> dict[str, Any]:
    """Acquire sources for the current pass of the research loop.

    Reads the method chain and the research plan, builds one query
    per method to research this pass, fetches sources for each, and
    returns them tagged with lineage plus the bumped loop counter.
    On the first pass every method is researched; on a loop-back
    only the spine methods are, since the blind spot is a one-shot
    investigation.
    """
    chain = list(state.get("method_chain") or [])
    if not chain:
        raise RuntimeError(
            "Node 5: no method_chain to research; Node 4 must run "
            "first"
        )

    iteration = state.get("research_iteration", 0) + 1
    first_pass = iteration == 1

    run_id = str(state.get("run_id") or "").strip()
    methods = _methods_to_research(chain, first_pass)
    hyp_text = _hypothesis_text(state)

    new_sources: list[dict[str, Any]] = []
    per_method: list[dict[str, Any]] = []
    for item in methods:
        query = _build_query(item, hyp_text)
        raw = _fetch_sources(query)
        tagged = _tag_sources(raw, query, item, iteration, run_id)
        new_sources.extend(tagged)
        per_method.append(
            {
                "method_id": item["method_id"],
                "target_hypothesis_id": item["target_hypothesis_id"],
                "query": query,
                "source_count": len(tagged),
            }
        )

    audit = {
        "node": "research_execution",
        "iteration": iteration,
        "first_pass": first_pass,
        "methods_researched": [m["method_id"] for m in methods],
        "sources_acquired": len(new_sources),
        "per_method": per_method,
    }

    return {
        "research_iteration": iteration,
        "research_mode": RESEARCH_MODE,
        "sources": new_sources,
        "audit_log": [audit],
    }


# -- Loop scope -----------------------------------------------


def _methods_to_research(
    chain: list[dict[str, Any]], first_pass: bool
) -> list[dict[str, Any]]:
    """Pick which chain methods this pass researches.

    First pass researches everything (spine and the one blind
    spot). A loop-back researches the spine only: the blind spot is
    investigated once and the bounded budget stays on the
    decision-critical spine.
    """
    if first_pass:
        return chain
    return [item for item in chain if item.get("slot") == "spine"]


# -- Query building (deterministic; no LLM) -------------------


def _build_query(item: dict[str, Any], hyp_text: str) -> str:
    """Compose a search query from the method and its hypothesis.

    Deterministic by design: the same chain item and hypothesis
    always yield the same query, so lineage is stable and the run
    is reproducible. No model call -- Node 4 already decided what to
    look at; this node only turns that decision into a query
    string.
    """
    name = item.get("name") or item.get("method_id", "")
    focus = hyp_text.get(item["target_hypothesis_id"], "")
    if focus:
        return f"{name}: evidence on whether {focus}"
    return f"{name}: supporting and contradicting evidence"


def _hypothesis_text(state: dict[str, Any]) -> dict[str, str]:
    """Map hypothesis id -> text for query focus and lineage.

    Node 4 tags each chain item with a target_hypothesis_id; the
    text behind that id lives in the register, so build a small
    lookup once rather than scanning the register per method.
    """
    out: dict[str, str] = {}
    for h in state.get("hypotheses") or []:
        hid = h.get("id")
        if hid:
            out[hid] = str(h.get("text", "")).strip()
    return out


# -- Fetcher: the single swap point ---------------------------

# The research mode this build runs in. The stub fetcher below is
# not real evidence, so the run is PLACEHOLDER: downstream must not
# treat acquired text as empirical support, and the report labels
# itself a structural demo rather than an empirically validated
# result. Whoever swaps in the real fetcher flips this to "LIVE" in
# the same change.
RESEARCH_MODE = "PLACEHOLDER"


def _fetch_sources(query: str) -> list[dict[str, Any]]:
    """Return raw candidate sources for a query.

    THIS IS THE ONE FUNCTION TO REPLACE with a real search call.
    It must return a list of dicts each carrying at least ``url``
    and ``title``; any extra keys are passed through untouched.
    Everything else in this node depends only on that shape, so a
    real fetcher drops in here without touching the loop, the
    tagging, or the tests' structure.

    In this build it returns deterministic stubs derived from the
    query, so the bounded loop and lineage tagging are testable
    with no network and no API key.
    """
    return [
        {
            "url": f"https://stub.local/{i}?q={_slug(query)}",
            "title": f"Stub source {i} for {query[:60]}",
            "raw_snippet": (
                f"Placeholder result {i}. Real fetcher replaces "
                f"this function."
            ),
        }
        for i in range(1, _STUB_SOURCES_PER_QUERY + 1)
    ]


def _slug(text: str) -> str:
    """Compact, url-safe stub slug from a query string."""
    return "-".join(text.lower().split())[:40]


# -- Lineage tagging ------------------------------------------


def _tag_sources(
    raw: list[dict[str, Any]],
    query: str,
    item: dict[str, Any],
    iteration: int,
    run_id: str = "",
) -> list[dict[str, Any]]:
    """Attach acquisition and lineage tags to raw fetch results.

    Each source records why it was fetched: the query, the method,
    and the target hypothesis. These tags are what Node 6 uses to
    map a source's claims onto the right hypothesis, and what keeps
    blind-spot evidence from mixing with spine evidence. The
    enrichment fields (authority tier, date, re-citation ref) are
    left unset here; Node 6 fills them. The run id, when the run
    has one, is stamped on so the source is self-describing about
    which run it belongs to.
    """
    tagged: list[dict[str, Any]] = []
    for n, src in enumerate(raw, start=1):
        url = str(src.get("url", "")).strip()
        title = str(src.get("title", "")).strip()
        if not url or not title:
            continue
        sid = f"S{iteration}-{item['method_id']}-{n}"
        entry = {
            "id": sid,
            "url": url,
            "title": title,
            # Lineage: why this source was fetched.
            "query": query,
            "method_id": item["method_id"],
            "target_hypothesis_id": item["target_hypothesis_id"],
            "slot": item.get("slot"),
            "research_iteration": iteration,
            # Passthrough for the validation node.
            "raw_snippet": src.get("raw_snippet", ""),
        }
        if run_id:
            entry["run_id"] = run_id
        tagged.append(entry)
    return tagged
