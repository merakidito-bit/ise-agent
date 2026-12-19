# ISE — Intelligence Strategy Engine

A **9-node LangGraph agent** that takes a business question or a stated
hypothesis and turns it into a structured, *challenged* strategy
foundation — then stops at a human decision gate. Built for Turing
College AI-Engineering Sprint 3.

Instead of answering, ISE argues with the thesis first: it frames the
decision, decomposes it into testable claims, generates blind spots and
a counter-hypothesis, routes and executes analytical methods over graded
evidence, adjudicates the thesis claim by claim, and hands back a
decision report for a human **Approve / Request more / Reject** call —
then persists the run as strategy memory.

![ISE — paused at the human decision gate](docs/ise-paused.png)

> **Demo research mode.** This build uses a placeholder research
> fetcher, so sources are structural stubs, not empirical proof. The
> reasoning, method execution, lineage, and human-in-the-loop flow are
> fully exercised; the report is labelled accordingly. Live research is
> a single fetcher swap (see below).

---

## Why it exists, and who it's for

Strategic decisions fail in two opposite ways: they rest on an
**unchallenged assumption**, or they sprawl into analysis that never says
what would change the call. A single LLM prompt makes both worse — it
returns a confident answer with no exposed assumptions, no competing
explanations, and no falsification conditions.

ISE is for the people who own those decisions — founders, strategy leads,
market-entry and product owners — facing questions like *which market to
enter first*, *which model to validate*, *is this problem actually real*,
or *which assumption carries the most risk*. It does not make the
decision. It builds the challenged, traceable foundation needed to make
it deliberately.

---

## What makes it an agent (not a single LLM call)

- A stateful **LangGraph** graph of nine nodes with a bounded research
  loop and **two human-in-the-loop interrupts** — an orchestrated agent,
  not a one-shot prompt.
- **Code owns structure and integrity; the model owns bounded
  reasoning.** Deterministic code owns IDs, state, validation,
  sufficiency, confidence, numeric guards, persistence, and integrity
  checks. The LLM reasons only over evidence the code has recorded.
- **Tool use / function calling** is where the agent reaches outside
  itself: the analytical methods it selects and executes, and the
  research fetcher (isolated behind one swap point).
- Every material conclusion is traceable:
  `source → claim → hypothesis → method result → insight → thesis`.

---

## The two human gates + the live UI

The Streamlit app streams the graph as it runs:

- **Left sidebar — read-only monitor.** Node states (done / running /
  paused / pending), a live "what's happening now" card, and a running
  token + cost meter. It cannot mutate the run.
- **Main window — where you act.** Guided input, the strategy report,
  the decision, and the report download.

The run pauses at two gates, both in the main window:

1. **Confirm what we're testing (G1).** On a *question* run, Node 1
   proposes candidate working theses; you pick one or write your own.
   A *hypothesis* run skips this — you already stated the thesis.
2. **Your decision (HITL).** After synthesis the report is shown and the
   run pauses for **Approve / Request more / Reject**. *Request more*
   sends a targeted uncertainty back into the research loop; the others
   persist the run. You can download a self-contained HTML report here.

---

## Example runs

- **Question mode — "I'm not sure yet."** Enter a decision question
  (e.g. *"Should first entry prioritise B2B over D2C?"*), a short
  context, and the impact / reversibility. ISE reframes it into candidate
  theses at G1; you confirm one; it builds the foundation.
- **Hypothesis mode — "I already have a belief."** Give the affected
  party, core problem, and key assumption. ISE skips G1, challenges the
  thesis, and pauses with the report.
- **Request more.** At the decision gate, pick or write an open
  uncertainty; the progress restarts from *Gathering evidence* and
  returns an updated report.

---

## Architecture (nine nodes)

1. `decision_context` — frame the decision; classify question vs thesis;
   confirm the working thesis with the human (G1).
2. `entry_discovery` — entry / discovery lens (a structural pass-through
   in this build).
3. `hypothesis_engine` — decompose the thesis into atomic claims;
   generate blind spots and a counter-hypothesis.
4. `analytical_router` — select an executable analytical method chain.
5. `research_execution` — acquire bounded sources (placeholder fetcher).
6. `evidence_validation` — sources → claims → evidence; score; detect
   contradictions; compute sufficiency (drives the research loop).
7. `thesis_synthesis` — execute methods; derive insights and foresight;
   adjudicate and transform the thesis; build the decision report.
8. `decision_human_review` — human Approve / Request more / Reject.
9. `memory_output` — persist evidence and strategy memory.

The graph, both interrupts, and the bounded loop are wired in
`strategy_engine/graph.py`.

### File structure

```
.
├── app.py                             Streamlit shell: streams the graph, renders monitor + report
├── strategy_engine/
│   ├── graph.py                       nine-node StateGraph: wiring, both interrupts, research loop
│   ├── state.py                       shared EngineState + reducers
│   ├── report.py                      deterministic report model (code owns every number)
│   ├── report_html.py                 report -> styled HTML (on-screen + self-contained download)
│   ├── ui_monitor.py                  pure sidebar-monitor logic (statuses, rows, step labels)
│   ├── core/
│   │   ├── llm.py                     single LLM gateway: OpenRouter call + token/cost + audit
│   │   ├── db.py                      SQLite connections: checkpointer DB + evidence ledger
│   │   ├── numeric_guard.py           deterministic guard: no ungrounded number reaches the report
│   │   └── prompt_rules.py            shared prompt clauses reused across generative nodes
│   ├── nodes/
│   │   ├── decision_context.py        Node 1  frame decision; question vs thesis; G1 confirm
│   │   ├── entry_discovery.py         Node 2  entry / discovery lens (structural pass-through)
│   │   ├── hypothesis_engine.py       Node 3  atomic claims; blind spots + counter-hypothesis
│   │   ├── analytical_router.py       Node 4  select an executable method chain
│   │   ├── research_execution.py      Node 5  acquire bounded sources (placeholder = swap point)
│   │   ├── evidence_validation.py     Node 6  claims / evidence / contradiction / sufficiency loop
│   │   ├── thesis_synthesis.py        Node 7  methods; insights + foresight; adjudicate; report
│   │   ├── decision_human_review.py   Node 8  HITL gate: Approve / Request more / Reject
│   │   └── memory_output.py           Node 9  persist evidence + strategy memory (long-term)
│   ├── methods/
│   │   ├── registry.py                static spec of each analytical method (router picks here)
│   │   └── executors/                 per-method executors (extension point)
│   └── models/
│       └── ledger.py                  typed evidence-ledger records (sources, evidence, hypotheses)
├── tests/                             pytest suite: graph, nodes, report, HTML, monitor, ledger, HITL
└── env.example                        copy to .env
```

---

## Robustness & error handling

- **Fail-loud integrity gates.** An insight with unresolved references or
  a missing required field is rejected, not rendered as a finding.
- **Numeric guard.** A number can't reach the report unless it came from
  founder input, grounded evidence, or a deterministic calculation on
  grounded data.
- **One corrective retry, then loud.** A recoverable model-formatting
  slip triggers one corrective re-call; a persistent violation still
  fails loud.
- **Bounded research loop.** Low sufficiency and *Request more* route
  back through research a limited number of times, so the loop always
  terminates.
- **Resume exactly where it paused.** The checkpointer persists both
  interrupts across restarts.
- **Warnings fail CI.** The suite runs under `-W error`.

---

## Safety & honesty

- Secrets stay out of the repo — all keys live in a git-ignored `.env`.
- The sidebar is read-only; the user acts only in the main window.
- Placeholder research is visibly labelled, so a demo run can't be
  mistaken for empirical validation.
- Evidence and analytical plausibility are reported separately, so a
  thesis can read "plausible" while still "unvalidated".
- The model can recommend, but it cannot approve its own thesis — the
  human decision is always final.

---

## Quickstart

```bash
uv sync                              # install into .venv
cp env.example .env                  # then fill in your keys
uv run streamlit run app.py
```

`.env` (git-ignored) needs at least `OPENROUTER_API_KEY`. LangSmith and
the research key are optional — see `env.example`.

---

## Testing

```bash
uv run pytest               # full suite
uv run pytest -q -W error   # warnings promoted to errors (must stay clean)
```

The suite covers the graph wiring, both HITL round-trips through the
Streamlit shell (via `AppTest`), the report model and its HTML rendering,
the sidebar-monitor logic, the ledger, the numeric guard, and each node.

---

## Sprint 3 optional requirements implemented

- **Short- & long-term memory.** The LangGraph **SqliteSaver**
  checkpointer persists each paused run so an interrupt resumes exactly
  where it stopped; **Node 9** bakes the finished run into durable
  strategy memory in the evidence ledger.
- **Token & cost accounting.** A single LLM gateway
  (`strategy_engine/core/llm.py`) records tokens and estimated USD cost
  per call and keeps a live running total, shown in the sidebar.
- **LangSmith tracing.** With `LANGSMITH_TRACING=true` and a key, every
  gateway call is traced; with no key it's a clean no-op.
- **Human-in-the-loop control.** Two interrupts keep a human responsible
  for both the working thesis and the final decision.

---

## Placeholder → live research (one swap point)

Research is isolated behind a single function so a real search API drops
in without touching the loop, tagging, or tests:

1. In `strategy_engine/nodes/research_execution.py`, replace
   `_fetch_sources(query)` with a live search call that returns source
   records carrying at least `url` and `title`.
2. Flip `RESEARCH_MODE = "PLACEHOLDER"` to `"LIVE"` in the same file.

Downstream the report stops labelling itself demo and its citations
become real once evidence is grounded in live sources.

---

## Stack

LangGraph · Streamlit · SQLite (SqliteSaver + evidence ledger) ·
Pydantic · OpenRouter (via the OpenAI SDK) · LangSmith · `uv` · pytest.
