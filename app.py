"""Streamlit shell for the Intelligence Strategy Engine (ISE).

The app is a small state machine. Streamlit re-runs this whole script
top to bottom on every interaction (like a PLC re-scanning its ladder
each cycle); anything that must survive a rerun lives in
``st.session_state`` (the retentive memory). ``session_state.phase``
holds the current position -- idle, paused at a gate, or done -- and
each rerun draws the panel for that phase.

Two regions, following the frozen design. The left ``st.sidebar`` is a
read-only run monitor: a vertical node panel that fills in live as the
graph streams, with per-node status and a running token/cost meter.
The main window carries all interaction -- guided input, the C-level
report, the human decision, and the report download.

Live progress comes from ``graph.stream(stream_mode="updates")``: each
chunk is ``{node_name: delta}`` as a node finishes, or an
``__interrupt__`` chunk carrying the gate the run paused at (G1 to
confirm the working thesis, HITL for the Approve / Request-more /
Reject decision). The merged final state is read back with
``graph.get_state(config).values`` since the stream returns deltas, not
the merged whole.
"""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command

from strategy_engine.core.db import (
    get_checkpointer,
    get_ledger_connection,
)
from strategy_engine.core.llm import format_usage, get_usage, reset_usage
from strategy_engine.graph import build_graph
from strategy_engine.report import build_c_level_report
from strategy_engine.report_html import (
    REPORT_CSS,
    build_download_html,
    render_report_html,
)
from strategy_engine.ui_monitor import (
    DONE,
    PAUSED,
    RUNNING,
    derive_statuses,
    gate_of_chunk,
    interrupt_payload,
    monitor_rows,
    step_description,
)

st.set_page_config(
    page_title="ISE \u2014 Intelligence Strategy Engine",
    layout="wide",
)

# -- Display labels. Stored values stay canonical: impact is
# LOW/MED/HIGH, reversibility is A/B/C; entry mode is question/thesis.
ENTRY_MODE_LABELS = {
    "question": "I only have a question",
    "thesis": "I already have a hypothesis",
}
IMPACT_LABELS = {
    "LOW": "Low \u2014 small test, easily corrected",
    "MED": "Med \u2014 meaningful effect on time, cost, or priorities",
    "HIGH": "High \u2014 market entry, major investment, or model",
}
REVERSIBILITY_LABELS = {
    "A": "A \u00b7 Reversible",
    "B": "B \u00b7 Reversible at some cost / loss",
    "C": "C \u00b7 Very hard to reverse",
}

# Chrome CSS: fonts, main width, sidebar monitor, button system. The
# report body styles live in REPORT_CSS (shared with the download).
CHROME_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"]{
  font-family:'Inter',system-ui,-apple-system,sans-serif;}
.block-container{max-width:920px;padding-top:3rem;}
[data-testid="stSidebar"]{background:var(--panel);}
[data-testid="stSidebar"] .block-container{padding-top:1rem;}

/* primary buttons filled green; others green outline */
.stButton>button, .stDownloadButton>button{
  border:1.5px solid var(--brand);color:var(--brand-ink);
  background:#fff;font-weight:600;border-radius:9px;}
.stButton>button:hover, .stDownloadButton>button:hover{
  background:var(--brand-wash);color:var(--brand-ink);}
.stButton>button[kind="primary"]{
  background:var(--brand);color:#fff;border-color:var(--brand);
  font-size:15px;font-weight:700;padding:9px 20px;}
.stButton>button[kind="primary"]:hover{
  background:#0DA271;color:#fff;}

/* stakes chips: grey when unselected, green wash when selected */
/* stakes chips: centered text, box size fixed so selecting never
   resizes the chip (padding forced identical for primary/secondary) */
[class*="st-key-imp_"] button,[class*="st-key-rev_"] button{
  border:1.5px solid var(--line)!important;background:#fff!important;
  color:var(--ink)!important;font-weight:500;font-size:14px;
  text-align:center!important;justify-content:center!important;
  padding:11px 14px!important;min-height:58px!important;
  align-items:center!important;}
[class*="st-key-imp_"] button[kind="primary"],
[class*="st-key-rev_"] button[kind="primary"]{
  border:1.5px solid var(--brand)!important;
  background:var(--brand-wash)!important;color:var(--brand-ink)!important;}
[class*="st-key-imp_"] button p,[class*="st-key-rev_"] button p{
  text-align:center!important;width:100%;margin:0;}
[class*="st-key-mode_"] button p{
  text-align:left!important;width:100%;margin:0;}

/* mode cards: radio dot (ring + inner) + bold title + smaller grey
   desc. Box size + padding forced so selected/unselected never differ
   and the radio never overlaps the text. */
[class*="st-key-mode_"] button{
  position:relative;border:1.5px solid var(--line)!important;
  background:#fff!important;color:var(--muted)!important;font-weight:400;
  font-size:12.5px;text-align:left!important;
  justify-content:flex-start!important;align-items:flex-start!important;
  min-height:82px!important;line-height:1.4;
  padding:14px 14px 14px 46px!important;}
[class*="st-key-mode_"] button::before{
  content:"";position:absolute;left:16px;top:16px;width:17px;height:17px;
  border-radius:50%;border:2px solid var(--pending);box-sizing:border-box;}
[class*="st-key-mode_"] button[kind="primary"]::before{
  border-color:var(--brand);}
[class*="st-key-mode_"] button[kind="primary"]::after{
  content:"";position:absolute;left:20.5px;top:20.5px;width:8px;
  height:8px;border-radius:50%;background:var(--brand);}
[class*="st-key-mode_"] button strong{
  color:var(--ink);font-size:16px;font-weight:700;display:block;
  margin-bottom:3px;}
[class*="st-key-mode_"] button[kind="primary"]{
  border:1.5px solid var(--brand)!important;
  background:var(--brand-wash)!important;}
[class*="st-key-mode_"] button[kind="primary"] strong{
  color:var(--brand-ink);}

/* Shared card look for G1 + request-more option buttons -- candidate
   cards AND the write-my-own card: border, a radio dot, green wash when
   selected. Left/centre alignment differs and is set separately below. */
[class*="st-key-g1cand_"] button,[class*="st-key-rtcand_"] button,
[class*="st-key-g1own_"] button,[class*="st-key-rtown_"] button{
  position:relative;border:1.5px solid var(--line)!important;
  background:#fff!important;color:var(--ink)!important;font-weight:400;
  line-height:1.45;min-height:0!important;
  padding:14px 16px 14px 44px!important;}
[class*="st-key-g1cand_"] button::before,[class*="st-key-rtcand_"] button::before,
[class*="st-key-g1own_"] button::before,[class*="st-key-rtown_"] button::before{
  content:"";position:absolute;left:15px;top:15px;width:17px;height:17px;
  border-radius:50%;border:2px solid var(--pending);box-sizing:border-box;}
[class*="st-key-g1cand_"] button[kind="primary"],
[class*="st-key-rtcand_"] button[kind="primary"],
[class*="st-key-g1own_"] button[kind="primary"],
[class*="st-key-rtown_"] button[kind="primary"]{
  border:1.5px solid var(--brand)!important;
  background:var(--brand-wash)!important;}
[class*="st-key-g1cand_"] button[kind="primary"]::before,
[class*="st-key-rtcand_"] button[kind="primary"]::before,
[class*="st-key-g1own_"] button[kind="primary"]::before,
[class*="st-key-rtown_"] button[kind="primary"]::before{
  border-color:var(--brand);}
[class*="st-key-g1cand_"] button[kind="primary"]::after,
[class*="st-key-rtcand_"] button[kind="primary"]::after,
[class*="st-key-g1own_"] button[kind="primary"]::after,
[class*="st-key-rtown_"] button[kind="primary"]::after{
  content:"";position:absolute;left:19.5px;top:19.5px;width:8px;height:8px;
  border-radius:50%;background:var(--brand);}

/* Candidate cards: left-aligned title + detail. Streamlit centres the
   button's inner flex by default; force a left column layout on the
   button and left text on every descendant so a single-line title also
   sits flush-left. This is deliberately forceful to survive DOM changes. */
[class*="st-key-g1cand_"] button,[class*="st-key-rtcand_"] button{
  display:flex!important;flex-direction:column!important;
  align-items:flex-start!important;justify-content:flex-start!important;
  text-align:left!important;}
[class*="st-key-g1cand_"] button *,[class*="st-key-rtcand_"] button *{
  text-align:left!important;}
[class*="st-key-g1cand_"] button>div,[class*="st-key-rtcand_"] button>div,
[class*="st-key-g1cand_"] button [data-testid="stMarkdownContainer"],
[class*="st-key-rtcand_"] button [data-testid="stMarkdownContainer"]{
  width:100%!important;}
[class*="st-key-g1cand_"] button p,[class*="st-key-rtcand_"] button p{
  width:100%;margin:0;}
[class*="st-key-g1cand_"] button strong,[class*="st-key-rtcand_"] button strong{
  color:var(--ink);font-size:14.5px;font-weight:700;line-height:1.45;
  display:block;}
[class*="st-key-g1cand_"] button p:not(:first-child),
[class*="st-key-rtcand_"] button p:not(:first-child){
  font-size:12.5px;color:var(--muted);margin-top:9px;line-height:1.5;}
[class*="st-key-g1cand_"] button[kind="primary"] strong,
[class*="st-key-rtcand_"] button[kind="primary"] strong{
  color:var(--brand-ink);}

/* Write-my-own card: kept centred (founder preference). */
[class*="st-key-g1own_"] button,[class*="st-key-rtown_"] button{
  display:flex!important;flex-direction:column!important;
  align-items:center!important;justify-content:center!important;
  text-align:center!important;}
[class*="st-key-g1own_"] button *,[class*="st-key-rtown_"] button *{
  text-align:center!important;}
[class*="st-key-g1own_"] button>div,[class*="st-key-rtown_"] button>div,
[class*="st-key-g1own_"] button [data-testid="stMarkdownContainer"],
[class*="st-key-rtown_"] button [data-testid="stMarkdownContainer"]{
  width:100%!important;}
[class*="st-key-g1own_"] button strong,[class*="st-key-rtown_"] button strong{
  color:var(--ink);font-size:14.5px;font-weight:700;}
[class*="st-key-g1own_"] button[kind="primary"] strong,
[class*="st-key-rtown_"] button[kind="primary"] strong{
  color:var(--brand-ink);}

/* Action buttons (Start analysis / Confirm / Send / Back) share one
   size + label scale so they read as one family. Streamlit puts the
   label in an inner <p>, so the size is set on `button p`. */
[class*="st-key-start_"] button,[class*="st-key-act_"] button{
  padding:12px 26px!important;border-radius:11px!important;}
[class*="st-key-start_"] button p,[class*="st-key-act_"] button p{
  font-size:18px!important;font-weight:700!important;}

/* what's happening now — folded into the sidebar, under the progress
   list (mock 06). Shown only while a node is running. */
.ise-mon .hhwrap{margin-top:16px;}
.ise-mon .hhlbl{font-size:11px;font-weight:700;color:var(--muted);
  text-transform:uppercase;letter-spacing:0.07em;margin-bottom:8px;}
.ise-mon .hh{border:1px solid var(--line);border-radius:12px;
  background:#fff;padding:13px 14px;}
.ise-mon .hh .hht{font-family:'Space Grotesk',sans-serif;font-size:14.5px;
  font-weight:700;color:var(--ink);}
.ise-mon .hh .hhd{font-size:12.5px;color:var(--muted);margin-top:6px;
  line-height:1.5;}
.ise-mon .hh .hhchips{display:flex;flex-wrap:wrap;gap:6px;margin-top:11px;
  padding-top:11px;border-top:1px dashed var(--line);}
.ise-mon .hh .hhguide{display:flex;gap:8px;align-items:flex-start;
  margin-top:11px;background:var(--warn-wash);border:1px solid var(--warn-border);
  border-radius:9px;padding:9px 11px;}
.ise-mon .hh .hhguide .gdot{width:8px;height:8px;border-radius:50%;
  background:var(--warn);flex:0 0 auto;margin-top:4px;}
.ise-mon .hh .hhguide .gt{font-size:12px;color:var(--warn-ink);
  line-height:1.5;}

/* sidebar monitor */
.ise-mon .cap{font-size:12px;color:var(--muted);margin:0 0 12px;
  line-height:1.4;}
.ise-mon .snode{display:flex;gap:10px;align-items:flex-start;}
.ise-mon .srail{display:flex;flex-direction:column;align-items:center;
  width:20px;flex:0 0 auto;}
.ise-mon .sdot{width:20px;height:20px;border-radius:50%;
  display:flex;align-items:center;justify-content:center;
  background:#fff;flex:0 0 auto;z-index:1;font-size:11px;}
.ise-mon .sconn{width:2px;flex:1 1 auto;min-height:14px;
  background:var(--line);margin:1px 0;}
.ise-mon .snode:last-child .sconn{display:none;}
.ise-mon .sbody{padding-bottom:10px;}
.ise-mon .sname{font-size:14px;font-weight:600;line-height:1.35;
  color:var(--ink);}
.ise-mon .smeta{font-size:12px;color:var(--muted);}
/* injected headings: reserve line-box so Space Grotesk ascenders and
   the pause glyph are never clipped at the top of a markdown block */
.ise-h{font-family:'Space Grotesk',sans-serif;font-weight:700;
  line-height:1.4;padding-top:4px;display:block;}
.ise-h1{font-size:20px;color:var(--brand-ink);}
.ise-sub{color:var(--muted);}
.ise-mon .done .sdot{background:var(--brand);color:#fff;}
.ise-mon .done .sconn{background:var(--brand);}
.ise-mon .running .sdot{background:var(--brand-wash);
  border:2px solid var(--brand);}
.ise-mon .running .sname{color:var(--brand-ink);font-weight:700;}
.ise-mon .pending .sdot{background:#fff;border:2px solid var(--pending);}
.ise-mon .pending .sname{color:var(--muted);}
/* gate rows are only highlighted when actually paused, not on idle */
.ise-mon .paused .sdot{background:var(--brand-wash);
  border:2px solid var(--brand);}
.ise-mon .paused .sname{color:var(--brand-ink);font-weight:700;}
.ise-mon .pill{display:inline-block;margin-top:3px;font-size:10px;
  font-weight:700;color:#fff;background:var(--brand);border-radius:5px;
  padding:2px 7px;}
.ise-mon .blink{width:9px;height:9px;border-radius:50%;
  background:var(--brand);animation:iseblink 1.2s ease-in-out infinite;}
@keyframes iseblink{0%,100%{opacity:1;transform:scale(1);}
  50%{opacity:.3;transform:scale(.7);}}
@media(prefers-reduced-motion:reduce){.ise-mon .blink{animation:none;}}
.ise-mon .tok{font-size:11px;color:var(--muted);background:#fff;
  border:1px solid var(--line);border-radius:6px;padding:2px 7px;
  font-variant-numeric:tabular-nums;}

/* decision options: the button IS the card (title + description in one),
   styled like the G1 candidate cards -- a radio dot on the left and a
   green wash on hover -- so the UI is consistent. Click runs the choice
   (no separate confirm step). All three equal weight and same height. */
[class*="st-key-dec_"] button{
  position:relative;border:1.5px solid var(--brand)!important;
  background:#fff!important;color:var(--ink)!important;text-align:left!important;
  justify-content:flex-start!important;align-items:flex-start!important;
  min-height:132px!important;padding:15px 16px 15px 44px!important;
  line-height:1.45;}
[class*="st-key-dec_"] button::before{
  content:"";position:absolute;left:15px;top:17px;width:17px;height:17px;
  border-radius:50%;border:2px solid var(--pending);box-sizing:border-box;}
[class*="st-key-dec_"] button:hover{background:var(--brand-wash)!important;}
[class*="st-key-dec_"] button:hover::before{border-color:var(--brand);}
[class*="st-key-dec_"] button:hover::after{
  content:"";position:absolute;left:19.5px;top:21.5px;width:8px;height:8px;
  border-radius:50%;background:var(--brand);}
[class*="st-key-dec_"] button [data-testid="stMarkdownContainer"]{
  width:100%;text-align:left!important;}
[class*="st-key-dec_"] button p{text-align:left!important;width:100%;margin:0;}
[class*="st-key-dec_"] button strong{
  display:block;color:var(--brand-ink);font-size:15px;font-weight:700;
  margin-bottom:7px;}
[class*="st-key-dec_"] button p:not(:first-child){
  font-size:12.5px;color:var(--muted);line-height:1.45;}
.ise-demo-guide{background:var(--warn-wash);border:1px solid var(--warn-border);
  border-radius:10px;padding:11px 13px;color:var(--warn-ink);font-size:13px;}

/* done / completion screen */
.ise-done .head{display:flex;align-items:center;gap:12px;margin:2px 0 4px;}
.ise-done .check{width:38px;height:38px;border-radius:50%;background:var(--brand);
  display:flex;align-items:center;justify-content:center;flex:0 0 auto;}
.ise-done .htxt{font-family:'Space Grotesk',sans-serif;font-size:22px;
  font-weight:700;color:var(--ink);line-height:1.2;}
.ise-done .badge{display:inline-block;font-size:11px;font-weight:700;
  border-radius:6px;padding:3px 10px;text-transform:uppercase;
  letter-spacing:0.04em;margin-left:2px;}
.ise-done .badge.approve{color:var(--brand-ink);background:var(--brand-wash);
  border:1px solid var(--brand-border);}
.ise-done .badge.reject{color:var(--warn-ink);background:var(--warn-wash);
  border:1px solid var(--warn-border);}
.ise-done .card{border:1px solid var(--line);border-radius:12px;
  padding:15px 17px;margin-top:14px;background:#fff;}
.ise-done .k{font-size:11px;font-weight:700;color:var(--muted);
  text-transform:uppercase;letter-spacing:0.05em;margin-bottom:5px;}
.ise-done .summary{font-size:14.5px;line-height:1.55;color:var(--ink);}
.ise-done .journey{display:flex;flex-wrap:wrap;gap:6px;align-items:center;}
.ise-done .jchip{font-size:12px;color:var(--brand-ink);background:var(--brand-wash);
  border:1px solid var(--brand-border);border-radius:7px;padding:3px 9px;}
.ise-done .jsep{color:var(--pending);font-size:12px;}
"""


@st.cache_resource
def get_graph() -> Any:
    """Build and cache the compiled graph once per server process.

    ``cache_resource`` keeps one graph (and the SqliteSaver's
    connection, opened with ``check_same_thread=False``) alive across
    the many reruns Streamlit triggers, instead of reopening the
    database on every interaction. The ledger connection is opened the
    same way and injected so Node 9 can persist finished runs.
    """
    saver, _conn = get_checkpointer()
    ledger_conn = get_ledger_connection()
    return build_graph(saver, ledger_conn)


graph = get_graph()

# -- Session state: the retentive memory that survives reruns --------
ss = st.session_state
# phase: idle | awaiting_g1 | awaiting_review |
# awaiting_request_target | done
ss.setdefault("phase", "idle")
ss.setdefault("thread_id", None)          # names the paused run
ss.setdefault("entry_mode", "question")   # question -> G1 fires
ss.setdefault("interrupt_payload", None)  # the current gate's payload
ss.setdefault("final_state", None)        # merged state once done
ss.setdefault("completed", set())         # internal node names streamed
ss.setdefault("gate", None)               # None | "G1" | "HITL"
ss.setdefault("finished", False)          # run reached the end
ss.setdefault("merged_state", None)       # get_state values at a pause
ss.setdefault("running", False)           # True while a leg is streaming
ss.setdefault("pending_resume", None)     # resume value held over a rerun
ss.setdefault("impact", "MED")            # D28 stakes (founder-owned)
ss.setdefault("reversibility", "A")


def run_config() -> dict[str, Any]:
    """LangGraph config that pins all calls to this run's thread."""
    return {"configurable": {"thread_id": ss.thread_id}}


def _merged_state() -> dict[str, Any]:
    """The merged run state (stream returns deltas, not the whole)."""
    try:
        return dict(graph.get_state(run_config()).values)
    except Exception:
        return {}


def _statuses() -> dict[str, str]:
    """Current monitor statuses for the run's rows.

    Before a run starts the panel previews every step as pending; once
    a run is under way the statuses come from the stream progress.
    """
    if ss.phase == "idle" and not ss.running:
        return {r["key"]: "pending" for r in monitor_rows(ss.entry_mode)}
    return derive_statuses(
        ss.entry_mode, ss.completed, ss.gate, ss.finished
    )


def _monitor_html(statuses: dict[str, str]) -> str:
    """Build the sidebar monitor as one HTML block from statuses."""
    rows = monitor_rows(ss.entry_mode)
    out = ['<div class="ise-mon">']
    if ss.phase == "idle":
        cap = (
            "The steps ISE will run once you start. "
            "You'll be asked to decide at two points."
        )
    else:
        cap = (
            "Read-only \u2014 tracks where you are. "
            "You act in the main window."
        )
    out.append(f'<div class="cap">{cap}</div>')
    for row in rows:
        state = statuses.get(row["key"], "pending")
        gate = " gaterow" if row["kind"] == "gate" else ""
        if state == DONE:
            dot = "\u2713"
            meta = ""
        elif state == RUNNING:
            # The running node stays compact here; its plain-language
            # detail is shown in the "what's happening now" card below.
            dot = '<span class="blink"></span>'
            meta = '<div class="smeta">running\u2026</div>'
        elif state == PAUSED:
            dot = "\u23f8"
            meta = '<span class="pill">\u23f8 PAUSED \u2014 SEE MAIN \u2192</span>'
        else:
            dot = ""
            meta = '<div class="smeta">waiting</div>'
        out.append(
            f'<div class="snode {state}{gate}"><div class="srail">'
            f'<div class="sdot">{dot}</div><div class="sconn"></div></div>'
            f'<div class="sbody"><div class="sname">{row["label"]}</div>'
            f"{meta}</div></div>"
        )

    # "What's happening now": always rendered under the progress list so
    # the area never disappears. The running node comes from the actual
    # statuses, NOT ss.phase -- during a thesis run's first leg ss.phase
    # stays "idle", so a phase guard here wrongly hid the running node and
    # the card froze on "Not started yet". On a real idle preview every
    # row is pending, so this is None and the idle message shows.
    running_row = next(
        (r for r in rows if statuses.get(r["key"]) == RUNNING), None
    )
    out.append(_happening_card_html(running_row, get_usage()))
    out.append("</div>")
    return "".join(out)


def _happening_card_html(
    running_row: dict[str, str] | None, usage: dict[str, Any]
) -> str:
    """Build the always-present 'what's happening now' card.

    Lives inside the sidebar monitor, under the progress list, and is
    shown in every phase so the area never goes blank:
    * running -- the current node's name, description, and a guide note;
    * at a gate -- points the user to the main window;
    * idle -- invites the user to start;
    * done -- confirms the run was saved.
    Cumulative usage chips ride inside the card. It deliberately shows no
    live per-node progress count: with ``stream_mode="updates"`` the
    shell only regains control at node boundaries, so an in-node counter
    could not advance honestly here.
    """
    chips = ""
    if usage.get("calls"):
        chips = (
            '<div class="hhchips">'
            f'<span class="tok">{int(usage["calls"])} calls</span>'
            f'<span class="tok">{int(usage["total_tokens"])} tok</span>'
            f'<span class="tok">${usage["cost_usd"]:.2f}</span></div>'
        )
    guide_html = ""
    if running_row is not None:
        title = running_row["label"]
        desc = step_description(running_row["key"])
        guide = (
            "This step can take a little while. You don't need to do "
            "anything yet \u2014 ISE will pause and ask you to decide "
            "once the strategy is ready."
        )
        guide_html = (
            '<div class="hhguide"><span class="gdot"></span>'
            f'<div class="gt">{guide}</div></div>'
        )
    elif ss.phase in (
        "awaiting_g1",
        "awaiting_review",
        "awaiting_request_target",
    ):
        title = "Paused for you"
        desc = "Your input is needed in the main window \u2192"
    elif ss.phase == "done":
        title = "Run complete"
        desc = "Saved to durable memory \u2014 retrievable for later."
    else:  # idle
        title = "Not started yet"
        desc = (
            "Press \u201cStart analysis\u201d to begin. Live progress "
            "will show here as each step runs."
        )
    return (
        '<div class="hhwrap"><div class="hhlbl">What\u2019s happening '
        'now</div><div class="hh">'
        f'<div class="hht">{title}</div>'
        f'<div class="hhd">{desc}</div>'
        f"{chips}{guide_html}"
        "</div></div>"
    )


def _refresh_monitor(ph: Any) -> None:
    """Redraw the sidebar monitor placeholder from current state."""
    ph.markdown(_monitor_html(_statuses()), unsafe_allow_html=True)


def _run_stream(payload: Any, ph: Any) -> None:
    """Stream the graph, driving the monitor, until a pause or the end.

    ``payload`` is the initial input dict or a ``Command(resume=...)``.
    Each ``updates`` chunk is either ``{node_name: delta}`` -- mark the
    node done and advance the monitor -- or an ``__interrupt__`` chunk,
    at which point we record the gate, stash its payload, and hand off
    to the matching main-window panel. The sidebar monitor is redrawn on
    every chunk; it carries the "what's happening now" card for the
    running node, so no separate main-window placeholder is needed. If
    the stream ends with no interrupt the run has finished: read the
    merged state and settle.
    """
    ss.running = True
    # Clear the gate we're resuming from. Otherwise derive_statuses keeps
    # treating the run as paused and marks no node "running", so nothing
    # blinks and the happening card can't find the current step.
    ss.gate = None
    _refresh_monitor(ph)  # show the first node as running before we block
    for chunk in graph.stream(
        payload, run_config(), stream_mode="updates"
    ):
        gate = gate_of_chunk(chunk)
        if gate is not None:
            ss.gate = gate
            ss.interrupt_payload = interrupt_payload(chunk) or {}
            if gate == "G1":
                ss.phase = "awaiting_g1"
            else:
                ss.phase = "awaiting_review"
                ss.merged_state = _merged_state()
            ss.running = False
            _refresh_monitor(ph)
            return
        for node_name in chunk:
            ss.completed.add(node_name)
        _refresh_monitor(ph)

    ss.finished = True
    ss.gate = None
    ss.merged_state = _merged_state()
    ss.final_state = ss.merged_state
    ss.phase = "done"
    ss.running = False
    _refresh_monitor(ph)


def _start_run(decision_context: dict[str, Any], ph: Any) -> None:
    """Mint a fresh run and stream the first leg from idle input."""
    ss.thread_id = f"run-{uuid.uuid4().hex[:8]}"
    ss.completed = set()
    ss.gate = None
    ss.finished = False
    ss.merged_state = None
    reset_usage()
    _run_stream({"decision_context": decision_context}, ph)


def reset() -> None:
    """Clear the run so a fresh decision can start from idle."""
    ss.phase = "idle"
    ss.thread_id = None
    ss.interrupt_payload = None
    ss.final_state = None
    ss.completed = set()
    ss.gate = None
    ss.finished = False
    ss.merged_state = None
    ss.download_html = None
    ss.download_name = None
    ss.g1_choice = None
    ss.rt_choice = None
    ss.pending_resume = None


def _problem_line() -> str:
    """A short problem statement for the report header, from state."""
    dc = (ss.merged_state or {}).get("decision_context", {})
    return (
        dc.get("question")
        or dc.get("problem")
        or dc.get("assumption")
        or ""
    )


def guided_field(label: str, sub: str, placeholder: str, key: str) -> str:
    """Render a labelled text field with a caption and example."""
    st.markdown(f"**{label}**")
    if sub:
        st.caption(sub)
    return st.text_area(
        label,
        placeholder=placeholder,
        label_visibility="collapsed",
        key=key,
    )


def stakes_selectors() -> tuple[str, str]:
    """Render impact and reversibility as green selectable chips.

    Founder-owned (never the LLM). The choice is held in session state
    so the chips survive reruns; returns the canonical codes (impact
    LOW/MED/HIGH, reversibility A/B/C).
    """
    st.markdown(
        "**How much does this decision affect the company?**"
    )
    for _col, _code in zip(st.columns(3), ["LOW", "MED", "HIGH"]):
        _sel = ss.impact == _code
        _head, _, _tail = IMPACT_LABELS[_code].partition(" \u2014 ")
        _label = f"**{_head}** \u2014 {_tail}" if _tail else f"**{_head}**"
        if _col.button(
            _label,
            key=f"imp_{_code}",
            use_container_width=True,
            type="primary" if _sel else "secondary",
        ):
            ss.impact = _code
            st.rerun()
    st.markdown(
        "**If the decision is wrong, how easily can you reverse it?**"
    )
    for _col, _code in zip(st.columns(3), ["A", "B", "C"]):
        _sel = ss.reversibility == _code
        _head, _, _tail = REVERSIBILITY_LABELS[_code].partition(" \u00b7 ")
        _label = f"**{_head}** \u2014 {_tail}" if _tail else f"**{_head}**"
        if _col.button(
            _label,
            key=f"rev_{_code}",
            use_container_width=True,
            type="primary" if _sel else "secondary",
        ):
            ss.reversibility = _code
            st.rerun()
    return ss.impact, ss.reversibility


def _decision_buttons(ph: Any) -> None:
    """Draw the three human-choice options as the buttons themselves.

    Each option is one clickable card (title + description merged into
    the button label), all the same height and equal weight, so it is
    obvious what to click -- no separate card sitting above a button.
    """
    specs = [
        (
            "Approve",
            "Adopt the revised thesis & next action as the current "
            "working strategy. Not permanent truth or launch authorization.",
            "dec_approve",
        ),
        (
            "Request more",
            "Do not adopt yet \u2014 send a targeted research question "
            "back into the loop before deciding.",
            "dec_request",
        ),
        (
            "Reject",
            "Do not adopt. The run, its reasoning, and blind spots are "
            "preserved as rejected learning.",
            "dec_reject",
        ),
    ]
    clicked = None
    for col, (title, desc, key) in zip(st.columns(3), specs):
        if col.button(
            f"**{title}**\n\n{desc}",
            key=key,
            use_container_width=True,
        ):
            clicked = key
    if clicked == "dec_approve":
        ss.pending_resume = "approve"
        ss.phase = "resolving"
        st.rerun()
    elif clicked == "dec_request":
        ss.phase = "awaiting_request_target"
        st.rerun()
    elif clicked == "dec_reject":
        ss.pending_resume = "reject"
        ss.phase = "resolving"
        st.rerun()


# ====================================================================
# CSS + sidebar monitor (drawn every rerun, updated live during a run)
# ====================================================================
st.markdown(
    f"<style>{REPORT_CSS}{CHROME_CSS}</style>", unsafe_allow_html=True
)

with st.sidebar:
    st.markdown(
        '<div style="display:flex;align-items:center;'
        'justify-content:flex-start;gap:8px;margin-bottom:2px;">'
        '<img alt="ISE" '
        'style="width:34px;height:19px;display:block;flex:0 0 auto;" '
        'src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzNiIgaGVpZ2h0PSIyMCIgdmlld0JveD0iMCAwIDQwIDIyIiBmaWxsPSJub25lIj48cGF0aCBkPSJNMTEgMTFjMC00LjQgMy03LjUgNi40LTcuNSAyLjMgMCAzLjggMS40IDUuNiAzLjlsLjkgMS4yTTI5IDExYzAgNC40LTMgNy41LTYuNCA3LjUtMi4zIDAtMy44LTEuNC01LjYtMy45bC0uOS0xLjIiIHN0cm9rZT0iIzEwQjk4MSIgc3Ryb2tlLXdpZHRoPSIyLjQiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPjxwYXRoIGQ9Ik0yOSAxMWMwLTQuNC0zLTcuNS02LjQtNy41LTIuMyAwLTMuOCAxLjQtNS42IDMuOU0xMSAxMWMwIDQuNCAzIDcuNSA2LjQgNy41IDIuMyAwIDMuOC0xLjQgNS42LTMuOSIgc3Ryb2tlPSIjMTBCOTgxIiBzdHJva2Utd2lkdGg9IjIuNCIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBvcGFjaXR5PSIwLjQ1Ii8+PC9zdmc+"/>'
        '<span style="font-family:Space Grotesk,'
        'sans-serif;font-weight:700;font-size:26px;color:#14261E;'
        'letter-spacing:-0.01em;line-height:1.2;">ISE</span></div>'
        '<div style="font-size:12px;color:#6B7B74;margin-bottom:14px;">'
        "Intelligence Strategy Engine</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="font-size:12px;font-weight:700;color:#6B7B74;'
        "text-transform:uppercase;letter-spacing:0.07em;"
        'margin-bottom:8px;">Run progress</div>',
        unsafe_allow_html=True,
    )
    monitor_ph = st.empty()
    _refresh_monitor(monitor_ph)

# ====================================================================
# MAIN WINDOW
# ====================================================================

# -- IDLE: guided input panel + Start analysis -----------------------
if ss.phase == "idle":
    st.markdown(
        '<div style="font-family:Space Grotesk,sans-serif;font-size:26px;'
        'font-weight:700;">What should we work on?</div>'
        '<div style="color:#6B7B74;margin:6px 0 4px;">Bring a business '
        "question or a hypothesis. ISE builds a structured, challenged "
        "strategy foundation \u2014 then pauses for your decision.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ise-demo-guide" style="margin:14px 0;">'
        '<span style="color:#F97316;font-weight:700;">\u24d8</span> '
        "For now, ISE works from placeholder sources \u2014 the reasoning "
        "is real, but the findings aren't backed by verified evidence "
        "yet. Live research fills that in.</div>",
        unsafe_allow_html=True,
    )

    _entry_desc = {
        "question": "You're not sure yet \u2014 let ISE frame the "
        "working thesis with you.",
        "thesis": "You have a belief to test \u2014 structure it and "
        "let ISE challenge it.",
    }
    _mcols = st.columns(2)
    for _col, _mode in zip(_mcols, ["question", "thesis"]):
        _sel = ss.entry_mode == _mode
        if _col.button(
            f"**{ENTRY_MODE_LABELS[_mode]}**\n\n{_entry_desc[_mode]}",
            key=f"mode_{_mode}",
            use_container_width=True,
            type="primary" if _sel else "secondary",
        ):
            ss.entry_mode = _mode
            st.rerun()
    entry_mode = ss.entry_mode

    if entry_mode == "question":
        question = guided_field(
            "What do you want to judge or decide?",
            "",
            "e.g. Should we make mid-market retailers our first B2B "
            "entry segment, or start with large chains?",
            key="q_question",
        )
        context = guided_field(
            "Why does this matter now? (context)",
            "Briefly note the current situation, constraints, trigger, "
            "or decision timing.",
            "e.g. We must pick a first pilot market within 3 months and "
            "decide which segment to validate first.",
            key="q_context",
        )
        st.markdown(
            '<div class="ise-demo-guide" style="margin:6px 0 4px;">'
            '<span style="color:#F97316;font-weight:700;">\u24d8</span> '
            "The affected party, core problem, and key assumption "
            "are confirmed right after you start \u2014 at the "
            "<b>\u201cConfirm what we're testing\u201d</b> step, once ISE "
            "proposes candidates. You won't need them now.</div>",
            unsafe_allow_html=True,
        )
        impact, reversibility = stakes_selectors()

        if st.button(
            "Start analysis", type="primary", key="start_q"
        ):
            if not question.strip():
                st.error("Please enter a question first.")
            else:
                _start_run(
                    {
                        "hint_mode": "question",
                        "question": question.strip(),
                        "context": context.strip(),
                        "impact": impact,
                        "reversibility": reversibility,
                    },
                    monitor_ph,
                )
                st.rerun()

    else:  # thesis mode
        st.subheader("Structure your hypothesis")
        affected_party = guided_field(
            "Who actually experiences this problem? "
            "(customer, partner, or your own company)",
            "Name the person, team, or organization directly affected "
            "by the problem.",
            "e.g. Procurement managers at mid-market regional buyers",
            key="t_affected",
        )
        problem = guided_field(
            "What do you think their core problem is?",
            "",
            "e.g. They struggle to get reliable, repeatable supply of a "
            "critical input.",
            key="t_problem",
        )
        assumption = guided_field(
            "What key assumption makes this problem matter?",
            "State the core belief you currently hold as true but "
            "haven't yet verified.",
            "e.g. Buyers value reliable repeat supply more than a wider "
            "choice of suppliers.",
            key="t_assumption",
        )
        context = guided_field(
            "Why does this hypothesis matter now? (context)",
            "Note the current situation, constraints, or the decision "
            "tied to this hypothesis.",
            "e.g. Before choosing this segment as our first B2B wedge, "
            "we need to confirm the pain is strong enough to change "
            "buying behavior.",
            key="t_context",
        )
        impact, reversibility = stakes_selectors()

        if st.button(
            "Start analysis", type="primary", key="start_t"
        ):
            if not (
                affected_party.strip()
                and problem.strip()
                and assumption.strip()
            ):
                st.error(
                    "Please fill in the affected party, the problem, "
                    "and the assumption."
                )
            else:
                _start_run(
                    {
                        "hint_mode": "thesis",
                        "affected_party": affected_party.strip(),
                        "problem": problem.strip(),
                        "assumption": assumption.strip(),
                        "context": context.strip(),
                        "impact": impact,
                        "reversibility": reversibility,
                    },
                    monitor_ph,
                )
                st.rerun()

# -- AWAITING G1: pick a candidate thesis or write your own ----------
elif ss.phase == "awaiting_g1":
    payload = ss.interrupt_payload or {}
    candidates = payload.get("candidates", [])
    by_id = {c["id"]: c for c in candidates}
    options = [c["id"] for c in candidates] + ["custom"]
    # Selection is held in session state (no radio widget). Default to
    # the first candidate, and self-heal if a stale id survived a rerun.
    if ss.get("g1_choice") not in options:
        ss.g1_choice = options[0]
    choice = ss.g1_choice

    st.markdown(
        '<span class="ise-h ise-h1">\u23f8 Confirm what we\'re '
        "testing</span>"
        '<div class="ise-sub" style="margin:4px 0 10px;">Paused for your '
        "input \u2014 what should we investigate?</div>",
        unsafe_allow_html=True,
    )
    prompt = payload.get("prompt", "")
    if prompt:
        st.markdown(
            f'<div style="font-size:14.5px;margin:0 0 2px;">{prompt}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div style="font-weight:600;font-size:14px;margin:14px 0 8px;">'
        "Pick a candidate thesis or write your own</div>",
        unsafe_allow_html=True,
    )

    # Candidate cards. The selected card's affected-party / problem /
    # assumption are merged into the button label so the whole thing is a
    # single green box (not a card + a detached detail panel).
    for cand in candidates:
        sel = choice == cand["id"]
        label = f'**{cand["label"]}**'
        if sel:
            label += (
                f'\n\nAffected party \u2014 {cand.get("affected_party", "")}'
                f'\n\nProblem \u2014 {cand.get("problem", "")}'
                f'\n\nAssumption \u2014 {cand.get("assumption", "")}'
            )
        if st.button(
            label,
            key=f'g1cand_{cand["id"]}',
            use_container_width=True,
            type="primary" if sel else "secondary",
        ):
            ss.g1_choice = cand["id"]
            st.rerun()

    # Write-my-own card (last option); selecting it reveals the fields.
    # Its own key scope keeps it centred while candidates align left.
    sel_custom = choice == "custom"
    if st.button(
        "**\u270e Write my own**",
        key="g1own_custom",
        use_container_width=True,
        type="primary" if sel_custom else "secondary",
    ):
        ss.g1_choice = "custom"
        st.rerun()

    if choice != "custom":
        cand = by_id[choice]
        resume_value: dict[str, Any] = {
            "affected_party": cand.get("affected_party", ""),
            "problem": cand.get("problem", ""),
            "assumption": cand.get("assumption", ""),
            "source": "candidate",
        }
    else:
        affected = st.text_area(
            "Who actually experiences this problem?", key="g1_affected"
        )
        problem = st.text_area(
            "What is their core problem?", key="g1_problem"
        )
        assumption = st.text_area(
            "What key assumption makes it matter?", key="g1_assumption"
        )
        resume_value = {
            "affected_party": affected.strip(),
            "problem": problem.strip(),
            "assumption": assumption.strip(),
            "source": "free_text",
        }

    if st.button(
        "Confirm this thesis", type="primary", key="act_confirm"
    ):
        if not resume_value["assumption"]:
            st.error("Please pick a candidate or write your assumption.")
        else:
            # Framing already produced the candidates; mark it done so the
            # resume leg starts the progress at "Building hypotheses"
            # instead of briefly jumping back to a framing-running state.
            ss.completed.add("decision_context")
            _run_stream(Command(resume=resume_value), monitor_ph)
            st.rerun()

# -- AWAITING REVIEW: the Node 8 human decision gate -----------------
elif ss.phase == "awaiting_review":
    payload = ss.interrupt_payload or {}
    report = build_c_level_report(
        payload.get("brief") or {},
        payload.get("insights") or [],
        payload.get("blind_spots") or [],
        payload.get("counter") or "",
        payload.get("methods_used") or [],
    )
    problem = _problem_line()
    sources = (ss.merged_state or {}).get("sources") or []

    # Top bar: status + download (self-contained HTML, DEMO-labelled).
    top_l, top_r = st.columns([3, 1])
    top_l.markdown(
        '<div style="color:#6B7B74;font-size:13px;padding-top:12px;'
        'line-height:1.4;">'
        "Strategy foundation \u00b7 <b style=\"color:#14261E;\">ready "
        "for your decision</b></div>",
        unsafe_allow_html=True,
    )
    download_html = build_download_html(
        report,
        sources,
        problem=problem,
        run_id=ss.thread_id or "",
        created_at=(ss.merged_state or {})
        .get("thesis_candidate", {})
        .get("created_at", ""),
    )
    download_name = f"ise_report_{ss.thread_id or 'run'}.html"
    # Stash so the done screen can offer the same download after a
    # decision, without rebuilding the report from the final state.
    ss.download_html = download_html
    ss.download_name = download_name
    top_r.download_button(
        "\u2b07 Download report",
        data=download_html,
        file_name=download_name,
        mime="text/html",
        use_container_width=True,
    )

    # A plain-language heading above the report, mirroring the G1 gate, so
    # the user knows where they are and why the run paused before reading.
    st.markdown(
        '<span class="ise-h ise-h1">\u23f8 Paused for your decision</span>'
        '<div class="ise-sub" style="margin:4px 0 14px;">ISE has built the '
        "strategy foundation below and is now waiting for you. Read it "
        "through, then choose <b>Approve</b>, <b>Request more</b>, or "
        "<b>Reject</b> at the bottom. This sets the current working "
        "foundation \u2014 it is not a launch order.</div>",
        unsafe_allow_html=True,
    )

    # The C-level report, rendered in the frozen layout.
    st.markdown(
        render_report_html(report, problem=problem),
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown(
        '<span class="ise-h ise-h1" style="font-size:18px;">\u23f8 Your '
        "decision</span>"
        '<div class="ise-sub" style="font-size:13px;margin:4px 0 12px;">'
        "Choose how to proceed. This is not a launch order \u2014 it sets "
        "the current working foundation.</div>",
        unsafe_allow_html=True,
    )
    _decision_buttons(monitor_ph)

# -- AWAITING REQUEST TARGET: pick or write what to investigate ------
elif ss.phase == "awaiting_request_target":
    payload = ss.interrupt_payload or {}
    candidates = payload.get("request_more_candidates", [])
    by_ref = {c["ref"]: c for c in candidates}
    options = [c["ref"] for c in candidates] + ["custom"]
    if ss.get("rt_choice") not in options:
        ss.rt_choice = options[0]
    ref = ss.rt_choice

    st.markdown(
        '<span class="ise-h ise-h1">\u23f8 What should we '
        "investigate?</span>"
        '<div class="ise-sub" style="margin:4px 0 8px;">Pick an open '
        "question the engine surfaced, or write your own research "
        "target.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ise-demo-guide" style="margin:0 0 6px;">'
        '<span style="color:#F97316;font-weight:700;">\u24d8</span> '
        "The run stays paused at <b>\u201cYour decision\u201d</b> while "
        "ISE gathers more on this. When it returns, you'll see an "
        "updated strategy and can decide again.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="font-weight:600;font-size:14px;margin:14px 0 8px;">'
        "Pick an open question, or write your own target</div>",
        unsafe_allow_html=True,
    )

    def _target_label(cand: dict[str, Any]) -> str:
        return cand.get("target_uncertainty") or cand.get("claim", "")

    # Candidate cards; the selected card's detail is merged into the
    # button label so the whole thing is one green box.
    for cand in candidates:
        sel = ref == cand["ref"]
        label = f'**{_target_label(cand)}**'
        if sel:
            label += (
                "\n\nOpen question \u2014 "
                f'{cand.get("target_uncertainty", "")}'
            )
            if cand.get("claim"):
                label += f'\n\nTied to claim \u2014 {cand.get("claim", "")}'
            if cand.get("action"):
                label += (
                    f'\n\nSuggested action \u2014 {cand.get("action", "")}'
                )
        if st.button(
            label,
            key=f'rtcand_{cand["ref"]}',
            use_container_width=True,
            type="primary" if sel else "secondary",
        ):
            ss.rt_choice = cand["ref"]
            st.rerun()

    # Write-my-own target card; its own key scope keeps it centred.
    sel_custom = ref == "custom"
    if st.button(
        "**\u270e Write my own target**",
        key="rtown_custom",
        use_container_width=True,
        type="primary" if sel_custom else "secondary",
    ):
        ss.rt_choice = "custom"
        st.rerun()

    if ref != "custom":
        cand = by_ref[ref]
        request_target = {
            "target_uncertainty": cand.get("target_uncertainty", ""),
            "needed_evidence": "",
            "preferred_method": "",
            "why_it_matters": "",
        }
    else:
        uncertainty = st.text_area(
            "What uncertainty should the next pass reduce?",
            key="rt_uncertainty",
        )
        needed = st.text_area(
            "What evidence would settle it?", key="rt_evidence"
        )
        why = st.text_area(
            "Why does it matter to the decision?", key="rt_why"
        )
        request_target = {
            "target_uncertainty": uncertainty.strip(),
            "needed_evidence": needed.strip(),
            "preferred_method": "",
            "why_it_matters": why.strip(),
        }

    col_send, col_back = st.columns([1, 1])
    if col_send.button("Send request", type="primary", key="act_send"):
        if not request_target["target_uncertainty"]:
            st.error("Pick a target or describe one before sending.")
        else:
            # The research loop re-runs these nodes; drop them from the
            # completed set so the sidebar progress visibly restarts from
            # "Gathering evidence" instead of showing everything done.
            for _k in (
                "research_execution",
                "evidence_validation",
                "thesis_synthesis",
            ):
                ss.completed.discard(_k)
            ss.pending_resume = {
                "choice": "request_more",
                "request_target": request_target,
            }
            ss.phase = "resolving"
            st.rerun()
    if col_back.button("Back to report", key="act_back"):
        ss.phase = "awaiting_review"
        st.rerun()

# -- RESOLVING: run the stored decision resume on a clean screen -----
elif ss.phase == "resolving":
    st.markdown(
        '<span class="ise-h ise-h1">\u23f8 Working on your '
        "decision\u2026</span>"
        '<div class="ise-sub" style="margin:4px 0 10px;">ISE is finishing '
        "up \u2014 the progress on the left shows what's running.</div>",
        unsafe_allow_html=True,
    )
    _cmd = ss.pending_resume
    ss.pending_resume = None
    if _cmd is None:
        # Nothing to resume (stale state); fall back to review.
        ss.phase = "awaiting_review"
        st.rerun()
    else:
        _run_stream(Command(resume=_cmd), monitor_ph)
        st.rerun()

# -- DONE: the run persisted -----------------------------------------
elif ss.phase == "done":
    final = ss.final_state or {}
    decision = final.get("human_decision", {})
    choice = str(decision.get("choice", "")).lower()
    foundation = final.get("decision_foundation", {}) or {}

    badge_cls = "approve" if choice == "approve" else "reject"
    if choice == "approve":
        head = "Strategy adopted"
        summary = (
            foundation.get("thesis_after")
            or "The revised thesis is now the current working strategy."
        )
    elif choice == "reject":
        head = "Strategy not adopted"
        summary = (
            "The thesis was not adopted. The run, its reasoning, and "
            "its blind spots are preserved as rejected learning."
        )
    else:
        head = "Run complete"
        summary = foundation.get("thesis_after", "")

    st.markdown(
        '<div class="ise-done"><div class="head">'
        '<span class="check"><svg width="20" height="20" '
        'viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7" stroke="#fff" '
        'stroke-width="2.8" fill="none" stroke-linecap="round" '
        'stroke-linejoin="round"/></svg></span>'
        f'<span class="htxt">{head}</span>'
        f'<span class="badge {badge_cls}">{choice or "done"}</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="ise-done"><div class="card">'
        '<div class="k">Working strategy</div>'
        f'<div class="summary">{summary}</div></div></div>',
        unsafe_allow_html=True,
    )

    # The run's journey: the visible pipeline steps, in plain language.
    visited = {
        a.get("node")
        for a in final.get("audit_log", [])
        if a.get("node")
    }
    steps = [
        r["label"]
        for r in monitor_rows(ss.entry_mode)
        if r["kind"] == "process" and r["key"] in visited
    ]
    if steps:
        chain = '<span class="jsep">\u2192</span>'.join(
            f'<span class="jchip">{s}</span>' for s in steps
        )
        st.markdown(
            '<div class="ise-done"><div class="card">'
            '<div class="k">The run\u2019s journey</div>'
            f'<div class="journey">{chain}</div>'
            '<div style="font-size:12px;color:#6B7B74;margin-top:10px;">'
            "Saved to durable memory \u2014 retrievable for future "
            "decisions.</div></div></div>",
            unsafe_allow_html=True,
        )

    col_dl, col_over = st.columns([1, 1])
    if ss.get("download_html"):
        col_dl.download_button(
            "\u2b07 Download report",
            data=ss.download_html,
            file_name=ss.get("download_name", "ise_report.html"),
            mime="text/html",
            use_container_width=True,
        )
    if col_over.button("Start over", use_container_width=True):
        reset()
        st.rerun()

    with st.expander("Full final state (JSON) \u2014 for debugging"):
        st.json(ss.final_state)
