"""HTML rendering for the C-level report (design-system faithful).

The engine's report model (``report.build_c_level_report``) is a
plain dict of already-decided fields. This module turns that dict
into HTML that matches the frozen visual system: the reasoning
journey strip, the seven sections, the three-tier rating scale with
its mandatory legend, and the honest DEMO labelling. It thinks about
nothing new -- it only lays the existing fields out and colours them.

The same body builder serves two surfaces:

* on screen -- the shell injects ``REPORT_CSS`` once and drops the
  body fragment into the main window;
* download -- ``build_download_html`` wraps the same body plus a
  citations section in a self-contained document (styles inlined,
  fonts linked) a founder can open or print to PDF for a board.

All strings are HTML-escaped at the boundary; internal ids and enum
values come from the engine and are treated as untrusted text. The
module is pure (dict in, string out) so it is unit-tested without a
browser, mirroring the report-model split.
"""

from __future__ import annotations

from html import escape
from typing import Any

# -- Colour + type tokens (two-colour chrome + three-tier rating).
# Kept in one string so the on-screen inject and the download doc
# never drift. These mirror the frozen design tokens exactly.
REPORT_CSS = """
:root{
  --bg:#FFFFFF; --panel:#F8FAF9; --line:#E6EBE8;
  --ink:#14261E; --muted:#6B7B74;
  --brand:#10B981; --brand-ink:#047857; --brand-wash:#E8F7F0;
  --brand-border:#86E0BF;
  --mid:#FACC15; --mid-wash:#FDF6E3; --mid-ink:#8A6D1A;
  --mid-border:#EFDFA0;
  --warn:#F97316; --warn-wash:#FEF0E6; --warn-ink:#9A4A16;
  --warn-border:#F6C79E;
  --pending:#C3CBC7; --pending-ink:#9AA5A0;
}
.ise-report{font-family:'Inter',system-ui,-apple-system,sans-serif;
  color:var(--ink);font-size:15px;line-height:1.55;max-width:840px;}
.ise-report h2{font-family:'Space Grotesk',sans-serif;font-size:17px;
  font-weight:700;margin:26px 0 4px;display:flex;align-items:center;gap:9px;}
.ise-report .snum{font-size:11px;font-weight:700;color:#fff;
  background:var(--ink);border-radius:6px;width:22px;height:22px;
  display:inline-flex;align-items:center;justify-content:center;}
.ise-report .card{border:1px solid var(--line);border-radius:12px;
  padding:16px 18px;margin-top:12px;background:#fff;}
.ise-report .subh{font-size:12px;font-weight:700;color:var(--brand-ink);
  text-transform:uppercase;letter-spacing:0.05em;margin:14px 0 4px;}
.ise-report .subh.wk{color:var(--warn-ink);}
.ise-report ul{margin:8px 0 2px;padding-left:20px;}
.ise-report li{margin:5px 0;}
.ise-report .col2{display:grid;grid-template-columns:1fr 1fr;gap:14px;}
@media(max-width:640px){.ise-report .col2{grid-template-columns:1fr;}}

/* DEMO banner (honesty) */
.ise-demo{display:flex;gap:10px;align-items:flex-start;background:var(--warn-wash);
  border:1px solid var(--warn-border);border-radius:10px;
  padding:11px 14px;margin:6px 0 4px;font-size:13px;color:var(--warn-ink);}
.ise-demo b{font-weight:700;}

/* reasoning journey strip */
.ise-journey{display:flex;align-items:stretch;gap:6px;margin:18px 0 6px;
  flex-wrap:wrap;}
.ise-jstep{flex:1 1 0;min-width:120px;background:var(--panel);
  border:1px solid var(--line);border-radius:9px;padding:9px 11px;}
.ise-jstep .k{font-size:10px;font-weight:700;color:var(--muted);
  text-transform:uppercase;letter-spacing:0.05em;}
.ise-jstep .v{font-size:12.5px;font-weight:600;margin-top:2px;line-height:1.3;}
.ise-jstep.end{border-color:var(--brand);background:var(--brand-wash);}
.ise-jstep.end .v{color:var(--brand-ink);}

/* judgment banner + lenses */
.ise-judge{font-size:15px;font-weight:700;border-radius:9px;
  padding:10px 13px;margin:8px 0 4px;display:flex;gap:9px;align-items:center;}
.ise-judge.g{color:var(--brand-ink);background:var(--brand-wash);
  border:1px solid var(--brand-border);}
.ise-judge.y{color:var(--mid-ink);background:var(--mid-wash);
  border:1px solid var(--mid-border);}
.ise-judge.o{color:var(--warn-ink);background:var(--warn-wash);
  border:1px solid var(--warn-border);}
.ise-lenses{display:flex;gap:10px;margin:8px 0 2px;flex-wrap:wrap;}
.ise-lens{flex:1 1 0;min-width:150px;border:1px solid var(--line);
  border-radius:10px;padding:11px 13px;}
.ise-lens .k{font-size:11px;color:var(--muted);font-weight:600;
  text-transform:uppercase;letter-spacing:0.04em;}
.ise-lens .v{font-size:16px;font-weight:700;margin-top:3px;}
.ise-lens.g .v{color:var(--brand-ink);} .ise-lens.g{background:var(--brand-wash);
  border-color:var(--brand-border);}
.ise-lens.y .v{color:var(--mid-ink);} .ise-lens.y{background:var(--mid-wash);
  border-color:var(--mid-border);}
.ise-lens.o .v{color:var(--warn-ink);} .ise-lens.o{background:var(--warn-wash);
  border-color:var(--warn-border);}

/* rating legend (mandatory wherever the scale shows) */
.ise-legend{font-size:11.5px;color:var(--muted);margin:8px 0 2px;
  display:flex;flex-wrap:wrap;gap:12px;align-items:center;}
.ise-legend .sw{display:inline-flex;align-items:center;gap:5px;}
.ise-legend .dot{width:10px;height:10px;border-radius:50%;}
.ise-legend .dot.g{background:var(--brand);}
.ise-legend .dot.y{background:var(--mid);}
.ise-legend .dot.o{background:var(--warn);}

/* tables + rating badges */
.ise-report table{width:100%;border-collapse:collapse;margin-top:10px;
  font-size:13px;}
.ise-report th,.ise-report td{text-align:left;padding:8px 10px;
  border-bottom:1px solid var(--line);vertical-align:top;}
.ise-report th{font-size:11px;color:var(--muted);text-transform:uppercase;
  letter-spacing:0.05em;font-weight:700;}
.ise-badge{font-size:11px;font-weight:700;border-radius:5px;padding:2px 7px;
  white-space:nowrap;}
.ise-badge.g{color:var(--brand-ink);background:var(--brand-wash);
  border:1px solid var(--brand-border);}
.ise-badge.y{color:var(--mid-ink);background:var(--mid-wash);
  border:1px solid var(--mid-border);}
.ise-badge.o{color:var(--warn-ink);background:var(--warn-wash);
  border:1px solid var(--warn-border);}

.ise-counter{border-left:3px solid var(--warn);background:var(--warn-wash);
  border-radius:0 8px 8px 0;padding:10px 13px;font-size:13.5px;
  color:var(--warn-ink);margin-top:4px;}
.ise-before{border-left:3px solid var(--pending);padding:8px 13px;
  color:var(--muted);font-size:13.5px;margin-bottom:10px;}
.ise-revised{border:1.5px solid var(--brand);background:var(--brand-wash);
  border-radius:10px;padding:13px 15px;font-size:14.5px;
  color:var(--brand-ink);line-height:1.5;}
.ise-insight-t{font-weight:700;font-size:15px;margin:0 0 6px;}
.ise-ground{font-size:12px;color:var(--muted);margin-top:8px;}
.ise-thesisq{font-size:14.5px;line-height:1.5;}
.ise-cite{font-size:12.5px;color:var(--muted);}
.ise-cite a{color:var(--brand-ink);}
"""

# Verdict word -> rating tier (green / yellow / orange). Positive and
# bounded verdicts read green, conditional plausibility yellow, and
# every strong-negative or not-established state orange (no red).
_VERDICT_TIER = {
    "SUPPORTED": "g",
    "PARTIALLY SUPPORTED": "g",
    "PLAUSIBLE WITH CONDITIONS": "y",
    "PLAUSIBLE": "y",
    "UNVALIDATED": "y",
    "VALIDATED": "g",
    "INCONCLUSIVE": "o",
    "REFUTED": "o",
    "NOT ESTABLISHED": "o",
    "NOT INVESTIGATED": "o",
    "INVESTIGATED": "g",
    "HIGH": "g",
    "MEDIUM": "y",
    "LOW": "o",
}


def _tier(value: str) -> str:
    """Map a verdict / rating word to a colour tier (g / y / o)."""
    key = str(value or "").strip().upper()
    return _VERDICT_TIER.get(key, "y")


def _e(text: Any) -> str:
    """HTML-escape any engine value before it enters markup."""
    return escape(str(text if text is not None else ""))


def _clip(text: Any, words: int = 7) -> str:
    """A short journey-cell phrase from the start of a longer field."""
    parts = str(text or "").replace("\n", " ").split()
    head = " ".join(parts[:words])
    return head + ("\u2026" if len(parts) > words else "")


def _legend() -> str:
    """The mandatory rating legend.

    One row, three swatches, each naming every verdict and rating word
    that colour maps to -- so a reader can see why INCONCLUSIVE,
    UNVALIDATED, LOW, etc. carry the colour they do (not just High /
    Medium / Low).
    """
    return (
        '<div class="ise-legend">'
        '<span style="font-weight:700;color:var(--ink);">How to read the '
        "colours \u2014</span>"
        '<span class="sw"><span class="dot g"></span>Green: supported / '
        "partially supported \u00b7 high \u00b7 investigated</span>"
        '<span class="sw"><span class="dot y"></span>Yellow: plausible '
        "with conditions \u00b7 unvalidated \u00b7 medium</span>"
        '<span class="sw"><span class="dot o"></span>Orange: inconclusive '
        "/ refuted \u00b7 not established \u00b7 low \u00b7 not "
        "investigated</span>"
        "</div>"
    )


def _journey(report: dict[str, Any]) -> str:
    """The reasoning-journey strip, derived from report fields.

    Five cells make the spec's non-negotiable chain visible at a
    glance: what we believed, how the engine challenged it, what we
    learned, what the thesis became, and that the call is the human's.
    Each cell is a short phrase pulled from an existing field, never
    new prose.
    """
    s1 = report["s01_executive_judgment"]
    s2 = report["s02_what_changed"]
    believed = _clip(s1.get("thesis_under_review"), 8)
    challenged = _clip(s2.get("counter"), 8) or "Is the core assumption right?"
    why = s1.get("why") or []
    learned = _clip(why[0], 8) if why else "Where the evidence is thin"
    lenses = s1.get("lenses") or []
    became = ""
    for lens in lenses:
        if lens.get("title") == "Thesis state":
            became = _clip(lens.get("value"), 5)
            break
    became = became or "Working thesis updated"
    cells = [
        ("We believed", believed or "The founder's thesis", False),
        ("Engine challenged", challenged, False),
        ("We learned", learned, False),
        ("Thesis became", became, False),
        ("Your call", "Approve \u00b7 more \u00b7 reject", True),
    ]
    arrow = (
        '<div style="display:flex;align-items:center;color:var(--pending);'
        'font-weight:700;">\u2192</div>'
    )
    parts = []
    for i, (k, v, end) in enumerate(cells):
        cls = "ise-jstep end" if end else "ise-jstep"
        parts.append(
            f'<div class="{cls}"><div class="k">{_e(k)}</div>'
            f'<div class="v">{_e(v)}</div></div>'
        )
        if i < len(cells) - 1:
            parts.append(arrow)
    return '<div class="ise-journey">' + "".join(parts) + "</div>"


def _demo_banner(report: dict[str, Any]) -> str:
    """The orange honesty banner, shown only on a placeholder run."""
    if not report.get("demo"):
        return ""
    icon = (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" '
        'style="flex:0 0 auto;margin-top:1px;">'
        '<path d="M12 8v5M12 16.5v.5" stroke="#F97316" stroke-width="2.2" '
        'stroke-linecap="round"/>'
        '<circle cx="12" cy="12" r="9" stroke="#F97316" stroke-width="2"/>'
        "</svg>"
    )
    return (
        f'<div class="ise-demo">{icon}<div>This report is built from '
        "placeholder research, so the findings are structural, "
        "<b>not verified evidence</b>. The reasoning and methods are real; "
        "the sources and citations are labelled placeholder until live "
        "research is switched on.</div></div>"
    )


def _ungrounded_note(report: dict[str, Any]) -> str:
    """A count-warning line when ungrounded numbers were flagged."""
    n = report.get("ungrounded_count") or 0
    if not n:
        return ""
    return (
        f'<div class="ise-cite" style="margin-top:6px;">\u26a0 {n} '
        "figures are not grounded in the founder input or evidence; "
        "treat every number as illustrative while research is "
        "placeholder.</div>"
    )


def _section_01(report: dict[str, Any]) -> str:
    s1 = report["s01_executive_judgment"]
    lenses = s1.get("lenses") or []
    state_val = ""
    for lens in lenses:
        if lens.get("title") == "Thesis state":
            state_val = lens.get("value", "")
            break
    judge_tier = _tier(state_val)
    parts = ['<section><h2><span class="snum">1</span> Executive judgment</h2>']
    parts.append('<div class="card">')
    if s1.get("thesis_under_review"):
        parts.append('<div class="subh">Thesis under review</div>')
        parts.append(
            f'<div class="ise-thesisq">{_e(s1["thesis_under_review"])}</div>'
        )
    parts.append(
        f'<div class="ise-judge {judge_tier}">{_e(s1.get("current_judgment"))}'
        "</div>"
    )
    if s1.get("strategic_direction"):
        parts.append(
            f'<div class="subh">Strategic direction: '
            f'{_e(s1["strategic_direction"])}</div>'
        )
        if s1.get("direction_rationale"):
            parts.append(
                f'<div class="ise-cite">{_e(s1["direction_rationale"])}</div>'
            )
    # Lenses (rating-coloured) + mandatory legend directly under them.
    parts.append('<div class="ise-lenses">')
    for lens in lenses:
        t = _tier(lens.get("value"))
        parts.append(
            f'<div class="ise-lens {t}"><div class="k">{_e(lens.get("title"))}'
            f'</div><div class="v">{_e(lens.get("value"))}</div></div>'
        )
    parts.append("</div>")
    parts.append(_legend())
    if s1.get("why"):
        parts.append('<div class="subh">Why this judgment</div><ul>')
        for reason in s1["why"]:
            parts.append(f"<li>{_e(reason)}</li>")
        parts.append("</ul>")
    parts.append("</div></section>")
    return "".join(parts)


def _section_02(report: dict[str, Any]) -> str:
    s2 = report["s02_what_changed"]
    parts = [
        '<section><h2><span class="snum">2</span> What changed our view</h2>'
    ]
    parts.append('<div class="card"><div class="col2">')
    # Strengthened / weakened: show a clear note when a side is empty,
    # not a bare dash that reads as a rendering bug.
    strengthened = s2.get("strengthened") or []
    parts.append('<div><div class="subh">Strengthened</div>')
    if strengthened:
        parts.append("<ul>")
        for x in strengthened:
            parts.append(f"<li>{_e(x)}</li>")
        parts.append("</ul>")
    else:
        parts.append(
            '<div class="ise-cite" style="margin-top:6px;">No part of the '
            "thesis was strengthened this run \u2014 the evidence did not "
            "support any claim yet.</div>"
        )
    parts.append("</div>")
    weakened = s2.get("weakened") or []
    parts.append('<div><div class="subh wk">Weakened</div>')
    if weakened:
        parts.append("<ul>")
        for x in weakened:
            parts.append(f"<li>{_e(x)}</li>")
        parts.append("</ul>")
    else:
        parts.append(
            '<div class="ise-cite" style="margin-top:6px;">No part of the '
            "thesis was weakened this run.</div>"
        )
    parts.append("</div></div>")
    if s2.get("counter"):
        parts.append('<div class="subh wk">Counter-hypothesis</div>')
        parts.append(f'<div class="ise-counter">{_e(s2["counter"])}</div>')
    if s2.get("factors"):
        parts.append(
            '<div class="subh">Blind spots detected \u2014 all shown</div>'
        )
        parts.append(
            "<table><tr><th>Blind spot</th><th>What it means</th>"
            "<th>Status</th></tr>"
        )
        for i, b in enumerate(s2["factors"], start=1):
            t = _tier(b.get("status"))
            parts.append(
                f'<tr><td><b>BS-{i:02d}</b> {_e(b.get("label"))}</td>'
                f'<td>{_e(b.get("note"))}</td>'
                f'<td><span class="ise-badge {t}">{_e(b.get("status"))}'
                "</span></td></tr>"
            )
        parts.append("</table>")
    if s2.get("methods_line"):
        parts.append(
            f'<div class="ise-cite" style="margin-top:10px;">'
            f'<b>Methods executed:</b> {_e(s2["methods_line"])}</div>'
        )
    parts.append("</div></section>")
    return "".join(parts)


def _section_03(report: dict[str, Any]) -> str:
    s3 = report["s03_key_insights"]
    if not s3:
        return ""
    parts = [
        '<section><h2><span class="snum">3</span> Key strategic insights</h2>'
    ]
    for ins in s3:
        head = ins.get("label", "")
        if ins.get("title"):
            head = f'{ins["label"]} \u2014 {ins["title"]}'
        parts.append('<div class="card">')
        parts.append(f'<div class="ise-insight-t">{_e(head)}</div>')
        parts.append(f"<div>{_e(ins.get('statement'))}</div>")
        if ins.get("why"):
            parts.append(
                f'<div class="ise-cite" style="margin-top:6px;">Why it '
                f'matters \u2014 {_e(ins["why"])}</div>'
            )
        if ins.get("implication"):
            parts.append(
                f'<div style="margin-top:4px;"><i>Strategic implication:</i> '
                f'{_e(ins["implication"])}</div>'
            )
        t = _tier(ins.get("strength"))
        parts.append(
            f'<div class="ise-ground">\u24d8 {_e(ins.get("grounding"))} '
            f'\u00b7 evidence strength <span class="ise-badge {t}">'
            f'{_e(ins.get("strength"))}</span></div>'
        )
        parts.append("</div>")
    parts.append("</section>")
    return "".join(parts)


def _section_04(report: dict[str, Any]) -> str:
    s4 = report["s04_adjudication"]
    parts = [
        '<section><h2><span class="snum">4</span> Thesis adjudication '
        "&amp; revised thesis</h2>"
    ]
    parts.append('<div class="card">')
    if s4.get("claims"):
        parts.append(
            "<table><tr><th>H-id</th><th>Claim</th><th>Evidence</th>"
            "<th>Analytical</th><th>Disposition</th></tr>"
        )
        for c in s4["claims"]:
            ev_t = _tier(c.get("evidence_status"))
            an_t = _tier(c.get("analytical_status"))
            parts.append(
                f'<tr><td><b>{_e(c.get("ref"))}</b></td>'
                f'<td>{_e(c.get("claim"))}</td>'
                f'<td><span class="ise-badge {ev_t}">'
                f'{_e(c.get("evidence_status"))}</span></td>'
                f'<td><span class="ise-badge {an_t}">'
                f'{_e(c.get("analytical_status"))}</span></td>'
                f'<td>{_e(c.get("disposition"))}</td></tr>'
            )
        parts.append("</table>")
        parts.append(_legend())
    if s4.get("thesis_before"):
        parts.append('<div class="subh">Thesis before</div>')
        parts.append(f'<div class="ise-before">{_e(s4["thesis_before"])}</div>')
    if s4.get("revised_thesis"):
        parts.append('<div class="subh">Revised thesis</div>')
        parts.append(
            f'<div class="ise-revised">{_e(s4["revised_thesis"])}</div>'
        )
    parts.append("</div></section>")
    return "".join(parts)


def _bullets(subh: str, items: list[str], wk: bool = False) -> str:
    if not items:
        return ""
    cls = "subh wk" if wk else "subh"
    out = [f'<div class="{cls}">{_e(subh)}</div><ul>']
    for x in items:
        out.append(f"<li>{_e(x)}</li>")
    out.append("</ul>")
    return "".join(out)


def _section_05(report: dict[str, Any]) -> str:
    s5 = report["s05_foresight"]
    if not any(s5.get(k) for k in ("if_right", "signals", "what_breaks",
                                   "implication")):
        return ""
    parts = [
        '<section><h2><span class="snum">5</span> Strategic foresight</h2>'
    ]
    parts.append('<div class="card"><div class="col2">')
    parts.append(
        "<div>" + _bullets("If the revised thesis is right",
                           s5.get("if_right") or []) + "</div>"
    )
    parts.append(
        "<div>" + _bullets("What would break it",
                           s5.get("what_breaks") or [], wk=True) + "</div>"
    )
    parts.append("</div>")
    parts.append(_bullets("Signals to watch", s5.get("signals") or []))
    parts.append(_bullets("Strategic implication", s5.get("implication") or []))
    parts.append("</div></section>")
    return "".join(parts)


def _section_06(report: dict[str, Any]) -> str:
    s6 = report["s06_next_action"]
    if not s6.get("action"):
        return ""
    parts = [
        '<section><h2><span class="snum">6</span> Suggested next action</h2>'
    ]
    parts.append('<div class="card">')
    parts.append('<div class="subh">What should we do next?</div>')
    parts.append(f"<div>{_e(s6['action'])}</div>")
    if s6.get("why"):
        parts.append(
            '<div class="subh">Why this is the highest-information move</div>'
        )
        parts.append(f"<div>{_e(s6['why'])}</div>")
    if s6.get("attacks"):
        parts.append(
            f'<div class="ise-cite" style="margin-top:6px;">Attacks \u2014 '
            f'{_e(s6["attacks"])}</div>'
        )
    parts.append('<div class="col2" style="margin-top:8px;">')
    parts.append(
        "<div>" + _bullets("Outcomes that would change the thesis",
                           s6.get("outcomes") or []) + "</div>"
    )
    parts.append(
        "<div>" + _bullets("What not to do yet",
                           s6.get("not_yet") or [], wk=True) + "</div>"
    )
    parts.append("</div>")
    if s6.get("parallel_check"):
        parts.append(
            _bullets("Worth checking in parallel (light-touch)",
                     s6.get("parallel_check") or [])
        )
    parts.append("</div></section>")
    return "".join(parts)


def render_report_html(
    report: dict[str, Any], problem: str = ""
) -> str:
    """Return the styled report body (sections 0-6) as an HTML string.

    Includes the DEMO banner, the reasoning-journey strip, and the six
    read sections. The human-decision section (07) is drawn by the
    shell as real buttons, not here, so this fragment is identical on
    screen and in the download.
    """
    parts = ['<div class="ise-report">']
    if problem:
        parts.append(
            '<div class="subh" style="margin-top:0;">Problem statement</div>'
            '<div style="font-family:\'Space Grotesk\',sans-serif;'
            'font-size:20px;font-weight:600;line-height:1.35;'
            'margin-bottom:8px;color:var(--ink);">'
            f"{_e(problem)}</div>"
        )
    parts.append(_demo_banner(report))
    parts.append(_ungrounded_note(report))
    parts.append(_journey(report))
    parts.append(_section_01(report))
    parts.append(_section_02(report))
    parts.append(_section_03(report))
    parts.append(_section_04(report))
    parts.append(_section_05(report))
    parts.append(_section_06(report))
    parts.append("</div>")
    return "".join(parts)


def _citations_section(
    sources: list[dict[str, Any]], demo: bool
) -> str:
    """Render acquired sources as a citations block, honestly labelled.

    On a placeholder run these are structural stubs, not empirical
    support, so the block is labelled placeholder and never dressed as
    real evidence. When live research lands, the same block lights up
    with real URLs and excerpts.
    """
    if not sources:
        return ""
    label = (
        "Placeholder / structural \u2014 not empirical support"
        if demo
        else "Live sources"
    )
    rows = [
        '<section><h2><span class="snum">\u2213</span> Sources &amp; '
        f'citations</h2><div class="card"><div class="ise-cite" '
        f'style="margin-bottom:8px;"><b>{_e(label)}</b></div><table>'
        "<tr><th>#</th><th>Source</th><th>Targets</th><th>Excerpt</th></tr>"
    ]
    for i, s in enumerate(sources, start=1):
        url = _e(s.get("url"))
        title = _e(s.get("title") or s.get("url") or "source")
        target = _e(s.get("target_hypothesis_id") or "-")
        method = _e(s.get("method_id") or "")
        excerpt = _e(s.get("raw_snippet") or s.get("excerpt") or "")
        link = f'<a href="{url}">{title}</a>' if url else title
        tcell = f"{target}" + (f" \u00b7 {method}" if method else "")
        rows.append(
            f"<tr><td>{i}</td><td>{link}</td><td>{tcell}</td>"
            f"<td>{excerpt}</td></tr>"
        )
    rows.append("</table></div></section>")
    return "".join(rows)


_FONTS_LINK = (
    '<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:'
    "wght@500;600;700&family=Inter:wght@400;500;600&display=swap"
    '" rel="stylesheet">'
)


def build_download_html(
    report: dict[str, Any],
    sources: list[dict[str, Any]] | None = None,
    problem: str = "",
    run_id: str = "",
    created_at: str = "",
) -> str:
    """Return a self-contained HTML document for download.

    Wraps the report body plus a citations section in a full page with
    the report styles inlined and web fonts linked, so it opens
    standalone in any browser and prints cleanly to PDF. On a
    placeholder run it inherits the DEMO labelling and its citations
    are marked placeholder (never presented as empirical).
    """
    sources = sources or []
    body = render_report_html(report, problem=problem)
    citations = _citations_section(sources, bool(report.get("demo")))
    meta_bits = []
    if run_id:
        meta_bits.append(f"run {escape(run_id)}")
    if created_at:
        meta_bits.append(escape(created_at))
    meta = " \u00b7 ".join(meta_bits)
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>ISE \u2014 Strategy report</title>"
        f"{_FONTS_LINK}<style>{REPORT_CSS}"
        "body{margin:0;padding:28px;background:#fff;}"
        ".ise-report{margin:0 auto;}"
        ".ise-foot{max-width:840px;margin:26px auto 0;font-size:11px;"
        "color:var(--muted);border-top:1px solid var(--line);"
        "padding-top:10px;}"
        "</style></head><body>"
        f"{body}{citations}"
        f"<div class='ise-foot'>ISE \u2014 Intelligence Strategy Engine"
        f"{(' \u00b7 ' + meta) if meta else ''}</div>"
        "</body></html>"
    )
