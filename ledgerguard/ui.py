"""Small HTML builders for the Streamlit app. Every value from the file is escaped."""
from __future__ import annotations

from html import escape

import pandas as pd

from .workflow import TICKMARK_LEGEND


def esc(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return escape(str(value))


def money(value: float, cents: bool = False) -> str:
    value = float(value or 0)
    if not cents and abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if not cents and abs(value) >= 10_000:
        return f"${value / 1_000:,.1f}K"
    return f"${value:,.2f}" if cents else f"${value:,.0f}"


def stamp(tier: str) -> str:
    tier = str(tier or "Low")
    return f'<span class="stamp {esc(tier.lower())}">{esc(tier)}</span>'


def wp_head(ref: str, title: str, purpose: str, client: str, period: str, prepared: tuple, reviewed: tuple) -> str:
    def sig(label, pair):
        name, when = pair
        if not name:
            return f'<div class="sig">{label} <span class="none">not yet</span></div>'
        return f'<div class="sig">{label} <span><b>{esc(name)}</b><span class="when">{esc(when)}</span></span></div>'

    return (
        '<div class="wp-head"><div class="left">'
        f'<div class="client"><span class="dot"></span>{esc(client)} &middot; {esc(period)}</div>'
        f'<div class="title">{esc(title)}</div>'
        f'<div class="purpose">{esc(purpose)}</div></div>'
        f'<div class="right"><div class="ref">{esc(ref)}</div>'
        f'{sig("Prepared", prepared)}{sig("Reviewed", reviewed)}</div></div>'
    )


def demo_banner(difficulty: str) -> str:
    return (f'<div class="demo"><b>Sample file</b>Hartwell Components is made up, and so are its problems. '
            f'We planted them ({esc(difficulty)} level), so the Accuracy page can check every test against the answers.</div>')


def stepper(steps: list[tuple[str, str]]) -> str:
    """steps: (name, state) where state is done, current or pending."""
    words = {"done": "done", "current": "in progress", "pending": "to do"}
    cells = []
    for i, (name, state) in enumerate(steps, start=1):
        cells.append(f'<div class="s {state}"><span class="n">{i:02d}</span>'
                     f'<span class="t">{esc(name)}</span><span class="st">{words.get(state, state)}</span></div>')
    return '<div class="stepper">' + "".join(cells) + "</div>"


def section(title: str, kicker: str = "") -> str:
    k = f'<span class="k">{esc(kicker)}</span>' if kicker else ""
    return f'<div class="sectionhead"><h3>{esc(title)}</h3>{k}</div>'


def legend() -> str:
    parts = "".join(f'<span class="tm">{esc(k)}</span>{esc(v)}' for k, v in TICKMARK_LEGEND.items())
    return f'<div class="legend">Tickmarks: {parts}</div>'


def findings(items: list[tuple[str, str]]) -> str:
    """items: (ref, text)."""
    return "".join(f'<div class="finding"><span class="ref">{esc(r)}</span>{esc(t)}</div>' for r, t in items)


def door(ref: str, title: str, body: str) -> str:
    return f'<div class="door"><div class="ref">{esc(ref)}</div><h4>{esc(title)}</h4><p>{esc(body)}</p></div>'


def table(frame: pd.DataFrame, numeric: tuple = (), total: dict | None = None, html_cols: tuple = ()) -> str:
    """A ruled table. ``html_cols`` are already-safe HTML (stamps, tickmarks)."""
    head = "".join(f'<th class="{"num" if c in numeric else ""}">{esc(c)}</th>' for c in frame.columns)
    rows = []
    for values in frame.itertuples(index=False):
        cells = []
        for col, value in zip(frame.columns, values):
            cls = "num" if col in numeric else ""
            text = value if col in html_cols else esc(value)
            cells.append(f'<td class="{cls}">{text}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    if total:
        cells = "".join(f'<td class="{"num" if c in numeric else ""}">{esc(total.get(c, ""))}</td>' for c in frame.columns)
        rows.append(f'<tr class="total">{cells}</tr>')
    return f'<table class="wp"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def sheet_mini(ledger: pd.DataFrame, scored: pd.DataFrame, n: int = 10) -> str:
    """A few real lines of the sample ledger. Hovering a line shows what the tests made of it (pure CSS)."""
    why = {}
    if len(scored):
        why = dict(zip(scored["line_id"], scored["reasons"].astype(str).str.split(" | ").str[0]))
    picks = pd.concat([ledger.loc[ledger["line_id"].isin(why)].head(4),
                       ledger.loc[~ledger["line_id"].isin(why)].head(n)]).head(n)
    picks = picks.sample(frac=1.0, random_state=3)
    rows = [f'<div class="cap"><span>GL detail &middot; FY2025</span><i>{len(why):,} flagged</i></div>']
    for r in picks.itertuples():
        reason = why.get(r.line_id)
        note = f"<b>Flagged:</b> {esc(reason)}" if reason else "Nothing on this line. It passes every test."
        rows.append(f'<div class="row{" hit" if reason else ""}"><span>{esc(str(r.date)[:10])}</span>'
                    f'<span class="d">{esc(r.description)}</span><span class="a">{float(r.amount):,.2f}</span>'
                    f'<span class="m">{"&#9679;" if reason else "&#10003;"}</span><span class="r">{note}</span></div>')
    rows.append('<div class="why">Point at a line to see what the tests made of it.</div>')
    return '<div class="sheet-mini">' + "".join(rows) + "</div>"
