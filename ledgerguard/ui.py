"""Small HTML builders for the Streamlit app. Every value from the file is escaped."""
from __future__ import annotations

from html import escape

import pandas as pd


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


def stamp(tier: str, big: bool = False) -> str:
    tier = str(tier or "Low")
    return f'<span class="stamp {tier.lower()}{" big" if big else ""}">{esc(tier)}</span>'


def kpi(label: str, value: str, sub: str = "", kind: str = "") -> str:
    sub_html = f'<div class="sub">{esc(sub)}</div>' if sub else ""
    return (f'<div class="lg-kpi {kind}"><div class="label">{esc(label)}</div>'
            f'<div class="value">{esc(value)}</div>{sub_html}</div>')


def kpi_row(cards: list[str]) -> str:
    return '<div class="lg-kpis">' + "".join(cards) + "</div>"


def section(title: str, kicker: str = "") -> str:
    k = f'<span class="kicker">{esc(kicker)}</span>' if kicker else ""
    return f'<div class="lg-section"><h3>{esc(title)}</h3>{k}</div>'


def progress(share: float, label: str) -> str:
    pct = max(0.0, min(1.0, float(share))) * 100
    return (f'<div class="lg-progress"><div style="width:{pct:.1f}%"></div></div>'
            f'<div class="lg-progress-label">{esc(label)}</div>')


def findings(items: list[str]) -> str:
    lis = "".join(f"<li>{esc(x)}</li>" for x in items)
    return f'<div class="lg-findings"><ol>{lis}</ol></div>'


def entry_cards(entries: pd.DataFrame, limit: int = 8) -> str:
    rows = []
    for r in entries.head(limit).itertuples():
        rows.append(
            '<div class="lg-entry">'
            f'<div>{stamp(r.tier)}</div>'
            f'<div><div class="id">{esc(r.entry_id)}</div><div class="tests">{esc(r.tests)}</div></div>'
            f'<div><div class="amt">{esc(money(r.amount, cents=True))}</div>'
            f'<div class="meta">{esc(r.date)} · {esc(r.preparer or "unknown")}</div></div>'
            "</div>"
        )
    return "".join(rows)


def ledger_tape(ledger: pd.DataFrame, scored: pd.DataFrame, n: int = 22) -> str:
    """Rows for the scrolling tape on the home screen: real lines, flagged ones highlighted."""
    if ledger.empty:
        return ""
    flagged_ids = set(scored["line_id"]) if len(scored) else set()
    tiers = dict(zip(scored["line_id"], scored["risk_tier"])) if len(scored) else {}
    top = scored.drop_duplicates("entry_id").head(n // 3) if len(scored) else scored
    clean = ledger.loc[~ledger["line_id"].isin(flagged_ids)].drop_duplicates("entry_id")
    clean = clean.sample(min(len(clean), n - len(top)), random_state=7) if len(clean) else clean
    pick = pd.concat([clean, top], ignore_index=True).sample(frac=1.0, random_state=3)
    rows = []
    for r in pick.itertuples():
        is_flag = r.line_id in flagged_ids
        account = str(r.account_name) if isinstance(getattr(r, "account_name", None), str) else str(r.account or "")
        desc = r.description if isinstance(r.description, str) and r.description else account
        mark = stamp(tiers.get(r.line_id, "Low")) if is_flag else '<span class="tick">✓</span>'
        rows.append(
            f'<div class="lg-row{" flag" if is_flag else ""}"><span>{esc(r.entry_id)}</span>'
            f'<span class="desc">{esc(desc)}</span><span class="amt">{esc(money(r.abs_amount, cents=True))}</span>'
            f"<span>{mark}</span></div>"
        )
    body = "".join(rows)
    return f'<div class="lg-tape"><div class="lg-tape-track">{body}{body}</div></div>'
