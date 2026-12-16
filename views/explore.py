"""Section X: look around the ledger. Find anything, open an account or a party,
and summarize the file any way you like."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ledgerguard import explore, ui
from ledgerguard.aging import aging

from . import charts, common, state
from .state import S

MONEY = st.column_config.NumberColumn(format="dollar")
LINE_COLS = ["line_id", "entry_id", "date", "account", "vendor", "description", "amount", "posted_by", "source",
             "risk_tier"]


def _lines_table(frame: pd.DataFrame, key: str, height: int = 360, extra: tuple = ()):
    cols = [c for c in (*LINE_COLS, *extra) if c in frame.columns]
    return st.dataframe(frame[cols], hide_index=True, width="stretch", height=height, key=key,
                        on_select="rerun", selection_mode="single-row",
                        column_config={"amount": MONEY, "running_balance": MONEY, "line_id": "Line",
                                       "entry_id": "Entry", "vendor": "Party", "posted_by": "Preparer",
                                       "risk_tier": "Tier"})


def _picked(event, frame: pd.DataFrame):
    rows = getattr(getattr(event, "selection", None), "rows", None) or []
    if not rows:
        return None
    return frame.iloc[rows[0]]


def _actions(row, ctx, where: str) -> None:
    """Buttons for the row someone clicked: open its account, its party, or its entry."""
    if row is None:
        st.caption("Click a row to open its account, its party or its entry.")
        return
    c1, c2, c3 = st.columns(3)
    if c1.button(f"Open account {str(row['account'])[:28]}", key=f"{where}_acct", width="stretch"):
        common.go("X-2", x_account=row["account"])
    party = str(row.get("vendor") or "").strip()
    if party and c2.button(f"Open party {party[:28]}", key=f"{where}_party", width="stretch"):
        common.go("X-3", x_party=party)
    flagged = set(ctx.scored["entry_id"]) if len(ctx.scored) else set()
    if row["entry_id"] in flagged:
        if c3.button(f"Investigate {row['entry_id']}", key=f"{where}_entry", width="stretch"):
            common.go("B-3", focus_line=row["entry_id"])
    else:
        lines = ctx.ledger.loc[ctx.ledger["entry_id"] == row["entry_id"],
                               ["line_id", "account", "description", "debit", "credit"]]
        with c3.popover(f"Entry {row['entry_id']}", width="stretch"):
            st.caption("Nothing in this entry was flagged.")
            st.dataframe(lines, hide_index=True, width="stretch",
                         column_config={"debit": MONEY, "credit": MONEY})


# ---------------------------------------------------------------- X-1 -------
def find() -> None:
    common.head("X-1")
    ctx = common.need_engagement()
    if ctx is None:
        return
    s = S()
    query = st.text_input("Search", value=s.get("find_query", ""), key="find_box",
                          placeholder="An entry number, vendor, account, word, preparer or amount",
                          help="Amounts: 4999 finds $4,999.00 to $4,999.99; 4,999.50 is exact; >10000, <=500 "
                               "and 1000-5000 work too. Words: every word has to appear somewhere on the line.")
    s.find_query = query
    if not query.strip():
        st.markdown(ui.findings([
            ("Try", "4999, the classic amount kept just under a $5,000 limit"),
            ("Try", "suspense, to see everything parked in a suspense account"),
            ("Try", ">100000, every line over a hundred thousand"),
            ("Try", "per management, the words people type when they force a number"),
        ]), unsafe_allow_html=True)
        return
    res = explore.find(ctx.ledger, ctx.scored, query)
    if not res["total"]:
        st.info(f"Nothing matches “{query}”. Check the spelling, or try fewer words.")
        return
    lines = res["lines"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lines", f"{res['total']:,}")
    c2.metric("Entries", f"{res['entries']:,}")
    c3.metric("Amount", ui.money(res["amount"]))
    c4.metric("Flagged", f"{int((lines['risk_tier'] != '').sum()):,}")
    if res["total"] > len(lines):
        st.caption(f"Showing the largest {len(lines):,} of {res['total']:,}.")
    event = _lines_table(lines, "find_lines")
    _actions(_picked(event, lines), ctx, "find")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(ui.section("By account"), unsafe_allow_html=True)
        st.dataframe(res["accounts"].head(15), hide_index=True, width="stretch", column_config={"amount": MONEY})
    with c2:
        st.markdown(ui.section("By party"), unsafe_allow_html=True)
        if len(res["parties"]):
            st.dataframe(res["parties"].head(15), hide_index=True, width="stretch", column_config={"amount": MONEY})
        else:
            st.caption("No vendor or customer on these lines.")
    st.download_button("Download these lines (CSV)", lines.to_csv(index=False).encode(), "search_results.csv",
                       "text/csv")
    if s.get("_last_logged_find") != query:
        state.log("search", query, after={"lines": res["total"]})
        s["_last_logged_find"] = query


# ---------------------------------------------------------------- X-2 -------
def account() -> None:
    common.head("X-2")
    ctx = common.need_engagement()
    if ctx is None:
        return
    s = S()
    accounts = ctx.ledger["account"].value_counts().index.tolist()
    accounts = sorted(accounts, key=str)
    default = s.get("x_account") if s.get("x_account") in accounts else accounts[0]
    acct = st.selectbox("Account", accounts, index=accounts.index(default), key="x2_account")
    s.x_account = acct
    d = explore.account_detail(ctx.ledger, ctx.scored, acct)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Type", d["kind"].capitalize())
    c2.metric("Lines", f"{len(d['lines']):,}")
    c3.metric("Debits", ui.money(d["debits"]))
    c4.metric("Credits", ui.money(d["credits"]))
    c5.metric("Flagged", f"{d['flagged']:,}")
    st.caption("Balances here are the year's activity only. Add the opening balance from the trial balance on A-3 "
               "to get the closing balance.")
    st.markdown(ui.section("Month by month", "activity and the running total"), unsafe_allow_html=True)
    months = d["months"]
    if len(months):
        base = alt.Chart(months).encode(x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=0)))
        bars = base.mark_bar(color=charts.FAINT).encode(y=alt.Y("net:Q", title="Net for the month",
                                                                 axis=alt.Axis(format="$,.0s")),
                                                        tooltip=["month", alt.Tooltip("net:Q", format="$,.0f"), "lines"])
        line = base.mark_line(color=charts.AMBER, point=alt.OverlayMarkDef(color=charts.AMBER)).encode(
            y=alt.Y("closing:Q", title="Running total", axis=alt.Axis(format="$,.0s", titleColor=charts.AMBER)))
        st.altair_chart(alt.layer(bars, line).resolve_scale(y="independent").properties(height=220), width="stretch")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.dataframe(months, hide_index=True, width="stretch",
                     column_config={"debits": MONEY, "credits": MONEY, "net": MONEY, "closing": MONEY})
    with c2:
        st.dataframe(d["parties"].head(12), hide_index=True, width="stretch",
                     column_config={"vendor": "Party", "amount": MONEY})
        st.dataframe(d["sources"], hide_index=True, width="stretch", column_config={"amount": MONEY})
    st.markdown(ui.section("Every line", "oldest first, with the running total"), unsafe_allow_html=True)
    only = st.toggle("Only flagged lines", key="x2_only")
    lines = d["lines"]
    if only:
        lines = lines.loc[lines["flagged"]]
    tiers = ctx.scored.set_index("line_id")["risk_tier"] if len(ctx.scored) else pd.Series(dtype=object)
    lines = lines.assign(risk_tier=lines["line_id"].map(tiers).fillna(""))
    event = _lines_table(lines, "x2_lines", extra=("running_balance",))
    _actions(_picked(event, lines), ctx, "x2")


# ---------------------------------------------------------------- X-3 -------
def party() -> None:
    common.head("X-3")
    ctx = common.need_engagement()
    if ctx is None:
        return
    s = S()
    counts = ctx.ledger["vendor"].fillna("").astype(str).str.strip()
    parties = counts.loc[counts != ""].value_counts().index.tolist()
    if not parties:
        st.info("The file has no vendor or customer column, so there is nothing to show here.")
        return
    parties = sorted(parties)
    default = s.get("x_party") if s.get("x_party") in parties else parties[0]
    who = st.selectbox("Vendor or customer", parties, index=parties.index(default), key="x3_party")
    s.x_party = who
    d = explore.party_detail(ctx.ledger, ctx.scored, who)
    lines = d["lines"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Lines", f"{len(lines):,}")
    c2.metric("Documents", f"{d['documents']:,}")
    c3.metric("Largest", ui.money(d["largest"]))
    c4.metric("Typical", ui.money(d["median"]))
    c5.metric("Flagged", f"{d['flagged']:,}")
    first, last = d["first"], d["last"]
    if first is not None:
        st.caption(f"First seen {first:%b %d, %Y}, last seen {last:%b %d, %Y}. "
                   f"Mostly posted by {', '.join(d['preparers'].index[:3]) or 'nobody named'}.")
    notes = []
    if len(d["lookalikes"]):
        names = ", ".join(f"{n} ({sim:.0f}% alike)" for n, sim in d["lookalikes"].itertuples(index=False))
        notes.append(("Lookalike", f"Other parties with nearly the same name: {names}. Check they aren't the same "
                                   "company set up twice."))
    if len(d["reused_refs"]):
        refs = ", ".join(f"{r} ({n} lines)" for r, n in d["reused_refs"].items())
        notes.append(("Reused", f"Document numbers used more than twice: {refs}."))
    if d["largest"] and d["median"] and d["largest"] > d["median"] * 10:
        notes.append(("Size", f"The largest line is {d['largest'] / d['median']:.0f} times the typical one."))
    if notes:
        st.markdown(ui.findings(notes), unsafe_allow_html=True)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown(ui.section("By month"), unsafe_allow_html=True)
        if len(d["months"]):
            chart = alt.Chart(d["months"]).mark_bar(color=charts.AMBER).encode(
                x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("amount:Q", title=None, axis=alt.Axis(format="$,.0s")),
                tooltip=["month", "lines", alt.Tooltip("amount:Q", format="$,.0f")]).properties(height=200)
            st.altair_chart(chart, width="stretch")
    with c2:
        st.markdown(ui.section("Accounts used"), unsafe_allow_html=True)
        st.dataframe(d["by_account"], hide_index=True, width="stretch",
                     column_config={"debits": MONEY, "credits": MONEY})
    for kind in ("payables", "receivables"):
        a = aging(ctx.ledger.loc[ctx.ledger["vendor"].astype(str) == who], kind, ctx.eng.period_end)
        if a["open_total"] > 0:
            st.markdown(ui.section(f"Open {kind}", f"as of {ctx.eng.period_end}"), unsafe_allow_html=True)
            st.markdown(ui.findings([(b, ui.money(v)) for b, v in a["totals"].items() if v]), unsafe_allow_html=True)
    st.markdown(ui.section("Every line"), unsafe_allow_html=True)
    tiers = ctx.scored.set_index("line_id")["risk_tier"] if len(ctx.scored) else pd.Series(dtype=object)
    lines = lines.assign(risk_tier=lines["line_id"].map(tiers).fillna(""))
    event = _lines_table(lines, "x3_lines", extra=("reference",))
    _actions(_picked(event, lines), ctx, "x3")


# ---------------------------------------------------------------- X-4 -------
def summarize() -> None:
    common.head("X-4")
    ctx = common.need_engagement()
    if ctx is None:
        return
    tab1, tab2 = st.tabs(["Summarize by", "Descriptions"])
    with tab1:
        fields = explore.SUMMARY_FIELDS
        by = st.multiselect("Group by (one or two)", list(fields), default=["account"], max_selections=2,
                            format_func=lambda f: fields[f], key="x4_by")
        if not by:
            st.caption("Pick at least one column.")
        else:
            table = explore.summarize(ctx.ledger, ctx.scored, by)
            st.caption(f"{len(table):,} groups. Share is each group's part of all the money that moved.")
            st.dataframe(table, hide_index=True, width="stretch", height=460,
                         column_config={"debits": MONEY, "credits": MONEY, "net": MONEY, "largest": MONEY,
                                        "share": st.column_config.ProgressColumn("Share", min_value=0.0,
                                                                                 max_value=float(table["share"].max() or 1),
                                                                                 format="percent")})
            st.download_button("Download this summary (CSV)", table.to_csv(index=False).encode(),
                               f"summary_by_{'_'.join(by)}.csv", "text/csv")
    with tab2:
        groups, rare = explore.description_groups(ctx.ledger, ctx.scored)
        st.caption("Descriptions with the numbers taken out, so 'Inv 49607 marketing' and 'Inv 50112 marketing' "
                   "count as one. Most of a ledger is a few dozen patterns. What doesn't fit is worth a read.")
        c1, c2 = st.columns(2)
        c1.metric("Patterns", f"{len(groups):,}")
        c2.metric("Used once or twice, for real money", f"{rare['description'].nunique() if len(rare) else 0:,}")
        if len(rare):
            st.markdown(ui.section("The odd ones out", "rare wording, larger than a typical line"),
                        unsafe_allow_html=True)
            show = rare.assign(risk_tier=rare["line_id"].map(
                ctx.scored.set_index("line_id")["risk_tier"] if len(ctx.scored) else pd.Series(dtype=object)).fillna(""))
            event = _lines_table(show, "x4_rare", height=240)
            _actions(_picked(event, show), ctx, "x4")
        st.markdown(ui.section("Every pattern"), unsafe_allow_html=True)
        st.dataframe(groups, hide_index=True, width="stretch", height=380, column_config={"amount": MONEY})
