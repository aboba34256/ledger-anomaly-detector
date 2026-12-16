"""Section B, continued: money flows, the year-end window, and aging."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ledgerguard import flows, ui, yearend
from ledgerguard.aging import BUCKET_LABELS, aging

from . import charts, common
from .explore import MONEY, _actions, _lines_table, _picked
from .state import S


def _tier(ctx, frame: pd.DataFrame) -> pd.DataFrame:
    tiers = ctx.scored.set_index("line_id")["risk_tier"] if len(ctx.scored) else pd.Series(dtype=object)
    return frame.assign(risk_tier=frame["line_id"].map(tiers).fillna(""))


@st.cache_data(show_spinner=False)
def _flows(ledger: pd.DataFrame):
    return flows.account_flows(ledger)


# ---------------------------------------------------------------- B-9 -------
def money_flows() -> None:
    common.head("B-9")
    ctx = common.need_engagement()
    if ctx is None:
        return
    led = ctx.ledger
    table = _flows(led)
    rare = table.loc[table["rare"]]
    middles = flows.pass_through_accounts(led)
    paths = flows.three_account_paths(led, middles)
    parked = flows.parked_items(led, ctx.eng.period_end, middles)
    wrong = flows.wrong_side(led)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Account-to-account flows", f"{len(table):,}")
    c2.metric("Rare flows", f"{len(rare):,}")
    c3.metric("Parked and never cleared", ui.money(parked["amount"].sum()) if len(parked) else "$0")
    c4.metric("On the wrong side", f"{len(wrong):,}")

    st.markdown(ui.section("Where the money went", "credited account to debited account"), unsafe_allow_html=True)
    st.caption("Each row is money leaving one account and landing in another, summed over the year. A handful of "
               "flows carry nearly everything; the rare ones between busy accounts are the ones to ask about.")
    top = table.head(12).assign(flow=lambda d: d["from"].astype(str).str[:22] + " → " + d["to"].astype(str).str[:22])
    chart = alt.Chart(top).mark_bar(color=charts.FAINT).encode(
        y=alt.Y("flow:N", sort="-x", title=None), x=alt.X("amount:Q", title=None, axis=alt.Axis(format="$,.0s")),
        color=alt.condition("datum.rare", alt.value(charts.PENCIL), alt.value(charts.INK)),
        tooltip=["from", "to", "entries", alt.Tooltip("amount:Q", format="$,.0f")]).properties(height=300)
    st.altair_chart(chart, width="stretch")
    if len(rare):
        st.markdown(ui.findings([("Rare", f"{r['from']} to {r['to']}: {int(r['entries'])} "
                                          f"entr{'y' if r['entries'] == 1 else 'ies'}, {ui.money(r['amount'])}. "
                                          "Both accounts are busy, but they almost never meet.")
                                 for _, r in rare.head(6).iterrows()]), unsafe_allow_html=True)
    with st.expander(f"Every flow ({len(table):,})"):
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "amount": MONEY, "share": st.column_config.NumberColumn(format="percent")})

    st.markdown(ui.section("Through a clearing account", "in and straight back out"), unsafe_allow_html=True)
    if middles:
        st.caption("Watching " + ", ".join(middles) + ". Money that goes in and comes straight back out to a "
                   "different account can hide where it really went.")
    else:
        st.caption("No clearing, suspense or barely used balance-sheet account in this file.")
    if len(paths):
        st.dataframe(paths, hide_index=True, width="stretch", column_config={"amount": MONEY})
    elif middles:
        st.caption("Nothing went in and straight back out within a week.")
    if len(parked):
        st.markdown(ui.findings([("Parked", f"{len(parked)} amount{'s' if len(parked) != 1 else ''} put into "
                                            f"{parked['account'].iloc[0]} never came back out, "
                                            f"{ui.money(parked['amount'].sum())} in all. The oldest has sat there "
                                            f"{int(parked['days_open'].max())} days. Ask what they are and where they belong.")]),
                    unsafe_allow_html=True)
        st.dataframe(parked, hide_index=True, width="stretch", column_config={"amount": MONEY})

    st.markdown(ui.section("Posted on the wrong side", "debits to revenue, credits to expense"),
                unsafe_allow_html=True)
    st.caption("Revenue normally only takes credits and expenses debits. Returns, refunds and reversals are "
               "left out when the description says so; what's left needs a reason.")
    if len(wrong):
        show = _tier(ctx, wrong)
        event = _lines_table(show, "b9_wrong", height=260, extra=("what",))
        _actions(_picked(event, show), ctx, "b9")
    else:
        st.caption("None found.")


# ---------------------------------------------------------------- B-10 ------
def year_end() -> None:
    common.head("B-10")
    ctx = common.need_engagement()
    if ctx is None:
        return
    led, eng = ctx.ledger, ctx.eng
    c1, c2 = st.columns(2)
    days = int(c1.number_input("Days before year end to look at", min_value=1, max_value=60, value=7, step=1,
                               key="b10_days"))
    manual_only = c2.toggle("Manual entries only for the profit check", value=True, key="b10_manual",
                            help="Subledger postings (sales, bills, payroll) are usually tested elsewhere.")
    window = yearend.cutoff_window(led, eng.period_end, days)
    boosts = yearend.profit_boosts(led, ctx.scored, eng.period_end, max(days, 31), manual_only)
    recurring = yearend.recurring_check(led, eng.period_start, eng.period_end)
    series = yearend.recurring_series(led)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Lines in the last {days} days", f"{(window['why'] == 'Dated in the last days').sum():,}")
    c2.metric("Posted after the close", f"{(window['why'] != 'Dated in the last days').sum():,}")
    c3.metric("Profit added by late entries", ui.money(boosts["effect"].sum()) if len(boosts) else "$0")
    c4.metric("Recurring entries out of pattern", f"{len(recurring):,}")

    st.markdown(ui.section("Cut-off window", f"through {eng.period_end}"), unsafe_allow_html=True)
    st.caption("The last days of the year and anything posted after the books closed. Pick lines here for "
               "cut-off testing: agree each to a shipping document, receiving report or invoice date.")
    if len(window):
        by_kind = window.groupby("kind")["abs_amount"].agg(["size", "sum"]).reset_index()
        st.markdown(ui.findings([(k.capitalize(), f"{n:,} lines, {ui.money(v)}") for k, n, v in by_kind.itertuples(index=False)]),
                    unsafe_allow_html=True)
        show = _tier(ctx, window)
        event = _lines_table(show, "b10_window", height=300, extra=("why",))
        _actions(_picked(event, show), ctx, "b10w")
    else:
        st.caption("No lines in the window.")

    st.markdown(ui.section("Entries that lifted profit", f"last {max(days, 31)} days, balance sheet to P&L"),
                unsafe_allow_html=True)
    st.caption("Credits to revenue or expense against a balance-sheet account make the year look better. "
               "Late, manual ones are where management override shows up most (AS 2401.61).")
    if len(boosts):
        share = boosts["effect"].sum() / ctx.materiality if ctx.materiality else 0
        if share:
            st.markdown(ui.findings([("Size", f"Together they add {ui.money(boosts['effect'].sum())} to profit, "
                                              f"{share:.0%} of overall materiality.")]), unsafe_allow_html=True)
        st.dataframe(boosts, hide_index=True, width="stretch", column_config={"effect": MONEY})
    else:
        st.caption("No " + ("manual " if manual_only else "") + "entry near year end added to profit. "
                   "The late manual entries in this file are accruals that lower it.")

    st.markdown(ui.section("Recurring entries", "missed months, doubles and jumps"), unsafe_allow_html=True)
    st.caption("Rent, insurance and service contracts usually post once a month for about the same amount. A "
               "missed month can mean an unrecorded bill; a month posted twice can be a duplicate.")
    if len(series):
        st.caption("Treated as recurring: " + "; ".join(f"{a} with {p or 'no party'} ({m} months)"
                                                         for a, p, m in series[["account", "party", "months"]].head(6)
                                                         .itertuples(index=False)) + ".")
    if len(recurring):
        st.dataframe(recurring, hide_index=True, width="stretch", column_config={"amount": MONEY, "usual": MONEY})
    else:
        st.caption("Every recurring entry posted once a month at its usual amount.")


# ---------------------------------------------------------------- B-11 ------
def aging_page() -> None:
    common.head("B-11")
    ctx = common.need_engagement()
    if ctx is None:
        return
    s = S()
    kind = st.radio("Ledger", ["payables", "receivables"], horizontal=True, key="b11_kind",
                    format_func=str.capitalize)
    a = aging(ctx.ledger, kind, ctx.eng.period_end)
    if not a["accounts"]:
        st.info(f"No {kind} account found by name. Aging needs an account called something like "
                f"'Accounts {'Payable' if kind == 'payables' else 'Receivable'}'.")
        return
    st.caption(f"From {', '.join(a['accounts'])}, as of {ctx.eng.period_end}. Payments are matched to the oldest "
               "bill first. The file only covers this year, so anything paid from last year's balance shows up "
               "as paid more than billed.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Open at year end", ui.money(a["open_total"]))
    over90 = a["totals"]["91 to 180"] + a["totals"]["Over 180"]
    c2.metric("Over 90 days", ui.money(over90))
    c3.metric("Paid more than billed", f"{len(a['wrong_way']):,} parties")
    totals = pd.DataFrame({"bucket": BUCKET_LABELS, "open": [a["totals"][b] for b in BUCKET_LABELS]})
    chart = alt.Chart(totals).mark_bar(color=charts.AMBER).encode(
        x=alt.X("bucket:O", sort=BUCKET_LABELS, title="Days old", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("open:Q", title=None, axis=alt.Axis(format="$,.0s")),
        color=alt.condition("datum.bucket == 'Over 180' || datum.bucket == '91 to 180'",
                            alt.value(charts.PENCIL), alt.value(charts.AMBER)),
        tooltip=["bucket", alt.Tooltip("open:Q", format="$,.0f")]).properties(height=200)
    st.altair_chart(chart, width="stretch")
    if a["open_total"] and over90 / a["open_total"] > 0.25:
        word = "bills still unpaid" if kind == "payables" else "customer balances still uncollected"
        st.markdown(ui.findings([("Old", f"{over90 / a['open_total']:.0%} of the open balance is over 90 days old. "
                                         f"Ask whether those {word} are real and, for receivables, whether the "
                                         "allowance covers them.")]), unsafe_allow_html=True)
    st.markdown(ui.section("By party", "click a row to open it"), unsafe_allow_html=True)
    table = a["by_party"]
    cfg = {b: MONEY for b in [*BUCKET_LABELS, "Total"]}
    event = st.dataframe(table, hide_index=True, width="stretch", key=f"b11_{kind}", on_select="rerun",
                         selection_mode="single-row", column_config={"party": "Party", **cfg})
    rows = event.selection.rows if event and event.selection else []
    if rows and st.button(f"Open {table.iloc[rows[0]]['party']}", key="b11_open"):
        common.go("X-3", x_party=table.iloc[rows[0]]["party"])
    if len(a["wrong_way"]):
        st.markdown(ui.section("Paid more than billed", "overpayments, mispostings or last year's balance"),
                    unsafe_allow_html=True)
        st.dataframe(a["wrong_way"], hide_index=True, width="stretch",
                     column_config={"billed": MONEY, "paid": MONEY, "excess": MONEY})
    with st.expander(f"Open items ({len(a['open_items']):,})"):
        st.dataframe(a["open_items"], hide_index=True, width="stretch", column_config={"open": MONEY})
        st.download_button("Download open items (CSV)", a["open_items"].to_csv(index=False).encode(),
                           f"{kind}_aging.csv", "text/csv")
    s["_aging_seen"] = True
