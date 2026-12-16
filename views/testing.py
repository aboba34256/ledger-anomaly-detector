"""Section B: lead, review queue, investigate, duplicates, patterns, digits,
analytics, revenue and fraud risk."""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
import streamlit as st

from ledgerguard import explain_entry, ui
from ledgerguard.analytics import (account_trend, as2401_checklist, compare_periods, manual_share,
                                   numbering_gaps, ratios, revenue_checks, sod_matrix)
from ledgerguard.detectors import RULE_LABELS
from ledgerguard.digits import benford_table, first_two_table, last_two_table, second_digit_table
from ledgerguard.insights import DAYS, entry_rollup, key_findings, people_table, vendor_table, weekday_hour
from ledgerguard.matching import KIND_LABELS, duplicate_pairs, similar_vendor_pairs
from ledgerguard.workflow import STATUSES, TICKMARKS, reviews_from_frame, time_to_close

from . import charts, common, state
from .state import S

TIER_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def _delta(now: float, before: float | None, pct: bool = False):
    if before is None:
        return None
    diff = now - before
    if pct:
        return f"{diff * 100:+.2f} pts"
    return f"{diff:+,.0f}"


# ---------------------------------------------------------------- B-1 -------
def lead() -> None:
    common.head("B-1")
    ctx = common.need_engagement()
    st.markdown(ui.stepper(common.steps(ctx)), unsafe_allow_html=True)
    if ctx is None:
        return
    s = S()
    led, sc, fl = ctx.ledger, ctx.scored, ctx.flags
    prior = ctx.prior
    cmp = compare_periods(led, sc, fl, prior[0], prior[2], prior[1]) if prior is not None else None
    p_led, p_sc = (prior[0], prior[2]) if prior is not None else (None, None)

    flagged_amt = float(sc["abs_amount"].sum()) if len(sc) else 0.0
    high = int((sc["risk_tier"] == "High").sum())
    medium = int((sc["risk_tier"] == "Medium").sum())
    open_n = int((sc["status"] == "open").sum())
    reviewed = 1 - open_n / max(len(sc), 1)
    mat = ctx.materiality
    p_flag_amt = float(p_sc["abs_amount"].sum()) if p_sc is not None else None

    r1 = st.columns(4)
    r1[0].metric("Population lines", f"{len(led):,}", _delta(len(led), len(p_led) if p_led is not None else None),
                 delta_color="off", help="Delta against the prior period.")
    r1[1].metric("Population entries", f"{led['entry_id'].nunique():,}",
                 _delta(led["entry_id"].nunique(), p_led["entry_id"].nunique() if p_led is not None else None),
                 delta_color="off")
    r1[2].metric("Flagged lines", f"{len(sc):,}", _delta(len(sc), len(p_sc) if p_sc is not None else None),
                 delta_color="inverse")
    r1[3].metric("Flagged amount", ui.money(flagged_amt),
                  None if p_flag_amt is None else f"{(flagged_amt - p_flag_amt) / max(p_flag_amt, 1):+.0%}",
                  delta_color="inverse")
    r2 = st.columns(4)
    r2[0].metric("Flagged $ as % of materiality", f"{flagged_amt / mat:.0%}" if mat else "n/a",
                 help="Absolute flagged dollars over overall materiality. Lines overlap, so this is a size cue, "
                      "not a misstatement.")
    r2[1].metric("High / Medium", f"{high:,} / {medium:,}",
                 None if cmp is None else f"{high - cmp['high'][1]:+,} High", delta_color="inverse")
    r2[2].metric("Open", f"{open_n:,}")
    r2[3].metric("Reviewed", f"{reviewed:.0%}")
    if prior is not None:
        st.caption(f"Deltas compare with {s.prior_source}.")

    entries = entry_rollup(sc, fl, ctx.cfg)
    people = people_table(led, sc, fl)
    st.markdown(ui.section("What stands out", "counts from this file"), unsafe_allow_html=True)
    st.markdown(ui.findings([("B-1", t) for t in key_findings(led, fl, sc, entries, people)]), unsafe_allow_html=True)
    if cmp is not None and any(cmp["new"].values()):
        new = cmp["new"]
        bits = [f"{k}: {', '.join(map(str, v[:5]))}" for k, v in new.items() if v]
        st.markdown(ui.findings([("B-7", "New since last year. " + "; ".join(bits))]), unsafe_allow_html=True)

    st.markdown(ui.section("Risk heat map", "click a cell to filter, double-click to clear"), unsafe_allow_html=True)
    view = st.segmented_control("View", ["Account group by month", "Preparer by test"], default="Account group by month",
                                key="heat_view", label_visibility="collapsed")
    work = sc.assign(month=pd.to_datetime(sc["timestamp"]).dt.strftime("%m"), group=charts.account_group(sc))
    if view == "Preparer by test":
        joined = fl.merge(sc[["line_id", "posted_by", "abs_amount"]], on="line_id")
        joined["test"] = joined["rule"].map(RULE_LABELS)
        joined["posted_by"] = joined["posted_by"].fillna("(blank)")
        data = joined.groupby(["posted_by", "test"]).agg(lines=("line_id", "nunique"), amount=("abs_amount", "sum")).reset_index()
        top_tests = data.groupby("test")["lines"].sum().nlargest(12).index
        data = data.loc[data["test"].isin(top_tests)]
        chart = charts.heatmap(data, "test", "posted_by", "lines", "Flagged lines by preparer and test")
        x, y = "test", "posted_by"
    else:
        data = work.groupby(["group", "month"]).agg(lines=("line_id", "size"), amount=("abs_amount", "sum")).reset_index()
        chart = charts.heatmap(data, "month", "group", "lines", "Flagged lines by account group and month",
                               x_title="Month")
        x, y = "month", "group"
    event = st.altair_chart(chart, width="stretch", on_select="rerun", selection_mode="cell", key=f"heat_{view}")
    selection = (event.get("selection") if event is not None else None) or {}
    picked = list(selection.get("cell") or [])
    table = sc
    if picked:
        cell = picked[0]
        if view == "Preparer by test":
            lines = fl.loc[fl["rule"].map(RULE_LABELS) == cell.get(x), "line_id"]
            table = sc.loc[sc["line_id"].isin(lines) & (sc["posted_by"].fillna("(blank)") == cell.get(y))]
        else:
            table = work.loc[(work["month"] == cell.get(x)) & (work["group"] == cell.get(y))]
        st.caption(f"Filtered to {cell.get(y)}, {cell.get(x)}: {len(table):,} lines.")

    st.markdown(ui.section("Open High-risk lines", "top 20"), unsafe_allow_html=True)
    queue = table.loc[(table["risk_tier"] == "High") & (table["status"] == "open")].sort_values("risk_score", ascending=False)
    if picked and queue.empty:
        queue = table.sort_values("risk_score", ascending=False)
    show = queue.head(20).assign(tier=lambda d: d["risk_tier"].map(ui.stamp),
                                 amount_=lambda d: d["amount"].map(lambda v: f"{v:,.2f}"),
                                 score=lambda d: d["risk_score"].map(lambda v: f"{v:.2f}"))
    if show.empty:
        st.success("No open High-risk lines. Every one has a mark.")
    else:
        st.markdown(ui.table(show[["tier", "entry_id", "date", "account", "posted_by", "amount_", "score", "rule_labels"]]
                             .rename(columns={"tier": "", "entry_id": "entry", "posted_by": "preparer",
                                              "amount_": "amount", "rule_labels": "why"}),
                             numeric=("amount", "score"), html_cols=("",)), unsafe_allow_html=True)
        st.page_link(s["_pages"]["B-2"], label="Mark them on B-2 Review queue")
    ttc = time_to_close(s.trail.frame())
    if len(ttc):
        st.caption(f"Median time to close a reviewed line: {ttc['hours'].median():.1f} hours across {len(ttc)} lines.")

    c1, c2 = st.columns([1, 2])
    with c1:
        st.altair_chart(charts.tier_bars(sc), width="stretch")
    with c2:
        m = led.assign(month=led["timestamp"].dt.strftime("%m")).groupby("month").size().rename("lines").to_frame()
        m["flagged"] = sc.assign(month=pd.to_datetime(sc["timestamp"]).dt.strftime("%m")).groupby("month").size()
        st.altair_chart(charts.monthly(m.fillna(0).reset_index()), width="stretch")


# ---------------------------------------------------------------- B-2 -------
def queue() -> None:
    common.head("B-2")
    ctx = common.need_engagement()
    if ctx is None:
        return
    s = S()
    sc, fl = ctx.scored, ctx.flags
    st.markdown(ui.legend(), unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns([1, 1.4, 1, 1.4])
    tiers = c1.multiselect("Tier", ["High", "Medium", "Low"], default=["High", "Medium"])
    tests = c2.multiselect("Test", sorted(fl["rule"].map(RULE_LABELS).dropna().unique()))
    statuses = c3.multiselect("Status", list(STATUSES), default=["open"])
    search = c4.text_input("Search entry, account, vendor, preparer, description")
    view = sc.loc[sc["risk_tier"].isin(tiers or ["High", "Medium", "Low"])]
    if tests:
        hit = fl.loc[fl["rule"].map(RULE_LABELS).isin(tests), "line_id"]
        view = view.loc[view["line_id"].isin(hit)]
    if statuses:
        view = view.loc[view["status"].isin(statuses)]
    if search:
        hay = view[["entry_id", "account", "vendor", "posted_by", "description"]].astype(str).agg(" ".join, axis=1)
        view = view.loc[hay.str.contains(re.escape(search), case=False)]
    view = view.sort_values(["risk_score", "abs_amount"], ascending=False)
    if "materiality_impact" in view and ctx.materiality:
        if st.toggle("Sort by size against performance materiality", value=False):
            view = view.sort_values("materiality_impact", ascending=False)
    st.caption(f"{len(view):,} of {len(sc):,} flagged lines. Showing up to 400.")
    cols = ["line_id", "entry_id", "date", "account", "vendor", "posted_by", "amount", "risk_tier", "risk_score",
            "rule_labels", "tickmark", "status", "reviewer", "review_note"]
    grid = view[[c for c in cols if c in view.columns]].head(400).reset_index(drop=True)
    edited = st.data_editor(
        grid, hide_index=True, width="stretch", height=520, key="queue_grid",
        disabled=[c for c in grid.columns if c not in ("tickmark", "status", "reviewer", "review_note")] if not common.read_only()
        else list(grid.columns),
        column_config={
            "line_id": st.column_config.TextColumn("Line", width="small"),
            "entry_id": st.column_config.TextColumn("Entry", width="small"),
            "amount": st.column_config.NumberColumn("Amount", format="%.2f"),
            "risk_tier": st.column_config.TextColumn("Tier", width="small"),
            "risk_score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f"),
            "rule_labels": st.column_config.TextColumn("Why", width="large"),
            "tickmark": st.column_config.SelectboxColumn("Tick", options=list(TICKMARKS), width="small"),
            "status": st.column_config.SelectboxColumn("Status", options=list(STATUSES)),
            "reviewer": st.column_config.TextColumn("Reviewer", width="small"),
            "review_note": st.column_config.TextColumn("Note", width="large"),
        },
    )
    c1, c2 = st.columns([1, 3])
    if c1.button("Save marks", type="primary", disabled=common.read_only()):
        n = state.save_reviews(reviews_from_frame(edited), ctx)
        st.toast(f"{n} line{'s' if n != 1 else ''} updated and logged.")
        st.rerun()
    c2.caption("Marking a line 'expected recurring' stops the same test firing again on the same account and "
               "vendor. The original line keeps its mark, and the suppression is listed on the workpaper.")
    if s.suppressions:
        with st.expander(f"Suppressions in force ({len(s.suppressions)})"):
            st.dataframe(pd.DataFrame(s.suppressions, columns=["rule", "account", "vendor", "from line"]),
                         hide_index=True, width="stretch")
            if st.button("Clear suppressions"):
                s.suppressions = []
                state.log("clear", "suppressions")
                st.rerun()


# ---------------------------------------------------------------- B-3 -------
def _parts(breakdown: str) -> pd.DataFrame:
    rows, score = [], 0.0
    for chunk in str(breakdown).split(" | "):
        m = re.match(r"(.+?) \((\d*\.?\d+)\):", chunk.strip())
        if not m:
            continue
        w = float(m.group(2))
        after = 1 - (1 - score) * (1 - w)
        rows.append({"test": m.group(1), "weight": w, "before": score, "after": after})
        score = after
    return pd.DataFrame(rows)


def investigate() -> None:
    common.head("B-3")
    ctx = common.need_engagement()
    if ctx is None:
        return
    s = S()
    sc = ctx.scored.sort_values("risk_score", ascending=False)
    if sc.empty:
        st.info("Nothing flagged.")
        return
    entries = list(dict.fromkeys(sc["entry_id"]))
    default = s.focus_line if s.focus_line in entries else entries[0]
    entry = st.selectbox("Entry", entries, index=entries.index(default),
                         format_func=lambda e: f"{e}  ·  {sc.loc[sc['entry_id'] == e, 'risk_tier'].iloc[0]}  ·  "
                                               f"{sc.loc[sc['entry_id'] == e, 'risk_score'].max():.2f}")
    s.focus_line = entry
    lines = ctx.ledger.loc[ctx.ledger["entry_id"] == entry]
    flagged = sc.loc[sc["entry_id"] == entry]
    st.markdown(ui.section(f"Entry {entry}", f"{len(lines)} lines, {len(flagged)} flagged"), unsafe_allow_html=True)
    show = lines[["line_id", "date", "account", "vendor", "description", "debit", "credit", "posted_by", "approved_by"]].copy()
    tier = dict(zip(flagged["line_id"], flagged["risk_tier"]))
    show.insert(0, "", show["line_id"].map(lambda x: ui.stamp(tier[x]) if x in tier else ""))
    for col in ("debit", "credit"):
        show[col] = show[col].map(lambda v: f"{v:,.2f}" if v else "")
    totals = {"debit": f"{lines['debit'].sum():,.2f}", "credit": f"{lines['credit'].sum():,.2f}", "description": "Total"}
    st.markdown(ui.table(show, numeric=("debit", "credit"), total=totals, html_cols=("",)), unsafe_allow_html=True)

    for row in flagged.itertuples():
        st.markdown(ui.section(f"Line {row.line_id}", f"{row.risk_tier}, score {row.risk_score:.2f}"),
                    unsafe_allow_html=True)
        c1, c2 = st.columns([1.2, 1])
        with c1:
            for reason in str(row.reasons).split(" | "):
                st.markdown(f"- {reason}")
            if ctx.truth is not None:
                planted = ctx.truth.loc[ctx.truth["line_id"] == row.line_id, "injected_type"]
                label = planted.iloc[0] if len(planted) else "clean"
                st.caption(f"Answer key: {'planted as ' + label.replace('|', ', ') if label != 'clean' else 'clean line, a false positive'}.")
        with c2:
            parts = _parts(row.breakdown)
            if len(parts):
                st.altair_chart(charts.breakdown(parts), width="stretch")
        note, _ = explain_entry(pd.Series(row._asdict()), use_llm=False)
        st.markdown(f'<div class="finding"><span class="ref">Next step</span>{ui.esc(note)}</div>', unsafe_allow_html=True)

    with st.expander("Draft a workpaper note with Claude (optional, off by default)"):
        st.caption("Sends only the flag reasons, tier and test names for the top line to Anthropic. No names, "
                   "vendors, descriptions or ids. The result is a draft and never concludes on intent.")
        key = os.getenv("ANTHROPIC_API_KEY", "")
        try:
            key = key or st.secrets.get("ANTHROPIC_API_KEY", "")
        except Exception:  # noqa: BLE001 - no secrets file
            pass
        key = st.text_input("Anthropic API key", value="", type="password") or key
        on = st.toggle("Draft with Claude", value=False, disabled=not key)
        if on and key:
            top = flagged.iloc[0]
            note, source = explain_entry(top, use_llm=True, api_key=key)
            st.markdown(f"**Draft ({'Claude' if source == 'claude' else 'template, Claude unavailable'})**")
            st.write(note)


# ---------------------------------------------------------------- B-4 -------
@st.cache_data(show_spinner="Pairing possible duplicates")
def _pairs(ledger: pd.DataFrame, window: int, tol: float, min_amount: float, vscore: float):
    return duplicate_pairs(ledger, window_days=window, tolerance=tol, min_amount=min_amount, vendor_threshold=vscore)


def duplicates() -> None:
    common.head("B-4")
    ctx = common.need_engagement()
    if ctx is None:
        return
    cfg = ctx.cfg
    pairs = _pairs(ctx.ledger, cfg.near_dup_window_days, cfg.near_dup_tolerance, cfg.near_dup_min_amount,
                   cfg.vendor_match_score)
    c1, c2, c3 = st.columns(3)
    c1.metric("Pairs", f"{len(pairs):,}")
    c2.metric("Same invoice", f"{int((pairs['kind'].isin(['exact', 'invoice'])).sum()) if len(pairs) else 0:,}")
    c3.metric("Near or transposed", f"{int((pairs['kind'].isin(['near', 'transposed'])).sum()) if len(pairs) else 0:,}")
    if pairs.empty:
        st.success("No duplicate pairs at these settings.")
    else:
        kinds = st.multiselect("Kind", sorted(pairs["kind"].unique()), format_func=lambda k: KIND_LABELS.get(k, k))
        view = pairs.loc[pairs["kind"].isin(kinds)] if kinds else pairs
        show = view.assign(kind=view["kind"].map(lambda k: KIND_LABELS.get(k, k)))
        for col in ("amount_a", "amount_b"):
            show[col] = show[col].map(lambda v: f"{v:,.2f}")
        show = show[["kind", "party", "entry_a", "date_a", "ref_a", "amount_a", "entry_b", "date_b", "ref_b", "amount_b",
                     "days_apart"]].rename(columns={"entry_a": "first entry", "date_a": "date", "ref_a": "invoice",
                                                    "amount_a": "amount", "entry_b": "second entry", "date_b": "date ",
                                                    "ref_b": "invoice ", "amount_b": "amount ", "days_apart": "days"})
        st.markdown(ui.table(show.head(60), numeric=("amount", "amount ", "days")), unsafe_allow_html=True)
        st.caption("The second line of each pair is the one flagged. Agree both to the vendor statement.")
    st.markdown(ui.section("Vendor names that look like one vendor", f"similarity {cfg.vendor_match_score:.0f} or more"),
                unsafe_allow_html=True)
    names = ctx.ledger["vendor"].dropna().unique()
    sim = similar_vendor_pairs(names, cfg.vendor_match_score)
    if sim.empty:
        st.caption("None found.")
    else:
        st.markdown(ui.table(sim.head(30).assign(similarity=sim["similarity"].round(0)), numeric=("similarity",)),
                    unsafe_allow_html=True)


# ---------------------------------------------------------------- B-5 -------
def patterns() -> None:
    common.head("B-5")
    ctx = common.need_engagement()
    if ctx is None:
        return
    led, sc, fl = ctx.ledger, ctx.scored, ctx.flags
    st.markdown(ui.section("Segregation of duties", "entries by preparer and approver"), unsafe_allow_html=True)
    sod = sod_matrix(led)
    if sod.empty:
        st.caption("The file has no preparer column.")
    else:
        st.dataframe(sod, width="stretch")
        diag = sum(int(sod.loc[p, p]) for p in sod.index if p in sod.columns)
        st.caption(f"Self-approved entries (the diagonal): {diag}. Approver '(none)' means no approval recorded.")
        if ctx.cfg.authorized_preparers:
            outside = sorted(set(led["posted_by"].dropna()) - set(ctx.cfg.authorized_preparers))
            st.caption("Preparers outside the authorized list: " + (", ".join(outside) if outside else "none."))
    st.markdown(ui.section("People"), unsafe_allow_html=True)
    people = people_table(led, sc, fl)
    st.dataframe(people, width="stretch", hide_index=True,
                 column_config={"flag_rate": st.column_config.ProgressColumn("Flag rate", min_value=0.0, max_value=1.0,
                                                                             format="%.2f")})
    ms = manual_share(led)
    if not ms.empty:
        st.markdown(ui.section("Manual journal share", "by preparer and month"), unsafe_allow_html=True)
        st.dataframe(ms.style.format("{:.0%}"), width="stretch")
        sensitive = fl.loc[fl["rule"] == "manual_sensitive"]
        st.caption(f"Manual entries to revenue, suspense or reserves: {sensitive['line_id'].nunique()} lines.")
    st.markdown(ui.section("When flagged lines were posted", "weekday by hour"), unsafe_allow_html=True)
    wh = weekday_hour(sc)
    if len(wh):
        import altair as alt
        chart = alt.Chart(wh).mark_rect(stroke="#FFFDF8").encode(
            x=alt.X("hour:O", title="Hour"), y=alt.Y("day:N", sort=list(DAYS), title=None),
            color=alt.Color("lines:Q", scale=alt.Scale(range=["#F3EBDD", charts.PENCIL]), legend=None),
            tooltip=["day", "hour", "lines"]).properties(height=200)
        st.altair_chart(chart, width="stretch")
    st.markdown(ui.section("Vendors and customers"), unsafe_allow_html=True)
    st.dataframe(vendor_table(led, sc).head(40), width="stretch", hide_index=True)
    st.markdown(ui.section("Numbering gaps", "missing entry numbers"), unsafe_allow_html=True)
    gaps = numbering_gaps(led)
    if gaps.empty:
        st.caption("No gaps.")
    else:
        st.markdown(ui.table(gaps.head(30), numeric=("after", "before", "missing")), unsafe_allow_html=True)


# ---------------------------------------------------------------- B-6 -------
def digits_page() -> None:
    common.head("B-6")
    ctx = common.need_engagement()
    if ctx is None:
        return
    amounts = ctx.ledger["abs_amount"]
    first, fs = benford_table(amounts)
    second, ss = second_digit_table(amounts)
    two, ts = first_two_table(amounts)
    last, ls = last_two_table(amounts)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("First digit MAD", f"{fs['mad']:.4f}", fs["conformity"], delta_color="off")
    c2.metric("Second digit MAD", f"{ss['mad']:.4f}", ss["conformity"], delta_color="off")
    c3.metric("First two MAD", f"{ts['mad']:.4f}", ts.get("conformity", ""), delta_color="off")
    c4.metric("Ending in 00", f"{ls['share_00']:.1%}", "expected 1.0%", delta_color="off")
    c1, c2 = st.columns(2)
    c1.altair_chart(charts.digits(first, "First digit against Benford"), width="stretch")
    c2.altair_chart(charts.digits(second, "Second digit against Benford", "second digit"), width="stretch")
    st.markdown(ui.section("First two digits", "largest z-scores"), unsafe_allow_html=True)
    worst = two.reindex(two["z"].abs().sort_values(ascending=False).index).head(10)
    st.markdown(ui.table(worst.assign(expected=worst["expected"].map("{:.2%}".format),
                                      observed=worst["observed"].map("{:.2%}".format), z=worst["z"].map("{:.2f}".format)),
                         numeric=("expected", "observed", "count", "z")), unsafe_allow_html=True)
    st.caption("A z above 1.96 is a spike worth reading the lines behind. Benford fits amounts that span several "
               "orders of magnitude; it does not fit fixed prices, payroll or capped reimbursements.")
    st.markdown(ui.section("Last two digits", "invented numbers favour 00 and 50"), unsafe_allow_html=True)
    st.altair_chart(charts.digits(last, "Last two digits (flat 1% expected)", "last two"), width="stretch")
    if ls["spikes"]:
        st.caption("Spikes at z of 3 or more: " + ", ".join(ls["spikes"]))


# ---------------------------------------------------------------- B-7 -------
def analytics_page() -> None:
    common.head("B-7")
    ctx = common.need_engagement()
    if ctx is None:
        return
    s = S()
    prior_ledger = ctx.prior[0] if ctx.prior is not None else None
    c1, c2 = st.columns(2)
    pm = ctx.eng.materiality.performance
    dollars = c1.number_input("Investigate variances over ($)", min_value=0.0, value=float(round(pm * 0.5, -2) if pm else 10_000),
                              step=1_000.0, format="%.0f", help="Defaults to half of performance materiality.")
    pct = c2.slider("and over (%)", 5, 100, 20, 5) / 100
    trend = account_trend(ctx.ledger, prior_ledger, dollars, pct)
    basis = "the same month last year" if prior_ledger is not None else "the average of the three months before"
    st.caption(f"Expectation: {basis}.")
    if trend.empty:
        st.info("Not enough months to form an expectation.")
    else:
        flagged = trend.loc[trend["investigate"]]
        st.metric("Account-months to investigate", f"{len(flagged):,}", f"of {len(trend):,}", delta_color="off")
        accounts = list(flagged.groupby("account")["variance"].apply(lambda v: v.abs().sum()).sort_values(ascending=False).index) \
            or list(trend["account"].unique())
        pick = st.selectbox("Account", accounts)
        one = trend.loc[trend["account"] == pick].rename(columns={"expected": "expectation"})
        st.altair_chart(charts.trend(one[["month", "actual", "expectation"]], pick), width="stretch")
        st.dataframe(flagged.sort_values("variance", key=lambda v: v.abs(), ascending=False).head(50),
                     width="stretch", hide_index=True,
                     column_config={"actual": st.column_config.NumberColumn(format="%.0f"),
                                    "expected": st.column_config.NumberColumn(format="%.0f"),
                                    "variance": st.column_config.NumberColumn(format="%.0f"),
                                    "variance_pct": st.column_config.NumberColumn(format="%.2f")})
    st.markdown(ui.section("Ratios by month", "gross margin, receivables, DSO"), unsafe_allow_html=True)
    st.dataframe(ratios(ctx.ledger), width="stretch", hide_index=True,
                 column_config={"gross_margin": st.column_config.NumberColumn(format="%.3f"),
                                "dso": st.column_config.NumberColumn("DSO (days)", format="%.1f")})
    if ctx.prior is not None:
        st.markdown(ui.section("Against the prior period", s.prior_source), unsafe_allow_html=True)
        cmp = compare_periods(ctx.ledger, ctx.scored, ctx.flags, ctx.prior[0], ctx.prior[2], ctx.prior[1])
        c1, c2, c3 = st.columns(3)
        c1.metric("Flag rate", f"{cmp['flag_rate'][0]:.2%}", f"{(cmp['flag_rate'][0] - cmp['flag_rate'][1]) * 100:+.2f} pts",
                  delta_color="inverse")
        c2.metric("High lines", f"{cmp['high'][0]:,}", f"{cmp['high'][0] - cmp['high'][1]:+,}", delta_color="inverse")
        c3.metric("Flagged amount", ui.money(cmp["flagged_amount"][0]),
                  f"{(cmp['flagged_amount'][0] - cmp['flagged_amount'][1]) / max(cmp['flagged_amount'][1], 1):+.0%}",
                  delta_color="inverse")
        moved = cmp["tests"].loc[cmp["tests"]["change"].abs() > 0].sort_values("change", ascending=False)
        if len(moved):
            st.dataframe(moved, width="stretch", hide_index=True)
        else:
            st.caption("Test rates are the same as last year.")
    else:
        st.caption("Load a prior-period ledger on A-2 to compare against last year.")


# ---------------------------------------------------------------- B-8 -------
def fraud() -> None:
    common.head("B-8")
    ctx = common.need_engagement()
    if ctx is None:
        return
    st.markdown(ui.section("Revenue", "presumed fraud risk, AU-C 240.26 / AS 2401.41"), unsafe_allow_html=True)
    rc = revenue_checks(ctx.ledger, ctx.flags, ctx.cfg)
    st.markdown(ui.table(rc.assign(amount=rc["amount"].map(lambda v: f"{v:,.0f}")), numeric=("count", "amount")),
                unsafe_allow_html=True)
    st.markdown(ui.section("AS 2401.61 characteristics", "and the tests that cover each"), unsafe_allow_html=True)
    ck = as2401_checklist(ctx.flags)
    ck.insert(0, "", np.where(ck["tests_that_fired"] > 0, '<span class="tm">E</span>', '<span class="tm">&#10003;</span>'))
    st.markdown(ui.table(ck, numeric=("lines_flagged", "tests_that_fired"), html_cols=("",)), unsafe_allow_html=True)
    st.caption("A pencil E means at least one covering test fired, so lines need review. A check mark means the "
               "tests ran and found nothing. Either way, the auditor still inquires of management and reads the "
               "board minutes; software covers the entries, not the inquiry.")
