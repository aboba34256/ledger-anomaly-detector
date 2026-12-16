"""Section C: sampling, conclusions, sign-off and the binder."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ledgerguard import flows, yearend
from ledgerguard import misstatements as ms
from ledgerguard.aging import aging
from ledgerguard import ui
from ledgerguard.analytics import account_trend, as2401_checklist
from ledgerguard.digits import benford_table, first_two_table, last_two_table, second_digit_table
from ledgerguard.matching import duplicate_pairs
from ledgerguard.quality import quality_screen
from ledgerguard.sampling import (high_plus_sample, key_items, monetary_unit_sample, mus_sample_size,
                                  random_sample, stratify, systematic_sample)
from ledgerguard.workpaper import REFS, Binder, pdf, workbook

from . import common, state
from .state import S

METHODS = {
    "Monetary unit (MUS)": "Each dollar has an equal chance, so large lines are more likely to be picked.",
    "100% of High plus a random Medium sample": "Every High line is tested; Medium lines are sampled.",
    "Random": "Every line has an equal chance.",
    "Systematic": "Every k-th line in date order after a random start.",
}
POPULATIONS = ["Flagged lines", "Whole ledger"]


# ---------------------------------------------------------------- C-1 -------
def sampling() -> None:
    common.head("C-1")
    ctx = common.need_engagement()
    if ctx is None:
        return
    s = S()
    eng = ctx.eng
    st.markdown(ui.section("Population", "stratified"), unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    pop_name = c1.radio("Population", POPULATIONS, horizontal=True)
    by = c2.selectbox("Stratify by", ["amount band", "account", "source", "preparer", "risk tier"])
    population = ctx.scored if pop_name == "Flagged lines" else ctx.ledger
    if by == "risk tier" and "risk_tier" not in population:
        by = "amount band"
    strata = stratify(population, by)
    st.markdown(ui.table(strata.assign(amount=strata["amount"].map(lambda v: f"{v:,.0f}"),
                                       largest=strata["largest"].map(lambda v: f"{v:,.0f}"),
                                       share_of_amount=strata["share_of_amount"].map("{:.1%}".format)),
                         numeric=("lines", "amount", "largest", "share_of_amount")), unsafe_allow_html=True)

    st.markdown(ui.section("Sample size", "n = (book value x RF) / (TM - EM x EF)"), unsafe_allow_html=True)
    book = float(population["abs_amount"].sum())
    c1, c2, c3, c4 = st.columns(4)
    bv = c1.number_input("Book value ($)", min_value=0.0, value=round(book, 0), step=1_000.0, format="%.0f")
    tm = c2.number_input("Tolerable misstatement ($)", min_value=0.0,
                         value=float(round(eng.materiality.performance or book * 0.05, 0)), step=1_000.0, format="%.0f",
                         help="Defaults to performance materiality.")
    em = c3.number_input("Expected misstatement ($)", min_value=0.0, value=0.0, step=1_000.0, format="%.0f")
    conf = c4.selectbox("Confidence", [0.95, 0.90, 0.80, 0.75], format_func=lambda v: f"{v:.0%}")
    size = mus_sample_size(bv, tm, em, conf)
    c1, c2, c3 = st.columns(3)
    c1.metric("Sample size", f"{size['n']:,}")
    c2.metric("Sampling interval", ui.money(size["interval"]))
    c3.metric("Reliability / expansion factor", f"{size['reliability_factor']:.2f} / {size['expansion_factor']:.2f}")
    st.caption(size["note"])

    st.markdown(ui.section("Key items", "tested in full, then left out of the sample"), unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2])
    use_key = c1.toggle("Test every large line in full", value=bool(s.get("key_on", True)), key="key_toggle")
    key_cut = c2.number_input("Key item threshold ($)", min_value=0.0, step=1_000.0, format="%.0f",
                              value=float(s.get("key_cut") or round(eng.materiality.performance or size["interval"] or 0, 0)),
                              help="Defaults to performance materiality. Lines this size or bigger are tested one by one.")
    s.key_on, s.key_cut = use_key, key_cut
    keys = key_items(population, key_cut) if use_key else population.head(0)
    rest = population.loc[~population["line_id"].isin(keys["line_id"])]
    if use_key:
        st.caption(f"{len(keys):,} key items worth {ui.money(keys['abs_amount'].sum())} "
                   f"({keys['abs_amount'].sum() / (book or 1):.0%} of the population). The sample is drawn from the "
                   f"other {len(rest):,} lines. Recompute the sample size above on {ui.money(rest['abs_amount'].sum())} "
                   "if you want it to reflect only what's left.")

    st.markdown(ui.section("Select", "the seed is logged so the selection can be repeated"), unsafe_allow_html=True)
    c1, c2, c3 = st.columns([2, 1, 1])
    method = c1.selectbox("Method", list(METHODS), help="\n\n".join(f"{k}: {v}" for k, v in METHODS.items()))
    seed = int(c2.number_input("Seed", min_value=0, value=int(s.get("sample_seed") or 2401), step=1))
    n = int(c3.number_input("Lines to select", min_value=0, value=int(min(size["n"] or 25, len(population))), step=1))
    st.caption(METHODS[method])
    if st.button("Select the sample", type="primary", disabled=common.read_only()):
        if method.startswith("Monetary"):
            pick = monetary_unit_sample(rest, n, seed=seed)
        elif method.startswith("100%"):
            pick = high_plus_sample(ctx.scored.loc[ctx.scored["line_id"].isin(rest["line_id"])], n, seed=seed)
        elif method == "Random":
            pick = random_sample(rest, n, seed=seed)
        else:
            pick = systematic_sample(rest, n, seed=seed)
        s.sample_pick = {"method": method, "seed": seed, "population": pop_name,
                         "lines": list(dict.fromkeys([*keys["line_id"], *pick["line_id"]])),
                         "key_lines": list(keys["line_id"]), "key_cut": key_cut if use_key else None,
                         "interval": float(size["interval"] or 0), "confidence": float(conf)}
        s.sample_seed = seed
        state.log("sample", method, after={"seed": seed, "n": len(pick), "key_items": len(keys), "population": pop_name})
        st.rerun()

    picked = s.sample_pick
    if picked:
        lines = set(picked["lines"])
        frame = ctx.ledger.loc[ctx.ledger["line_id"].isin(lines)].merge(
            ctx.scored[["line_id", "risk_tier", "risk_score"]], on="line_id", how="left")
        key_set = set(picked.get("key_lines") or [])
        st.success(f"{len(frame):,} lines selected: {len(key_set):,} key items plus "
                   f"{len(frame) - len(key_set):,} by {picked['method'].lower()} from {picked['population'].lower()}, "
                   f"seed {picked['seed']}. Totals {ui.money(frame['abs_amount'].sum())}.")
        show = frame[["entry_id", "line_id", "date", "account", "vendor", "amount", "risk_tier"]].copy()
        show["amount"] = show["amount"].map(lambda v: f"{v:,.2f}")
        show["risk_tier"] = show["risk_tier"].fillna("").map(lambda t: ui.stamp(t) if t else "")
        show.insert(0, "", show["line_id"].map(lambda x: '<span class="tm">K</span>' if x in key_set
                                               else '<span class="tm">S</span>'))
        st.markdown(ui.table(show.head(200), numeric=("amount",), html_cols=("", "risk_tier")), unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.download_button("Download the selection (CSV)", frame.to_csv(index=False).encode(), "sample_selection.csv",
                           "text/csv")
        if c2.button("Log what I found on C-2", width="stretch"):
            common.go("C-2")
        if c3.button("Build the request list on C-3", width="stretch"):
            common.go("C-3", req_source="The sample")


def _sample_frame(ctx) -> pd.DataFrame | None:
    picked = S().sample_pick
    if not picked:
        return None
    return ctx.ledger.loc[ctx.ledger["line_id"].isin(set(picked["lines"]))]


def _wrapup_parts(ctx) -> dict:
    s = S()
    m = ctx.eng.materiality
    items = ms.frame(s.misstatements)
    picked = s.sample_pick or {}
    ev = ms.mus_evaluation(items, picked.get("interval") or 0, picked.get("confidence") or 0.95)
    summ = ms.summary(items, m.overall, m.performance, m.trivial, ev["projected"])
    text = (f"Total misstatement {summ['total']:,.2f} against overall materiality {m.overall:,.0f} "
            f"({summ['share_of_overall']:.0%}). {summ['verdict']}")
    if picked.get("interval") and str(picked.get("method", "")).startswith("Monetary"):
        text += (f" Sample projection {ev['projected']:,.2f}, upper misstatement limit {ev['upper_limit']:,.2f} "
                 f"at a {ev['interval']:,.0f} interval.")
    notes = pd.DataFrame(s.review_notes) if s.review_notes else None
    led, end = ctx.ledger, ctx.eng.period_end
    table = flows.account_flows(led)
    flow_parts = {"Rare flows": table.loc[table["rare"]],
                  "Through a clearing account": flows.three_account_paths(led),
                  "Parked and never cleared": flows.parked_items(led, end),
                  "Posted on the wrong side": flows.wrong_side(led)[["line_id", "entry_id", "date", "account",
                                                                     "description", "amount", "what"]]}
    window = yearend.cutoff_window(led, end, 7)
    ye = {"Cut-off window (last 7 days and late posts)": window[["line_id", "entry_id", "date", "account", "vendor",
                                                                  "amount", "why"]],
          "Late manual entries that raised profit": yearend.profit_boosts(led, ctx.scored, end, 31, True),
          "Recurring entries out of pattern": yearend.recurring_check(led, ctx.eng.period_start, end)}
    ages = {}
    for kind in ("payables", "receivables"):
        a = aging(led, kind, end)
        if a["accounts"]:
            ages[f"{kind.capitalize()} by party"] = a["by_party"]
    return {"misstatements": items if len(items) else None, "misstatement_summary": text if len(items) else "",
            "flows": flow_parts, "year_end": ye, "aging": ages,
            "requests": pd.DataFrame(s.requests) if s.requests else None, "review_notes": notes}


@st.cache_data(show_spinner="Putting the binder together")
def _binder_files(_binder: Binder, key: str):
    return workbook(_binder), pdf(_binder)


# ---------------------------------------------------------------- C-4 -------
def conclude() -> None:
    common.head("C-4")
    ctx = common.need_engagement()
    if ctx is None:
        return
    s = S()
    st.markdown(ui.stepper(common.steps(ctx)), unsafe_allow_html=True)
    open_high = int(((ctx.scored["risk_tier"] == "High") & (ctx.scored["status"] == "open")).sum())
    if open_high:
        st.warning(f"{open_high} High-risk lines are still open. Mark them on B-2 before signing.")
    open_notes = [n for n in s.review_notes if n["status"] == "open"]
    if open_notes:
        st.warning(f"{len(open_notes)} review note{'s are' if len(open_notes) != 1 else ' is'} still open. "
                   "Clear them on C-3 before signing.")

    st.markdown(ui.section("Procedure and conclusion", "one per workpaper"), unsafe_allow_html=True)
    titles = {r: title for r, title, _ in REFS}
    ref = st.selectbox("Workpaper", [r for r, _t, _p in REFS], format_func=lambda r: f"{r}  {titles[r]}")
    current = s.conclusions.get(ref, {})
    with st.form(f"conclusion_{ref}"):
        procedure = st.text_area("Procedure performed", value=current.get("procedure", ""), height=110,
                                 placeholder="What was done, to what population, with what parameters.")
        conclusion = st.text_area("Conclusion", value=current.get("conclusion", ""), height=90,
                                  placeholder="What the work shows. Exceptions and how they were resolved.")
        tick = st.selectbox("Tickmark", ["", "✓", "E", "NA", "S"],
                            index=["", "✓", "E", "NA", "S"].index(current.get("tickmark", "")))
        if st.form_submit_button("Save", disabled=common.read_only()):
            new = {"procedure": procedure.strip(), "conclusion": conclusion.strip(), "tickmark": tick}
            state.log("conclusion", ref, before=current or None, after=new)
            s.conclusions[ref] = new
            st.rerun()
    done = [r for r, _t, _p in REFS if s.conclusions.get(r, {}).get("conclusion")]
    st.caption(f"Concluded: {', '.join(done) if done else 'none yet'}.")

    st.markdown(ui.section("Sign-off", "reviewer cannot be the preparer"), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    for col, role, label in ((c1, "prepared", "Prepared by"), (c2, "reviewed", "Reviewed by")):
        with col:
            name, when = s.signoffs.get(f"{role}_by"), s.signoffs.get(f"{role}_at")
            if name:
                st.markdown(f'<div class="signed">{label} <b>{ui.esc(name)}</b><br><span class="small">{ui.esc(when)}</span></div>',
                            unsafe_allow_html=True)
            disabled = common.read_only() or (role == "reviewed" and s.role != "Reviewer")
            if st.button(f"Sign as {'preparer' if role == 'prepared' else 'reviewer'}", key=f"sign_{role}",
                         disabled=disabled):
                err = state.sign(role)
                if err:
                    st.error(err)
                else:
                    st.rerun()
    if s.role != "Reviewer":
        st.caption("Switch the role to Reviewer in the sidebar to sign as reviewer.")

    st.markdown(ui.section("Audit trail", "append-only"), unsafe_allow_html=True)
    trail = s.trail.frame()
    if trail.empty:
        st.caption("Nothing logged yet.")
    else:
        st.dataframe(trail.sort_values("id", ascending=False), width="stretch", hide_index=True, height=240)

    st.markdown(ui.section("The binder", "Excel and PDF with the same refs"), unsafe_allow_html=True)
    table, summary = state.completeness(ctx)
    cfg = ctx.cfg
    amounts = ctx.ledger["abs_amount"]
    prior_ledger = ctx.prior[0] if ctx.prior is not None else None
    binder = Binder(
        ledger=ctx.ledger, flags=ctx.flags, scored=ctx.scored, cfg=cfg, engagement=ctx.eng, notes=ctx.notes,
        source_name=ctx.source, quality=quality_screen(ctx.ledger, ctx.eng.period_start, ctx.eng.period_end),
        completeness=table, completeness_summary=summary,
        pairs=duplicate_pairs(ctx.ledger, cfg.near_dup_window_days, cfg.near_dup_tolerance, cfg.near_dup_min_amount,
                              cfg.vendor_match_score),
        digits={"First digit": benford_table(amounts)[0], "Second digit": second_digit_table(amounts)[0],
                "First two digits": first_two_table(amounts)[0], "Last two digits": last_two_table(amounts)[0]},
        analytics=account_trend(ctx.ledger, prior_ledger, float(ctx.eng.materiality.performance or 0) * 0.5, 0.2),
        checklist=as2401_checklist(ctx.flags), sample=_sample_frame(ctx),
        sample_method=(s.sample_pick or {}).get("method", ""), sample_seed=(s.sample_pick or {}).get("seed"),
        conclusions=dict(s.conclusions), signoffs=dict(s.signoffs), trail=trail,
        **_wrapup_parts(ctx),
    )
    key = f"{len(trail)}|{len(s.reviews)}|{len(s.misstatements)}|{len(s.requests)}|{len(s.review_notes)}|{s.high_cut}|{s.medium_cut}|{len(s.conclusions)}|{s.signoffs}|{s.sample_pick}|{ctx.source}"
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("Build the binder", type="primary"):
        s["_binder_key"] = key
    if s.get("_binder_key") == key:
        xlsx, pdf_bytes = _binder_files(binder, key)
        slug = "".join(ch for ch in (ctx.eng.client or "engagement") if ch.isalnum() or ch in "-_ ").strip().replace(" ", "_")
        c2.download_button("Excel binder", xlsx, f"{slug}_JE_testing.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        c3.download_button("PDF binder", pdf_bytes, f"{slug}_JE_testing.pdf", "application/pdf")
    else:
        c2.caption("Build first. It takes a few seconds.")
    c4.download_button("Review file", state.review_file().encode(), "ledgerguard_engagement.json", "application/json")
    st.download_button("Flagged lines (CSV)", ctx.scored.to_csv(index=False).encode(), "flagged_lines.csv", "text/csv")
