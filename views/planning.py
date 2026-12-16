"""Section A: engagement setup, import and data quality, completeness."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ledgerguard import Config, analyze, suggest_mapping, ui
from ledgerguard.completeness import suggest_tb_mapping
from ledgerguard.engagement import BENCHMARKS, FRAMEWORKS, Engagement, Materiality, revenue_from_ledger
from ledgerguard.evaluation import calibrate_cutoffs, pr_curve
from ledgerguard.generate import generate_ledger
from ledgerguard.ledger import apply_mapping, validate_mapping
from ledgerguard.presets import PRESETS, apply_preset, detect_preset, mapping_from_json, mapping_to_json
from ledgerguard.quality import quality_screen, quality_verdict

from . import charts, common, state
from .state import S

TEMPLATE = Path(__file__).resolve().parent.parent / "data" / "gl_template.csv"
SKIP = "Not mapped"
FIELDS = [
    ("date", "Effective date"), ("post_date", "Posting date"), ("amount", "Amount (signed)"),
    ("debit", "Debit"), ("credit", "Credit"), ("account", "Account number"), ("account_name", "Account name"),
    ("entry_id", "Entry number"), ("line_id", "Line number"), ("description", "Description"),
    ("posted_by", "Prepared by"), ("approved_by", "Approved by"), ("approval_date", "Approval date"),
    ("vendor", "Vendor or customer"), ("source", "Source or journal type"), ("reference", "Invoice or reference"),
    ("currency", "Currency"),
]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ---------------------------------------------------------------- A-1 -------
@st.cache_data(show_spinner="Scoring three held-out sample ledgers")
def _calibration(cfg: dict):
    curves = []
    for seed in (1001, 1002, 1003):
        raw, truth = generate_ledger(4_000, seed, 0.03)
        _, _, scored, _ = analyze(raw, Config(**cfg))
        curves.append(pr_curve(truth, scored))
    return curves, calibrate_cutoffs(curves)


def _preview(ctx: state.Ctx | None, high: float, medium: float) -> None:
    """Precision and recall at the chosen cut-offs, live."""
    if ctx is not None and ctx.truth is not None:
        points = pr_curve(ctx.truth, ctx.scored)
        source = "this sample ledger's answer key"
    else:
        curves, _ = _calibration(asdict(state.config()))
        points = curves[0]
        source = "a held-out sample ledger (your own file has no answer key)"

    def at(cut):
        row = points.loc[points["threshold"] >= cut].head(1)
        return (float(row["precision"].iloc[0]), float(row["recall"].iloc[0])) if len(row) else (np.nan, np.nan)

    ph, rh = at(high)
    pm, rm = at(medium)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("High: precision", f"{ph:.0%}")
    c2.metric("High: recall", f"{rh:.0%}")
    c3.metric("Medium and up: precision", f"{pm:.0%}")
    c4.metric("Medium and up: recall", f"{rm:.0%}")
    st.altair_chart(charts.pr_curve(points, high, medium), width="stretch")
    st.caption(f"Measured on {source}. Synthetic plants are easier than real ledgers, so read these as a guide "
               "to the trade-off, not as a promise.")


def setup() -> None:
    common.head("A-1")
    s = S()
    eng = s.eng or Engagement(client="", sample=False, authorized_preparers=[])
    ctx = state.context() if s.raw is not None else None
    ro = common.read_only()

    with st.form("engagement"):
        st.markdown(ui.section("Engagement"), unsafe_allow_html=True)
        c1, c2 = st.columns([2, 1])
        client = c1.text_input("Client", value=eng.client, placeholder="Client legal name")
        framework = c2.radio("Framework", list(FRAMEWORKS), index=list(FRAMEWORKS).index(eng.framework)
                             if eng.framework in FRAMEWORKS else 1, horizontal=True,
                             help="PCAOB for public companies (AS 2401, AS 2305). AICPA for private (AU-C 240, AU-C 520).")
        c1, c2, c3 = st.columns(3)
        start = c1.date_input("Period start", value=pd.Timestamp(eng.period_start).date())
        end = c2.date_input("Period end", value=pd.Timestamp(eng.period_end).date())
        fye = c3.selectbox("Fiscal year-end month", MONTHS, index=eng.fye_month - 1)
        c1, c2 = st.columns(2)
        limit = c1.number_input("Approval limit", min_value=0.0, value=float(eng.approval_limit), step=500.0,
                                format="%.0f", help="Drives the just-under-limit, split and missing-approval tests.")
        recurring = c2.text_input("Known recurring entries (comma separated)", value=", ".join(eng.known_recurring),
                                  help="Lines whose description has one of these words get half weight on timing "
                                       "and amount tests. Control tests are never reduced.")
        preparers = st.text_area("Authorized preparers (one per line or comma separated)",
                                 value="\n".join(eng.authorized_preparers), height=90,
                                 help="Leave blank to skip the authorized-preparer test.")

        st.markdown(ui.section("Materiality", "AU-C 320, AS 2105"), unsafe_allow_html=True)
        m = eng.materiality
        guess = m.benchmark_amount
        if not guess and ctx is not None:
            guess = round(revenue_from_ledger(ctx.ledger), -3)
        c1, c2 = st.columns(2)
        bench = c1.selectbox("Benchmark", list(BENCHMARKS), index=list(BENCHMARKS).index(m.benchmark)
                             if m.benchmark in BENCHMARKS else 1)
        amount = c2.number_input("Benchmark amount", min_value=0.0, value=float(guess or 0), step=10_000.0,
                                 format="%.0f", help="Revenue is filled in from the ledger when one is loaded.")
        band = BENCHMARKS[bench]
        c1, c2, c3 = st.columns(3)
        pct = c1.slider("Percent of benchmark", 0.1, 10.0, float(round(m.percent * 100, 2)), 0.05, format="%.2f%%",
                        help=f"Usual for {bench.lower()}: {band['low']:.1%} to {band['high']:.1%}.")
        pm_pct = c2.slider("Performance materiality, % of overall", 40, 85, int(round(m.pm_percent * 100)), 5,
                           format="%d%%")
        tr_pct = c3.slider("Clearly trivial, % of overall", 1, 10, int(round(m.trivial_percent * 100)), 1,
                           format="%d%%")
        rationale = st.text_area("Rationale", value=m.rationale or band["why"], height=70)
        saved = st.form_submit_button("Save engagement", type="primary", disabled=ro)

    if saved:
        mat = Materiality(benchmark=bench, benchmark_amount=float(amount), percent=pct / 100, pm_percent=pm_pct / 100,
                          trivial_percent=tr_pct / 100, rationale=rationale)
        split = [p.strip() for chunk in preparers.splitlines() for p in chunk.split(",") if p.strip()]
        new = Engagement(client=client.strip() or "Unnamed client", period_start=str(start), period_end=str(end),
                         fiscal_year_end=f"{MONTHS.index(fye) + 1:02d}-{pd.Timestamp(end).day:02d}",
                         framework=framework, approval_limit=float(limit),
                         authorized_preparers=split, known_recurring=[w.strip() for w in recurring.split(",") if w.strip()],
                         materiality=mat, sample=s.kind == "sample")
        if s.eng is None:
            state.open_new(new)
        else:
            state.log("edit", "engagement", before=s.eng.to_json(), after=new.to_json())
            s.eng = new
        st.success("Saved. The tests use these settings from now on.")
        if s.raw is None:
            st.page_link(s["_pages"]["A-2"], label="Next: A-2 Import and data quality")

    if s.eng is not None:
        mat = s.eng.materiality
        c1, c2, c3 = st.columns(3)
        c1.metric("Overall materiality", ui.money(mat.overall, cents=False))
        c2.metric("Performance materiality", ui.money(mat.performance))
        c3.metric("Clearly trivial", ui.money(mat.trivial))
        st.caption(mat.summary())
        for warn in mat.checks():
            st.warning(warn)

    st.markdown(ui.section("Tier cut-offs", "live precision and recall"), unsafe_allow_html=True)
    st.caption("Each line's score is 1 minus the product of (1 minus each test's weight). Move the cut-offs and "
               "watch what they do to precision and recall.")
    c1, c2 = st.columns(2)
    s.high_cut = c1.slider("High from", 0.40, 0.95, float(s.high_cut), 0.01, disabled=ro)
    s.medium_cut = c2.slider("Medium from", 0.20, float(s.high_cut), min(float(s.medium_cut), float(s.high_cut)), 0.01,
                             disabled=ro)
    _preview(ctx, s.high_cut, s.medium_cut)
    with st.expander("Calibrated suggestion from held-out ledgers"):
        _, cal = _calibration(asdict(state.config()))
        st.write(f"Lowest High cut-off that keeps precision at 99% or better: **{cal['high']}**. "
                 f"Lowest Medium cut-off at 95% or better: **{cal['medium']}**.")
        st.caption("Three sample ledgers the tests were not tuned on. Synthetic, so a guide only.")


# ---------------------------------------------------------------- A-2 -------
def _mapping_form(frame: pd.DataFrame, token: str) -> dict:
    s = S()
    preset_names = ["Detect from headers"] + list(PRESETS)
    guess = detect_preset(frame.columns)
    c1, c2 = st.columns([2, 1])
    preset = c1.selectbox("Export preset", preset_names, index=preset_names.index(guess) if guess else 0,
                          help="QuickBooks Online journal report, NetSuite saved search, SAP FBL3N. "
                               "Headers vary by setup, so check each choice below.")
    saved = c2.file_uploader("Saved mapping (.json)", type=["json"], key=f"mapfile_{token}")
    suggested = suggest_mapping(list(frame.columns))
    if preset != "Detect from headers":
        suggested.update(apply_preset(frame.columns, preset))
    if s.mapping:
        suggested.update({k: v for k, v in s.mapping.items() if v in frame.columns})
    if saved is not None:
        try:
            suggested.update({k: v for k, v in mapping_from_json(saved.getvalue().decode()).items() if v in frame.columns})
        except ValueError:
            st.warning("That mapping file didn't open.")
    options = [SKIP] + list(frame.columns)
    mapping = {}
    cols = st.columns(3)
    for i, (field, label) in enumerate(FIELDS):
        current = suggested.get(field) or SKIP
        if current not in options:
            current = SKIP
        choice = cols[i % 3].selectbox(label, options, index=options.index(current), key=f"map_{token}_{field}_{preset}")
        mapping[field] = None if choice == SKIP else choice
    st.download_button("Save this mapping", mapping_to_json(mapping, preset), "ledgerguard_mapping.json",
                       "application/json")
    return mapping


def import_page() -> None:
    common.head("A-2")
    s = S()
    if s.eng is None:
        st.info("Start on A-1 first. The tests need the period and the approval limit.")
        st.page_link(s["_pages"]["A-1"], label="Go to A-1 Engagement setup")
        return

    if s.kind == "sample":
        st.markdown(f"Population: **{s.source}**. Upload your own file below to replace it.")
    st.markdown(ui.section("General ledger", "CSV, Excel or Parquet, up to 1 GB"), unsafe_allow_html=True)
    if TEMPLATE.exists():
        st.download_button("Blank GL template", TEMPLATE.read_bytes(), "gl_template.csv", "text/csv")
    file = st.file_uploader("GL detail export", type=["csv", "tsv", "txt", "xlsx", "xlsm", "xls", "parquet"], key="gl_upload",
                            help="Up to 1 GB. For files over a few hundred thousand lines, CSV or Parquet opens much "
                                 "faster than Excel.")
    if file is not None:
        payload = file.getvalue()
        sheets = state.excel_sheets(file.name, payload)
        sheet = st.selectbox("Sheet", sheets) if len(sheets) > 1 else None
        try:
            frame = state.read_table(file.name, payload, sheet)
        except Exception as exc:  # noqa: BLE001 - show any reader error in words
            st.error(f"That file didn't open: {exc}")
            return
        st.caption(f"{len(frame):,} rows, {len(frame.columns)} columns.")
        st.dataframe(frame.head(8), width="stretch", hide_index=True)
        mapping = _mapping_form(frame, file.name)
        problems = validate_mapping(mapping)
        for p in problems:
            st.warning(p)
        if st.button("Use this file", type="primary", disabled=bool(problems) or common.read_only()):
            s.raw = apply_mapping(frame, mapping)
            s.mapping, s.source, s.truth, s.kind = mapping, file.name, None, "upload"
            s.reviews, s.suppressions = {}, []
            if s.prior_source.endswith("(sample)"):
                s.prior_raw, s.prior_source = None, ""
            if s.tb_source.startswith("Hartwell"):
                s.tb_raw, s.tb_source = None, ""
            state.log("import", file.name, after={"rows": len(frame), "mapping": mapping})
            st.rerun()

    with st.expander("Prior-period ledger (optional, for comparisons on B-1 and B-7)"):
        prior = st.file_uploader("Prior-period GL, same layout", type=["csv", "tsv", "txt", "xlsx", "xlsm", "xls", "parquet"],
                                 key="prior_upload")
        if prior is not None and st.button("Use as prior period"):
            frame = state.read_table(prior.name, prior.getvalue(), None)
            s.prior_raw = apply_mapping(frame, s.mapping or suggest_mapping(list(frame.columns)))
            s.prior_source = prior.name
            state.log("import prior", prior.name)
            st.rerun()
        if s.prior_source:
            st.caption(f"Prior period: {s.prior_source}")

    ctx = state.context()
    if ctx is None:
        return
    st.markdown(ui.section("Data quality screen", "before any test"), unsafe_allow_html=True)
    screen = quality_screen(ctx.ledger, s.eng.period_start, s.eng.period_end)
    verdict = quality_verdict(screen)
    marks = {"Pass": "&#10003;", "Review": "?", "Fail": "E"}
    show = screen.assign(tm=screen["result"].map(lambda r: f'<span class="tm">{marks.get(r, "")}</span>'))
    st.markdown(ui.table(show[["tm", "check", "result", "count", "detail"]].rename(columns={"tm": ""}),
                         numeric=("count",), html_cols=("",)), unsafe_allow_html=True)
    st.markdown(f"**{verdict}**")
    for note in ctx.notes:
        st.caption(note)


# ---------------------------------------------------------------- A-3 -------
def completeness_page() -> None:
    common.head("A-3")
    s = S()
    ctx = common.need_engagement()
    if ctx is None:
        return
    st.markdown("A clean test of an incomplete population proves nothing. For every account, opening balance plus "
                "GL activity should equal the closing balance on the trial balance.")
    file = st.file_uploader("Trial balance (account, opening balance, closing balance)",
                            type=["csv", "xlsx", "xlsm", "xls"], key="tb_upload")
    if file is not None:
        frame = state.read_table(file.name, file.getvalue(), None)
        guess = suggest_tb_mapping(frame.columns)
        options = [SKIP] + list(frame.columns)
        cols = st.columns(4)
        tb_map = {}
        for i, (field, label) in enumerate((("account", "Account"), ("account_name", "Account name"),
                                            ("opening", "Opening balance"), ("closing", "Closing balance"))):
            cur = guess.get(field) or SKIP
            pick = cols[i].selectbox(label, options, index=options.index(cur) if cur in options else 0, key=f"tb_{field}")
            tb_map[field] = None if pick == SKIP else pick
        if st.button("Use this trial balance", type="primary"):
            s.tb_raw, s.tb_source, s["tb_map"] = frame, file.name, tb_map
            state.log("import TB", file.name)
            st.rerun()
    if s.tb_raw is None:
        if st.button("Skip completeness for now"):
            s["completeness_skipped"] = True
            state.log("skip", "A-3")
        return
    table, summary = state.completeness(ctx)
    if table is None:
        return
    st.caption(f"Trial balance: {s.tb_source}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accounts", f"{summary['accounts']:,}")
    c2.metric("Tie", f"{summary['tie']:,}")
    c3.metric("Exceptions", f"{summary['exceptions']:,}")
    c4.metric("Net difference", ui.money(summary["net_difference"], cents=True))
    if summary["complete"]:
        st.success("It ties. Opening balance plus the year's activity lands on the trial balance, so you are testing everything.")
    else:
        st.error("It doesn't tie yet, so the population is not shown complete. Clear the differences below before you lean on the tests.")
    if not summary["tb_balances"]:
        st.warning(f"The trial balance doesn't balance on its own (it nets to {summary['tb_net']:,.2f}).")
    exceptions = table.loc[~table["status"].str.startswith("Ties")]
    if len(exceptions):
        st.markdown(ui.section("Exceptions"), unsafe_allow_html=True)
        st.dataframe(exceptions, width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                    ("opening", "debits", "credits", "activity", "expected_closing", "closing", "difference")})
    with st.expander("Roll-forward, every account"):
        st.dataframe(table, width="stretch", hide_index=True)
