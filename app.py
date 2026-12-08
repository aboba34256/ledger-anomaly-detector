"""LedgerGuard. Run with: streamlit run app.py"""
from __future__ import annotations

from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from ledgerguard import Config, analyze, explain_entry, generate_ledger, suggest_mapping
from ledgerguard.detectors import RULE_LABELS, RULE_WEIGHTS
from ledgerguard.digits import benford_table, ending_digit_table, first_two_table
from ledgerguard.evaluation import evaluate
from ledgerguard.ledger import apply_mapping, validate_mapping
from ledgerguard.report import flagged_frame, pdf_bytes, workbook_bytes
from ledgerguard.sampling import monetary_unit_sample
from ledgerguard.workflow import STATUSES, attach_reviews, reviews_from_frame

st.set_page_config(page_title="LedgerGuard", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.3rem; padding-bottom: 2.4rem; max-width: 1180px;}
    h1 {font-weight: 500; letter-spacing: -0.02em; font-size: 1.7rem;}
    h2, h3 {font-weight: 500;}
    div[data-testid="stMetric"] {
        background: #FFFCF8;
        border: 1px solid #E3DDD2;
        padding: 0.35rem 0.75rem 0.15rem 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

INK = "#1F4B45"
PAPER = "#C4BEB4"
TIER_COLORS = {"High": "#7A3B2E", "Medium": "#8C6A32", "Low": "#4E6248"}
TEMPLATE = Path(__file__).resolve().parent / "data" / "gl_template.csv"
SKIP = "Not mapped"
FIELDS = [
    ("date", "Effective date"),
    ("post_date", "Posting date"),
    ("amount", "Amount"),
    ("debit", "Debit"),
    ("credit", "Credit"),
    ("account", "Account number"),
    ("account_name", "Account name"),
    ("entry_id", "Entry number"),
    ("line_id", "Line number"),
    ("description", "Description"),
    ("posted_by", "Prepared by"),
    ("approved_by", "Approved by"),
    ("vendor", "Vendor or customer"),
    ("source", "Source"),
    ("reference", "Invoice or reference"),
]


@st.cache_data(show_spinner=False)
def cached_sample(n: int, seed: int, rate: float, cfg: dict):
    raw, truth = generate_ledger(int(n), int(seed), float(rate))
    ledger, flags, scored, notes = analyze(raw, Config(**cfg))
    return ledger, flags, scored, notes, truth


@st.cache_data(show_spinner=False)
def cached_upload(file_token: str, frame: pd.DataFrame, cfg: dict):
    del file_token
    return analyze(frame, Config(**cfg))


@st.cache_data(show_spinner=False)
def read_table(name: str, payload: bytes, sheet: str):
    buffer = BytesIO(payload)
    if name.lower().endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(buffer, sheet_name=sheet or 0)
    return pd.read_csv(buffer, encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def excel_sheets(name: str, payload: bytes):
    if not name.lower().endswith((".xlsx", ".xlsm", ".xls")):
        return []
    return list(pd.ExcelFile(BytesIO(payload)).sheet_names)


def sidebar_config() -> Config:
    with st.sidebar.expander("Thresholds"):
        limit = st.number_input("Approval limit", min_value=100.0, max_value=1_000_000.0,
                                value=10_000.0, step=500.0, format="%.0f")
        window = st.slider("Duplicate window, days", 1, 30, 7)
        z = st.slider("Unusual-amount cutoff (median deviations)", 2.0, 8.0, 4.0, 0.5)
        start, end = st.slider("Business hours", 0, 24, (7, 19))
        period_days = st.slider("Period-end window, days", 1, 7, 3)
        multiple = st.selectbox("Round-amount multiple", [100, 1_000, 10_000], index=1)
        holidays = st.checkbox("Flag US federal holidays", value=True)
        forest = st.checkbox("Isolation forest", value=True)
    return Config(
        approval_limit=float(limit),
        duplicate_window_days=int(window),
        outlier_z=float(z),
        business_start=int(start),
        business_end=int(end),
        period_end_days=int(period_days),
        round_multiple=float(multiple),
        flag_holidays=bool(holidays),
        isolation_enabled=bool(forest),
    )


def mapping_form(frame: pd.DataFrame, token: str) -> dict:
    suggested = suggest_mapping(list(frame.columns))
    options = [SKIP] + list(frame.columns)
    mapping = {}
    left, right = st.columns(2)
    for i, (field, label) in enumerate(FIELDS):
        column = left if i % 2 == 0 else right
        current = suggested.get(field) or SKIP
        if current not in options:
            current = SKIP
        choice = column.selectbox(label, options, index=options.index(current), key=f"map_{token}_{field}")
        mapping[field] = None if choice == SKIP else choice
    return mapping


def show(text) -> None:
    """Streamlit treats $...$ as math. Amounts in the note have to be escaped."""
    st.markdown(str(text).replace("$", r"\$"))


def bar_chart(frame: pd.DataFrame, x: str, y: str, title: str, color: str = INK):
    if frame.empty:
        st.caption(f"{title}: nothing to plot.")
        return
    chart = (
        alt.Chart(frame).mark_bar(color=color).encode(
            x=alt.X(x, sort="-y", title=None),
            y=alt.Y(y, title=None),
            tooltip=[x, y],
        ).properties(height=260, title=title)
    )
    st.altair_chart(chart, use_container_width=True)


def tier_chart(scored: pd.DataFrame):
    if scored.empty:
        st.caption("No flagged lines.")
        return
    counts = scored["risk_tier"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
    frame = pd.DataFrame({"tier": counts.index, "lines": counts.values})
    chart = (
        alt.Chart(frame).mark_bar().encode(
            x=alt.X("tier:N", sort=["High", "Medium", "Low"], title=None),
            y=alt.Y("lines:Q", title=None),
            color=alt.Color("tier:N", scale=alt.Scale(
                domain=list(TIER_COLORS), range=list(TIER_COLORS.values())), legend=None),
            tooltip=["tier", "lines"],
        ).properties(height=260, title="Flagged lines by tier")
    )
    st.altair_chart(chart, use_container_width=True)


def month_chart(ledger: pd.DataFrame, scored: pd.DataFrame):
    if scored.empty:
        return
    work = scored.copy()
    work["month"] = pd.to_datetime(work["timestamp"]).dt.strftime("%Y-%m")
    counts = work.groupby("month").size().rename("lines").reset_index()
    chart = (
        alt.Chart(counts).mark_bar(color=INK).encode(
            x=alt.X("month:N", title=None, sort=None),
            y=alt.Y("lines:Q", title=None),
            tooltip=["month", "lines"],
        ).properties(height=260, title="Flagged lines by month")
    )
    st.altair_chart(chart, use_container_width=True)
    del ledger


def overview(ledger, flags, scored, notes, truth, cfg: Config):
    high = int((scored["risk_tier"] == "High").sum()) if len(scored) else 0
    open_n = int((scored["status"] == "open").sum()) if len(scored) else 0
    amount = float(scored["abs_amount"].sum()) if len(scored) else 0.0
    a, b, c, d, e = st.columns(5)
    a.metric("Lines", f"{len(ledger):,}")
    b.metric("Flagged", f"{len(scored):,}")
    c.metric("High", f"{high:,}")
    d.metric("Open", f"{open_n:,}")
    e.metric("Flagged amount", f"${amount:,.0f}")
    st.caption("A flag is a reason to look. It is not a finding, and it is not evidence of fraud.")

    left, right = st.columns(2)
    with left:
        tier_chart(scored)
    with right:
        if flags.empty:
            st.caption("No tests fired.")
        else:
            counts = flags["rule"].value_counts().rename_axis("rule").reset_index(name="lines")
            counts["test"] = counts["rule"].map(RULE_LABELS)
            bar_chart(counts, "test:N", "lines:Q", "Lines by test")
    month_chart(ledger, scored)

    if notes:
        with st.expander("Tests that did not run"):
            for note in notes:
                st.write(note)

    with st.expander("How the score is built"):
        st.write(
            "Each test has a weight between 0 and 1. A line's score is "
            "1 minus the product of (1 minus the weight) for every test that fired. "
            f"High starts at {cfg.high_threshold:.2f}. Medium starts at {cfg.medium_threshold:.2f}. "
            "One mild test, such as a weekend post, stays in Low. A control break, or two mild tests together, moves the line up."
        )

    if truth is not None:
        with st.expander("Planted lines in this sample"):
            per, summary = evaluate(truth, flags, scored)
            st.write(
                "This journal was generated with known plants, so the rates below can be computed. "
                "They are not a field accuracy rate."
            )
            x, y, z = st.columns(3)
            x.metric("Recall", f"{summary['any_flag']['recall']:.1%}")
            y.metric("Precision", f"{summary['any_flag']['precision']:.1%}")
            z.metric("False-positive rate", f"{summary['any_flag']['false_positive_rate']:.2%}")
            show = per[["label", "planted", "flagged", "true_positives", "recall", "precision"]].copy()
            st.dataframe(show, hide_index=True, use_container_width=True)


def flagged_page(ledger, flags, scored, use_llm: bool, api_key: str):
    st.subheader("Flagged lines")
    if scored.empty:
        st.write("Nothing was flagged at these settings.")
        return
    accounts = ["All"] + sorted(scored["account"].dropna().unique().tolist())
    users = ["All"] + sorted(scored["posted_by"].dropna().unique().tolist())
    tests = ["All"] + sorted({
        label for labels in scored["rule_labels"].dropna() for label in str(labels).split(", ") if label
    })
    f1, f2, f3, f4 = st.columns(4)
    tier = f1.multiselect("Tier", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    status = f2.multiselect("Status", list(STATUSES), default=list(STATUSES))
    account = f3.selectbox("Account", accounts)
    user = f4.selectbox("Preparer", users)
    g1, g2 = st.columns([1, 2])
    test = g1.selectbox("Test", tests)
    query = g2.text_input("Search entry, description, vendor, account")

    view = scored[scored["risk_tier"].isin(tier) & scored["status"].isin(status)]
    if account != "All":
        view = view[view["account"] == account]
    if user != "All":
        view = view[view["posted_by"] == user]
    if test != "All":
        view = view[view["rule_labels"].fillna("").str.contains(test, regex=False)]
    if query.strip():
        blob = view[["entry_id", "line_id", "description", "vendor", "account"]].fillna("").astype(str).agg(" ".join, axis=1)
        view = view[blob.str.contains(query.strip(), case=False)]
    st.caption(f"{len(view):,} lines in this view.")
    if view.empty:
        st.write("Nothing matches these filters.")
        return

    edit_cols = ["line_id", "entry_id", "date", "account", "abs_amount", "posted_by",
                 "risk_tier", "risk_score", "rule_labels", "status", "reviewer", "review_note"]
    edited = st.data_editor(
        view[edit_cols],
        column_config={
            "line_id": st.column_config.TextColumn("Line"),
            "entry_id": st.column_config.TextColumn("Entry"),
            "date": "Date",
            "account": "Account",
            "abs_amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            "posted_by": "Preparer",
            "risk_tier": "Tier",
            "risk_score": st.column_config.NumberColumn("Score", format="%.2f"),
            "rule_labels": "Tests",
            "status": st.column_config.SelectboxColumn("Status", options=list(STATUSES), required=True),
            "reviewer": st.column_config.TextColumn("Reviewer"),
            "review_note": st.column_config.TextColumn("Note"),
        },
        disabled=["line_id", "entry_id", "date", "account", "abs_amount", "posted_by",
                  "risk_tier", "risk_score", "rule_labels"],
        hide_index=True,
        height=380,
        key=f"flag_editor_{len(view)}_{view['line_id'].iloc[0]}",
    )
    st.session_state.reviews.update(reviews_from_frame(edited))

    st.subheader("Line detail")
    labels = {
        row.line_id: f"{row.line_id}   {row.entry_id}   ${row.abs_amount:,.0f}   {row.risk_tier}"
        for row in view.itertuples()
    }
    choice = st.selectbox("Open a line", list(labels), format_func=lambda key: labels[key])
    row = view.set_index("line_id", drop=False).loc[choice]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    facts, tests = st.columns([1, 1.4])
    with facts:
        show(f"**{row.risk_tier}**  {row.risk_score:.2f}")
        show(f"Entry {row.entry_id} on {row.date}")
        show(f"Amount ${row.abs_amount:,.2f}")
        show(str(row.account) if isinstance(row.account, str) else "No account")
        vendor = row.vendor if isinstance(row.vendor, str) else "No counterparty"
        show(vendor)
        show(f"Prepared by {row.posted_by if isinstance(row.posted_by, str) else 'unknown'}")
        show(f"Approved by {row.approved_by if isinstance(row.approved_by, str) else 'nobody recorded'}")
        if isinstance(row.description, str) and row.description:
            show(row.description)
    with tests:
        detail = flags[flags["line_id"] == choice][["rule", "detail"]].copy()
        detail["test"] = detail["rule"].map(RULE_LABELS)
        detail["weight"] = detail["rule"].map(RULE_WEIGHTS)
        st.dataframe(
            detail[["test", "weight", "detail"]],
            hide_index=True,
            use_container_width=True,
            column_config={"weight": st.column_config.NumberColumn("Weight", format="%.2f"),
                           "detail": "Why", "test": "Test"},
        )
        st.caption(
            "Score = 1 - product of (1 - weight). "
            f"High from {st.session_state.cfg.high_threshold:.2f}, "
            f"medium from {st.session_state.cfg.medium_threshold:.2f}."
        )
        note, source = explain_entry(row, use_llm=use_llm and bool(api_key), api_key=api_key or None)
        with st.container(border=True):
            show(note)
        st.caption("Template" if source == "template" else "Drafted note")
        if use_llm and api_key and source == "template":
            st.caption("The draft request failed. The template is shown instead.")
    del ledger


def profile_block(name: str, lines: pd.DataFrame, flags: pd.DataFrame, scored: pd.DataFrame):
    amount = float(lines["abs_amount"].sum()) if len(lines) else 0.0
    flagged_ids = set(flags.loc[flags["line_id"].isin(set(lines["line_id"])), "line_id"]) if len(flags) else set()
    a, b, c = st.columns(3)
    a.metric("Lines", f"{len(lines):,}")
    b.metric("Flagged", f"{len(flagged_ids):,}")
    c.metric("Amount", f"${amount:,.0f}")
    if flagged_ids and len(flags):
        counts = flags[flags["line_id"].isin(flagged_ids)]["rule"].value_counts()
        frame = pd.DataFrame({"test": counts.index.map(RULE_LABELS), "lines": counts.values})
        bar_chart(frame, "test:N", "lines:Q", f"Tests on {name}")
    extra_cols = ["line_id", "risk_tier", "risk_score", "rule_labels"]
    extra = scored.loc[scored["line_id"].isin(set(lines["line_id"])), extra_cols] if len(scored) else pd.DataFrame(columns=extra_cols)
    table = lines.merge(extra, on="line_id", how="left")
    rank = {"High": 0, "Medium": 1, "Low": 2}
    table["_rank"] = table["risk_tier"].map(rank).fillna(9) if "risk_tier" in table.columns else 9
    table = table.sort_values(["_rank", "abs_amount"], ascending=[True, False])
    keep = [c for c in ["entry_id", "date", "account", "posted_by", "abs_amount",
                        "description", "risk_tier", "rule_labels"] if c in table.columns]
    labels = {
        "entry_id": "Entry", "date": "Date", "account": "Account", "posted_by": "Preparer",
        "abs_amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
        "description": "Description", "risk_tier": "Tier", "rule_labels": "Tests",
    }
    st.dataframe(table[keep].head(200), hide_index=True, use_container_width=True, height=320,
                 column_config={k: v for k, v in labels.items() if k in keep})


def investigate(ledger, flags, scored):
    st.subheader("Investigate")
    mode = st.radio("Look up", ["Entry", "Account", "Preparer"], horizontal=True, label_visibility="collapsed")
    if mode == "Entry":
        query = st.text_input("Entry number", placeholder="JE-2025-014402")
        if not query.strip():
            st.caption("Type an entry number. Partial matches are listed.")
            return
        hits = ledger[ledger["entry_id"].astype(str).str.contains(query.strip(), case=False)]
        if hits.empty:
            st.write("No entry with that number.")
            return
        ids = hits["entry_id"].drop_duplicates().head(20)
        chosen = st.selectbox("Matching entries", ids.tolist()) if len(ids) > 1 else ids.iloc[0]
        lines = ledger[ledger["entry_id"] == chosen].copy()
        profile_block(str(chosen), lines, flags, scored)
        return
    column = "account" if mode == "Account" else "posted_by"
    options = sorted(ledger[column].dropna().unique().tolist())
    if not options:
        st.write(f"No {mode.lower()} values in this file.")
        return
    # Put the names with the most flagged amount first.
    if len(scored) and column in scored.columns:
        order = scored.groupby(column)["abs_amount"].sum().sort_values(ascending=False).index.tolist()
        options = [name for name in order if name in options] + [name for name in options if name not in order]
    chosen = st.selectbox(mode, options)
    lines = ledger[ledger[column] == chosen]
    profile_block(str(chosen), lines, flags, scored)


def digits_page(ledger, cfg: Config):
    st.subheader("Digits")
    first, stats = benford_table(ledger["abs_amount"])
    a, b, c = st.columns(3)
    a.metric("First-digit conformity", stats["conformity"])
    b.metric("MAD", f"{stats['mad']:.4f}")
    c.metric("Chi-square", f"{stats['chi2']:.1f}")
    st.caption(
        "MAD is the measure used here. Chi-square gets more certain as the file gets larger, "
        "so a big ordinary ledger will 'fail' it. Nigrini's bands: close under 0.006, "
        "acceptable under 0.012, marginal under 0.015."
    )
    long = first.melt("digit", ["expected", "observed"], var_name="series", value_name="share")
    chart = (
        alt.Chart(long).mark_bar().encode(
            x=alt.X("digit:O", title="First digit"),
            y=alt.Y("share:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("series:N", scale=alt.Scale(
                domain=["expected", "observed"], range=[PAPER, INK]),
                legend=alt.Legend(title=None)),
            xOffset="series:N",
            tooltip=["digit", "series", alt.Tooltip("share:Q", format=".1%")],
        ).properties(height=280, title="First digit, expected and observed")
    )
    st.altair_chart(chart, use_container_width=True)

    two, two_stats = first_two_table(ledger["abs_amount"])
    st.write(f"First two digits: {two_stats['conformity']} (MAD {two_stats['mad']:.4f}, n={two_stats['n']:,}).")
    worst = two.reindex(two["z"].abs().sort_values(ascending=False).index).head(8)
    worst = worst.assign(digit=worst["digit"].astype(int), z=worst["z"].round(2),
                         expected=(worst["expected"] * 100).round(2),
                         observed=(worst["observed"] * 100).round(2))
    st.dataframe(worst[["digit", "expected", "observed", "count", "z"]], hide_index=True,
                 use_container_width=True)
    st.caption("The eight first-two-digit pairs furthest from Benford, by z-score. Expected and observed are in percent.")

    ending, ending_stats = ending_digit_table(ledger["abs_amount"])
    st.write(
        f"Ones digit of the dollar. Share ending in 0 is {ending_stats['share_0']:.1%}, "
        f"ending in 5 is {ending_stats['share_5']:.1%}. A uniform file is about 10% each."
    )
    end_chart = (
        alt.Chart(ending).mark_bar(color=INK).encode(
            x=alt.X("digit:O", title="Ones digit"),
            y=alt.Y("observed:Q", title=None, axis=alt.Axis(format="%")),
            tooltip=["digit", alt.Tooltip("observed:Q", format=".1%"), "count"],
        ).properties(height=240, title="Ones digit")
    )
    rule = alt.Chart(pd.DataFrame({"y": [0.1]})).mark_rule(color=PAPER, strokeDash=[4, 4]).encode(y="y:Q")
    st.altair_chart(end_chart + rule, use_container_width=True)

    rows = []
    grouped = ledger.dropna(subset=["vendor"])
    for vendor, group in grouped.groupby("vendor"):
        if int((group["abs_amount"] > 0).sum()) < cfg.benford_min_n:
            continue
        _table, vendor_stats = benford_table(group["abs_amount"])
        rows.append({
            "party": vendor,
            "lines": vendor_stats["n"],
            "MAD": round(vendor_stats["mad"], 4),
            "conformity": vendor_stats["conformity"],
        })
    if rows:
        st.subheader("By vendor or customer")
        st.dataframe(pd.DataFrame(rows).sort_values("MAD", ascending=False), hide_index=True,
                     use_container_width=True)
        st.caption("Parties with fewer than the minimum number of lines are left off. A narrow range, such as payroll, can fail Benford for an ordinary reason.")


def export_page(ledger, flags, scored, notes, cfg: Config, source_name: str):
    st.subheader("Export")
    st.write("Review marks live in this browser session. Download the file if you want to keep them.")
    frame = flagged_frame(scored)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Flagged lines, CSV", frame.to_csv(index=False), "flagged_lines.csv", "text/csv")
    c2.download_button(
        "Workbook",
        workbook_bytes(ledger, flags, scored, cfg, notes, source_name),
        "ledgerguard_review.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    c3.download_button(
        "Summary PDF",
        pdf_bytes(ledger, flags, scored, cfg, notes, source_name),
        "ledgerguard_summary.pdf",
        "application/pdf",
    )

    st.subheader("Monetary-unit sample")
    st.write(
        "Systematic sample on absolute amount. The interval is the total divided by the sample size. "
        "A line larger than the interval can be selected more than once. The selections column counts that."
    )
    n_items = st.number_input("Sample size", min_value=5, max_value=500, value=30, step=5)
    population = st.radio("Draw from", ["Flagged lines", "Whole file"], horizontal=True)
    source = scored if population == "Flagged lines" and len(scored) else ledger
    sample = monetary_unit_sample(source, int(n_items), seed=1)
    st.caption(f"{len(sample):,} distinct lines, {int(sample['selections'].sum()) if len(sample) else 0} hits.")
    if len(sample):
        st.dataframe(sample[[c for c in ["entry_id", "line_id", "date", "account", "abs_amount", "selections"]
                             if c in sample.columns]].head(50),
                     hide_index=True, use_container_width=True)
        st.download_button("Sample, CSV", sample.to_csv(index=False), "mus_sample.csv", "text/csv")

    st.subheader("Load a saved review")
    incoming = st.file_uploader("Review CSV with line_id, status, reviewer, review_note", type="csv", key="review_upload")
    if incoming is not None and st.button("Apply review file"):
        loaded = pd.read_csv(incoming)
        if "review_note" not in loaded.columns and "note" in loaded.columns:
            loaded = loaded.rename(columns={"note": "review_note"})
        st.session_state.reviews.update(reviews_from_frame(loaded))
        st.success(f"Applied {len(loaded):,} rows. Open Flagged lines to see them.")


def main():
    st.sidebar.title("LedgerGuard")
    st.sidebar.caption("Journal entry testing. The file stays in this session.")
    source = st.sidebar.radio("Data", ["Sample journal", "Upload"])
    cfg = sidebar_config()
    st.session_state.cfg = cfg
    cfg_dict = asdict(cfg)

    with st.sidebar.expander("Draft the note"):
        use_llm = st.checkbox("Ask Claude to draft the workpaper note", value=False)
        api_key = st.text_input("Anthropic API key", type="password", disabled=not use_llm)
        st.caption("Optional. Without a key, the note is filled from the tests. The key is not stored.")

    truth = None
    source_name = "sample"
    if source == "Sample journal":
        n = st.sidebar.slider("Lines", 2_000, 20_000, 5_000, step=1_000)
        seed = st.sidebar.number_input("Seed", min_value=0, max_value=99, value=1)
        st.sidebar.caption("Hartwell Components, a fictional manufacturer. The plants are known, so the sample page can show recall.")
        with st.spinner("Running the tests"):
            ledger, flags, scored, notes, truth = cached_sample(int(n), int(seed), 0.03, cfg_dict)
        source_name = f"Hartwell sample, seed {int(seed)}"
    else:
        upload = st.sidebar.file_uploader("CSV or Excel", type=["csv", "xlsx", "xlsm"])
        st.sidebar.caption("Processed in memory only. Nothing is written to disk or sent out, unless you use the optional note draft.")
        if upload is None:
            st.title("LedgerGuard")
            st.write("Upload a general-ledger export, map the columns, and run the tests. Or switch to the sample journal.")
            template = TEMPLATE.read_bytes() if TEMPLATE.exists() else b""
            st.download_button("Download a template", template, "gl_template.csv", "text/csv")
            st.stop()
        payload = upload.getvalue()
        sheets = excel_sheets(upload.name, payload)
        sheet = st.sidebar.selectbox("Sheet", sheets) if sheets else ""
        raw = read_table(upload.name, payload, sheet)
        token = f"{upload.name}:{len(payload)}:{sheet}"
        if st.session_state.get("upload_token") != token:
            st.session_state.upload_token = token
            st.session_state.ready = False
        if not st.session_state.get("ready"):
            st.title("Map the columns")
            st.write(f"{upload.name} has {len(raw):,} rows and {len(raw.columns)} columns. Check the mapping, then run the tests.")
            mapping = mapping_form(raw, token)
            st.dataframe(raw.head(8), hide_index=True, use_container_width=True)
            errors = validate_mapping(mapping)
            for error in errors:
                st.error(error)
            if st.button("Run tests", type="primary", disabled=bool(errors)):
                st.session_state.mapped = apply_mapping(raw, mapping)
                st.session_state.ready = True
                st.session_state.source_name = upload.name
                st.rerun()
            st.stop()
        source_name = st.session_state.get("source_name", upload.name)
        with st.spinner("Running the tests"):
            ledger, flags, scored, notes = cached_upload(token, st.session_state.mapped, cfg_dict)
        if st.sidebar.button("Change column mapping"):
            st.session_state.ready = False
            st.rerun()

    scored = attach_reviews(scored, st.session_state.setdefault("reviews", {}))
    st.title("LedgerGuard")
    st.caption(source_name)
    overview_tab, flagged_tab, look_tab, digit_tab, export_tab = st.tabs(
        ["Overview", "Flagged lines", "Investigate", "Digits", "Export"]
    )
    with overview_tab:
        overview(ledger, flags, scored, notes, truth, cfg)
    with flagged_tab:
        flagged_page(ledger, flags, scored, use_llm, api_key)
    with look_tab:
        investigate(ledger, flags, scored)
    with digit_tab:
        digits_page(ledger, cfg)
    with export_tab:
        export_page(ledger, flags, scored, notes, cfg, source_name)


if __name__ == "__main__":
    main()
