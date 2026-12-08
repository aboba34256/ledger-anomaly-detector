"""Excel workbook and a short PDF summary.

Both are built in memory. Nothing is written unless the caller saves the bytes.
"""
from __future__ import annotations

from io import BytesIO

import pandas as pd

from .config import Config
from .detectors import RULE_LABELS
from .digits import benford_table, ending_digit_table, first_two_table

EXPORT_COLUMNS = [
    "entry_id", "line_id", "date", "post_date", "account", "vendor", "description",
    "source", "reference", "debit", "credit", "amount", "abs_amount",
    "posted_by", "approved_by", "risk_tier", "risk_score", "n_rules",
    "rule_labels", "reasons", "status", "reviewer", "review_note",
]


def _safe(text) -> str:
    return str(text).encode("latin-1", "replace").decode("latin-1")


def flagged_frame(scored: pd.DataFrame) -> pd.DataFrame:
    frame = scored.copy()
    for col, default in (("status", "open"), ("reviewer", ""), ("review_note", "")):
        if col not in frame.columns:
            frame[col] = default
    cols = [c for c in EXPORT_COLUMNS if c in frame.columns]
    return frame[cols]


def _by_rule(flags: pd.DataFrame) -> pd.DataFrame:
    if flags.empty:
        return pd.DataFrame(columns=["test", "lines"])
    counts = flags["rule"].value_counts().rename_axis("rule").reset_index(name="lines")
    counts.insert(0, "test", counts["rule"].map(RULE_LABELS).fillna(counts["rule"]))
    return counts[["test", "rule", "lines"]]


def _by(scored: pd.DataFrame, column: str) -> pd.DataFrame:
    if scored.empty or column not in scored.columns:
        return pd.DataFrame(columns=[column, "lines", "amount", "high"])
    work = scored.copy()
    work[column] = work[column].fillna("(blank)")
    rows = []
    for key, group in work.groupby(column):
        rows.append({
            column: key,
            "lines": len(group),
            "amount": float(group["abs_amount"].sum()) if "abs_amount" in group else float(group["amount"].abs().sum()),
            "high": int((group["risk_tier"] == "High").sum()),
        })
    return pd.DataFrame(rows).sort_values(["high", "amount"], ascending=False)


def workbook_bytes(ledger: pd.DataFrame, flags: pd.DataFrame, scored: pd.DataFrame,
                   cfg: Config, notes: list[str] | None = None, source_name: str = "") -> bytes:
    notes = notes or []
    first, first_stats = benford_table(ledger["abs_amount"])
    two, two_stats = first_two_table(ledger["abs_amount"])
    ending, ending_stats = ending_digit_table(ledger["abs_amount"])
    worst = two.reindex(two["z"].abs().sort_values(ascending=False).index).head(15)

    params = pd.DataFrame([
        {"item": "Source file", "value": source_name or "(not recorded)"},
        {"item": "Lines analysed", "value": len(ledger)},
        {"item": "Lines flagged", "value": len(scored)},
        {"item": "Approval limit", "value": cfg.approval_limit},
        {"item": "Just-under band", "value": cfg.threshold_band},
        {"item": "Duplicate window (days)", "value": cfg.duplicate_window_days},
        {"item": "Outlier z", "value": cfg.outlier_z},
        {"item": "Business hours", "value": f"{cfg.business_start}:00 to {cfg.business_end}:00"},
        {"item": "Period-end days", "value": cfg.period_end_days},
        {"item": "Round multiple", "value": cfg.round_multiple},
        {"item": "Isolation forest", "value": "on" if cfg.isolation_enabled else "off"},
        {"item": "High tier from", "value": cfg.high_threshold},
        {"item": "Medium tier from", "value": cfg.medium_threshold},
        {"item": "First-digit MAD", "value": round(first_stats["mad"], 4)},
        {"item": "First-digit conformity", "value": first_stats["conformity"]},
        {"item": "First-two MAD", "value": round(two_stats["mad"], 4)},
        {"item": "First-two conformity", "value": two_stats["conformity"]},
        {"item": "Share ending in 0", "value": round(ending_stats["share_0"], 4)},
    ])
    if notes:
        params = pd.concat([params, pd.DataFrame([{"item": "Note", "value": n} for n in notes])], ignore_index=True)

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        flagged_frame(scored).to_excel(writer, sheet_name="Flagged lines", index=False)
        _by_rule(flags).to_excel(writer, sheet_name="By test", index=False)
        _by(scored, "account").to_excel(writer, sheet_name="By account", index=False)
        _by(scored, "posted_by").to_excel(writer, sheet_name="By preparer", index=False)
        first.to_excel(writer, sheet_name="Benford first digit", index=False)
        worst.to_excel(writer, sheet_name="First-two outliers", index=False)
        ending.to_excel(writer, sheet_name="Ending digit", index=False)
        params.to_excel(writer, sheet_name="Parameters", index=False)
    return buffer.getvalue()


def pdf_bytes(ledger: pd.DataFrame, flags: pd.DataFrame, scored: pd.DataFrame,
              cfg: Config, notes: list[str] | None = None, source_name: str = "") -> bytes:
    from fpdf import FPDF

    notes = notes or []
    _, stats = benford_table(ledger["abs_amount"])
    pdf = FPDF(format="Letter")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.set_font("Helvetica", "", 16)
    pdf.cell(0, 10, "LedgerGuard", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, "Journal entry testing summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(31, 75, 69)
    pdf.line(10, pdf.get_y() + 1, 200, pdf.get_y() + 1)
    pdf.ln(6)
    def line(text, size=10, gap=5):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", size)
        pdf.multi_cell(pdf.epw, gap, _safe(text))

    high = int((scored["risk_tier"] == "High").sum()) if len(scored) else 0
    open_n = int((scored["status"] == "open").sum()) if "status" in scored.columns and len(scored) else len(scored)
    amount = float(scored["abs_amount"].sum()) if len(scored) else 0.0
    for text in (
        f"File: {source_name or 'not recorded'}",
        f"Lines analysed: {len(ledger):,}",
        f"Lines flagged: {len(scored):,}",
        f"High risk: {high:,}",
        f"Still open: {open_n:,}",
        f"Flagged amount (absolute): ${amount:,.0f}",
        f"Approval limit used: ${cfg.approval_limit:,.0f}",
        f"Benford first digit: {stats['conformity']} (MAD {stats['mad']:.4f}, n={stats['n']:,})",
    ):
        line(text)

    line("Tests", size=12, gap=7)
    by_rule = _by_rule(flags)
    if by_rule.empty:
        line("No test fired.")
    else:
        for row in by_rule.itertuples():
            line(f"{row.test}: {int(row.lines):,} lines")

    line("Highest lines", size=12, gap=7)
    if scored.empty:
        line("None.")
    else:
        for row in scored.head(12).itertuples():
            account = row.account if isinstance(row.account, str) else ""
            line(
                f"{row.entry_id}  {row.date}  ${row.abs_amount:,.0f}  {row.risk_tier} "
                f"{row.risk_score:.2f}  {account}  {row.rule_labels}",
                size=9,
            )

    if notes:
        line("Run notes", size=12, gap=7)
        for note in notes[:8]:
            line(note, size=9)

    line(
        "Screening summary only. A flag is a reason to look, not a finding and not evidence of fraud. "
        "The score is 1 minus the product of (1 minus each test weight). Thresholds are on the "
        "Parameters sheet of the Excel workbook.",
        size=9,
    )
    out = pdf.output()
    return bytes(out)
