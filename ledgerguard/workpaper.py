"""Firm-style workpapers: an Excel binder and a matching PDF.

Every sheet carries the same header block (client, period, reference,
prepared by, reviewed by), the way a paper binder does, and the index on the
second sheet points to each reference. Both files are built in memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from io import BytesIO

import pandas as pd

from .config import Config
from .detectors import RULE_LABELS, RULE_WEIGHTS
from .workflow import TICKMARK_LEGEND

# Reference, title, purpose. The app's pages use the same references.
REFS = [
    ("A-1", "Engagement setup and materiality", "Who, what period, and the thresholds the tests used."),
    ("A-2", "Data import and quality", "What was read, what was dropped, and whether the file is fit to test."),
    ("A-3", "Completeness: TB to GL", "Opening balance plus GL activity agrees to the trial balance."),
    ("B-1", "JE testing lead", "Tests run, thresholds, weights, and what each found."),
    ("B-2", "Flagged lines", "Every flagged line with its reasons, tickmark, status and notes."),
    ("B-4", "Duplicate pairs", "Exact and near duplicates, side by side."),
    ("B-6", "Digit tests", "First digit, second digit, first two and last two digits."),
    ("B-7", "Analytical procedures", "Account trends against an expectation (AS 2305)."),
    ("B-8", "Fraud risk checklist", "AS 2401 / AU-C 240 procedures and where each is covered."),
    ("B-9", "Money flows", "Rare account-to-account flows, items parked in clearing accounts, wrong-side postings."),
    ("B-10", "Year end", "Cut-off window, late entries that raised profit, recurring entries out of pattern."),
    ("B-11", "Payables and receivables aging", "Open balances at year end by age."),
    ("C-1", "Sample", "Key items, selection method, seed, and the items selected."),
    ("C-2", "Misstatements", "Every misstatement found, the sample projection, and the total against materiality."),
    ("C-3", "Requests and review notes", "What was asked of the client, and the review points and how they were cleared."),
    ("C-4", "Conclusion and sign-off", "Procedure, conclusion and sign-off for each area."),
    ("L-1", "Lead schedule by account", "Population and flagged amounts by account."),
    ("Z-1", "Audit trail", "Append-only log of reviews and sign-offs."),
]

PAPER = "F6F1E7"
INK = "17332E"
RULE = "B9AE98"
HEAD = "E8DFCC"


@dataclass
class Binder:
    """Everything a set of workpapers needs. Missing pieces print as 'not performed'."""

    ledger: pd.DataFrame
    flags: pd.DataFrame
    scored: pd.DataFrame
    cfg: Config
    engagement: object | None = None
    notes: list = field(default_factory=list)
    source_name: str = ""
    quality: pd.DataFrame | None = None
    completeness: pd.DataFrame | None = None
    completeness_summary: dict | None = None
    pairs: pd.DataFrame | None = None
    digits: dict = field(default_factory=dict)
    analytics: pd.DataFrame | None = None
    checklist: pd.DataFrame | None = None
    sample: pd.DataFrame | None = None
    sample_method: str = ""
    sample_seed: int | None = None
    flows: dict = field(default_factory=dict)
    year_end: dict = field(default_factory=dict)
    aging: dict = field(default_factory=dict)
    misstatements: pd.DataFrame | None = None
    misstatement_summary: str = ""
    requests: pd.DataFrame | None = None
    review_notes: pd.DataFrame | None = None
    conclusions: dict = field(default_factory=dict)
    signoffs: dict = field(default_factory=dict)
    trail: pd.DataFrame | None = None

    # -- header facts ---------------------------------------------------
    @property
    def client(self) -> str:
        return getattr(self.engagement, "client", "") or "(client not set)"

    @property
    def period(self) -> str:
        eng = self.engagement
        if eng is None:
            return "(period not set)"
        return getattr(eng, "period_label", "") or f"{eng.period_start} to {eng.period_end}"

    def who(self, role: str) -> str:
        name = self.signoffs.get(f"{role}_by") or getattr(self.engagement, f"{role}_by", "") or ""
        when = self.signoffs.get(f"{role}_at", "")
        return f"{name} {when}".strip() or "(not signed)"


def _safe(text) -> str:
    text = str(text).replace("✓", "V").replace("—", "-").replace("–", "-").replace("’", "'")
    return text.encode("latin-1", "replace").decode("latin-1")


def lead_schedule(ledger: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    key = "account"
    pop = ledger.groupby(key).agg(lines=("line_id", "size"), debits=("amount", lambda s: s[s > 0].sum()),
                                  credits=("amount", lambda s: -s[s < 0].sum()), net=("amount", "sum"))
    if len(scored):
        fl = scored.groupby(key).agg(flagged_lines=("line_id", "size"), flagged_amount=("abs_amount", "sum"),
                                     high=("risk_tier", lambda s: int((s == "High").sum())))
        pop = pop.join(fl, how="left")
    for col in ("flagged_lines", "flagged_amount", "high"):
        if col not in pop:
            pop[col] = 0
    pop = pop.fillna(0).reset_index()
    pop["flagged_share"] = (pop["flagged_lines"] / pop["lines"]).round(4)
    return pop.sort_values("flagged_amount", ascending=False).reset_index(drop=True)


def test_summary(flags: pd.DataFrame, scored: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    counts = flags["rule"].value_counts() if len(flags) else pd.Series(dtype=int)
    amounts = {}
    if len(flags) and len(scored):
        joined = flags.merge(scored[["line_id", "abs_amount"]], on="line_id", how="left")
        amounts = joined.groupby("rule")["abs_amount"].sum().to_dict()
    weights = flags.groupby("rule")["weight"].mean().to_dict() if len(flags) and "weight" in flags else {}
    rows = []
    for rule, label in RULE_LABELS.items():
        rows.append({"rule": rule, "test": label, "base_weight": RULE_WEIGHTS.get(rule, 0.25),
                     "mean_weight_used": round(float(weights.get(rule, RULE_WEIGHTS.get(rule, 0.25))), 3),
                     "lines": int(counts.get(rule, 0)), "amount": float(amounts.get(rule, 0.0))})
    return pd.DataFrame(rows).sort_values(["lines", "base_weight"], ascending=False).reset_index(drop=True)


def parameters(cfg: Config) -> pd.DataFrame:
    keep = ["approval_limit", "threshold_band", "duplicate_window_days", "outlier_z", "business_start",
            "business_end", "period_end_days", "round_multiple", "isolation_percentile", "high_threshold",
            "medium_threshold", "materiality", "performance_materiality", "trivial_threshold",
            "near_dup_tolerance", "vendor_match_score", "cutoff_days", "dormant_days", "new_vendor_min",
            "bulk_approval_n", "bulk_approval_minutes", "fiscal_year_end_month"]
    rows = [{"parameter": k, "value": getattr(cfg, k)} for k in keep if hasattr(cfg, k)]
    rows.append({"parameter": "scoring", "value": "1 - product of (1 - weight) over the tests that fired"})
    rows.append({"parameter": "model weight cap", "value": RULE_WEIGHTS.get("isolation")})
    return pd.DataFrame(rows)


def flagged_sheet(scored: pd.DataFrame) -> pd.DataFrame:
    cols = ["entry_id", "line_id", "date", "account", "vendor", "description", "amount", "posted_by",
            "approved_by", "risk_tier", "risk_score", "materiality_impact", "rule_labels", "reasons",
            "tickmark", "status", "reviewer", "review_note"]
    frame = scored.copy()
    for col, default in (("tickmark", ""), ("status", "open"), ("reviewer", ""), ("review_note", "")):
        if col not in frame:
            frame[col] = default
    return frame[[c for c in cols if c in frame.columns]]


def _sheets(b: Binder) -> list[tuple[str, str, list[tuple[str, pd.DataFrame | str]]]]:
    """(ref, title, blocks). A block is a caption and a frame, or a caption and text."""
    eng = b.engagement
    setup_rows = []
    if eng is not None:
        m = eng.materiality
        setup_rows = [
            ("Client", eng.client), ("Period", b.period), ("Framework", eng.framework),
            ("Approval limit", eng.approval_limit),
            ("Authorized preparers", ", ".join(eng.authorized_preparers) or "(not listed)"),
            ("Known recurring", ", ".join(eng.known_recurring)),
            ("Materiality benchmark", f"{m.benchmark}: {m.benchmark_amount:,.0f} at {m.percent:.2%}"),
            ("Overall materiality", round(m.overall, 2)), ("Performance materiality", round(m.performance, 2)),
            ("Clearly trivial", round(m.trivial, 2)), ("Rationale", m.rationale or "(none recorded)"),
        ]
    setup = pd.DataFrame(setup_rows, columns=["item", "value"]) if setup_rows else "Engagement not set up."
    trivial = []
    if eng is not None:
        trivial = [("Materiality checks", "\n".join(eng.materiality.checks()) or "Within the usual ranges.")]

    comp_text = "Not performed: no trial balance was loaded."
    if b.completeness_summary:
        s = b.completeness_summary
        comp_text = (f"{s['tie']} of {s['accounts']} accounts tie. Exceptions: {s['exceptions']}. "
                     f"Trial balance {'balances' if s['tb_balances'] else 'does not balance'}. "
                     f"Population {'complete' if s['complete'] else 'NOT shown complete'}.")
    digits_blocks = [(name, frame) for name, frame in b.digits.items()] or [("Digit tests", "Not run.")]
    sample_text = (f"Method: {b.sample_method or 'not recorded'}. Seed: {b.sample_seed}. "
                   "Re-running with the same seed reproduces the selection.")
    conclusions = pd.DataFrame([
        {"ref": ref, "area": title, "procedure": b.conclusions.get(ref, {}).get("procedure", ""),
         "conclusion": b.conclusions.get(ref, {}).get("conclusion", ""),
         "tickmark": b.conclusions.get(ref, {}).get("tickmark", "")}
        for ref, title, _ in REFS if ref not in ("Z-1", "L-1")])
    signoff = pd.DataFrame([
        {"role": "Prepared by", "name": b.signoffs.get("prepared_by", ""), "date": b.signoffs.get("prepared_at", "")},
        {"role": "Reviewed by", "name": b.signoffs.get("reviewed_by", ""), "date": b.signoffs.get("reviewed_at", "")},
    ])
    return [
        ("A-1", "Engagement setup and materiality", [("Engagement", setup), *trivial,
                                                     ("Parameters and weights used", parameters(b.cfg))]),
        ("A-2", "Data import and quality", [("Source", b.source_name or "(not recorded)"),
                                            ("Data quality screen", b.quality if b.quality is not None else "Not run."),
                                            ("Run notes", "\n".join(b.notes) or "None.")]),
        ("A-3", "Completeness: TB to GL", [("Result", comp_text),
                                          ("Roll-forward by account",
                                           b.completeness if b.completeness is not None else "Not performed.")]),
        ("B-1", "JE testing lead", [("Tests, thresholds and weights", test_summary(b.flags, b.scored, b.cfg))]),
        ("B-2", "Flagged lines", [("Tickmarks", "  ".join(f"{k} {v}" for k, v in TICKMARK_LEGEND.items() if k)),
                                  ("Flagged lines", flagged_sheet(b.scored))]),
        ("B-4", "Duplicate pairs", [("Pairs", b.pairs if b.pairs is not None and len(b.pairs) else "No pairs found.")]),
        ("B-6", "Digit tests", digits_blocks),
        ("B-7", "Analytical procedures", [("Accounts against expectation",
                                           b.analytics if b.analytics is not None else "Not performed.")]),
        ("B-8", "Fraud risk checklist", [("AS 2401 / AU-C 240", b.checklist if b.checklist is not None else "Not run.")]),
        ("B-9", "Money flows", [(k, v if len(v) else "None found.") for k, v in b.flows.items()]
                                or [("Money flows", "Not run.")]),
        ("B-10", "Year end", [(k, v if len(v) else "None found.") for k, v in b.year_end.items()]
                             or [("Year end", "Not run.")]),
        ("B-11", "Payables and receivables aging", [(k, v if len(v) else "Nothing open.") for k, v in b.aging.items()]
                                                   or [("Aging", "Not run.")]),
        ("C-1", "Sample", [("Selection", sample_text),
                           ("Items", b.sample if b.sample is not None and len(b.sample) else "No sample drawn.")]),
        ("C-2", "Misstatements", [("Where it leaves you", b.misstatement_summary or "No misstatements logged."),
                                  ("Log", b.misstatements if b.misstatements is not None and len(b.misstatements)
                                   else "None logged.")]),
        ("C-3", "Requests and review notes", [
            ("Request list", b.requests if b.requests is not None and len(b.requests) else "No request list kept."),
            ("Review notes", b.review_notes if b.review_notes is not None and len(b.review_notes) else "No review notes.")]),
        ("C-4", "Conclusion and sign-off", [("Conclusions", conclusions), ("Sign-off", signoff)]),
        ("L-1", "Lead schedule by account", [("By account", lead_schedule(b.ledger, b.scored))]),
        ("Z-1", "Audit trail", [("Log", b.trail if b.trail is not None and len(b.trail) else "No entries.")]),
    ]


def workbook(b: Binder) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    thin = Side(style="thin", color=RULE)
    head_fill = PatternFill("solid", fgColor=HEAD)
    paper = PatternFill("solid", fgColor=PAPER)
    bold = Font(name="Calibri", bold=True, color=INK)
    plain = Font(name="Calibri", color=INK)
    title_font = Font(name="Georgia", size=16, color=INK)

    def header_block(ws, ref, title):
        ws.sheet_view.showGridLines = False
        ws["A1"] = b.client
        ws["A1"].font = Font(name="Georgia", size=13, bold=True, color=INK)
        ws["A2"] = f"{title}  |  {b.period}"
        ws["A2"].font = plain
        ws["F1"], ws["G1"] = "Ref", ref
        ws["F2"], ws["G2"] = "Prepared by", b.who("prepared")
        ws["F3"], ws["G3"] = "Reviewed by", b.who("reviewed")
        for cell in ("F1", "F2", "F3"):
            ws[cell].font = bold
        ws["G1"].font = Font(name="Georgia", size=13, bold=True, color="A8362A")
        for col in range(1, 9):
            ws.cell(row=4, column=col).border = Border(bottom=Side(style="medium", color=INK))
        return 6

    def put_frame(ws, row, caption, frame):
        ws.cell(row=row, column=1, value=caption).font = bold
        row += 1
        if isinstance(frame, str):
            for part in frame.split("\n"):
                ws.cell(row=row, column=1, value=part).font = plain
                row += 1
            return row + 1
        frame = frame.copy()
        for col in frame.columns:
            if pd.api.types.is_datetime64_any_dtype(frame[col]):
                frame[col] = frame[col].dt.strftime("%Y-%m-%d %H:%M")
        for j, col in enumerate(frame.columns, start=1):
            c = ws.cell(row=row, column=j, value=str(col).replace("_", " ").capitalize())
            c.font, c.fill = bold, head_fill
            c.border = Border(top=thin, bottom=thin)
        row += 1
        for values in frame.itertuples(index=False):
            for j, value in enumerate(values, start=1):
                if isinstance(value, float) and pd.isna(value):
                    value = None
                elif not isinstance(value, (int, float, str, type(None))):
                    value = str(value)
                c = ws.cell(row=row, column=j, value=value)
                c.font = plain
                c.border = Border(bottom=Side(style="hair", color=RULE))
                if isinstance(value, float):
                    c.number_format = "#,##0.00" if abs(value) >= 1 or value == 0 else "0.0000"
            row += 1
        return row + 1

    # Cover
    ws = wb.active
    ws.title = "Cover"
    ws.sheet_view.showGridLines = False
    ws["B3"] = b.client
    ws["B3"].font = Font(name="Georgia", size=22, color=INK)
    ws["B5"] = "Journal entry testing workpapers"
    ws["B5"].font = title_font
    eng = b.engagement
    facts = [("Period", b.period), ("Framework", getattr(eng, "framework", "") or "(not set)"),
             ("Source file", b.source_name or "(not recorded)"), ("Lines in population", len(b.ledger)),
             ("Lines flagged", len(b.scored)), ("Prepared by", b.who("prepared")), ("Reviewed by", b.who("reviewed")),
             ("Purpose", "Rank journal entries for testing under AS 2401 / AU-C 240. A flag is a reason to look, "
                         "not a finding.")]
    for i, (k, v) in enumerate(facts, start=7):
        ws.cell(row=i, column=2, value=k).font = bold
        ws.cell(row=i, column=3, value=v).font = plain
    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 90

    # Index
    ws = wb.create_sheet("Index")
    r = header_block(ws, "IDX", "Index")
    idx = pd.DataFrame(REFS, columns=["ref", "workpaper", "purpose"])
    put_frame(ws, r, "Workpapers", idx)
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 36
    ws.column_dimensions["C"].width = 80

    for ref, title, blocks in _sheets(b):
        ws = wb.create_sheet(re.sub(r"[:\\/?*\[\]]", "", f"{ref} {title}")[:31])
        r = header_block(ws, ref, title)
        for caption, frame in blocks:
            r = put_frame(ws, r, caption, frame)
        for col in range(1, 20):
            ws.column_dimensions[get_column_letter(col)].width = 16
        ws.column_dimensions["A"].width = 22
        for row in ws.iter_rows(min_row=1, max_row=3):
            for cell in row:
                cell.fill = paper
        ws.freeze_panes = "A6"
        for row in ws.iter_rows(min_row=6):
            for cell in row:
                if isinstance(cell.value, str) and len(cell.value) > 40:
                    cell.alignment = Alignment(wrap_text=False, vertical="top")
    out = BytesIO()
    wb.save(out)
    return out.getvalue()


def pdf(b: Binder) -> bytes:
    from fpdf import FPDF

    sheets = _sheets(b)

    class Paper(FPDF):
        ref = ""
        title_text = ""

        def header(self):
            self.page_ref = self.ref
            self.set_font("Helvetica", "B", 10)
            self.set_text_color(23, 51, 46)
            self.cell(120, 5, _safe(b.client))
            self.set_font("Helvetica", "B", 11)
            self.set_text_color(168, 54, 42)
            self.cell(0, 5, _safe(self.ref), align="R", new_x="LMARGIN", new_y="NEXT")
            self.set_text_color(23, 51, 46)
            self.set_font("Helvetica", "", 8)
            self.cell(120, 4, _safe(f"{self.title_text} | {b.period}"))
            self.cell(0, 4, _safe(f"Prepared {b.who('prepared')}  Reviewed {b.who('reviewed')}"), align="R",
                      new_x="LMARGIN", new_y="NEXT")
            self.set_draw_color(23, 51, 46)
            self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
            self.ln(5)

        def footer(self):
            self.set_y(-12)
            self.set_font("Helvetica", "", 7)
            self.set_text_color(110, 110, 100)
            self.cell(0, 5, _safe(f"{getattr(self, 'page_ref', self.ref)} - page {self.page_no()}  |  LedgerGuard screening workpaper. "
                                  "A flag is a reason to look, not a finding."), align="C")

    doc = Paper(format="Letter", orientation="L")
    doc.set_auto_page_break(auto=True, margin=16)

    def text(t, size=9, style=""):
        doc.set_x(doc.l_margin)
        doc.set_font("Helvetica", style, size)
        doc.multi_cell(doc.epw, 4.5, _safe(t), new_x="LMARGIN", new_y="NEXT")

    def table(frame: pd.DataFrame, max_rows=40):
        frame = frame.head(max_rows)
        preferred = ["entry_id", "date", "account", "amount", "posted_by", "risk_tier", "risk_score",
                     "rule_labels", "tickmark", "status"]
        if "risk_tier" in frame.columns:
            cols = [c for c in preferred if c in frame.columns]
        else:
            cols = list(frame.columns)[:9]
        width = doc.epw / max(len(cols), 1)
        doc.set_font("Helvetica", "B", 7)
        doc.set_fill_color(232, 223, 204)
        for c in cols:
            doc.cell(width, 5, _safe(str(c).replace("_", " ")[:22]), border="B", fill=True)
        doc.ln()
        doc.set_font("Helvetica", "", 7)
        for values in frame[cols].itertuples(index=False):
            for v in values:
                if isinstance(v, float):
                    v = "" if pd.isna(v) else (f"{v:,.2f}" if abs(v) >= 1 or v == 0 else f"{v:.4f}")
                doc.cell(width, 4.5, _safe(str(v))[:int(width / 1.6)], border="B")
            doc.ln()
        doc.ln(2)

    doc.ref, doc.title_text = "IDX", "Index"
    doc.add_page()
    doc.set_font("Helvetica", "", 18)
    doc.cell(0, 10, _safe("Journal entry testing workpapers"), new_x="LMARGIN", new_y="NEXT")
    text(f"Population: {len(b.ledger):,} lines. Flagged: {len(b.scored):,}. Source: {b.source_name or 'not recorded'}.")
    doc.ln(2)
    page_of = {}
    for ref, title, _ in REFS:
        text(f"{ref}   {title}", size=10)

    for ref, title, blocks in sheets:
        doc.ref, doc.title_text = ref, title
        doc.add_page()
        page_of[ref] = doc.page_no()
        doc.set_font("Helvetica", "", 14)
        doc.cell(0, 8, _safe(f"{ref}  {title}"), new_x="LMARGIN", new_y="NEXT")
        for caption, frame in blocks:
            text(caption, size=10, style="B")
            if isinstance(frame, str):
                text(frame)
            else:
                table(frame)
                if len(frame) > 40:
                    text(f"First 40 of {len(frame):,} rows. The full table is in the Excel workbook, sheet {ref}.",
                         size=7)
    doc.ref, doc.title_text = "C-4", "Sign-off"
    doc.add_page()
    text("Sign-off", size=12, style="B")
    for role in ("prepared", "reviewed"):
        text(f"{role.title()} by: {b.who(role)}", size=10)
        doc.ln(6)
    text("Page references: " + ", ".join(f"{k} p.{v}" for k, v in page_of.items()), size=8)
    return bytes(doc.output())
