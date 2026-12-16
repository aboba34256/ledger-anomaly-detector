"""Data quality screen, run before any test.

Every check returns Pass, Review or Fail with a count and a plain sentence, so
the screen can go straight into the workpaper as the population check.
"""
from __future__ import annotations

import pandas as pd

PASS, REVIEW, FAIL = "Pass", "Review", "Fail"


def _row(check, result, count, detail, ref=""):
    return {"check": check, "result": result, "count": int(count), "detail": detail, "ref": ref}


def quality_screen(ledger: pd.DataFrame, period_start=None, period_end=None) -> pd.DataFrame:
    """Checks on the normalised ledger. ``attrs`` carry what the loader dropped."""
    rows = []
    rows_in = int(ledger.attrs.get("rows_in", len(ledger)))
    dropped = rows_in - len(ledger)
    rows.append(_row("Rows read", PASS if dropped == 0 else REVIEW, dropped,
                     f"{rows_in:,} rows read, {len(ledger):,} kept"
                     + ("." if dropped == 0 else f", {dropped:,} dropped for unreadable dates, amounts or zero amounts.")))

    dup = int(ledger["line_id"].duplicated().sum())
    rows.append(_row("Duplicate line ids", PASS if dup == 0 else FAIL, dup,
                     "Every line id is unique." if dup == 0 else f"{dup:,} line ids repeat."))

    blank_acct = int(ledger["account"].isna().sum())
    rows.append(_row("Blank accounts", PASS if blank_acct == 0 else REVIEW, blank_acct,
                     "Every line has an account." if blank_acct == 0 else f"{blank_acct:,} lines have no account."))

    for col, name in (("posted_by", "preparer"), ("approved_by", "approver"), ("description", "description"),
                      ("source", "source")):
        if col not in ledger.columns:
            continue
        values = ledger[col]
        missing = int(values.isna().sum() + (values.astype(str).str.strip() == "").sum()) if values.notna().any() else len(ledger)
        if values.notna().sum() == 0:
            rows.append(_row(f"Missing {name}", REVIEW, missing,
                             f"No {name} column was mapped. Tests that need it are skipped."))
        else:
            share = missing / max(len(ledger), 1)
            result = PASS if missing == 0 else (REVIEW if share < 0.25 else FAIL)
            rows.append(_row(f"Missing {name}", result, missing,
                             f"Every line has a {name}." if missing == 0 else f"{missing:,} lines ({share:.1%}) have none."))

    if period_start and period_end:
        a, b = pd.Timestamp(period_start), pd.Timestamp(period_end) + pd.Timedelta(1, unit="D")
        outside = ledger.loc[(ledger["timestamp"] < a) | (ledger["timestamp"] >= b)]
        rows.append(_row("Dates outside the period", PASS if outside.empty else REVIEW, len(outside),
                         "Every effective date is inside the period." if outside.empty else
                         f"{len(outside):,} lines are dated outside {a:%b %d, %Y} to {(b - pd.Timedelta(1, unit="D")):%b %d, %Y}, "
                         f"from {outside['timestamp'].min():%b %d, %Y} to {outside['timestamp'].max():%b %d, %Y}."))

    if ledger["post_timestamp"].notna().any():
        before = int((ledger["post_timestamp"] < ledger["timestamp"].dt.normalize()).sum())
        rows.append(_row("Posted before effective date", PASS if before == 0 else REVIEW, before,
                         "No line was posted before its effective date." if before == 0 else
                         f"{before:,} lines carry a posting date earlier than their effective date."))

    if "currency" in ledger.columns and ledger["currency"].notna().any():
        cur = ledger["currency"].dropna().astype(str).str.upper().str.strip()
        kinds = sorted(cur.unique())
        rows.append(_row("Mixed currencies", PASS if len(kinds) <= 1 else FAIL, max(len(kinds) - 1, 0),
                         f"One currency ({kinds[0]})." if len(kinds) == 1 else
                         f"{len(kinds)} currencies ({', '.join(kinds[:6])}). Amounts are not comparable until translated."))

    sums = ledger.groupby("entry_id")["amount"].sum()
    off = sums.loc[sums.abs() > 1.0]
    rows.append(_row("Entries in balance", PASS if off.empty else REVIEW, len(off),
                     "Every entry nets to zero." if off.empty else
                     f"{len(off):,} of {len(sums):,} entries do not net to zero (largest ${off.abs().max():,.2f})."))

    debits = float(ledger.loc[ledger["amount"] > 0, "amount"].sum())
    credits = float(-ledger.loc[ledger["amount"] < 0, "amount"].sum())
    diff = debits - credits
    rows.append(_row("Total debits equal total credits", PASS if abs(diff) <= 1.0 else FAIL, 0 if abs(diff) <= 1 else 1,
                     f"Debits ${debits:,.2f}, credits ${credits:,.2f}, difference ${diff:,.2f}."))
    out = pd.DataFrame(rows)
    return out


def quality_verdict(screen: pd.DataFrame) -> str:
    if (screen["result"] == FAIL).any():
        return FAIL
    if (screen["result"] == REVIEW).any():
        return REVIEW
    return PASS
