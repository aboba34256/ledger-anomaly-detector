"""Payables and receivables aging, worked out from the ledger itself.

Bills (credits to payables, debits to receivables) are matched to payments
oldest first, the way most subledgers apply cash. What is left open is aged
from its date to the as-of date. The ledger only holds this period, so a bill
from last year that was paid this year shows up as a payment with nothing to
match. Those parties land in the "paid more than billed" list, which is also
where overpayments and mispostings show up.
"""
from __future__ import annotations

import pandas as pd

from .accounts import is_payables, is_receivables

BUCKETS = [(0, 30, "0 to 30"), (31, 60, "31 to 60"), (61, 90, "61 to 90"), (91, 180, "91 to 180"),
           (181, 10**6, "Over 180")]
BUCKET_LABELS = [b[2] for b in BUCKETS]


def control_accounts(ledger: pd.DataFrame, kind: str) -> list[str]:
    names = ledger.groupby("account")["account_name"].first().fillna("").astype(str)
    test = is_payables if kind == "payables" else is_receivables
    return [a for a, n in names.items() if test(n) or test(a)]


def _bucket(days: int) -> str:
    for lo, hi, label in BUCKETS:
        if lo <= days <= hi:
            return label
    return BUCKET_LABELS[0]


def aging(ledger: pd.DataFrame, kind: str, as_of, accounts: list[str] | None = None) -> dict:
    """kind is 'payables' or 'receivables'."""
    as_of = pd.Timestamp(as_of).normalize() + pd.Timedelta(1, unit="D")
    accounts = control_accounts(ledger, kind) if accounts is None else accounts
    lines = ledger.loc[ledger["account"].isin(accounts) & (ledger["timestamp"] < as_of)].copy()
    lines["party"] = lines["vendor"].fillna("").astype(str).str.strip().replace("", "(no party)")
    # A bill raises the balance: credit on payables, debit on receivables.
    lines["up"] = -lines["amount"] if kind == "payables" else lines["amount"]
    open_rows, wrong, summary = [], [], []
    for party, g in lines.sort_values("timestamp").groupby("party"):
        bills = g.loc[g["up"] > 0]
        paid = float(-g.loc[g["up"] < 0, "up"].sum())
        billed = float(bills["up"].sum())
        remaining = paid
        for b in bills.itertuples():
            amt = float(b.up)
            applied = min(amt, remaining)
            remaining -= applied
            left = amt - applied
            if left > 0.005:
                days = int((as_of - b.timestamp).days) - 1
                open_rows.append({"party": party, "entry_id": b.entry_id, "date": b.date,
                                  "reference": b.reference, "open": round(left, 2), "days": days,
                                  "bucket": _bucket(days)})
        if paid - billed > 0.005:
            wrong.append({"party": party, "billed": round(billed, 2), "paid": round(paid, 2),
                          "excess": round(paid - billed, 2), "lines": len(g)})
        summary.append({"party": party, "billed": round(billed, 2), "settled": round(min(paid, billed), 2)})
    cols = ["party", "entry_id", "date", "reference", "open", "days", "bucket"]
    open_items = pd.DataFrame(open_rows, columns=cols)
    if len(open_items):
        table = open_items.pivot_table(index="party", columns="bucket", values="open", aggfunc="sum", fill_value=0.0)
        for label in BUCKET_LABELS:
            if label not in table:
                table[label] = 0.0
        table = table[BUCKET_LABELS]
        table["Total"] = table.sum(axis=1)
        table = table.sort_values("Total", ascending=False).reset_index()
    else:
        table = pd.DataFrame(columns=["party", *BUCKET_LABELS, "Total"])
    totals = {label: float(open_items.loc[open_items["bucket"] == label, "open"].sum()) for label in BUCKET_LABELS}
    return {"accounts": accounts, "by_party": table, "open_items": open_items.sort_values("days", ascending=False),
            "wrong_way": pd.DataFrame(wrong, columns=["party", "billed", "paid", "excess", "lines"])
                         .sort_values("excess", ascending=False),
            "totals": totals, "open_total": float(open_items["open"].sum()) if len(open_items) else 0.0,
            "parties": len(summary)}
