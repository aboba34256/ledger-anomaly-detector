"""Where the money went: account-to-account flows, money passing through a
clearing account, and lines posted on the side an account doesn't normally take.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .accounts import kinds

PASS_THROUGH = re.compile(r"suspense|clearing|intercompany|inter-company|transfer|in transit|wash|holding|unapplied"
                          r"|unallocated")
_REVENUE_OK = re.compile(r"return|refund|discount|rebate|revers|credit memo|allowance|chargeback|write[- ]?off")
_EXPENSE_OK = re.compile(r"revers|refund|rebate|reclass|credit|return|recover|reimburs|accrual|true[- ]?up|rebill|void")


def account_flows(ledger: pd.DataFrame, max_lines: int = 60) -> pd.DataFrame:
    """Money from each credited account to each debited account, summed over entries.

    In an entry with several debits and credits the amount is shared in proportion,
    so a three-line entry splits its credit across the two debits it paid for.
    """
    df = ledger[["entry_id", "account", "amount"]]
    size = df.groupby("entry_id")["amount"].transform("size")
    df = df.loc[size <= max_lines]
    dr = df.loc[df["amount"] > 0].rename(columns={"account": "to", "amount": "dr"})
    cr = df.loc[df["amount"] < 0].rename(columns={"account": "from", "amount": "cr"})
    cr = cr.assign(cr=-cr["cr"])
    total = dr.groupby("entry_id")["dr"].sum().rename("total")
    pairs = cr.merge(dr, on="entry_id").merge(total, on="entry_id")
    pairs = pairs.loc[pairs["from"] != pairs["to"]]
    pairs["amount"] = pairs["cr"] * pairs["dr"] / pairs["total"]
    out = (pairs.groupby(["from", "to"]).agg(entries=("entry_id", "nunique"), amount=("amount", "sum"))
           .reset_index().sort_values("amount", ascending=False))
    busy = ledger["account"].value_counts()
    out["from_lines"] = out["from"].map(busy).fillna(0).astype(int)
    out["to_lines"] = out["to"].map(busy).fillna(0).astype(int)
    out["rare"] = (out["entries"] <= 2) & (out["from_lines"] >= 50) & (out["to_lines"] >= 50)
    grand = float(out["amount"].sum()) or 1.0
    out["share"] = (out["amount"] / grand).round(4)
    return out.reset_index(drop=True)


def pass_through_accounts(ledger: pd.DataFrame) -> list[str]:
    """Clearing, suspense and similar accounts, plus balance-sheet accounts that are hardly used."""
    names = ledger.groupby("account")["account_name"].first().fillna("").astype(str).str.lower()
    hits = set(names.loc[names.str.contains(PASS_THROUGH)].index)
    k = kinds(ledger).groupby(ledger["account"]).first()
    counts = ledger["account"].value_counts()
    quiet = counts.loc[counts <= max(5, int(len(ledger) * 0.001))].index
    hits |= {a for a in quiet if k.get(a) in ("asset", "liability", "suspense")}
    return sorted(hits)


def _other_side(ledger: pd.DataFrame, middle: str, sign: int) -> pd.DataFrame:
    """For entries touching ``middle`` on one side, the biggest account on the other side."""
    leg = ledger.loc[(ledger["account"] == middle) & (ledger["amount"] * sign > 0),
                     ["entry_id", "timestamp", "amount", "posted_by", "description"]]
    other = ledger.loc[ledger["entry_id"].isin(leg["entry_id"]) & (ledger["account"] != middle)
                       & (ledger["amount"] * sign < 0), ["entry_id", "account", "abs_amount"]]
    top = other.sort_values("abs_amount", ascending=False).drop_duplicates("entry_id")[["entry_id", "account"]]
    return leg.merge(top, on="entry_id", how="left")


def three_account_paths(ledger: pd.DataFrame, middles: list[str] | None = None, window_days: int = 7,
                        min_amount: float = 0.0) -> pd.DataFrame:
    """Money that goes into a clearing account and comes straight back out to a different account.

    Account A is credited and M debited, then within ``window_days`` M is credited for the
    same amount, to the cent, and B debited. The pair A to M to B is the path an auditor wants
    explained. Ins and outs are joined on the amount, so a busy clearing account stays quick.
    """
    middles = pass_through_accounts(ledger) if middles is None else middles
    frames = []
    for middle in middles:
        ins = _other_side(ledger, middle, +1).rename(columns=lambda c: f"in_{c}")
        outs = _other_side(ledger, middle, -1).rename(columns=lambda c: f"out_{c}")
        if ins.empty or outs.empty:
            continue
        ins["cents"] = (ins["in_amount"].abs() * 100).round().astype("int64")
        outs["cents"] = (outs["out_amount"].abs() * 100).round().astype("int64")
        pairs = ins.loc[ins["cents"] >= min_amount * 100].merge(outs, on="cents")
        days = (pairs["out_timestamp"] - pairs["in_timestamp"]).dt.total_seconds() / 86_400
        pairs = pairs.assign(days=days).loc[days.between(0, window_days)
                                            & (pairs["in_entry_id"] != pairs["out_entry_id"])]
        if pairs.empty:
            continue
        same = pairs["in_posted_by"].fillna("").astype(str)
        frames.append(pd.DataFrame({
            "from": pairs["in_account"], "through": middle, "to": pairs["out_account"],
            "amount": (pairs["cents"] / 100).round(2), "days": pairs["days"].round(1),
            "in_entry": pairs["in_entry_id"], "out_entry": pairs["out_entry_id"],
            "same_person": (same != "") & (same == pairs["out_posted_by"].fillna("").astype(str)),
            "in_by": pairs["in_posted_by"], "out_by": pairs["out_posted_by"]}))
    cols = ["from", "through", "to", "amount", "days", "in_entry", "out_entry", "same_person", "in_by", "out_by"]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    return out[cols].sort_values("amount", ascending=False).drop_duplicates(["in_entry", "out_entry"]).reset_index(drop=True)


def wrong_side(ledger: pd.DataFrame) -> pd.DataFrame:
    """Debits to revenue and credits to expense that don't say they are a return, refund or reversal."""
    k = kinds(ledger)
    text = ledger["description"].fillna("").astype(str).str.lower()
    rev = (k == "revenue") & (ledger["amount"] > 0) & ~text.str.contains(_REVENUE_OK)
    exp = (k == "expense") & (ledger["amount"] < 0) & ~text.str.contains(_EXPENSE_OK)
    out = ledger.loc[rev | exp].copy()
    out["what"] = (rev.loc[out.index].map({True: "Debit to revenue", False: "Credit to expense"}))
    return out.sort_values("abs_amount", ascending=False)


def parked_items(ledger: pd.DataFrame, as_of, middles: list[str] | None = None,
                 tolerance: float = 0.005) -> pd.DataFrame:
    """Amounts put into a clearing or suspense account that never came back out by ``as_of``.

    Each amount in is matched, oldest first, with the first later amount out that is within
    ``tolerance`` of it. Whatever is left unmatched is still sitting there.
    """
    middles = pass_through_accounts(ledger) if middles is None else middles
    as_of = pd.Timestamp(as_of)
    rows = []
    for middle in middles:
        ins = _other_side(ledger, middle, +1).sort_values("timestamp")
        outs = _other_side(ledger, middle, -1).sort_values("timestamp")
        out_amt = outs["amount"].abs().to_numpy(dtype=float)
        out_when = outs["timestamp"].to_numpy()
        free = np.ones(len(outs), dtype=bool)
        for r in ins.itertuples():
            amt = abs(float(r.amount))
            ok = free & (out_when >= np.datetime64(r.timestamp)) & (np.abs(out_amt - amt) <= amt * tolerance + 0.01)
            hit = np.flatnonzero(ok)
            if hit.size:
                free[hit[0]] = False
                continue
            rows.append({"account": middle, "entry_id": r.entry_id, "date": r.timestamp.date().isoformat(),
                         "amount": round(amt, 2), "from": r.account, "days_open": int((as_of - r.timestamp).days),
                         "posted_by": r.posted_by, "description": r.description})
    cols = ["account", "entry_id", "date", "amount", "from", "days_open", "posted_by", "description"]
    return pd.DataFrame(rows, columns=cols).sort_values("days_open", ascending=False).reset_index(drop=True)
