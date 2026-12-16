"""Completeness: does the general ledger roll the trial balance forward?

For every account, opening balance + GL activity should equal the closing
balance on the trial balance. Journal-entry testing starts here, because a
clean test of an incomplete population proves nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ledger import norm_header, parse_amount

TB_ALIASES = {
    "account": ("account", "account_number", "account_no", "gl_account", "acct", "account_code"),
    "account_name": ("account_name", "description", "account_description", "name"),
    "opening": ("opening", "opening_balance", "beginning_balance", "begin_balance", "prior_balance",
                "balance_forward", "open"),
    "closing": ("closing", "closing_balance", "ending_balance", "end_balance", "balance", "close"),
}


def suggest_tb_mapping(columns) -> dict:
    lookup = {}
    for col in columns:
        lookup.setdefault(norm_header(col), col)
    out = {}
    used = set()
    for field, aliases in TB_ALIASES.items():
        out[field] = None
        for alias in aliases:
            src = lookup.get(alias)
            if src and src not in used:
                out[field] = src
                used.add(src)
                break
    return out


def normalize_tb(tb: pd.DataFrame, mapping: dict | None = None) -> pd.DataFrame:
    mapping = mapping or suggest_tb_mapping(tb.columns)
    if not mapping.get("account") or not mapping.get("closing"):
        raise ValueError("Map at least the account and the closing balance of the trial balance.")
    out = pd.DataFrame({
        "account": tb[mapping["account"]].astype(str).str.strip().str.replace(r"\.0+$", "", regex=True),
        "account_name": tb[mapping["account_name"]].astype(str) if mapping.get("account_name") else "",
        "opening": parse_amount(tb[mapping["opening"]]).fillna(0.0) if mapping.get("opening") else 0.0,
        "closing": parse_amount(tb[mapping["closing"]]).fillna(0.0),
    })
    return out.loc[out["account"].ne("") & out["account"].ne("nan")].reset_index(drop=True)


def gl_activity(ledger: pd.DataFrame) -> pd.DataFrame:
    key = ledger["account_number"].where(ledger["account_number"].notna(), ledger["account"])
    act = ledger.assign(acct=key.astype(str)).groupby("acct").agg(
        activity=("amount", "sum"), debits=("amount", lambda s: s[s > 0].sum()),
        credits=("amount", lambda s: abs(float(s[s < 0].sum()))), lines=("amount", "size"),
        name=("account_name", "first"))
    return act.reset_index().rename(columns={"acct": "account"})


def reconcile(ledger: pd.DataFrame, tb: pd.DataFrame, tolerance: float = 1.0) -> tuple[pd.DataFrame, dict]:
    """One row per account: opening, activity, expected closing, TB closing, difference."""
    if "closing" not in tb.columns:
        tb = normalize_tb(tb)
    act = gl_activity(ledger)
    merged = tb.merge(act, on="account", how="outer", indicator=True)
    merged["account_name"] = merged["account_name"].where(
        merged["account_name"].astype(str).str.strip().ne("") & merged["account_name"].notna(), merged["name"])
    for col in ("opening", "closing", "activity", "debits", "credits", "lines"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)
    merged["expected_closing"] = merged["opening"] + merged["activity"]
    merged["difference"] = (merged["expected_closing"] - merged["closing"]).round(2)
    merged["status"] = np.select(
        [merged["_merge"] == "right_only",
         (merged["_merge"] == "left_only") & (merged["difference"].abs() > tolerance),
         merged["difference"].abs() <= tolerance],
        ["In GL, not on TB", "On TB, no GL activity", "Ties"], default="Does not tie")
    merged.loc[(merged["_merge"] == "left_only") & (merged["difference"].abs() <= tolerance), "status"] = "Ties (no activity)"
    out = merged[["account", "account_name", "opening", "debits", "credits", "activity", "expected_closing",
                  "closing", "difference", "lines", "status"]].sort_values("account").reset_index(drop=True)
    tb_net = float(tb["closing"].sum())
    summary = {
        "accounts": len(out),
        "tie": int(out["status"].str.startswith("Ties").sum()),
        "exceptions": int((~out["status"].str.startswith("Ties")).sum()),
        "net_difference": float(out["difference"].sum()),
        "tb_balances": abs(tb_net) <= tolerance,
        "tb_net": tb_net,
        "gl_debits": float(ledger.loc[ledger["amount"] > 0, "amount"].sum()),
        "gl_credits": float(-ledger.loc[ledger["amount"] < 0, "amount"].sum()),
    }
    summary["complete"] = summary["exceptions"] == 0 and summary["tb_balances"]
    return out, summary


def sample_trial_balance(ledger: pd.DataFrame, seed: int = 0, breaks: int = 1) -> pd.DataFrame:
    """A trial balance that the sample ledger rolls forward to, with ``breaks``
    accounts knocked out of agreement so the check has something to find."""
    rng = np.random.default_rng(seed)
    act = gl_activity(ledger)
    opening = []
    for acct in act["account"]:
        first = str(acct)[:1]
        scale = float(rng.uniform(50_000, 900_000))
        if first == "1":
            opening.append(round(scale, 2))
        elif first in "23":
            opening.append(round(-scale, 2))
        else:
            opening.append(0.0)
    act["opening"] = opening
    # Balance the openings with retained earnings so the TB nets to zero.
    plug = -float(np.sum(opening))
    tb = pd.DataFrame({"account": act["account"], "account_name": act["name"], "opening": act["opening"],
                       "closing": (act["opening"] + act["activity"]).round(2)})
    # A real TB balances even when the GL extract does not, so retained earnings
    # absorbs any out-of-balance GL activity and shows up as a difference.
    gl_net = float(act["activity"].sum())
    tb = pd.concat([tb, pd.DataFrame([{"account": "30100", "account_name": "Retained Earnings",
                                        "opening": round(plug, 2), "closing": round(plug - gl_net, 2)}])],
                   ignore_index=True)
    if breaks:
        movable = tb.index[tb["account"].astype(str).str[0].isin(list("456"))].tolist()
        for idx in rng.choice(movable, size=min(breaks, len(movable)), replace=False):
            shift = round(float(rng.uniform(4_000, 25_000)), 2)
            tb.loc[idx, "closing"] = round(tb.loc[idx, "closing"] + shift, 2)
            # Keep the TB itself in balance: the other side sits in suspense.
            tb = pd.concat([tb, pd.DataFrame([{"account": "69900", "account_name": "Suspense",
                                                "opening": 0.0, "closing": -shift}])], ignore_index=True)
    tb = tb.groupby(["account"], as_index=False).agg(
        account_name=("account_name", "first"), opening=("opening", "sum"), closing=("closing", "sum"))
    return tb.rename(columns={"account": "Account", "account_name": "Account Name",
                              "opening": "Opening Balance", "closing": "Closing Balance"})
