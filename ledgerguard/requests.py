"""The request list: what to ask the client for, entry by entry.

Each entry gets one line with the support to ask for, written from the tests
that flagged it, so the list can go to the client contact as it is.
"""
from __future__ import annotations

import pandas as pd

from .detectors import RULE_LABELS
from .explain import FOLLOW_UP

ALWAYS = "the journal entry with its support and the approval evidence"


def _asks(rules: list[str], limit: int = 3) -> str:
    seen, out = set(), []
    for rule in rules:
        text = FOLLOW_UP.get(rule)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    picked = [ALWAYS] + out[:limit]
    return "; ".join(p[0].upper() + p[1:] if i == 0 else p for i, p in enumerate(picked)) + "."


def request_list(ledger: pd.DataFrame, scored: pd.DataFrame, flags: pd.DataFrame, line_ids,
                 owner: str = "", due: str = "") -> pd.DataFrame:
    """One row per entry behind the chosen lines."""
    line_ids = set(line_ids)
    entries = ledger.loc[ledger["line_id"].isin(line_ids), "entry_id"].unique()
    lines = ledger.loc[ledger["entry_id"].isin(entries)]
    rules = flags.loc[flags["line_id"].isin(lines["line_id"])].merge(lines[["line_id", "entry_id"]], on="line_id")
    by_entry = rules.groupby("entry_id")["rule"].agg(list).to_dict()
    tiers = scored.set_index("line_id")["risk_tier"] if len(scored) else pd.Series(dtype=object)
    rank = {"High": 3, "Medium": 2, "Low": 1}
    rows = []
    for entry, g in lines.groupby("entry_id", sort=False):
        t = [x for x in g["line_id"].map(tiers).dropna()]
        found = by_entry.get(entry, [])
        rows.append({
            "entry_id": entry, "date": str(g["date"].iloc[0]),
            "amount": round(float(g.loc[g["amount"] > 0, "amount"].sum()), 2),
            "accounts": " / ".join(pd.unique(g["account"].astype(str))[:3]),
            "party": next((v for v in g["vendor"].fillna("").astype(str) if v.strip()), ""),
            "posted_by": g["posted_by"].iloc[0],
            "why": ", ".join(dict.fromkeys(RULE_LABELS.get(r, r) for r in found)) or "Selected for testing",
            "please_provide": _asks(found),
            "risk": max(t, key=lambda x: rank.get(x, 0)) if t else "",
            "owner": owner, "due": due, "status": "Requested",
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["entry_id", "date", "amount", "accounts", "party", "posted_by", "why",
                                     "please_provide", "risk", "owner", "due", "status"])
    order = out["risk"].map(rank).fillna(0)
    return out.assign(_o=order).sort_values(["_o", "amount"], ascending=False).drop(columns="_o").reset_index(drop=True)
