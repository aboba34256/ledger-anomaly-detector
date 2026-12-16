"""The days around the close: cut-off, entries that lifted profit at the last
minute, and recurring entries that skipped a month or came twice.
"""
from __future__ import annotations

import pandas as pd

from .accounts import PROFIT_AND_LOSS, kinds
from .detectors import is_manual


def cutoff_window(ledger: pd.DataFrame, period_end, days: int = 5) -> pd.DataFrame:
    """Lines dated in the last ``days`` of the period, or posted after it closed, or dated after it."""
    end = pd.Timestamp(period_end).normalize() + pd.Timedelta(1, unit="D")
    eff = ledger["timestamp"]
    post = ledger["post_timestamp"].fillna(eff)
    last_days = (eff >= end - pd.Timedelta(int(days), unit="D")) & (eff < end)
    late_post = (eff < end) & (post >= end)
    after = eff >= end
    out = ledger.loc[last_days | late_post | after].copy()
    out["why"] = "Dated in the last days"
    out.loc[late_post.loc[out.index], "why"] = "Posted after the close"
    out.loc[after.loc[out.index], "why"] = "Dated after period end"
    out["kind"] = kinds(out)
    out["days_to_end"] = ((end - out["timestamp"]).dt.total_seconds() / 86_400).round(1)
    return out.sort_values("timestamp", ascending=False)


def profit_boosts(ledger: pd.DataFrame, scored: pd.DataFrame, period_end, days: int = 10,
                  manual_only: bool = True) -> pd.DataFrame:
    """Entries near year end that raised profit by moving money between the balance sheet and the P&L.

    Profit effect is the credit to revenue and expense accounts less the debits. A positive
    number made the year look better. Pure P&L reclasses are left out because they don't
    change profit.
    """
    end = pd.Timestamp(period_end).normalize() + pd.Timedelta(1, unit="D")
    near = ledger.loc[(ledger["timestamp"] >= end - pd.Timedelta(int(days), unit="D")) & (ledger["timestamp"] < end + pd.Timedelta(31, unit="D"))]
    ids = near["entry_id"].unique()
    lines = ledger.loc[ledger["entry_id"].isin(ids)].assign(kind=lambda d: kinds(d))
    lines["pl"] = lines["kind"].isin(PROFIT_AND_LOSS)
    lines["manual"] = is_manual(lines["source"]) if "source" in lines else False
    tiers = scored.set_index("line_id")["risk_tier"] if len(scored) else pd.Series(dtype=object)
    lines["tier"] = lines["line_id"].map(tiers)
    rank = {"High": 3, "Medium": 2, "Low": 1}

    def per_entry(g: pd.DataFrame) -> pd.Series:
        effect = -float(g.loc[g["pl"], "amount"].sum())
        top = g.loc[g["tier"].notna(), "tier"]
        return pd.Series({
            "date": str(g["date"].iloc[0]), "effect": round(effect, 2), "has_balance_sheet": bool((~g["pl"]).any()),
            "manual": bool(g["manual"].any()), "posted_by": g["posted_by"].iloc[0],
            "accounts": " / ".join(pd.unique(g["account"].astype(str))[:4]),
            "description": g["description"].iloc[0],
            "tier": max(top, key=lambda t: rank.get(t, 0)) if len(top) else "",
        })

    if lines.empty:
        return pd.DataFrame(columns=["entry_id", "date", "effect", "has_balance_sheet", "manual", "posted_by",
                                     "accounts", "description", "tier"])
    out = lines.groupby("entry_id").apply(per_entry, include_groups=False).reset_index()
    out = out.loc[(out["effect"] > 0) & out["has_balance_sheet"]]
    if manual_only:
        out = out.loc[out["manual"]]
    return out.sort_values("effect", ascending=False).reset_index(drop=True)


def recurring_check(ledger: pd.DataFrame, period_start, period_end, min_months: int = 6,
                    jump: float = 0.5) -> pd.DataFrame:
    """Account and party pairs posted most months: the months they missed, came twice, or jumped.

    Rent, insurance, leases and service contracts usually post once a month for about the
    same amount. A missing month can mean an unrecorded liability; a double month a
    duplicate; a jump a changed contract or a misposting.
    """
    start = pd.Timestamp(period_start).to_period("M")
    end = pd.Timestamp(period_end).to_period("M")
    months = pd.period_range(start, end, freq="M")
    frame = ledger.loc[ledger["amount"] > 0].assign(month=ledger["timestamp"].dt.to_period("M"))
    frame = frame.loc[frame["month"].between(start, end)]
    frame = frame.assign(party=frame["vendor"].fillna("").astype(str))
    rows = []
    for (account, party), g in frame.groupby(["account", "party"]):
        per_month = g.groupby("month").agg(n=("line_id", "size"), amount=("amount", "sum"))
        if len(per_month) < min_months or len(per_month) > len(months):
            continue
        typical_n = per_month["n"].median()
        if typical_n > 1.5:  # posts many times a month: not a recurring charge
            continue
        typical = float(per_month["amount"].median())
        spread = float((per_month["amount"] - typical).abs().median())
        if typical <= 0 or spread > typical * 0.15:
            continue
        for m in months:
            label = str(m)
            if m not in per_month.index:
                rows.append({"account": account, "party": party, "month": label, "what": "Missing month",
                             "amount": 0.0, "usual": round(typical, 2)})
                continue
            n, amt = int(per_month.loc[m, "n"]), float(per_month.loc[m, "amount"])
            if n >= 2:
                rows.append({"account": account, "party": party, "month": label, "what": f"Posted {n} times",
                             "amount": round(amt, 2), "usual": round(typical, 2)})
            elif abs(amt - typical) > typical * jump:
                rows.append({"account": account, "party": party, "month": label,
                             "what": "Higher than usual" if amt > typical else "Lower than usual",
                             "amount": round(amt, 2), "usual": round(typical, 2)})
    cols = ["account", "party", "month", "what", "amount", "usual"]
    return pd.DataFrame(rows, columns=cols)


def recurring_series(ledger: pd.DataFrame, min_months: int = 6) -> pd.DataFrame:
    """The account and party pairs treated as recurring, with how many months they appear."""
    frame = ledger.loc[ledger["amount"] > 0].assign(month=ledger["timestamp"].dt.to_period("M"),
                                                   party=ledger["vendor"].fillna("").astype(str))
    g = frame.groupby(["account", "party"]).agg(months=("month", "nunique"), lines=("line_id", "size"),
                                                usual=("amount", "median"))
    g = g.loc[(g["months"] >= min_months) & (g["lines"] <= g["months"] * 1.5)]
    return g.reset_index().sort_values("usual", ascending=False)
