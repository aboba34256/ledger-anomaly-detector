"""Roll the line-level results up into the views a reviewer actually works from.

Everything here is a summary of ``analyze`` output. Nothing re-runs a test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIERS = ("High", "Medium", "Low")
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _tier_from_score(score: float, cfg) -> str:
    if score >= cfg.high_threshold:
        return "High"
    if score >= cfg.medium_threshold:
        return "Medium"
    return "Low"


def entry_rollup(scored: pd.DataFrame, flags: pd.DataFrame, cfg) -> pd.DataFrame:
    """One row per journal entry: the auditor selects entries, not lines.

    The entry score combines every distinct test on any of its lines with the
    same formula as a line, using each test's strongest weight once.
    """
    cols = ["entry_id", "date", "lines", "amount", "preparer", "tests", "n_tests", "score", "tier", "description"]
    if scored.empty or flags.empty:
        return pd.DataFrame(columns=cols)
    f = flags.merge(scored[["line_id", "entry_id"]], on="line_id", how="inner")
    if "weight" not in f.columns:
        from .detectors import RULE_WEIGHTS
        f["weight"] = f["rule"].map(RULE_WEIGHTS)
    best = f.groupby(["entry_id", "rule"])["weight"].max().reset_index()
    best["keep"] = 1.0 - best["weight"].astype(float)
    score = 1.0 - best.groupby("entry_id")["keep"].prod()
    from .detectors import RULE_LABELS
    tests = best.groupby("entry_id")["rule"].apply(lambda s: ", ".join(RULE_LABELS.get(r, r) for r in sorted(s)))
    n_tests = best.groupby("entry_id")["rule"].nunique()
    g = scored.groupby("entry_id")
    out = pd.DataFrame({
        "date": g["date"].first(),
        "lines": g["line_id"].nunique(),
        "amount": g["abs_amount"].max(),
        "preparer": g["posted_by"].first(),
        "description": g["description"].first(),
    })
    out["tests"] = tests.reindex(out.index)
    out["n_tests"] = n_tests.reindex(out.index).fillna(0).astype(int)
    out["score"] = score.reindex(out.index).astype(float)
    out["tier"] = [_tier_from_score(v, cfg) for v in out["score"]]
    out = out.reset_index().sort_values(["score", "amount"], ascending=False).reset_index(drop=True)
    return out[cols]


def people_table(ledger: pd.DataFrame, scored: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Each preparer: volume, how much of it was flagged, and the control breaks."""
    cols = ["preparer", "lines", "flagged", "flag_rate", "high", "avg_score", "flagged_amount",
            "self_approved", "off_hours", "top_test"]
    if ledger.empty or not ledger["posted_by"].notna().any():
        return pd.DataFrame(columns=cols)
    base = ledger.dropna(subset=["posted_by"]).groupby("posted_by").agg(lines=("line_id", "nunique"))
    if scored.empty:
        base["flagged"] = 0
        base["high"] = 0
        base["avg_score"] = 0.0
        base["flagged_amount"] = 0.0
    else:
        s = scored.dropna(subset=["posted_by"]).groupby("posted_by")
        base["flagged"] = s["line_id"].nunique().reindex(base.index).fillna(0).astype(int)
        base["high"] = s["risk_tier"].apply(lambda t: int((t == "High").sum())).reindex(base.index).fillna(0).astype(int)
        base["avg_score"] = s["risk_score"].mean().reindex(base.index).fillna(0.0)
        base["flagged_amount"] = s["abs_amount"].sum().reindex(base.index).fillna(0.0)
    base["flag_rate"] = base["flagged"] / base["lines"].clip(lower=1)
    fl = flags.merge(ledger[["line_id", "posted_by"]], on="line_id", how="inner") if len(flags) else pd.DataFrame(columns=["rule", "posted_by"])
    for rule in ("self_approved", "off_hours"):
        counts = fl.loc[fl["rule"] == rule].groupby("posted_by")["line_id"].nunique() if len(fl) else pd.Series(dtype=int)
        base[rule] = counts.reindex(base.index).fillna(0).astype(int)
    from .detectors import RULE_LABELS
    top = fl.groupby("posted_by")["rule"].agg(lambda s: RULE_LABELS.get(s.value_counts().index[0], "")) if len(fl) else pd.Series(dtype=str)
    base["top_test"] = top.reindex(base.index).fillna("")
    base = base.reset_index().rename(columns={"posted_by": "preparer"})
    return base.sort_values(["flagged_amount", "flagged"], ascending=False).reset_index(drop=True)[cols]


def vendor_table(ledger: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    cols = ["party", "lines", "total", "flagged", "flagged_amount", "high", "largest", "first_seen", "last_seen"]
    if ledger.empty or not ledger["vendor"].notna().any():
        return pd.DataFrame(columns=cols)
    led = ledger.dropna(subset=["vendor"])
    g = led.groupby("vendor")
    out = pd.DataFrame({
        "lines": g["line_id"].nunique(),
        "total": g["abs_amount"].sum() / 2,
        "largest": g["abs_amount"].max(),
        "first_seen": g["timestamp"].min().dt.date,
        "last_seen": g["timestamp"].max().dt.date,
    })
    if len(scored):
        s = scored.dropna(subset=["vendor"]).groupby("vendor")
        out["flagged"] = s["line_id"].nunique().reindex(out.index).fillna(0).astype(int)
        out["flagged_amount"] = s["abs_amount"].sum().reindex(out.index).fillna(0.0)
        out["high"] = s["risk_tier"].apply(lambda t: int((t == "High").sum())).reindex(out.index).fillna(0).astype(int)
    else:
        out["flagged"] = 0
        out["flagged_amount"] = 0.0
        out["high"] = 0
    out = out.reset_index().rename(columns={"vendor": "party"})
    return out.sort_values(["flagged_amount", "flagged"], ascending=False).reset_index(drop=True)[cols]


def weekday_hour(frame: pd.DataFrame) -> pd.DataFrame:
    """Counts by day of week and hour, for a heatmap. Date-only rows sit at hour 0."""
    if frame.empty:
        return pd.DataFrame(columns=["day", "hour", "lines"])
    ts = pd.to_datetime(frame["timestamp"])
    work = pd.DataFrame({"day": ts.dt.dayofweek.map(dict(enumerate(DAYS))), "hour": ts.dt.hour})
    grid = pd.MultiIndex.from_product([DAYS, range(24)], names=["day", "hour"])
    counts = work.groupby(["day", "hour"]).size().reindex(grid, fill_value=0)
    return counts.rename("lines").reset_index()


def monthly(ledger: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """Lines and flagged amount per month, with the flagged share."""
    if ledger.empty:
        return pd.DataFrame(columns=["month", "lines", "flagged", "flagged_amount", "share"])
    month = pd.to_datetime(ledger["timestamp"]).dt.to_period("M").astype(str)
    total = ledger.groupby(month)["line_id"].nunique().rename("lines")
    if len(scored):
        smonth = pd.to_datetime(scored["timestamp"]).dt.to_period("M").astype(str)
        flagged = scored.groupby(smonth)["line_id"].nunique().rename("flagged")
        amount = scored.groupby(smonth)["abs_amount"].sum().rename("flagged_amount")
    else:
        flagged = pd.Series(dtype=int, name="flagged")
        amount = pd.Series(dtype=float, name="flagged_amount")
    out = pd.concat([total, flagged, amount], axis=1).fillna(0)
    out["flagged"] = out["flagged"].astype(int)
    out["share"] = out["flagged"] / out["lines"].clip(lower=1)
    out.index.name = "month"
    return out.reset_index()


def account_month(scored: pd.DataFrame, top: int = 12) -> pd.DataFrame:
    if scored.empty:
        return pd.DataFrame(columns=["account", "month", "amount", "lines"])
    work = scored.dropna(subset=["account"]).copy()
    work["month"] = pd.to_datetime(work["timestamp"]).dt.to_period("M").astype(str)
    keep = work.groupby("account")["abs_amount"].sum().nlargest(top).index
    work = work.loc[work["account"].isin(keep)]
    return (work.groupby(["account", "month"])
            .agg(amount=("abs_amount", "sum"), lines=("line_id", "nunique")).reset_index())


def review_progress(scored: pd.DataFrame) -> dict:
    if scored.empty or "status" not in scored.columns:
        return {"total": 0, "done": 0, "share": 1.0, "by_status": {}}
    by = scored["status"].value_counts().to_dict()
    done = int(len(scored) - by.get("open", 0))
    return {"total": int(len(scored)), "done": done, "share": done / max(len(scored), 1), "by_status": by}


def key_findings(ledger: pd.DataFrame, flags: pd.DataFrame, scored: pd.DataFrame,
                 entries: pd.DataFrame, people: pd.DataFrame, limit: int = 5) -> list[str]:
    """Short, factual sentences about what stands out. Every one is a count from the file."""
    out: list[str] = []
    if scored.empty:
        return ["Nothing was flagged at these settings. Loosen a threshold or try another file."]
    from .detectors import RULE_LABELS
    high = entries.loc[entries["tier"] == "High"] if len(entries) else entries
    if len(high):
        top = high.iloc[0]
        out.append(
            f"{len(high)} journal entr{'y' if len(high) == 1 else 'ies'} reached High. The top one, "
            f"{top['entry_id']}, trips {top['n_tests']} test{'s' if top['n_tests'] != 1 else ''}: {top['tests']}."
        )
    multi = entries.loc[entries["n_tests"] >= 2] if len(entries) else entries
    if len(multi):
        out.append(f"{len(multi)} entries trip two or more different tests. Those are the best place to start.")
    breaks = flags.loc[flags["rule"].isin(["self_approved", "missing_approval", "out_of_balance"])]
    if len(breaks):
        n_entries = scored.loc[scored["line_id"].isin(set(breaks["line_id"])), "entry_id"].nunique()
        out.append(f"{n_entries} entries show a control break: self-approval, a missing approval, or an entry that does not balance.")
    if len(people):
        p = people.loc[people["flagged"] > 0].sort_values("flag_rate", ascending=False)
        p = p.loc[p["lines"] >= 10]
        if len(p) and p.iloc[0]["flag_rate"] >= 0.05:
            r = p.iloc[0]
            out.append(
                f"{r['preparer']} has the highest flag rate: {int(r['flagged'])} of {int(r['lines'])} lines "
                f"({r['flag_rate']:.0%}), mostly {r['top_test'].lower() or 'mixed tests'}."
            )
    month = pd.to_datetime(scored["timestamp"]).dt.to_period("M").astype(str)
    amounts = scored.groupby(month)["abs_amount"].sum()
    if len(amounts) >= 3:
        m = amounts.idxmax()
        share = amounts.max() / max(amounts.sum(), 1)
        if share >= 0.2:
            out.append(f"{share:.0%} of the flagged dollars sit in {pd.Period(m).strftime('%B %Y')}.")
    counts = flags["rule"].value_counts()
    if len(counts):
        out.append(f"The test that fired most is {RULE_LABELS.get(counts.index[0], counts.index[0]).lower()}, on {int(counts.iloc[0])} lines.")
    return out[:limit]
