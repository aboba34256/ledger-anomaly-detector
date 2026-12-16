"""Substantive analytics (AS 2305 / AU-C 520), revenue fraud-risk checks,
segregation of duties, and a comparison with the prior period."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .detectors import RULE_LABELS, is_manual

_REV = r"revenue|sales"
_NOT_REV = r"cost of|expense|return|discount|tax"


def _label(df: pd.DataFrame) -> pd.Series:
    name = df["account_name"] if "account_name" in df.columns else pd.Series("", index=df.index)
    return (df["account"].fillna("") + " " + name.fillna("")).str.lower()


def is_revenue(df: pd.DataFrame) -> pd.Series:
    lab = _label(df)
    return lab.str.contains(_REV) & ~lab.str.contains(_NOT_REV)


def account_trend(ledger: pd.DataFrame, prior: pd.DataFrame | None = None, threshold: float = 0.0,
                  pct_threshold: float = 0.20) -> pd.DataFrame:
    """Monthly activity by account, with an expectation and the variance from it.

    The expectation is the same month last year when a prior-period ledger is
    supplied, otherwise the average of the three months before. A variance is
    flagged when it is over ``threshold`` dollars and over ``pct_threshold``.
    """
    d = ledger.assign(month=ledger["timestamp"].dt.to_period("M").astype(str))
    pivot = d.pivot_table(index="account", columns="month", values="amount", aggfunc="sum", fill_value=0.0)
    rows = []
    prior_pivot = None
    if prior is not None and len(prior):
        p = prior.assign(m=prior["timestamp"].dt.month)
        prior_pivot = p.pivot_table(index="account", columns="m", values="amount", aggfunc="sum", fill_value=0.0)
    months = list(pivot.columns)
    for acct, series in pivot.iterrows():
        for i, month in enumerate(months):
            actual = float(series[month])
            if prior_pivot is not None:
                m = int(month[-2:])
                expected = float(prior_pivot.loc[acct, m]) if acct in prior_pivot.index and m in prior_pivot.columns else np.nan
                basis = "same month last year"
            else:
                if i < 3:
                    continue
                expected = float(series[months[i - 3:i]].mean())
                basis = "average of the prior three months"
            if np.isnan(expected):
                continue
            var = actual - expected
            pct = var / abs(expected) if abs(expected) > 1e-9 else np.nan
            flagged = abs(var) > threshold and (np.isnan(pct) or abs(pct) > pct_threshold)
            rows.append({"account": acct, "month": month, "actual": actual, "expected": expected,
                         "variance": var, "variance_pct": pct, "basis": basis, "investigate": bool(flagged)})
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["account", "month", "actual", "expected", "variance", "variance_pct",
                                     "basis", "investigate"])
    return out


def ratios(ledger: pd.DataFrame, tb: pd.DataFrame | None = None) -> pd.DataFrame:
    """Gross margin and days sales outstanding by month, where the accounts can be found by name."""
    lab = _label(ledger)
    d = ledger.assign(month=ledger["timestamp"].dt.to_period("M"))
    rev = d.loc[is_revenue(ledger)].groupby("month")["amount"].sum() * -1
    cogs = d.loc[lab.str.contains("cost of goods|cost of sales|cost of revenue")].groupby("month")["amount"].sum()
    ar_mask = lab.str.contains("receivable") & ~lab.str.contains("allowance")
    ar_act = d.loc[ar_mask].groupby("month")["amount"].sum()
    opening_ar = 0.0
    if tb is not None and len(tb):
        tb_lab = (tb["account"].astype(str) + " " + tb["account_name"].astype(str)).str.lower()
        opening_ar = float(tb.loc[tb_lab.str.contains("receivable") & ~tb_lab.str.contains("allowance"), "opening"].sum())
    months = sorted(set(rev.index) | set(cogs.index) | set(ar_act.index))
    rows = []
    ar = opening_ar
    for m in months:
        r = float(rev.get(m, 0.0))
        c = float(cogs.get(m, 0.0))
        ar += float(ar_act.get(m, 0.0))
        rows.append({
            "month": str(m), "revenue": r, "cost_of_sales": c,
            "gross_margin": (r - c) / r if r else np.nan,
            "ar_balance": ar if ar_mask.any() else np.nan,
            "dso": (ar / r * m.days_in_month) if r and ar_mask.any() else np.nan,
        })
    return pd.DataFrame(rows)


def revenue_checks(ledger: pd.DataFrame, flags: pd.DataFrame, cfg) -> pd.DataFrame:
    """The revenue fraud-risk checks, each with a count and what it looked at."""
    rev = is_revenue(ledger)
    manual = is_manual(ledger["source"]) if ledger["source"].notna().any() else pd.Series(False, index=ledger.index)
    rows = []
    r = ledger.loc[rev]
    rows.append({"check": "Manual entries to revenue", "count": int((rev & manual).sum()),
                 "amount": float(ledger.loc[rev & manual, "abs_amount"].sum()),
                 "looked_at": "Revenue lines whose source is a manual journal."})
    # Revenue credited with an unusual other side.
    entries = ledger.loc[rev, "entry_id"].unique()
    other = ledger.loc[ledger["entry_id"].isin(entries) & ~rev]
    odd = other.loc[_label(other).str.contains("suspense|intercompany|clearing|accrued|equity|retained")]
    rows.append({"check": "Revenue booked against suspense, intercompany or accruals", "count": int(odd["entry_id"].nunique()),
                 "amount": float(odd["abs_amount"].sum()),
                 "looked_at": "The other side of each revenue entry, where it is not receivables or cash."})
    if len(r):
        q_end = r["timestamp"].dt.is_quarter_end | (r["timestamp"].dt.days_in_month - r["timestamp"].dt.day < 5) & r["timestamp"].dt.month.isin([3, 6, 9, 12])
        share = float(r.loc[q_end, "abs_amount"].sum() / max(r["abs_amount"].sum(), 1e-9))
        rows.append({"check": "Revenue in the last five days of a quarter", "count": int(q_end.sum()),
                     "amount": float(r.loc[q_end, "abs_amount"].sum()),
                     "looked_at": f"{share:.1%} of revenue dollars, against about {4 * 5 / 365:.1%} of the calendar."})
        round_rev = r.loc[(np.round(r["abs_amount"] * 100).astype(np.int64) % 100_000 == 0) & (r["abs_amount"] >= 1_000)]
        rows.append({"check": "Round-dollar revenue", "count": len(round_rev), "amount": float(round_rev["abs_amount"].sum()),
                     "looked_at": "Revenue lines that are an exact multiple of $1,000."})
    cut = flags.loc[flags["rule"] == "cutoff"] if len(flags) else flags
    rows.append({"check": "Period-end revenue reversed or credited next month", "count": int(len(cut)),
                 "amount": float(ledger.loc[ledger["line_id"].isin(cut.get("line_id", [])), "abs_amount"].sum()),
                 "looked_at": "Revenue in the last days of a month taken back early in the next."})
    return pd.DataFrame(rows)


# AS 2401.61 characteristics of fraudulent entries, and the tests that look for each.
AS2401_CHECKLIST = [
    ("Entries to unrelated, unusual or seldom-used accounts",
     ["rare_account", "unusual_pairing", "new_for_user", "manual_sensitive"]),
    ("Entries made by individuals who typically do not make journal entries",
     ["unusual_user", "unauthorized_preparer", "first_weekend"]),
    ("Entries recorded at the end of the period or as post-closing entries with little or no explanation",
     ["period_end", "backdated", "cutoff", "reversal", "blank_description", "terse_description"]),
    ("Entries made before or during the preparation of the financial statements without account numbers",
     ["blank_description", "out_of_balance"]),
    ("Entries that contain round numbers or consistent ending numbers",
     ["round_number", "ending_digit", "benford_vendor"]),
    ("Entries that bypass or override approval controls",
     ["self_approved", "missing_approval", "threshold", "split", "late_approval", "bulk_approval"]),
    ("Duplicate, near-duplicate or unsupported payments",
     ["duplicate", "near_duplicate", "new_vendor_large", "dormant_party", "rsf"]),
]


def as2401_checklist(flags: pd.DataFrame) -> pd.DataFrame:
    fired = flags.groupby("rule")["line_id"].nunique().to_dict() if len(flags) else {}
    rows = []
    for factor, rules in AS2401_CHECKLIST:
        hits = {r: fired.get(r, 0) for r in rules}
        rows.append({"characteristic": factor,
                     "tests": ", ".join(RULE_LABELS.get(r, r) for r in rules),
                     "lines_flagged": int(sum(hits.values())),
                     "tests_that_fired": sum(1 for v in hits.values() if v)})
    return pd.DataFrame(rows)


def sod_matrix(ledger: pd.DataFrame) -> pd.DataFrame:
    """Entries by preparer (rows) and approver (columns). The diagonal is self-approval."""
    if not ledger["posted_by"].notna().any():
        return pd.DataFrame()
    e = ledger.groupby("entry_id").agg(preparer=("posted_by", "first"), approver=("approved_by", "first"))
    e["approver"] = e["approver"].fillna("(none)")
    return pd.crosstab(e["preparer"], e["approver"])


def manual_share(ledger: pd.DataFrame) -> pd.DataFrame:
    """Share of each preparer's lines that are manual journals, by month."""
    if not ledger["source"].notna().any() or not ledger["posted_by"].notna().any():
        return pd.DataFrame()
    d = ledger.assign(month=ledger["timestamp"].dt.to_period("M").astype(str), manual=is_manual(ledger["source"]))
    return d.pivot_table(index="posted_by", columns="month", values="manual", aggfunc="mean").fillna(0.0)


def compare_periods(cur_ledger, cur_scored, cur_flags, prior_ledger, prior_scored, prior_flags) -> dict:
    """Flag rates, preparers and new patterns against the prior period."""
    def rate(scored, ledger):
        return len(scored) / max(len(ledger), 1)

    tests = pd.DataFrame({
        "current": cur_flags.groupby("rule")["line_id"].nunique() / max(len(cur_ledger), 1) if len(cur_flags) else pd.Series(dtype=float),
        "prior": prior_flags.groupby("rule")["line_id"].nunique() / max(len(prior_ledger), 1) if len(prior_flags) else pd.Series(dtype=float),
    }).fillna(0.0)
    tests["change"] = tests["current"] - tests["prior"]
    tests.insert(0, "test", tests.index.map(lambda r: RULE_LABELS.get(r, r)))
    tests = tests.sort_values("change", ascending=False).reset_index(drop=True)

    def per_user(ledger, scored):
        lines = ledger.groupby("posted_by").size()
        flagged = scored.groupby("posted_by").size() if len(scored) else pd.Series(dtype=float)
        return (flagged / lines).fillna(0.0), lines

    cur_rate, cur_lines = per_user(cur_ledger, cur_scored)
    pri_rate, pri_lines = per_user(prior_ledger, prior_scored)
    people = pd.DataFrame({"lines_now": cur_lines, "lines_prior": pri_lines, "flag_rate_now": cur_rate,
                           "flag_rate_prior": pri_rate}).fillna(0).reset_index(names="preparer")
    people["change"] = people["flag_rate_now"] - people["flag_rate_prior"]
    new = {
        "preparers": sorted(set(cur_ledger["posted_by"].dropna()) - set(prior_ledger["posted_by"].dropna())),
        "accounts": sorted(set(cur_ledger["account"].dropna()) - set(prior_ledger["account"].dropna())),
        "vendors": sorted(set(cur_ledger["vendor"].dropna()) - set(prior_ledger["vendor"].dropna())),
    }
    return {
        "flag_rate": (rate(cur_scored, cur_ledger), rate(prior_scored, prior_ledger)),
        "high": (int((cur_scored["risk_tier"] == "High").sum()) if len(cur_scored) else 0,
                 int((prior_scored["risk_tier"] == "High").sum()) if len(prior_scored) else 0),
        "flagged_amount": (float(cur_scored["abs_amount"].sum()) if len(cur_scored) else 0.0,
                           float(prior_scored["abs_amount"].sum()) if len(prior_scored) else 0.0),
        "lines": (len(cur_ledger), len(prior_ledger)),
        "entries": (cur_ledger["entry_id"].nunique(), prior_ledger["entry_id"].nunique()),
        "tests": tests, "people": people.sort_values("change", ascending=False), "new": new,
    }


def _gaps(nums, label):
    rows = []
    nums = sorted(set(int(x) for x in nums))
    for a, b in zip(nums[:-1], nums[1:]):
        if b - a > 1:
            rows.append({"source": label, "after": a, "before": b, "missing": b - a - 1})
    return rows


def numbering_gaps(ledger: pd.DataFrame) -> pd.DataFrame:
    """Missing entry numbers. Each source journal gets its own sequence, unless
    the sources share one numbering (then the shared sequence is checked)."""
    num = pd.to_numeric(ledger["entry_id"].astype(str).str.extract(r"(\d+)\D*$")[0], errors="coerce")
    d = ledger.assign(n=num, src=ledger["source"].fillna("(none)")).dropna(subset=["n"])
    shared = _gaps(d["n"], "(one sequence for all sources)")
    per = [row for src, group in d.groupby("src") for row in _gaps(group["n"], src)]
    missing_shared = sum(r["missing"] for r in shared)
    missing_per = sum(r["missing"] for r in per)
    rows = shared if d["src"].nunique() > 1 and missing_shared < 0.2 * max(missing_per, 1) else per
    out = pd.DataFrame(rows, columns=["source", "after", "before", "missing"])
    return out.sort_values("missing", ascending=False).reset_index(drop=True)
