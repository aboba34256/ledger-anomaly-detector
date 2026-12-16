"""The misstatement log: what was found, how it projects, and how it compares
with materiality (the summary of uncorrected misstatements, AU-C 450 / AS 2810).

A misstatement is book value less audited value, so an overstatement is
positive. Sample results project with the monetary unit method: an item at or
over the sampling interval counts as found; a smaller item's tainting (the
misstatement as a share of its book value) is spread over the whole interval.
"""
from __future__ import annotations

import pandas as pd

KINDS = ("Factual", "Judgmental", "Projected")

# Poisson upper-limit factors for 0 to 5 overstatements (AICPA audit sampling guide).
FACTORS = {
    0.95: [3.00, 4.75, 6.30, 7.76, 9.16, 10.52],
    0.90: [2.31, 3.89, 5.33, 6.69, 8.00, 9.28],
    0.80: [1.61, 2.99, 4.28, 5.52, 6.72, 7.91],
}


def factor(confidence: float, errors: int) -> float:
    table = FACTORS.get(round(float(confidence), 2), FACTORS[0.95])
    if errors < len(table):
        return table[errors]
    step = table[-1] - table[-2]
    return table[-1] + step * (errors - len(table) + 1)


def frame(items: list[dict]) -> pd.DataFrame:
    cols = ["id", "line_id", "entry_id", "account", "book", "audited", "misstatement", "kind", "from_sample", "note",
            "by", "at"]
    out = pd.DataFrame(items or [], columns=[c for c in cols if c != "misstatement"])
    out["book"] = pd.to_numeric(out["book"], errors="coerce").fillna(0.0)
    out["audited"] = pd.to_numeric(out["audited"], errors="coerce").fillna(0.0)
    out["misstatement"] = (out["book"] - out["audited"]).round(2)
    return out[cols]


def mus_evaluation(items: pd.DataFrame, interval: float, confidence: float = 0.95) -> dict:
    """Projected misstatement and upper misstatement limit from the sample items.

    Only overstatements enter the upper limit, ranked by tainting, which is the usual way
    the evaluation is laid out.
    """
    interval = float(interval or 0)
    sample = items.loc[items["from_sample"].astype(bool)] if len(items) else items
    if not interval or sample.empty:
        return {"rows": pd.DataFrame(), "known": 0.0, "projected": 0.0, "basic_precision": factor(confidence, 0) * interval,
                "incremental": 0.0, "upper_limit": factor(confidence, 0) * interval, "interval": interval}
    rows = []
    for r in sample.itertuples():
        book, miss = float(r.book), float(r.misstatement)
        if book >= interval:
            rows.append({"line_id": r.line_id, "book": book, "misstatement": miss, "tainting": None,
                         "projected": miss, "how": "Over the interval: counted as found"})
        elif book:
            taint = miss / book
            rows.append({"line_id": r.line_id, "book": book, "misstatement": miss, "tainting": round(taint, 4),
                         "projected": round(taint * interval, 2), "how": "Tainting times the interval"})
    table = pd.DataFrame(rows)
    known = float(table.loc[table["tainting"].isna(), "projected"].sum()) if len(table) else 0.0
    small = table.loc[table["tainting"].notna() & (table["projected"] > 0)].sort_values("tainting", ascending=False)
    basic = factor(confidence, 0) * interval
    incremental = 0.0
    for i, r in enumerate(small.itertuples(), start=1):
        step = factor(confidence, i) - factor(confidence, i - 1)
        incremental += float(r.projected) * step
    projected = float(table["projected"].sum()) if len(table) else 0.0
    # The upper limit adds basic precision, the ranked projections with their factor increments,
    # and the items over the interval at face value.
    upper = basic + incremental + max(known, 0.0)
    return {"rows": table, "known": known, "projected": projected, "basic_precision": basic,
            "incremental": incremental, "upper_limit": upper, "interval": interval}


def summary(items: pd.DataFrame, overall: float, performance: float, trivial: float,
            projected_from_sample: float = 0.0) -> dict:
    """Totals by kind against the three materiality numbers, and what that means."""
    above = items.loc[items["misstatement"].abs() > trivial] if len(items) else items
    by_kind = {k: float(above.loc[above["kind"] == k, "misstatement"].sum()) if len(above) else 0.0 for k in KINDS}
    sample_known = float(above.loc[above["from_sample"].astype(bool), "misstatement"].sum()) if len(above) else 0.0
    # Replace the sample's found items with their projection so they are not counted twice.
    extra = max(projected_from_sample - sample_known, 0.0)
    total = sum(by_kind.values()) + extra
    below = int((items["misstatement"].abs() <= trivial).sum()) if len(items) else 0
    if overall and abs(total) >= overall:
        verdict = "At or over overall materiality. The financial statements are materially misstated unless corrected."
        tone = "high"
    elif performance and abs(total) >= performance:
        verdict = ("Over performance materiality. Not material on its own, but too close for comfort. "
                   "Ask for corrections or do more work.")
        tone = "medium"
    elif total:
        verdict = "Below performance materiality. Ask management to correct them anyway and note what they decide."
        tone = "low"
    else:
        verdict = "Nothing above the clearly trivial threshold has been logged."
        tone = "low"
    return {"by_kind": by_kind, "projection_added": extra, "total": total, "below_trivial": below,
            "share_of_overall": (total / overall) if overall else 0.0, "verdict": verdict, "tone": tone}
