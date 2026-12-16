"""Systematic monetary-unit sample.

Interval = book value / sample size. A line larger than the interval can be
selected more than once; ``selections`` records that. This is a way to draw
a sample, not a conclusion about misstatement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def monetary_unit_sample(df: pd.DataFrame, n: int, amount_col: str = "abs_amount", seed: int = 1) -> pd.DataFrame:
    if df.empty or n <= 0 or amount_col not in df.columns:
        return df.iloc[0:0].copy()
    order = [col for col in ("timestamp", "entry_id", "line_id") if col in df.columns]
    work = df.loc[df[amount_col].fillna(0) > 0].sort_values(order) if order else df.loc[df[amount_col].fillna(0) > 0]
    if work.empty:
        return work.copy()
    n = min(int(n), len(work))
    amounts = work[amount_col].to_numpy(dtype=float)
    total = float(amounts.sum())
    if total <= 0:
        return work.iloc[0:0].copy()
    interval = total / n
    start = float(np.random.default_rng(seed).uniform(0, interval))
    cumulative = np.cumsum(amounts)
    hits: dict[int, int] = {}
    point = start
    cursor = 0
    while point < total:
        while cursor < len(cumulative) and cumulative[cursor] < point:
            cursor += 1
        if cursor >= len(cumulative):
            break
        hits[cursor] = hits.get(cursor, 0) + 1
        point += interval
    if not hits:
        return work.iloc[0:0].copy()
    picked = work.iloc[list(hits)].copy()
    picked["selections"] = [hits[i] for i in hits]
    return picked.reset_index(drop=True)


# ---------------------------------------------------------------- sizing
# Poisson reliability factors for zero expected errors, and the AICPA audit
# sampling guide's expansion factors, by confidence level.
RELIABILITY = {0.80: 1.61, 0.85: 1.90, 0.90: 2.31, 0.95: 3.00, 0.99: 4.61}
EXPANSION = {0.80: 1.15, 0.85: 1.25, 0.90: 1.50, 0.95: 1.60, 0.99: 1.90}


def mus_sample_size(book_value: float, tolerable: float, expected: float = 0.0,
                    confidence: float = 0.95) -> dict:
    """n = (book value x reliability factor) / (tolerable - expected x expansion factor)."""
    rf = RELIABILITY.get(round(confidence, 2), 3.00)
    ef = EXPANSION.get(round(confidence, 2), 1.60)
    denom = tolerable - expected * ef
    if book_value <= 0 or tolerable <= 0 or denom <= 0:
        return {"n": 0, "interval": 0.0, "reliability_factor": rf, "expansion_factor": ef,
                "note": "Tolerable misstatement has to be larger than expected misstatement times the expansion factor."}
    n = int(np.ceil(book_value * rf / denom))
    return {"n": n, "interval": book_value / max(n, 1), "reliability_factor": rf, "expansion_factor": ef,
            "note": f"({book_value:,.0f} x {rf:.2f}) / ({tolerable:,.0f} - {expected:,.0f} x {ef:.2f}) = {n}"}


def random_sample(df: pd.DataFrame, n: int, seed: int = 1) -> pd.DataFrame:
    if df.empty or n <= 0:
        return df.iloc[0:0].copy()
    out = df.sample(n=min(int(n), len(df)), random_state=seed).copy()
    out["selections"] = 1
    return out.reset_index(drop=True)


def systematic_sample(df: pd.DataFrame, n: int, seed: int = 1) -> pd.DataFrame:
    """Every k-th line after a random start, in date order."""
    if df.empty or n <= 0:
        return df.iloc[0:0].copy()
    order = [c for c in ("timestamp", "entry_id", "line_id") if c in df.columns]
    work = df.sort_values(order).reset_index(drop=True)
    n = min(int(n), len(work))
    step = len(work) / n
    start = float(np.random.default_rng(seed).uniform(0, step))
    picks = sorted({int(start + i * step) for i in range(n)})
    out = work.iloc[picks].copy()
    out["selections"] = 1
    return out.reset_index(drop=True)


def high_plus_sample(scored: pd.DataFrame, n_medium: int, seed: int = 1) -> pd.DataFrame:
    """Every High line, plus a random sample of Medium lines."""
    if scored.empty:
        return scored.iloc[0:0].copy()
    high = scored.loc[scored["risk_tier"] == "High"].copy()
    high["basis"] = "100% of High"
    medium = random_sample(scored.loc[scored["risk_tier"] == "Medium"], n_medium, seed)
    medium["basis"] = "Random Medium"
    out = pd.concat([high, medium], ignore_index=True)
    out["selections"] = 1
    return out


BANDS = [0, 1_000, 5_000, 10_000, 50_000, 100_000, float("inf")]
BAND_LABELS = ["Under $1K", "$1K to $5K", "$5K to $10K", "$10K to $50K", "$50K to $100K", "$100K and over"]


def stratify(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Population summary by amount band, account, source or risk tier."""
    if df.empty:
        return pd.DataFrame(columns=["stratum", "lines", "amount", "share_of_amount"])
    work = df.copy()
    if by == "amount band":
        work["stratum"] = pd.cut(work["abs_amount"], BANDS, labels=BAND_LABELS, right=False).astype(str)
    else:
        col = {"account": "account", "source": "source", "risk tier": "risk_tier", "preparer": "posted_by"}.get(by, by)
        work["stratum"] = work[col].fillna("(blank)").astype(str) if col in work.columns else "(all)"
    out = work.groupby("stratum", observed=True).agg(lines=("line_id", "size"), amount=("abs_amount", "sum"),
                                                     largest=("abs_amount", "max")).reset_index()
    out["share_of_amount"] = out["amount"] / max(float(out["amount"].sum()), 1e-9)
    if by == "amount band":
        out["_o"] = out["stratum"].map({b: i for i, b in enumerate(BAND_LABELS)})
        return out.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    return out.sort_values("amount", ascending=False).reset_index(drop=True)


def key_items(df: pd.DataFrame, threshold: float, amount_col: str = "abs_amount") -> pd.DataFrame:
    """Lines at or over ``threshold``. These are tested in full and left out of the sampled population."""
    if not threshold or threshold <= 0:
        return df.head(0)
    return df.loc[df[amount_col] >= threshold]
