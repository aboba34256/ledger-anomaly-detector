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
