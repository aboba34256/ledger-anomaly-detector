"""Digit tests used in journal-entry work.

Benford's Law for the first digit and the first two digits, plus the last
(ones) digit of the dollar amount. Pass/fail for a population uses Nigrini's
mean absolute deviation, not chi-square. Chi-square rejects almost any large
real ledger. The z-score is only there to point at which digit is off.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Nigrini (2012), first-digit MAD bands.
_FIRST_BANDS = ((0.006, "Close conformity"), (0.012, "Acceptable conformity"),
                (0.015, "Marginal conformity"))
# First-two-digit MAD bands from the same source.
_F2_BANDS = ((0.0012, "Close conformity"), (0.0018, "Acceptable conformity"),
             (0.0022, "Marginal conformity"))

EXPECTED_FIRST = np.log10(1 + 1 / np.arange(1, 10))
EXPECTED_FIRST_TWO = np.log10(1 + 1 / np.arange(10, 100))


def _band(mad: float, bands) -> str:
    for limit, label in bands:
        if mad < limit:
            return label
    return "Nonconformity"


def _positive(amounts) -> np.ndarray:
    a = np.abs(np.asarray(amounts, dtype=float))
    return a[np.isfinite(a) & (a > 0)]


def leading_digit(amounts: pd.Series) -> pd.Series:
    """First significant digit, aligned to ``amounts``. NaN when undefined."""
    a = pd.to_numeric(amounts, errors="coerce").abs()
    out = pd.Series(np.nan, index=amounts.index, dtype=float)
    ok = a > 0
    if ok.any():
        exp = np.floor(np.log10(a[ok].to_numpy()))
        out.loc[ok] = np.floor(a[ok].to_numpy() / np.power(10.0, exp))
    return out


def first_two_digit(amounts: pd.Series) -> pd.Series:
    a = pd.to_numeric(amounts, errors="coerce").abs()
    out = pd.Series(np.nan, index=amounts.index, dtype=float)
    ok = a > 0
    if ok.any():
        exp = np.floor(np.log10(a[ok].to_numpy()))
        sig = a[ok].to_numpy() / np.power(10.0, exp)
        out.loc[ok] = np.floor(sig * 10)
    return out


def ones_digit(amounts: pd.Series) -> pd.Series:
    """Ones digit of the dollar, so 1,840.20 and 1,840.00 both end in 0."""
    a = pd.to_numeric(amounts, errors="coerce").abs()
    out = pd.Series(np.nan, index=amounts.index, dtype=float)
    ok = a.notna()
    if ok.any():
        dollars = np.floor(np.round(a[ok].to_numpy(), 2)).astype(np.int64)
        out.loc[ok] = np.abs(dollars) % 10
    return out


def _counts(digits: np.ndarray, start: int, stop: int) -> np.ndarray:
    return np.array([(digits == d).sum() for d in range(start, stop)], dtype=float)


def _z_scores(counts: np.ndarray, expected: np.ndarray) -> np.ndarray:
    n = counts.sum()
    if n <= 0:
        return np.zeros_like(expected)
    p = counts / n
    se = np.sqrt(expected * (1 - expected) / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (p - expected) / se
    return np.nan_to_num(z, nan=0.0)


def _table(digits: np.ndarray, start: int, stop: int, expected: np.ndarray) -> tuple[pd.DataFrame, dict]:
    counts = _counts(digits, start, stop)
    n = int(counts.sum())
    observed = counts / n if n else np.zeros_like(expected)
    mad = float(np.abs(observed - expected).mean()) if n else 0.0
    chi2 = float((((counts - n * expected) ** 2) / (n * expected)).sum()) if n else 0.0
    table = pd.DataFrame({
        "digit": list(range(start, stop)),
        "expected": expected,
        "observed": observed,
        "count": counts.astype(int),
        "z": _z_scores(counts, expected),
    })
    return table, {"n": n, "mad": mad, "chi2": chi2}


def benford_table(amounts, cfg=None):
    """First-digit table. ``fails`` follows the MAD band, not chi-square."""
    del cfg  # kept so older callers can pass a Config
    digits = leading_digit(pd.Series(np.asarray(amounts, dtype=float))).dropna().to_numpy()
    table, stats = _table(digits, 1, 10, EXPECTED_FIRST)
    stats["conformity"] = _band(stats["mad"], _FIRST_BANDS) if stats["n"] else "n/a"
    stats["fails"] = bool(stats["n"] >= 20 and stats["mad"] > 0.015)
    return table, stats


def first_two_table(amounts) -> tuple[pd.DataFrame, dict]:
    digits = first_two_digit(pd.Series(np.asarray(amounts, dtype=float))).dropna().to_numpy()
    table, stats = _table(digits, 10, 100, EXPECTED_FIRST_TWO)
    stats["conformity"] = _band(stats["mad"], _F2_BANDS) if stats["n"] else "n/a"
    stats["fails"] = bool(stats["n"] >= 80 and stats["mad"] > 0.0022)
    return table, stats


def ending_digit_table(amounts) -> tuple[pd.DataFrame, dict]:
    digits = ones_digit(pd.Series(np.asarray(amounts, dtype=float))).dropna().to_numpy()
    expected = np.full(10, 0.1)
    table, stats = _table(digits, 0, 10, expected)
    # Spikes at 0 and 5 are the usual sign of estimated or rounded dollars.
    share_0 = float((digits == 0).mean()) if stats["n"] else 0.0
    share_5 = float((digits == 5).mean()) if stats["n"] else 0.0
    stats.update({"share_0": share_0, "share_5": share_5, "expected_each": 0.1})
    return table, stats


def digit_z(count: float, n: int, expected_p: float) -> float:
    if n <= 0 or not 0 < expected_p < 1:
        return 0.0
    return float((count / n - expected_p) / np.sqrt(expected_p * (1 - expected_p) / n))


# Second digit (Nigrini): the expected share of each second digit, 0 to 9.
EXPECTED_SECOND = np.array([sum(np.log10(1 + 1 / (10 * d1 + d2)) for d1 in range(1, 10)) for d2 in range(10)])
_SECOND_BANDS = ((0.008, "Close conformity"), (0.010, "Acceptable conformity"),
                 (0.012, "Marginal conformity"))


def second_digit(amounts: pd.Series) -> pd.Series:
    two = first_two_digit(amounts)
    return two % 10


def second_digit_table(amounts) -> tuple[pd.DataFrame, dict]:
    a = pd.Series(np.asarray(amounts, dtype=float))
    a = a.loc[a.abs() >= 10]
    digits = second_digit(a).dropna().to_numpy()
    table, stats = _table(digits, 0, 10, EXPECTED_SECOND)
    stats["conformity"] = _band(stats["mad"], _SECOND_BANDS) if stats["n"] else "n/a"
    return table, stats


def last_two_table(amounts, min_amount: float = 10.0) -> tuple[pd.DataFrame, dict]:
    """Last two digits of the dollar amount, 00 to 99. Expected is flat at 1%.

    Spikes at 00 and 50 suggest estimates; a spike at 99 suggests amounts kept
    just under a round number.
    """
    a = np.abs(np.asarray(amounts, dtype=float))
    a = a[np.isfinite(a) & (a >= min_amount)]
    dollars = np.floor(np.round(a, 2)).astype(np.int64) % 100
    expected = np.full(100, 0.01)
    table, stats = _table(dollars, 0, 100, expected)
    for d in (0, 50, 99):
        stats[f"share_{d:02d}"] = float((dollars == d).mean()) if len(dollars) else 0.0
    spikes = table.loc[table["z"] >= 3.0, "digit"].tolist()
    stats["spikes"] = [f"{int(d):02d}" for d in spikes]
    return table, stats
