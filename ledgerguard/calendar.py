"""US federal holidays, with the usual Saturday/Sunday observed dates.

The list is the federal calendar only. It is the wrong calendar for a non-US
ledger. Turn it off with Config.flag_holidays when that is the case.
"""
from __future__ import annotations

import pandas as pd


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    shift = (weekday - int(first.dayofweek)) % 7
    return pd.Timestamp(year=year, month=month, day=1 + shift + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> pd.Timestamp:
    if month == 12:
        last = pd.Timestamp(year=year, month=12, day=31)
    else:
        last = pd.Timestamp(year=year, month=month + 1, day=1) - pd.Timedelta(1, unit="D")
    shift = (int(last.dayofweek) - weekday) % 7
    return last - pd.Timedelta(int(shift), unit="D")


def _observe(day: pd.Timestamp) -> pd.Timestamp:
    if day.dayofweek == 5:
        return day - pd.Timedelta(1, unit="D")
    if day.dayofweek == 6:
        return day + pd.Timedelta(1, unit="D")
    return day


def us_federal_holidays(years) -> set[pd.Timestamp]:
    found: set[pd.Timestamp] = set()
    for year in (int(y) for y in years):
        fixed = [
            pd.Timestamp(year, 1, 1),
            pd.Timestamp(year, 6, 19),
            pd.Timestamp(year, 7, 4),
            pd.Timestamp(year, 11, 11),
            pd.Timestamp(year, 12, 25),
        ]
        floating = [
            _nth_weekday(year, 1, 0, 3),
            _nth_weekday(year, 2, 0, 3),
            _last_weekday(year, 5, 0),
            _nth_weekday(year, 9, 0, 1),
            _nth_weekday(year, 10, 0, 2),
            _nth_weekday(year, 11, 3, 4),
        ]
        for day in fixed:
            found.add(_observe(day).normalize())
        for day in floating:
            found.add(day.normalize())
    return found
