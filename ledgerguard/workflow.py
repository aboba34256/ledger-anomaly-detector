"""Review status, tickmarks and notes for flagged lines.

Marks live in the session and, through ``trail.py``, in an append-only log.
Download the engagement file if the marks need to outlive the browser tab.
"""
from __future__ import annotations

import pandas as pd

STATUSES = ("open", "reviewed", "cleared", "escalated", "expected recurring")
TICKMARKS = ("", "✓", "E", "NA", "S")
TICKMARK_LEGEND = {
    "✓": "Agreed to support without exception",
    "E": "Exception noted, see note",
    "NA": "Not applicable",
    "S": "Selected for sample",
}


def _text(value) -> str:
    if value is None or isinstance(value, float):
        return ""
    return str(value)


def attach_reviews(scored: pd.DataFrame, reviews: dict) -> pd.DataFrame:
    out = scored.copy()
    cols = ("status", "tickmark", "reviewer", "review_note")
    if out.empty:
        for col in cols:
            out[col] = pd.Series(dtype=str)
        return out
    status, tick, reviewer, note = [], [], [], []
    for line_id in out["line_id"]:
        item = reviews.get(line_id) or {}
        chosen = item.get("status") or "open"
        status.append(chosen if chosen in STATUSES else "open")
        mark = _text(item.get("tickmark"))
        tick.append(mark if mark in TICKMARKS else "")
        reviewer.append(_text(item.get("reviewer")))
        note.append(_text(item.get("note")))
    out["status"] = status
    out["tickmark"] = tick
    out["reviewer"] = reviewer
    out["review_note"] = note
    return out


def reviews_from_frame(frame: pd.DataFrame) -> dict:
    """Read status, tickmark, reviewer and note back off an edited grid."""
    found = {}
    if frame.empty or "line_id" not in frame.columns:
        return found
    for row in frame.itertuples(index=False):
        status = getattr(row, "status", "open")
        if not isinstance(status, str) or status not in STATUSES:
            status = "open"
        tick = _text(getattr(row, "tickmark", ""))
        found[str(row.line_id)] = {
            "status": status,
            "tickmark": tick if tick in TICKMARKS else "",
            "reviewer": _text(getattr(row, "reviewer", "")),
            "note": _text(getattr(row, "review_note", "")),
        }
    return found


def suppressions_from_reviews(reviews: dict, scored: pd.DataFrame, flags: pd.DataFrame) -> tuple:
    """Lines marked 'expected recurring' become (rule, account, vendor, line) suppressions."""
    marked = [k for k, v in reviews.items() if (v or {}).get("status") == "expected recurring"]
    if not marked or scored.empty:
        return tuple()
    info = scored.set_index("line_id")
    out = []
    for line in marked:
        if line not in info.index:
            continue
        row = info.loc[line]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        for rule in flags.loc[flags["line_id"] == line, "rule"].unique():
            out.append((rule, str(row.get("account") or ""), str(row.get("vendor") or ""), line))
    return tuple(out)


def time_to_close(reviews_log: pd.DataFrame) -> pd.DataFrame:
    """Hours from the first mark to the close, per line, from the audit trail."""
    if reviews_log is None or reviews_log.empty:
        return pd.DataFrame(columns=["target", "opened", "closed", "hours"])
    r = reviews_log.loc[reviews_log["action"] == "review"].copy()
    r["at"] = pd.to_datetime(r["at"].str.replace(" UTC", "", regex=False))
    closed = r.loc[r["after"].fillna("").str.contains('"status": "(?:cleared|reviewed)"', regex=True)]
    first = r.groupby("target")["at"].min()
    last = closed.groupby("target")["at"].max()
    out = pd.DataFrame({"opened": first, "closed": last}).dropna()
    out["hours"] = (out["closed"] - out["opened"]).dt.total_seconds() / 3600
    return out.reset_index(names="target")
