"""Review status for flagged lines.

Status lives with the session, not in a database. Download the flagged file
if the marks need to outlive the browser tab.
"""
from __future__ import annotations

import pandas as pd

STATUSES = ("open", "reviewed", "cleared", "escalated")


def attach_reviews(scored: pd.DataFrame, reviews: dict) -> pd.DataFrame:
    out = scored.copy()
    if out.empty:
        out["status"] = pd.Series(dtype=str)
        out["reviewer"] = pd.Series(dtype=str)
        out["review_note"] = pd.Series(dtype=str)
        return out
    status, reviewer, note = [], [], []
    for line_id in out["line_id"]:
        item = reviews.get(line_id) or {}
        chosen = item.get("status") or "open"
        status.append(chosen if chosen in STATUSES else "open")
        reviewer.append("" if item.get("reviewer") is None else str(item.get("reviewer") or ""))
        note.append("" if item.get("note") is None else str(item.get("note") or ""))
    out["status"] = status
    out["reviewer"] = reviewer
    out["review_note"] = note
    return out


def reviews_from_frame(frame: pd.DataFrame) -> dict:
    """Read status, reviewer, and note back off an edited grid."""
    found = {}
    if frame.empty or "line_id" not in frame.columns:
        return found
    for row in frame.itertuples(index=False):
        status = getattr(row, "status", "open")
        if status not in STATUSES or (isinstance(status, float)):
            status = "open"
        reviewer = getattr(row, "reviewer", "")
        note = getattr(row, "review_note", "")
        if reviewer is None or (isinstance(reviewer, float)):
            reviewer = ""
        if note is None or (isinstance(note, float)):
            note = ""
        found[str(row.line_id)] = {"status": status, "reviewer": str(reviewer), "note": str(note)}
    return found
