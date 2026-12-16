"""Append-only audit trail and engagement store, in SQLite.

The trail table refuses UPDATE and DELETE through triggers, so a mark, a
note, a tickmark or a sign-off can be added but never rewritten. Each change
is a new row with who, when, what and the value before and after.

On Streamlit Community Cloud the database lives in the app's temporary disk
and is lost when the app restarts. Download the engagement file to keep it.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS trail (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    engagement TEXT NOT NULL,
    user TEXT NOT NULL,
    role TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    before TEXT,
    after TEXT
);
CREATE TRIGGER IF NOT EXISTS trail_no_update BEFORE UPDATE ON trail
BEGIN SELECT RAISE(ABORT, 'The audit trail is append-only.'); END;
CREATE TRIGGER IF NOT EXISTS trail_no_delete BEFORE DELETE ON trail
BEGIN SELECT RAISE(ABORT, 'The audit trail is append-only.'); END;
CREATE TABLE IF NOT EXISTS engagements (
    name TEXT PRIMARY KEY,
    saved_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class AuditTrail:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def log(self, engagement: str, user: str, role: str, action: str, target: str,
            before=None, after=None) -> None:
        def text(v):
            if v is None:
                return None
            return v if isinstance(v, str) else json.dumps(v, default=str, sort_keys=True)

        self.conn.execute(
            "INSERT INTO trail (at, engagement, user, role, action, target, before, after) VALUES (?,?,?,?,?,?,?,?)",
            (now(), engagement, user or "(unnamed)", role, action, target, text(before), text(after)),
        )
        self.conn.commit()

    def frame(self, engagement: str | None = None) -> pd.DataFrame:
        query = "SELECT id, at, engagement, user, role, action, target, before, after FROM trail"
        params: tuple = ()
        if engagement:
            query += " WHERE engagement = ?"
            params = (engagement,)
        return pd.read_sql_query(query + " ORDER BY id", self.conn, params=params)

    def save_engagement(self, name: str, payload: dict) -> None:
        self.conn.execute("INSERT OR REPLACE INTO engagements (name, saved_at, payload) VALUES (?,?,?)",
                          (name, now(), json.dumps(payload, default=str)))
        self.conn.commit()

    def load_engagement(self, name: str) -> dict | None:
        row = self.conn.execute("SELECT payload FROM engagements WHERE name = ?", (name,)).fetchone()
        return json.loads(row[0]) if row else None

    def engagements(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT name FROM engagements ORDER BY saved_at DESC")]


def record_review_changes(trail: AuditTrail, engagement: str, user: str, role: str,
                          before: dict, after: dict) -> int:
    """Log one row per line whose status, tickmark, reviewer or note changed."""
    count = 0
    for line_id, new in after.items():
        old = before.get(line_id) or {}
        changed = {k: v for k, v in new.items() if (old.get(k) or "") != (v or "")}
        if not changed:
            continue
        trail.log(engagement, user, role, "review", line_id,
                  {k: old.get(k, "") for k in changed}, changed)
        count += 1
    return count
