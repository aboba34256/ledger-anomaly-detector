"""Tests added in version 3: fuzzy duplicates, vendor and people patterns,
approval timing, sensitive manual entries and description quality.

Each function takes the normalised ledger and a Config and returns flag rows,
the same contract as ``detectors.py``.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from .config import Config
from .detectors import (_GENERIC_DESC, DEFAULT_KEYWORDS, _empty, _flags, _notes, is_manual)
from .matching import KIND_LABELS, duplicate_pairs, norm_vendor

_SENSITIVE = re.compile(r"revenue|sales|suspense|intercompany|inter-company|reserve|allowance|clearing")
_NOT_SENSITIVE = re.compile(r"cost of|expense|tax payable")


def detect_near_duplicates(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """Same party, amount a hair apart or with two digits swapped."""
    del notes
    pairs = duplicate_pairs(df, cfg.near_dup_window_days, cfg.near_dup_tolerance,
                            cfg.near_dup_min_amount, cfg.vendor_match_score)
    # Exact repeats under one vendor name belong to the duplicate test. A repeat
    # under a variant name ("Grainger" and "GRAINGER INC") is caught here.
    variant = pairs["party"].astype(str).str.contains(" / ", regex=False)
    pairs = pairs.loc[pairs["kind"].isin(["near", "transposed", "invoice"]) | variant]
    if pairs.empty:
        return _empty("near_duplicate")
    ids, details = [], []
    for row in pairs.itertuples():
        what = KIND_LABELS[row.kind].lower()
        text = (f"{what.capitalize()}: ${row.amount_a:,.2f} on {row.entry_a} and ${row.amount_b:,.2f} on "
                f"{row.entry_b}, {row.days_apart:.0f} day(s) apart, {row.party}.")
        # The later line is the suspect one; the first is what it copies.
        ids.append(row.line_b)
        details.append(text)
    return _flags(ids, "near_duplicate", details)


def detect_new_vendor_large(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """A party never seen before whose first bill is large."""
    del notes
    d = df.loc[df["vendor"].notna(), ["line_id", "entry_id", "timestamp", "vendor", "abs_amount"]]
    if d.empty:
        return _empty("new_vendor_large")
    d = d.assign(vkey=d["vendor"].map(norm_vendor))
    start = df["timestamp"].min() + pd.Timedelta(int(cfg.new_vendor_grace_days), unit="D")
    first = d.sort_values(["timestamp", "entry_id"]).groupby("vkey")["entry_id"].first()
    first_at = d.groupby("vkey")["timestamp"].min()
    ids, details = [], []
    for key, entry in first.items():
        if first_at[key] < start:
            continue
        lines = d.loc[(d["vkey"] == key) & (d["entry_id"] == entry)]
        if lines["abs_amount"].max() < cfg.new_vendor_min:
            continue
        for row in lines.itertuples():
            ids.append(row.line_id)
            details.append(f"First appearance of {row.vendor}, on {row.timestamp:%d %b %Y}, "
                           f"with a ${row.abs_amount:,.0f} line.")
    return _flags(ids, "new_vendor_large", details)


def detect_first_weekend(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """Someone who has only ever posted on weekdays posts on a weekend."""
    del notes
    if not df["posted_by"].notna().any():
        return _empty("first_weekend")
    d = df.loc[df["posted_by"].notna(), ["line_id", "entry_id", "timestamp", "posted_by"]]
    ids, details = [], []
    for user, g in d.sort_values("timestamp").groupby("posted_by"):
        weekend = g["timestamp"].dt.dayofweek >= 5
        if not weekend.any():
            continue
        first_pos = int(np.argmax(weekend.to_numpy()))
        before = first_pos
        if before < cfg.first_weekend_history:
            continue
        entry = g["entry_id"].iloc[first_pos]
        when = g["timestamp"].iloc[first_pos]
        for line in g.loc[g["entry_id"] == entry, "line_id"]:
            ids.append(line)
            details.append(f"{user} posted {before:,} lines, all on weekdays, before this {when:%A %d %b %Y} entry.")
    return _flags(ids, "first_weekend", details)


def detect_manual_sensitive(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """Manual journals to revenue, suspense, intercompany or reserves."""
    del notes
    if not df["source"].notna().any():
        return _empty("manual_sensitive")
    label = (df["account"].fillna("") + " " + df["account_name"].fillna("")).str.lower()
    sensitive = label.str.contains(_SENSITIVE) & ~label.str.contains(_NOT_SENSITIVE)
    hit = df.loc[sensitive & is_manual(df["source"]) & (df["abs_amount"] >= cfg.sensitive_min)]
    details = [f"Manual ({src}) entry of ${amt:,.0f} to {acct}."
               for src, amt, acct in zip(hit["source"], hit["abs_amount"], hit["account"].fillna(""))]
    return _flags(hit["line_id"], "manual_sensitive", details)


def detect_terse_description(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """A large manual entry explained in a word or two."""
    del notes
    if not df["source"].notna().any():
        return _empty("terse_description")
    text = df["description"].fillna("").astype(str).str.strip()
    words = text.str.split().str.len().fillna(0)
    generic = text.str.lower().isin(_GENERIC_DESC)
    hit = df.loc[is_manual(df["source"]) & (df["abs_amount"] >= cfg.approval_limit)
                 & ~generic & (words <= cfg.terse_max_words)]
    details = [f'A ${amt:,.0f} manual entry described only as "{desc}".'
               for amt, desc in zip(hit["abs_amount"], text.loc[hit.index])]
    return _flags(hit["line_id"], "terse_description", details)


def detect_keyword_typos(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """'plugg' or 'suspence': a rare word one letter away from a red-flag word."""
    del notes
    words = [w.strip().lower() for w in (cfg.keyword_list or DEFAULT_KEYWORDS)]
    single = sorted({w for w in words if " " not in w and "-" not in w and len(w) >= 4})
    if not single:
        return _empty("keyword")
    text = df["description"].fillna("").astype(str).str.lower()
    tokens = text.str.findall(r"[a-z]{3,}")
    counts = pd.Series([t for row in tokens for t in row]).value_counts()
    rare = {t for t, c in counts.items() if c <= 3 and t not in single}
    close: dict[str, str] = {}
    for token in rare:
        for word in single:
            if token[0] != word[0] or abs(len(token) - len(word)) > 1:
                continue
            if SequenceMatcher(None, token, word).ratio() >= 0.85:
                close[token] = word
                break
    if not close:
        return _empty("keyword")
    ids, details = [], []
    for idx, row_tokens in tokens.items():
        found = next((t for t in row_tokens if t in close), None)
        if found:
            ids.append(df.at[idx, "line_id"])
            details.append(f'Description has "{found}", which reads like "{close[found]}".')
    return _flags(ids, "keyword", details)


def detect_unauthorized(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    allowed = {u.strip().lower() for u in cfg.authorized_preparers if str(u).strip()}
    if not allowed:
        return _empty("unauthorized_preparer")
    user = df["posted_by"].fillna("").astype(str).str.strip()
    hit = df.loc[user.ne("") & ~user.str.lower().isin(allowed)]
    if len(hit):
        notes.append(f"{hit['posted_by'].nunique()} preparer(s) are not on the authorized list.")
    details = [f"{u} is not on the authorized preparer list." for u in hit["posted_by"]]
    return _flags(hit["line_id"], "unauthorized_preparer", details)


def detect_approval_timing(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """Approvals dated after posting, and approvers clearing a pile at once."""
    notes = _notes(notes)
    if "approval_timestamp" not in df.columns or not df["approval_timestamp"].notna().any():
        return pd.concat([_empty("late_approval"), _empty("bulk_approval")], ignore_index=True)
    frames = []
    posted = df["post_timestamp"].fillna(df["timestamp"])
    lag = (df["approval_timestamp"] - posted).dt.total_seconds() / 86_400
    late = df.loc[lag > cfg.late_approval_days]
    frames.append(_flags(late["line_id"], "late_approval",
                         [f"Approved {lag.loc[i]:.0f} day(s) after it was posted." for i in late.index]))

    entries = (df.loc[df["approval_timestamp"].notna() & df["approved_by"].notna()]
               .groupby("entry_id").agg(approver=("approved_by", "first"), at=("approval_timestamp", "first"))
               .reset_index().sort_values(["approver", "at"]))
    window = pd.Timedelta(int(cfg.bulk_approval_minutes), unit="min")
    bulk_entries: dict[str, str] = {}
    for approver, g in entries.groupby("approver"):
        times = g["at"].to_numpy()
        ids = g["entry_id"].to_numpy()
        start = 0
        for end in range(len(g)):
            while times[end] - times[start] > window:
                start += 1
            if end - start + 1 >= cfg.bulk_approval_n:
                for k in range(start, end + 1):
                    bulk_entries[ids[k]] = (f"{approver} approved {end - start + 1} entries within "
                                            f"{cfg.bulk_approval_minutes} minutes.")
    bulk = df.loc[df["entry_id"].isin(bulk_entries)]
    frames.append(_flags(bulk["line_id"], "bulk_approval", [bulk_entries[e] for e in bulk["entry_id"]]))
    if len(bulk):
        notes.append(f"{bulk['entry_id'].nunique()} entries were approved in bulk runs.")
    return pd.concat(frames, ignore_index=True)


EXTRA_DETECTORS = [
    detect_near_duplicates, detect_new_vendor_large, detect_first_weekend, detect_manual_sensitive,
    detect_terse_description, detect_keyword_typos, detect_unauthorized, detect_approval_timing,
]
