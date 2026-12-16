"""Journal-entry tests.

Each test returns one row per hit: line_id, rule, detail. ``detail`` is the
sentence that shows up in the workpaper. A test that cannot run on this file
appends a short note and returns no rows, rather than guessing.

The score is applied later. Weights are the inputs to that formula, not
probabilities.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .calendar import us_federal_holidays
from .config import Config
from .matching import norm_invoice
from .digits import EXPECTED_FIRST, benford_table, digit_z, leading_digit, ones_digit

RULE_LABELS = {
    "duplicate": "Duplicate amount",
    "round_number": "Round amount",
    "off_hours": "Off-hours posting",
    "threshold": "Just under approval limit",
    "split": "Possible split",
    "outlier": "Unusual amount for account",
    "self_approved": "Preparer approved own entry",
    "missing_approval": "Missing approval",
    "benford_vendor": "Vendor digit pattern",
    "period_end": "Period-end manual entry",
    "keyword": "Description keyword",
    "reversal": "Reversal",
    "out_of_balance": "Entry out of balance",
    "rare_account": "Seldom-used account",
    "unusual_user": "Unusual preparer",
    "new_for_user": "New account for this preparer",
    "unusual_pairing": "Unusual account pairing",
    "backdated": "Posted after the period",
    "manual_cash": "Manual entry to cash",
    "blank_description": "Blank description",
    "ending_digit": "Repeated ending digit",
    "rsf": "Amount far above the vendor's next invoice",
    "sequence_gap": "Gap in entry numbers",
    "isolation": "Model outlier (ensemble)",
    "cutoff": "Period-end revenue reversed next month",
    "dormant_party": "Dormant vendor or customer returns",
    "near_duplicate": "Near-duplicate or transposed amount",
    "new_vendor_large": "New party, large first bill",
    "first_weekend": "First weekend post by this preparer",
    "manual_sensitive": "Manual entry to revenue, suspense or reserves",
    "terse_description": "Large manual entry, one-word description",
    "unauthorized_preparer": "Preparer not on the authorized list",
    "late_approval": "Approved after posting",
    "bulk_approval": "Bulk approval run",
}

RULE_WEIGHTS = {
    "duplicate": 0.62,
    "out_of_balance": 0.70,
    "self_approved": 0.58,
    "missing_approval": 0.56,
    "manual_cash": 0.52,
    "outlier": 0.50,
    "rsf": 0.48,
    "split": 0.48,
    "benford_vendor": 0.45,
    "unusual_pairing": 0.44,
    "reversal": 0.42,
    "threshold": 0.40,
    "isolation": 0.30,   # capped: a model alone cannot reach Medium
    "backdated": 0.38,
    "sequence_gap": 0.36,
    "rare_account": 0.36,
    "unusual_user": 0.36,
    "new_for_user": 0.34,
    "keyword": 0.34,
    "blank_description": 0.33,
    "round_number": 0.32,
    "off_hours": 0.30,
    "period_end": 0.30,
    "ending_digit": 0.30,
    "cutoff": 0.50,
    "dormant_party": 0.34,
    "near_duplicate": 0.40,
    "new_vendor_large": 0.40,
    "first_weekend": 0.36,
    "manual_sensitive": 0.36,
    "terse_description": 0.28,
    "unauthorized_preparer": 0.55,
    "late_approval": 0.40,
    "bulk_approval": 0.34,
}

# Phrases that show up in entries someone typed to force a tie-out.
# "Adjust" and "reverse" are left out on purpose. Those words are normal.
DEFAULT_KEYWORDS = (
    "plug", "write-off", "write off", "suspense", "to balance", "per management",
    "per cfo", "as directed", "true-up", "true up", "correction", "fudge",
    "do not audit", "clear out", "clean up", "below approval", "unknown vendor",
)

_MANUAL_EXACT = {"gj", "mj", "top", "manual", "spreadsheet", "elim"}
_GENERIC_DESC = {"", ".", "-", "--", "n/a", "na", "none", "null", "tbd", "xxx", "test"}
_COLS = ["line_id", "rule", "detail"]


def _notes(notes):
    return notes if notes is not None else []


def _flags(ids, rule: str, details, weights=None) -> pd.DataFrame:
    """One row per hit. ``weights`` overrides the rule's default weight per line,
    for tests whose evidence comes in grades (an invoice-number duplicate is
    stronger than a same-amount duplicate)."""
    frame = pd.DataFrame({"line_id": list(ids), "rule": rule, "detail": list(details)}, columns=_COLS)
    if weights is not None:
        frame["weight"] = [float(w) for w in weights]
    return frame


def _empty(rule: str) -> pd.DataFrame:
    return _flags([], rule, [])


def is_manual(source: pd.Series) -> pd.Series:
    text = source.fillna("").astype(str).str.strip().str.lower()
    exact = text.isin(_MANUAL_EXACT)
    fuzzy = text.str.contains(r"manual|top[\s-]?side|spreadsheet|eliminat", regex=True)
    return exact | fuzzy


def _has_clock(ts: pd.Series) -> pd.Series:
    return (ts.dt.hour != 0) | (ts.dt.minute != 0) | (ts.dt.second != 0)


def _recurring(df: pd.DataFrame, months: int) -> pd.Series:
    """True when the same account and amount lands in several different months."""
    cents = np.round(df["abs_amount"].to_numpy(dtype=float) * 100).astype(np.int64)
    month = df["timestamp"].dt.strftime("%Y-%m")
    account = df["account"].fillna("(none)").astype(str)
    tmp = pd.DataFrame({"account": account.to_numpy(), "cents": cents, "month": month.to_numpy()})
    n_months = tmp.groupby(["account", "cents"])["month"].transform("nunique")
    return pd.Series(n_months.to_numpy() >= months, index=df.index)


# ---------------------------------------------------------------- duplicates
def detect_duplicates(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    del notes
    d = df.loc[df["abs_amount"] >= 100, ["line_id", "entry_id", "timestamp", "abs_amount", "amount",
                                      "vendor", "account", "reference", "description"]].copy()
    if d.empty:
        return _empty("duplicate")
    d["amt"] = np.round(d["abs_amount"].to_numpy(dtype=float), 2)
    # Opposite signs are reversals, handled on their own. A duplicate repeats the side.
    d["sign"] = np.sign(d["amount"].to_numpy(dtype=float))
    keys = [col for col in ("vendor", "account") if d[col].notna().any()]
    if not keys:
        keys = ["description"]
    d = d.dropna(subset=keys).sort_values(keys + ["amt", "sign", "timestamp", "line_id"])
    grouped = d.groupby(keys + ["amt", "sign"], sort=False)
    d["prev_ts"] = grouped["timestamp"].shift()
    d["prev_entry"] = grouped["entry_id"].shift()
    gap = (d["timestamp"] - d["prev_ts"]).dt.total_seconds() / 86_400
    same_entry = d["entry_id"].eq(d["prev_entry"])
    d["prev_ref"] = grouped["reference"].shift()
    window_hit = d["prev_ts"].notna() & gap.le(cfg.duplicate_window_days) & ~same_entry.fillna(False)
    hit = d.loc[window_hit].copy()
    details: dict = {}
    weights: dict = {}
    strong = RULE_WEIGHTS["duplicate"]
    for idx, row in hit.iterrows():
        ref_now = norm_invoice(row.reference) or None
        ref_then = norm_invoice(row.prev_ref) or None
        days = f"{gap.loc[idx]:.0f} day(s) earlier"
        if ref_now and ref_then and ref_now == ref_then:
            details[row.line_id] = (
                f"Same {', '.join(keys)}, amount (${row.amt:,.2f}) and invoice {row.reference} as "
                f"{row.prev_entry}, posted {days}."
            )
            weights[row.line_id] = strong
        elif ref_now and ref_then:
            # Same, same, different: the classic duplicate-payment pattern, but a
            # different invoice number is also what a genuine second order looks like.
            details[row.line_id] = (
                f"Same {', '.join(keys)} and amount (${row.amt:,.2f}) as {row.prev_entry}, posted "
                f"{days}, under a different invoice number ({row.prev_ref} then {row.reference})."
            )
            weights[row.line_id] = cfg.duplicate_weak_weight
        else:
            details[row.line_id] = (
                f"Same {', '.join(keys)} and amount (${row.amt:,.2f}) as {row.prev_entry}, "
                f"posted {days}."
            )
            weights[row.line_id] = strong

    # Same invoice number and amount, even when the dates are further apart.
    ref = d[d["reference"].notna() & d["vendor"].notna()].copy()
    ref["inv"] = ref["reference"].map(norm_invoice)
    ref = ref.loc[ref["inv"] != ""].sort_values(["vendor", "inv", "amt", "timestamp", "line_id"])
    if not ref.empty:
        grouped = ref.groupby(["vendor", "inv", "amt", "sign"], sort=False)
        ref = ref.copy()
        ref["prev_entry"] = grouped["entry_id"].shift()
        ref["prev_ts"] = grouped["timestamp"].shift()
        extra = ref["prev_ts"].notna() & ref["entry_id"].ne(ref["prev_entry"])
        for idx, row in ref.loc[extra].iterrows():
            if row.line_id not in details or weights.get(row.line_id, strong) < strong:
                details[row.line_id] = (
                    f"Invoice {row.reference} for {row.vendor} (${row.amt:,.2f}) also appears on {row.prev_entry}."
                )
                weights[row.line_id] = strong
    if not details:
        return _empty("duplicate")
    ids = list(details)
    return _flags(ids, "duplicate", [details[i] for i in ids], [weights[i] for i in ids])


# ------------------------------------------------------------------ amounts
def detect_round_numbers(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    del notes
    cents = np.round(df["abs_amount"].to_numpy(dtype=float) * 100).astype(np.int64)
    multiple = max(int(round(cfg.round_multiple * 100)), 1)
    raw = (df["abs_amount"] >= cfg.round_min) & (cents % multiple == 0)
    keep = raw & ~_recurring(df, cfg.recurring_months)
    hit = df.loc[keep]
    details = [
        f"Amount ${amt:,.0f} is a multiple of ${cfg.round_multiple:,.0f}, and it does not repeat monthly."
        for amt in hit["abs_amount"]
    ]
    return _flags(hit["line_id"], "round_number", details)


def detect_threshold(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    del notes
    lo = cfg.approval_limit * (1 - cfg.threshold_band)
    amt = df["abs_amount"]
    hit = df.loc[(amt >= lo) & (amt < cfg.approval_limit)]
    details = [
        f"${a:,.2f} is just under the ${cfg.approval_limit:,.0f} approval limit "
        f"(band starts at ${lo:,.2f})."
        for a in hit["abs_amount"]
    ]
    return _flags(hit["line_id"], "threshold", details)


def detect_splits(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """Several invoices, each under the limit, that together clear it.

    A long run of similar invoices is left alone. That looks like normal billing.
    """
    notes = _notes(notes)
    keys = [col for col in ("vendor", "account") if df[col].notna().any()]
    if not keys:
        notes.append("Split test needs a vendor or an account. Neither column had values.")
        return _empty("split")
    lo = cfg.approval_limit * cfg.split_min_fraction
    hi = cfg.approval_limit
    d = df.loc[(df["abs_amount"] >= lo) & (df["abs_amount"] < hi),
               keys + ["line_id", "entry_id", "timestamp", "abs_amount"]].dropna(subset=keys)
    if d.empty:
        return _empty("split")
    d = d.sort_values(keys + ["timestamp", "line_id"])
    window = np.timedelta64(cfg.duplicate_window_days, "D")
    found: dict[str, str] = {}
    for _, group in d.groupby(keys, sort=False):
        times = group["timestamp"].to_numpy()
        amts = group["abs_amount"].to_numpy(dtype=float)
        lids = group["line_id"].to_numpy()
        entries = group["entry_id"].to_numpy()
        left = 0
        for right in range(len(group)):
            while times[right] - times[left] > window:
                left += 1
            count = right - left + 1
            if count < 2 or count > cfg.split_max_pieces:
                continue
            if len(set(entries[left:right + 1])) < 2:
                continue
            total = float(amts[left:right + 1].sum())
            if total < cfg.approval_limit:
                continue
            who = ", ".join(str(group.iloc[right][k]) for k in keys)
            text = (
                f"{count} lines for {who} within {cfg.duplicate_window_days} days total "
                f"${total:,.0f}, and each is under the ${cfg.approval_limit:,.0f} limit."
            )
            for lid in lids[left:right + 1]:
                found.setdefault(lid, text)
    return _flags(list(found), "split", list(found.values()))


def detect_outliers(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    del notes
    d = df.loc[df["abs_amount"] > 0, ["line_id", "abs_amount", "account"]].copy()
    if d.empty:
        return _empty("outlier")
    d["grp"] = d["account"].fillna("(no account)")
    logs = np.log(d["abs_amount"].to_numpy(dtype=float))
    log_s = pd.Series(logs, index=d.index)
    med = log_s.groupby(d["grp"]).transform("median")
    mad = (log_s - med).abs().groupby(d["grp"]).transform("median") * 1.4826
    z = (log_s - med) / mad.where(mad > 0)
    size = d.groupby("grp")["line_id"].transform("size")
    keep = z.gt(cfg.outlier_z) & size.ge(cfg.outlier_min_n)
    hit = d.loc[keep.fillna(False)]
    details = []
    for idx, row in hit.iterrows():
        details.append(
            f"${row.abs_amount:,.0f} is {z.loc[idx]:.1f} median-deviations above the usual "
            f"{row.grp} amount (median ${np.exp(med.loc[idx]):,.0f})."
        )
    return _flags(hit["line_id"], "outlier", details)


def detect_rsf(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """Nigrini's relative size factor, computed once per entry so both sides of a
    journal do not become the 'largest' and the 'second largest'."""
    notes = _notes(notes)
    if not df["vendor"].notna().any():
        notes.append("No vendor or customer column. The relative-size test was skipped.")
        return _empty("rsf")
    d = df.loc[df["vendor"].notna() & (df["abs_amount"] > 0),
               ["vendor", "entry_id", "line_id", "abs_amount"]]
    per_entry = d.groupby(["vendor", "entry_id"], as_index=False)["abs_amount"].max()
    found: dict[str, str] = {}
    for vendor, group in per_entry.groupby("vendor"):
        if len(group) < cfg.rsf_min_entries:
            continue
        top = group["abs_amount"].nlargest(2)
        largest, second = float(top.iloc[0]), float(top.iloc[1])
        if second <= 0 or largest < cfg.rsf_min_amount:
            continue
        ratio = largest / second
        if ratio < cfg.rsf_ratio:
            continue
        entry = group.loc[group["abs_amount"].idxmax(), "entry_id"]
        lines = d.loc[(d["vendor"] == vendor) & (d["entry_id"] == entry), "line_id"]
        text = (
            f"Largest amount for {vendor} is ${largest:,.0f}, {ratio:.1f} times the next "
            f"entry (${second:,.0f})."
        )
        for lid in lines:
            found[lid] = text
    return _flags(list(found), "rsf", list(found.values()))


# -------------------------------------------------------------------- timing
def detect_off_hours(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    ts = df["timestamp"]
    clock = _has_clock(ts)
    if not bool(clock.any()):
        notes.append("No clock times in the file. Off-hours covers weekends and holidays only.")
    weekend = ts.dt.dayofweek >= 5
    night = clock & ((ts.dt.hour < cfg.business_start) | (ts.dt.hour >= cfg.business_end))
    holiday = pd.Series(False, index=df.index)
    holiday_days: set[pd.Timestamp] = set()
    if cfg.flag_holidays:
        years = sorted(set(int(y) for y in ts.dt.year.dropna().unique()))
        holiday_days = us_federal_holidays(years) if years else set()
        holiday = ts.dt.normalize().isin(holiday_days)
    odd = weekend | night | holiday
    routine = _routine_off_hours(df, odd, cfg)
    if bool(routine.any()):
        kinds = df.loc[routine, ["posted_by", "account"]].drop_duplicates()
        names = ", ".join(f"{r.posted_by} to {r.account}" for r in kinds.head(4).itertuples())
        notes.append(
            f"{int(routine.sum())} off-hours lines were treated as routine and not flagged: that preparer "
            f"posts that kind of entry outside hours most of the time, in {cfg.routine_off_hours_weeks} or "
            f"more different weeks ({names}). A recurring Saturday close is ordinary work."
        )
    hit = df.loc[odd & ~routine]
    details = []
    for row in hit.itertuples():
        when = row.timestamp
        why = []
        if when.dayofweek >= 5:
            why.append("a weekend")
        if when.normalize() in holiday_days:
            why.append("a US federal holiday")
        if bool(clock.loc[row.Index]) and (when.hour < cfg.business_start or when.hour >= cfg.business_end):
            why.append(f"outside {cfg.business_start:02d}:00-{cfg.business_end:02d}:00")
        stamp = when.strftime("%A %H:%M") if bool(clock.loc[row.Index]) else when.strftime("%A %d %b %Y")
        details.append(f"Posted {stamp}, which is {' and '.join(why)}.")
    return _flags(hit["line_id"], "off_hours", details)


def _routine_off_hours(df: pd.DataFrame, odd: pd.Series, cfg: Config) -> pd.Series:
    """Off-hours lines that are a habit, not an exception.

    A pattern is the same preparer, account and description stem. It is routine
    when most of that pattern's lines are posted outside hours, in several
    different weeks, under the approval limit. That is a standing close
    procedure. The same pattern that is normally posted on a weekday, with a
    few odd-hours exceptions, is not routine: the exceptions are what we want.
    """
    if cfg.routine_off_hours_weeks <= 0 or not bool(odd.any()):
        return pd.Series(False, index=df.index)
    work = df[["posted_by", "account", "description", "timestamp", "abs_amount"]].copy()
    work["stem"] = (
        work["description"].fillna("").astype(str).str.lower()
        .str.replace(r"[^a-z ]", " ", regex=True).str.split().str[:3].str.join(" ")
    )
    work["odd"] = odd.to_numpy()
    work["week"] = work["timestamp"].dt.strftime("%G-%V")
    work = work.dropna(subset=["posted_by", "account"])
    work = work.loc[work["stem"].str.len() > 0]
    if work.empty:
        return pd.Series(False, index=df.index)
    keys = ["posted_by", "account", "stem"]
    share = work.groupby(keys)["odd"].transform("mean")
    odd_weeks = work["week"].where(work["odd"]).groupby([work[k] for k in keys]).transform("nunique")
    keep = (
        work["odd"]
        & (share >= cfg.routine_off_hours_share)
        & (odd_weeks >= cfg.routine_off_hours_weeks)
        & (work["abs_amount"] < cfg.approval_limit)
    )
    out = pd.Series(False, index=df.index)
    out.loc[work.index[keep.to_numpy()]] = True
    return out


def detect_cutoff(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """Revenue booked in the last days of a month and taken back early next month.

    The cut-off test: a sale recorded just before the close and reversed just
    after it inflates the period that closed. Both lines are flagged.
    """
    notes = _notes(notes)
    name = df["account"].fillna("").astype(str).str.lower()
    revenue = name.str.contains(r"revenue|sales|income", regex=True) & ~name.str.contains(
        r"cost of|expense|tax|discount|return", regex=True)
    if not bool(revenue.any()):
        notes.append("No revenue or sales account by name. The cut-off test was skipped.")
        return _empty("cutoff")
    rev = df.loc[revenue & (df["abs_amount"] >= cfg.cutoff_min_amount),
                 ["line_id", "entry_id", "timestamp", "account", "vendor", "amount", "abs_amount"]].copy()
    if rev.empty or not ((rev["amount"] > 0).any() and (rev["amount"] < 0).any()):
        return _empty("cutoff")
    ts = rev["timestamp"]
    rev["late"] = ts.dt.day > (ts.dt.days_in_month - cfg.cutoff_days)
    rev["early"] = ts.dt.day <= cfg.cutoff_reverse_days
    rev["amt"] = np.round(rev["abs_amount"].to_numpy(dtype=float), 2)
    rev["sign"] = np.sign(rev["amount"].to_numpy(dtype=float))
    rev["party"] = rev["vendor"].fillna("(none)").astype(str)
    late = rev.loc[rev["late"]]
    early = rev.loc[rev["early"]]
    if late.empty or early.empty:
        return _empty("cutoff")
    pairs = late.merge(early, on=["account", "party", "amt"], suffixes=("", "_r"))
    next_month = (pairs["timestamp"].dt.to_period("M") + 1).astype(str)
    pairs = pairs.loc[
        pairs["sign"].eq(-pairs["sign_r"])
        & next_month.eq(pairs["timestamp_r"].dt.to_period("M").astype(str))
        & pairs["entry_id"].ne(pairs["entry_id_r"])
    ]
    ids, details = [], []
    for row in pairs.itertuples():
        text = (
            f"${row.amt:,.2f} to {row.account} on {row.timestamp:%d %b} ({row.entry_id}) is reversed by "
            f"{row.entry_id_r} on {row.timestamp_r:%d %b}, just after the month closed."
        )
        ids += [row.line_id, row.line_id_r]
        details += [text, text]
    return _flags(ids, "cutoff", details)


def detect_dormant_parties(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """A vendor or customer with a history, silent for months, back with a large amount."""
    del notes
    if not df["vendor"].notna().any():
        return _empty("dormant_party")
    per_entry = (
        df.dropna(subset=["vendor"])
        .sort_values(["vendor", "timestamp", "abs_amount"], ascending=[True, True, False])
        .drop_duplicates(["vendor", "entry_id"])
    )
    per_entry = per_entry.copy()
    grouped = per_entry.groupby("vendor", sort=False)
    per_entry["n_before"] = grouped.cumcount()
    per_entry["prev_ts"] = grouped["timestamp"].shift()
    gap = (per_entry["timestamp"] - per_entry["prev_ts"]).dt.days
    hit = per_entry.loc[
        gap.ge(cfg.dormant_days)
        & per_entry["n_before"].ge(cfg.dormant_min_history)
        & per_entry["abs_amount"].ge(cfg.dormant_min_amount)
    ]
    if hit.empty:
        return _empty("dormant_party")
    entries = dict(zip(hit["entry_id"], zip(hit["vendor"], gap.loc[hit.index], hit["abs_amount"])))
    lines = df.loc[df["entry_id"].isin(entries) & df["vendor"].isin({v for v, _, _ in entries.values()})]
    ids, details = [], []
    for row in lines.itertuples():
        vendor, days, amount = entries[row.entry_id]
        if row.vendor != vendor:
            continue
        ids.append(row.line_id)
        details.append(
            f"{vendor} had no activity for {int(days)} days, then an entry for ${amount:,.2f}."
        )
    return _flags(ids, "dormant_party", details)


def detect_period_end(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    ts = df["timestamp"]
    month_end = ts.dt.days_in_month
    at_end = ts.dt.day > (month_end - cfg.period_end_days)
    large = df["abs_amount"] >= cfg.period_end_min
    if df["source"].notna().any():
        manual = is_manual(df["source"])
        hit = df.loc[at_end & large & manual]
    else:
        notes.append(
            "No source column. Period-end flags every large entry in the last "
            f"{cfg.period_end_days} days of the month, including ordinary invoices."
        )
        hit = df.loc[at_end & large]
        manual = pd.Series(False, index=df.index)
    details, weights = [], []
    fye = int(cfg.fiscal_year_end_month)
    quarter_ends = {((fye - 1 - 3 * k) % 12) + 1 for k in range(4)}
    for row in hit.itertuples():
        kind = "Manual entry" if bool(manual.loc[row.Index]) else "Entry"
        month = row.timestamp.month
        if month == fye:
            when, weight = "fiscal year", 0.40
        elif month in quarter_ends:
            when, weight = "quarter", 0.34
        else:
            when, weight = "month", RULE_WEIGHTS["period_end"]
        details.append(
            f"{kind} dated {row.timestamp:%d %b %Y}, in the last {cfg.period_end_days} days of the {when}, "
            f"for ${row.abs_amount:,.0f}."
        )
        weights.append(weight)
    return _flags(hit["line_id"], "period_end", details, weights)


def detect_backdated(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    if df["post_timestamp"].isna().all():
        notes.append("No posting date separate from the effective date. The late-posting test was skipped.")
        return _empty("backdated")
    posted = df["post_timestamp"]
    lag = (posted.dt.normalize() - df["timestamp"].dt.normalize()).dt.days
    crossed = posted.dt.to_period("M").astype(str) != df["timestamp"].dt.to_period("M").astype(str)
    hit = df.loc[lag.ge(cfg.backdate_days) & crossed.fillna(False)]
    details = [
        f"Effective date {row.timestamp:%d %b %Y}, posted {row.post_timestamp:%d %b %Y} "
        f"({int(lag.loc[row.Index])} days later, in a later month)."
        for row in hit.itertuples()
    ]
    return _flags(hit["line_id"], "backdated", details)


# ------------------------------------------------------------------ controls
def detect_control_breaks(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    frames = []
    posted = df["posted_by"]
    approved = df["approved_by"]
    both = posted.notna() & approved.notna()
    same = both & posted.str.strip().str.casefold().eq(approved.str.strip().str.casefold())
    hit = df.loc[same]
    frames.append(_flags(
        hit["line_id"], "self_approved",
        [f"Prepared and approved by the same user ({u})." for u in hit["posted_by"]],
    ))
    if approved.notna().any():
        missing = df.loc[approved.isna() & posted.notna() & (df["abs_amount"] >= cfg.approval_limit)]
        frames.append(_flags(
            missing["line_id"], "missing_approval",
            [f"${a:,.0f} is at or above the approval limit and has no approver."
             for a in missing["abs_amount"]],
        ))
    elif posted.notna().any():
        notes.append("No approver column is populated. The missing-approval test was skipped.")
    else:
        notes.append("No preparer or approver column. Segregation tests were skipped.")
    return pd.concat(frames, ignore_index=True)


def detect_manual_cash(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    if not df["source"].notna().any():
        notes.append("No source column. The manual-cash test was skipped.")
        return _empty("manual_cash")
    number = df["account_number"].fillna("").astype(str)
    label = (df["account"].fillna("") + " " + df["account_name"].fillna("")).str.lower()
    cash = number.str.startswith(("101", "102")) | label.str.contains("cash")
    hit = df.loc[cash & is_manual(df["source"]) & (df["abs_amount"] >= cfg.round_min)]
    details = [
        f"Manual source ({src}) posted ${amt:,.0f} to {acct}."
        for src, amt, acct in zip(hit["source"], hit["abs_amount"], hit["account"].fillna("cash"))
    ]
    return _flags(hit["line_id"], "manual_cash", details)


def detect_out_of_balance(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    counts = df.groupby("entry_id")["line_id"].transform("size")
    multi = df.loc[counts >= 2]
    n_entries = int(multi["entry_id"].nunique())
    if n_entries < 10:
        notes.append("Fewer than 10 multi-line entries. The balance test was skipped.")
        return _empty("out_of_balance")
    sums = df.groupby("entry_id")["amount"].sum()
    multi_ids = set(multi["entry_id"])
    multi_sums = sums.loc[sums.index.isin(multi_ids)]
    share = float((multi_sums.abs() <= cfg.balance_tolerance).mean())
    if share < cfg.balance_min_share:
        notes.append(
            f"Balance test skipped. Only {share:.0%} of multi-line entries net to zero, "
            "so this does not look like a complete journal."
        )
        return _empty("out_of_balance")
    bad = multi_sums.index[multi_sums.abs() > cfg.balance_tolerance]
    hit = df.loc[df["entry_id"].isin(set(bad))]
    diff = multi_sums.to_dict()
    details = [
        f"Entry {eid} is out of balance by ${abs(diff[eid]):,.2f}."
        for eid in hit["entry_id"]
    ]
    return _flags(hit["line_id"], "out_of_balance", details)


def detect_sequence_gaps(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    parsed = pd.to_numeric(df["entry_id"].astype(str).str.extract(r"(\d+)$", expand=False), errors="coerce")
    if float(parsed.notna().mean()) < 0.80:
        notes.append("Entry numbers are not mostly numeric. The gap test was skipped.")
        return _empty("sequence_gap")
    per = (pd.DataFrame({"entry_id": df["entry_id"].to_numpy(), "num": parsed.to_numpy()})
           .dropna(subset=["num"])
           .groupby("entry_id", as_index=False)["num"].min()
           .sort_values("num"))
    if len(per) < 30:
        return _empty("sequence_gap")
    diff = per["num"].diff()
    gaps = per.loc[(diff > 1) & (diff <= cfg.gap_max + 1)].copy()
    gaps["prev"] = per["num"].shift().loc[gaps.index]
    gaps["missing"] = diff.loc[gaps.index] - 1
    if gaps.empty:
        return _empty("sequence_gap")
    if len(gaps) > max(15, 0.02 * len(per)):
        notes.append(
            "Gap test skipped. More than 2% of entry numbers follow a break, which usually "
            "means the export is a filtered slice rather than the full sequence."
        )
        return _empty("sequence_gap")
    info = gaps.set_index("entry_id")
    hit = df.loc[df["entry_id"].isin(set(info.index))]
    details = []
    for eid in hit["entry_id"]:
        row = info.loc[eid]
        details.append(
            f"Entry numbers jump from {int(row['prev'])} to {int(row['num'])} "
            f"({int(row['missing'])} missing)."
        )
    return _flags(hit["line_id"], "sequence_gap", details)


# --------------------------------------------------------------- who / where
def detect_rare_accounts(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    if len(df) < cfg.rare_min_rows or not df["account"].notna().any():
        return _empty("rare_account")
    accounts = df["account"].fillna("(none)")
    if accounts.nunique() > len(df) * 0.20:
        notes.append("Too many distinct accounts for the seldom-used test. It was skipped.")
        return _empty("rare_account")
    counts = accounts.map(accounts.value_counts())
    hit = df.loc[accounts.notna() & counts.le(cfg.rare_account_max) & df["abs_amount"].ge(cfg.rare_min_amount)]
    details = [
        f"Account {acct} is used {int(n)} times in this file. This line is ${amt:,.0f}."
        for acct, n, amt in zip(hit["account"], counts.loc[hit.index], hit["abs_amount"])
    ]
    return _flags(hit["line_id"], "rare_account", details)


def detect_unusual_users(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    if not df["posted_by"].notna().any():
        notes.append("No preparer column. The unusual-preparer test was skipped.")
        return _empty("unusual_user")
    if len(df) < cfg.rare_min_rows:
        return _empty("unusual_user")
    users = df["posted_by"]
    counts = users.map(users.value_counts())
    hit = df.loc[users.notna() & counts.le(cfg.rare_user_max) & df["abs_amount"].ge(cfg.rare_user_min_amount)]
    if len(hit) > 0.03 * len(df):
        notes.append(
            "Unusual-preparer test skipped. At this cutoff it would flag more than 3% of lines. "
            "Lower the user-count threshold if you still want the test."
        )
        return _empty("unusual_user")
    details = [
        f"{user} prepared {int(n)} lines in this file. This one is ${amt:,.0f}."
        for user, n, amt in zip(hit["posted_by"], counts.loc[hit.index], hit["abs_amount"])
    ]
    return _flags(hit["line_id"], "unusual_user", details)


def detect_new_for_user(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    if len(df) < cfg.rare_min_rows or not df["posted_by"].notna().any() or not df["account"].notna().any():
        return _empty("new_for_user")
    base = df.loc[df["posted_by"].notna() & df["account"].notna(),
                  ["line_id", "posted_by", "account", "abs_amount"]].copy()
    if base.empty:
        return _empty("new_for_user")
    # Counts use the whole file. The dollar cutoff only decides which lines are worth listing.
    base["user_n"] = base.groupby("posted_by")["line_id"].transform("size")
    base["acct_n"] = base.groupby("account")["line_id"].transform("size")
    base["pair_n"] = base.groupby(["posted_by", "account"])["line_id"].transform("size")
    hit = base.loc[
        base["user_n"].ge(cfg.new_user_min_posts)
        & base["acct_n"].ge(cfg.new_account_min_posts)
        & base["pair_n"].le(1)
        & base["abs_amount"].ge(cfg.rare_min_amount)
    ]
    if len(hit) > 0.02 * len(df):
        notes.append("New-account-for-user test skipped. It would have flagged more than 2% of lines.")
        return _empty("new_for_user")
    details = [
        f"{row.posted_by} has {int(row.user_n)} lines, but only {int(row.pair_n)} to {row.account}."
        for row in hit.itertuples()
    ]
    return _flags(hit["line_id"], "new_for_user", details)


def detect_unusual_pairing(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    d = df.loc[df["account"].notna() & df["entry_id"].notna(), ["entry_id", "account", "line_id"]].copy()
    if d.empty:
        return _empty("unusual_pairing")
    sizes = d.groupby("entry_id")["line_id"].transform("size")
    d = d.loc[sizes.between(2, cfg.pairing_max_lines)].copy()
    n_entries = int(d["entry_id"].nunique()) if len(d) else 0
    if n_entries < 30:
        return _empty("unusual_pairing")
    acct_entries = d.groupby("account")["entry_id"].nunique()

    pieces = []
    entry_size = d.groupby("entry_id").size()
    two_ids = entry_size.index[entry_size == 2]
    pairs = d.loc[d["entry_id"].isin(two_ids)].sort_values(["entry_id", "account"]).copy()
    if not pairs.empty:
        pairs["ord"] = pairs.groupby("entry_id").cumcount()
        wide = pairs.pivot(index="entry_id", columns="ord", values="account")
        piece = wide.reset_index().rename(columns={0: "a", 1: "b"})
        pieces.append(piece.loc[:, ["entry_id", "a", "b"]])
    wide = d.loc[~d["entry_id"].isin(two_ids)]
    rows = []
    for eid, group in wide.groupby("entry_id"):
        accounts = sorted(set(group["account"]))
        if not 2 <= len(accounts) <= 6:
            continue
        for i, left in enumerate(accounts):
            for right in accounts[i + 1:]:
                rows.append((eid, left, right))
    if rows:
        pieces.append(pd.DataFrame(rows, columns=["entry_id", "a", "b"]))
    if not pieces:
        return _empty("unusual_pairing")
    pair_df = pd.concat(pieces, ignore_index=True)
    pair_df = pair_df.loc[pair_df["a"] != pair_df["b"]]
    swap = pair_df["a"] > pair_df["b"]
    pair_df.loc[swap, ["a", "b"]] = pair_df.loc[swap, ["b", "a"]].to_numpy()
    pair_df = pair_df.drop_duplicates(["entry_id", "a", "b"])
    pair_df["n"] = pair_df.groupby(["a", "b"])["entry_id"].transform("size")
    rare = pair_df.loc[pair_df["n"].le(cfg.new_pair_max)].copy()
    rare = rare.loc[
        rare["a"].map(acct_entries).fillna(0).ge(cfg.pairing_min_account_entries)
        & rare["b"].map(acct_entries).fillna(0).ge(cfg.pairing_min_account_entries)
    ]
    bad_entries = set(rare["entry_id"])
    if len(bad_entries) > max(15, 0.01 * n_entries):
        notes.append(
            "Unusual-pairing test skipped. Too many account pairs show up only once or twice in this file."
        )
        return _empty("unusual_pairing")
    if not bad_entries:
        return _empty("unusual_pairing")
    described = {}
    for row in rare.itertuples():
        described.setdefault(row.entry_id, f"{row.a} with {row.b} ({int(row.n)} entr{'y' if row.n == 1 else 'ies'})")
    hit = df.loc[df["entry_id"].isin(bad_entries)]
    details = [
        f"Account pair is unusual here: {described.get(eid, 'rare pair')}."
        for eid in hit["entry_id"]
    ]
    return _flags(hit["line_id"], "unusual_pairing", details)


# ------------------------------------------------------------------- text / digits
def detect_keywords(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    del notes
    words = tuple(w.strip().lower() for w in (cfg.keyword_list or DEFAULT_KEYWORDS) if str(w).strip())
    if not words:
        return _empty("keyword")
    pattern = r"(?<![a-z0-9])(?:" + "|".join(re.escape(w) for w in words) + r")(?![a-z0-9])"
    text = df["description"].fillna("").astype(str)
    found = text.str.lower().str.contains(pattern, regex=True)
    hit = df.loc[found]
    details = []
    for raw in text.loc[hit.index]:
        match = re.search(pattern, raw.lower())
        shown = match.group(0) if match else "a listed phrase"
        details.append(f'Description contains "{shown}".')
    return _flags(hit["line_id"], "keyword", details)


def detect_blank_description(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    del cfg, notes
    text = df["description"].fillna("").astype(str).str.strip().str.lower()
    hit = df.loc[text.isin(_GENERIC_DESC) & df["abs_amount"].ge(250)]
    details = [f"No usable description on a ${amt:,.0f} line." for amt in hit["abs_amount"]]
    return _flags(hit["line_id"], "blank_description", details)


def detect_reversals(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    if not ((df["amount"] > 0).any() and (df["amount"] < 0).any()):
        notes.append("Amounts do not have both signs. Reversal matching was skipped.")
        return _empty("reversal")
    cols = ["line_id", "entry_id", "timestamp", "account", "vendor", "abs_amount", "amount"]
    d = df.loc[df["abs_amount"] > 0, cols].copy()
    d["amt"] = np.round(d["abs_amount"].to_numpy(dtype=float), 2)
    d["sign"] = np.sign(d["amount"].to_numpy(dtype=float))
    keys = ["account", "amt"]
    if d["vendor"].notna().any():
        keys = ["vendor", "account", "amt"]
        d = d.loc[d["vendor"].notna()]
    d = d.dropna(subset=["account"]).sort_values(keys + ["timestamp", "line_id"])
    if d.empty:
        return _empty("reversal")
    grouped = d.groupby(keys, sort=False)
    d["prev_sign"] = grouped["sign"].shift()
    d["prev_ts"] = grouped["timestamp"].shift()
    d["prev_entry"] = grouped["entry_id"].shift()
    gap = (d["timestamp"] - d["prev_ts"]).dt.total_seconds() / 86_400
    keep = (
        d["prev_ts"].notna()
        & d["sign"].eq(-d["prev_sign"])
        & gap.le(cfg.reversal_window_days)
        & gap.ge(0)
        & d["entry_id"].ne(d["prev_entry"])
    )
    hit = d.loc[keep]
    details = [
        f"Opposite-sign amount ${row.amt:,.2f} on the same account as {row.prev_entry}, "
        f"{gap.loc[idx]:.0f} day(s) earlier."
        for idx, row in hit.iterrows()
    ]
    return _flags(hit["line_id"], "reversal", details)


def detect_benford_vendors(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    if not df["vendor"].notna().any():
        notes.append("No vendor or customer column. The per-vendor Benford test was skipped.")
        return _empty("benford_vendor")
    ids, details = [], []
    skipped_narrow = False
    for vendor, group in df.dropna(subset=["vendor"]).groupby("vendor"):
        group = group.loc[group["abs_amount"] > 0]
        if len(group) < cfg.benford_min_n:
            continue
        # Benford needs the amounts to cover a wide range. Payroll, rent, and
        # other tight clusters fail it for a boring reason.
        low = float(group["abs_amount"].min())
        high = float(group["abs_amount"].max())
        if low <= 0 or high / low < 50:
            skipped_narrow = True
            continue
        table, stats = benford_table(group["abs_amount"])
        if stats["mad"] <= cfg.benford_mad or stats["n"] < cfg.benford_min_n:
            continue
        table = table.set_index("digit")
        digits = leading_digit(group["abs_amount"])
        for lid, dig in zip(group["line_id"], digits):
            if not np.isfinite(dig):
                continue
            dig = int(dig)
            excess = float(table.at[dig, "observed"] - table.at[dig, "expected"])
            z = float(table.at[dig, "z"])
            if excess >= cfg.benford_excess and z >= cfg.benford_z:
                ids.append(lid)
                details.append(
                    f"{vendor} does not follow Benford's first-digit pattern "
                    f"(MAD {stats['mad']:.3f}, n={stats['n']}). Leading digit {dig} is "
                    f"{table.at[dig, 'observed']:.0%} of their amounts against "
                    f"{EXPECTED_FIRST[dig - 1]:.0%} expected."
                )
    if skipped_narrow:
        notes.append(
            "Benford was not applied to parties whose amounts span less than 50x. "
            "Payroll, rent, and other narrow ranges usually sit in that group."
        )
    if not ids:
        return _empty("benford_vendor")
    return _flags(ids, "benford_vendor", details)


def detect_ending_digits(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    notes = _notes(notes)
    if not df["posted_by"].notna().any():
        return _empty("ending_digit")
    # One observation per entry. The two sides of a journal share an amount,
    # and a monthly rent cheque would otherwise dominate the person's digits.
    work = df.loc[df["posted_by"].notna() & ~_recurring(df, cfg.recurring_months)].copy()
    work["ones"] = ones_digit(work["abs_amount"])
    work = work.loc[work["ones"].notna()]
    per_entry = work.sort_values("abs_amount", ascending=False).drop_duplicates(["posted_by", "entry_id"])
    ids, details = [], []
    for user, group in per_entry.groupby("posted_by"):
        n = len(group)
        if n < cfg.ending_min_n:
            continue
        share = float((group["ones"] == 0).mean())
        z = digit_z(int(round(share * n)), n, 0.1)
        if z < cfg.ending_z or share < 0.25:
            continue
        hit = work.loc[
            (work["posted_by"] == user)
            & (work["ones"] == 0)
            & (work["abs_amount"] >= cfg.ending_min_amount)
            & work["entry_id"].isin(set(group["entry_id"]))
        ]
        for row in hit.itertuples():
            ids.append(row.line_id)
            details.append(
                f"{user}: {share:.0%} of {n} entries end in 0 (z={z:.1f}), "
                f"ignoring amounts that recur monthly. This line is ${row.abs_amount:,.2f}."
            )
    return _flags(ids, "ending_digit", details)


# ---------------------------------------------------------- isolation forest
def detect_isolation(df: pd.DataFrame, cfg: Config, notes=None) -> pd.DataFrame:
    """Model ensemble: isolation forest, local outlier factor and a small autoencoder.

    Each model ranks every line. The ranks are averaged, and the top slice is a
    candidate. A candidate is kept only when one named feature explains it
    (robust z of at least ``isolation_min_z``), so every hit can be read.
    The weight is capped at 0.30: a model alone never makes a line Medium.
    """
    notes = _notes(notes)
    if not cfg.isolation_enabled:
        notes.append("The model ensemble is turned off.")
        return _empty("isolation")
    if len(df) < cfg.isolation_min_n:
        notes.append(f"The model ensemble needs at least {cfg.isolation_min_n} lines. This file has {len(df)}.")
        return _empty("isolation")
    from sklearn.ensemble import IsolationForest

    matrix, names, explain_at = _isolation_matrix(df)
    std = (matrix - matrix.mean(axis=0)) / np.where(matrix.std(axis=0) > 1e-9, matrix.std(axis=0), 1.0)
    scores = {}
    forest = IsolationForest(n_estimators=80, max_samples=min(512, len(df)), random_state=0, n_jobs=1,
                             contamination="auto").fit(std)
    scores["isolation forest"] = -forest.score_samples(std)
    if cfg.ml_lof:
        from sklearn.neighbors import LocalOutlierFactor

        lof = LocalOutlierFactor(n_neighbors=min(35, len(df) - 1))
        lof.fit(std)
        scores["local outlier factor"] = -lof.negative_outlier_factor_
    recon_err = None
    if cfg.ml_autoencoder:
        recon_err = _autoencoder_error(std)
        if recon_err is not None:
            scores["autoencoder"] = recon_err.sum(axis=1)
    ranks = {k: pd.Series(v).rank(pct=True).to_numpy() for k, v in scores.items()}
    avg = np.mean(np.column_stack(list(ranks.values())), axis=1)
    cutoff = float(np.quantile(avg, cfg.isolation_percentile / 100.0))
    candidates = np.flatnonzero(avg >= cutoff)
    ids, details = [], []
    top = 1 - cfg.isolation_percentile / 100.0
    for idx in candidates:
        zs = [_robust_z(matrix[:, col], matrix[idx, col]) for col in explain_at]
        order = sorted(range(len(explain_at)), key=lambda i: abs(zs[i]), reverse=True)
        if abs(zs[order[0]]) < cfg.isolation_min_z:
            continue
        parts = []
        for pos in order[:2]:
            if abs(zs[pos]) < 1.5:
                continue
            direction = "high" if zs[pos] > 0 else "low"
            parts.append(f"{names[explain_at[pos]]} is {direction} (z={zs[pos]:.1f})")
        if not parts:
            continue
        agree = [k for k, r in ranks.items() if r[idx] >= 1 - top * 3]
        ids.append(df["line_id"].iloc[idx])
        details.append(
            f"Model ensemble, top {top:.1%} of this file ({len(agree)} of {len(ranks)} models agree). "
            + "; ".join(parts) + "."
        )
    return _flags(ids, "isolation", details)


def _autoencoder_error(std: np.ndarray):
    """Per-feature squared reconstruction error from a small bottleneck network."""
    try:
        from sklearn.neural_network import MLPRegressor
    except Exception:  # noqa: BLE001
        return None
    import warnings

    rng = np.random.default_rng(0)
    fit_rows = std if len(std) <= 8_000 else std[rng.choice(len(std), 8_000, replace=False)]
    net = MLPRegressor(hidden_layer_sizes=(8, 3, 8), activation="tanh", max_iter=120,
                       random_state=0, learning_rate_init=0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net.fit(fit_rows, fit_rows)
    return (net.predict(std) - std) ** 2


def _isolation_matrix(df: pd.DataFrame):
    amount = df["abs_amount"].clip(lower=1e-6).to_numpy(dtype=float)
    ts = df["timestamp"]
    clock = _has_clock(ts).to_numpy()
    hour = np.where(clock, ts.dt.hour.to_numpy(), 12).astype(float)
    account = df["account"].fillna("(none)").astype(str)
    user = df["posted_by"].fillna("(none)").astype(str)
    account_n = account.map(account.value_counts()).to_numpy(dtype=float)
    user_n = user.map(user.value_counts()).to_numpy(dtype=float)
    to_end = (ts.dt.days_in_month - ts.dt.day).to_numpy().astype(float)
    matrix = np.column_stack([
        np.log(amount), hour, ts.dt.day.to_numpy().astype(float),
        np.log1p(account_n), np.log1p(user_n), to_end,
    ])
    names = ["log amount", "hour", "day of month", "account frequency", "preparer frequency",
             "days to period end"]
    # A hit has to be explained by its amount or its hour. Rare accounts, rare
    # preparers and weekends have their own tests and would otherwise dominate.
    explain_at = [0, 1]
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0), names, explain_at


def _robust_z(column: np.ndarray, value: float) -> float:
    med = float(np.median(column))
    mad = float(np.median(np.abs(column - med)))
    if mad < 1e-9:
        return 0.0
    return (value - med) / (1.4826 * mad)


DETECTORS = [
    detect_duplicates, detect_round_numbers, detect_off_hours, detect_threshold,
    detect_splits, detect_outliers, detect_rsf, detect_control_breaks,
    detect_manual_cash, detect_period_end, detect_backdated, detect_out_of_balance,
    detect_sequence_gaps, detect_rare_accounts, detect_unusual_users, detect_new_for_user,
    detect_unusual_pairing, detect_keywords, detect_blank_description, detect_reversals,
    detect_benford_vendors, detect_ending_digits, detect_isolation, detect_cutoff,
    detect_dormant_parties,
]


def run_all_detectors(ledger: pd.DataFrame, cfg: Config | None = None, notes: list | None = None) -> pd.DataFrame:
    cfg = cfg or Config()
    notes = notes if notes is not None else []
    from .more_detectors import EXTRA_DETECTORS

    parts = [fn(ledger, cfg, notes) for fn in DETECTORS + EXTRA_DETECTORS]
    flags = pd.concat([p for p in parts if not p.empty] or parts[:1], ignore_index=True)
    if flags.empty:
        return flags
    if "weight" not in flags.columns:
        flags["weight"] = np.nan
    flags["weight"] = flags["weight"].fillna(flags["rule"].map(RULE_WEIGHTS)).fillna(0.25).astype(float)
    return flags.drop_duplicates(["line_id", "rule"]).reset_index(drop=True)
