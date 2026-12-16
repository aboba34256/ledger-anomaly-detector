"""Fuzzy matching for vendors, invoice numbers and amounts.

Uses rapidfuzz when it is installed and falls back to the standard library, so
the app runs either way. Scores are on a 0-100 scale in both cases.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

try:  # pragma: no cover - exercised when the package is present
    from rapidfuzz import fuzz as _rf_fuzz
except Exception:  # noqa: BLE001
    _rf_fuzz = None

_SUFFIXES = {
    "inc", "incorporated", "llc", "l", "lc", "ltd", "limited", "co", "corp", "corporation",
    "company", "the", "plc", "lp", "llp", "pc", "pllc", "gmbh", "sa", "usa", "us",
}


def norm_vendor(name) -> str:
    """'GRAINGER, Inc.' and 'Grainger' both become 'grainger'."""
    if not isinstance(name, str):
        return ""
    words = re.sub(r"[^a-z0-9 ]+", " ", name.lower().replace("&", " and ")).split()
    kept = [w for w in words if w not in _SUFFIXES]
    return " ".join(kept or words)


def norm_invoice(ref) -> str:
    """'INV-000123', 'inv 123' and '123' all become '123'."""
    if not isinstance(ref, str) or not ref.strip():
        return ""
    s = re.sub(r"[^A-Z0-9]", "", ref.upper())
    s = re.sub(r"^(INVOICE|INV|BILL|DOC|REF|NO|NUM|PO|CM)+", "", s)
    s = s.lstrip("0")
    return s or "0"


def similarity(a: str, b: str) -> float:
    """Token-set similarity, 0 to 100. Word order and extra words matter less."""
    if not a or not b:
        return 0.0
    if _rf_fuzz is not None:
        return float(_rf_fuzz.token_set_ratio(a, b))
    ta, tb = set(a.split()), set(b.split())
    inter = " ".join(sorted(ta & tb))
    rest_a = " ".join(sorted(ta - tb))
    rest_b = " ".join(sorted(tb - ta))
    joined_a = f"{inter} {rest_a}".strip()
    joined_b = f"{inter} {rest_b}".strip()
    pairs = [(inter, joined_a), (inter, joined_b), (joined_a, joined_b)]
    best = 0.0
    for x, y in pairs:
        if x and y:
            best = max(best, SequenceMatcher(None, x, y).ratio() * 100)
    return best


def vendor_clusters(names, threshold: float = 90.0, max_names: int = 2_000) -> dict:
    """Map each raw vendor name to a canonical key, joining names that match fuzzily."""
    raw = [n for n in pd.unique(pd.Series(list(names)).dropna()) if isinstance(n, str)]
    norm = {n: norm_vendor(n) for n in raw}
    keys = sorted(set(norm.values()) - {""})
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    if len(keys) <= max_names:
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                # Cheap guard: names that share no word cannot reach 90.
                if not set(a.split()) & set(b.split()) and abs(len(a) - len(b)) > 3:
                    continue
                if similarity(a, b) >= threshold:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    return {n: (find(norm[n]) if norm[n] else "") for n in raw}


def similar_vendor_pairs(names, threshold: float = 90.0) -> pd.DataFrame:
    """Distinct vendor names that look like the same supplier entered twice."""
    raw = [n for n in pd.unique(pd.Series(list(names)).dropna()) if isinstance(n, str)]
    rows = []
    norm = {n: norm_vendor(n) for n in raw}
    for i, a in enumerate(raw):
        for b in raw[i + 1:]:
            if a == b:
                continue
            score = 100.0 if norm[a] == norm[b] else similarity(norm[a], norm[b])
            if score >= threshold:
                rows.append({"vendor_a": a, "vendor_b": b, "similarity": round(score, 1)})
    return pd.DataFrame(rows, columns=["vendor_a", "vendor_b", "similarity"])


def invoices_alike(a: str, b: str) -> bool:
    """Same invoice keyed twice: 4558 and 4558A, 4558 and 4558-2. Not 4558 and 4559,
    which is the next invoice in an ordinary sequence."""
    if not a or not b:
        return False
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    return long_.startswith(short) and len(long_) - len(short) <= 2 and len(short) >= 3


def is_transposition(a: float, b: float) -> bool:
    """True when two amounts differ by swapping two adjacent digits (1,234 vs 1,243)."""
    sa = f"{abs(a):.2f}".replace(".", "")
    sb = f"{abs(b):.2f}".replace(".", "")
    if len(sa) != len(sb) or sa == sb:
        return False
    diff = [i for i in range(len(sa)) if sa[i] != sb[i]]
    return len(diff) == 2 and diff[1] == diff[0] + 1 and sa[diff[0]] == sb[diff[1]] and sa[diff[1]] == sb[diff[0]]


def _could_be_swap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cheap test for is_transposition on cents. Swapping two adjacent digits
    keeps the digit count and moves the amount by 9 x d x 10^p, d from 1 to 9."""
    diff = np.abs(a - b)
    q, r = np.divmod(diff, 9)
    ok = (r == 0) & (q > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.floor(np.log10(np.where(ok, q, 1))).astype(np.int64)
        same_len = np.floor(np.log10(np.maximum(a, 1))) == np.floor(np.log10(np.maximum(b, 1)))
    scale = np.power(10, np.clip(p, 0, 18)).astype(np.int64)
    return ok & same_len & (q % scale == 0)


def duplicate_pairs(df: pd.DataFrame, window_days: int = 14, tolerance: float = 0.015,
                    min_amount: float = 500.0, vendor_threshold: float = 90.0) -> pd.DataFrame:
    """Pairs of lines that look like the same bill entered twice.

    kind is one of:
      exact      same party, same amount, same invoice number (after cleaning)
      amount     same party, same amount, no invoice number to compare
      payment    same party, same amount, different invoice number
      near       same party, amount within ``tolerance``
      transposed same party, two adjacent digits swapped
      invoice    same party and invoice number, different amount
    """
    cols = ["line_a", "line_b", "entry_a", "entry_b", "party", "date_a", "date_b",
            "amount_a", "amount_b", "ref_a", "ref_b", "days_apart", "kind"]
    need = {"vendor", "abs_amount", "timestamp", "entry_id", "line_id", "amount"}
    if df.empty or not need <= set(df.columns) or not df["vendor"].notna().any():
        return pd.DataFrame(columns=cols)
    d = df.loc[df["vendor"].notna() & (df["abs_amount"] >= min_amount),
               ["line_id", "entry_id", "timestamp", "vendor", "amount", "abs_amount", "reference"]].copy()
    if d.empty:
        return pd.DataFrame(columns=cols)
    clusters = vendor_clusters(d["vendor"], vendor_threshold)
    d["vkey"] = d["vendor"].map(clusters)
    d["inv"] = d["reference"].map(norm_invoice)
    d["sign"] = np.sign(d["amount"].to_numpy(dtype=float))
    # One line per entry and party: both sides of a balanced entry name the same party.
    d = d.sort_values(["abs_amount"], ascending=False).drop_duplicates(["entry_id", "vkey", "sign"])
    d = d.sort_values(["vkey", "timestamp", "line_id"])
    if "account" in df.columns:
        d["acct"] = df.loc[d.index, "account"].fillna("").astype(str)
    else:
        d["acct"] = ""
    d["_pos"] = np.arange(len(d))
    every = d.to_dict("records")   # once, not once per party
    rows = []
    window = pd.Timedelta(int(window_days), unit="D")
    for _key, g in d.groupby("vkey", sort=False):
        if len(g) < 2:
            continue
        ts = g["timestamp"].to_numpy()
        amt = g["abs_amount"].to_numpy(dtype=float)
        sign = g["sign"].to_numpy()
        inv = g["inv"].to_numpy()
        acct = g["acct"].to_numpy()
        entry = g["entry_id"].to_numpy()
        pos = g["_pos"].to_numpy()
        # How far apart this party's bills usually are. A payroll run that moves
        # 1% a week is not a near-duplicate of last week's run.
        steps = np.abs(np.diff(np.log(np.clip(amt, 1e-6, None))))
        spread = float(np.median(steps)) if len(steps) else 0.0
        # Every pair inside the window, built at once, then cut down with cheap
        # array tests to the few that could be a duplicate. _pair_kind has the
        # final say, so the result is the same as checking every pair one by one.
        cents = np.round(amt * 100).astype(np.int64)
        first = np.searchsorted(ts, ts - window, side="left")
        counts = np.arange(len(g)) - first
        counts = np.clip(counts, 0, None)
        total = int(counts.sum())
        J = np.repeat(np.arange(len(g)), counts)
        offsets = np.repeat(np.cumsum(counts) - counts, counts)
        I = np.repeat(first, counts) + (np.arange(total) - offsets)
        keep = (entry[I] != entry[J]) & (sign[I] == sign[J])
        same_amount = cents[I] == cents[J]
        same_inv = (inv[I] == inv[J]) & (inv[I] != "")
        same_acct = acct[I] == acct[J]
        rel = np.abs(amt[I] - amt[J]) / np.maximum(np.maximum(amt[I], amt[J]), 1e-9)
        days_all = (ts[J] - ts[I]) / np.timedelta64(1, "D")
        swap = _could_be_swap(cents[I], cents[J]) & (days_all <= 7)
        maybe = keep & (same_amount | same_inv | (same_acct & ((rel <= tolerance) | swap)))
        for i, j, days in zip(I[maybe], J[maybe], days_all[maybe]):
            kind = _pair_kind(amt[i], amt[j], inv[i], inv[j], tolerance, spread, acct[i] == acct[j], days)
            if kind:
                rows.append(_pair_row(every[pos[i]], every[pos[j]], kind))
        # Same invoice number further apart than the window.
        has_inv = g.loc[(g["inv"] != "") & g["inv"].duplicated(keep=False)]
        for _inv, same in has_inv.groupby("inv"):
            if len(same) < 2:
                continue
            same_recs = [every[k] for k in same["_pos"]]
            for i in range(1, len(same_recs)):
                a, b = same_recs[i - 1], same_recs[i]
                if a["entry_id"] == b["entry_id"] or b["timestamp"] - a["timestamp"] <= window:
                    continue
                if a["sign"] != b["sign"]:
                    continue
                kind = "exact" if round(a["abs_amount"], 2) == round(b["abs_amount"], 2) else "invoice"
                rows.append(_pair_row(a, b, kind))
    out = pd.DataFrame(rows, columns=cols)
    return out.drop_duplicates(["line_a", "line_b"]).reset_index(drop=True)


def _pair_kind(a: float, b: float, inv_a: str, inv_b: str, tolerance: float,
               spread: float = 1.0, same_account: bool = True, days_apart: float = 0.0) -> str:
    same_amount = round(a, 2) == round(b, 2)
    both_inv = bool(inv_a) and bool(inv_b)
    same_inv = both_inv and inv_a == inv_b
    if same_amount and same_inv:
        return "exact"
    if same_amount and both_inv:
        return "payment"
    if same_amount:
        return "amount"
    if same_inv:
        return "invoice"
    if not same_account:
        return ""
    if is_transposition(a, b):
        return "transposed" if days_apart <= 7 else ""
    rel = abs(a - b) / max(a, b)
    if rel > tolerance:
        return ""
    if both_inv:
        # A re-keyed bill usually carries a near-identical invoice number too.
        return "near" if invoices_alike(inv_a, inv_b) else ""
    # No invoice numbers: only when this party's bills normally move a lot more.
    return "near" if spread > 0 and rel <= 0.1 * spread else ""


def _pair_row(a: dict, b: dict, kind: str) -> dict:
    return {
        "line_a": a["line_id"], "line_b": b["line_id"], "entry_a": a["entry_id"], "entry_b": b["entry_id"],
        "party": a["vendor"] if a["vendor"] == b["vendor"] else f"{a['vendor']} / {b['vendor']}",
        "date_a": a["timestamp"], "date_b": b["timestamp"],
        "amount_a": round(float(a["abs_amount"]), 2), "amount_b": round(float(b["abs_amount"]), 2),
        "ref_a": a.get("reference"), "ref_b": b.get("reference"),
        "days_apart": round((b["timestamp"] - a["timestamp"]).total_seconds() / 86_400, 1),
        "kind": kind,
    }


KIND_LABELS = {
    "exact": "Same amount and invoice",
    "amount": "Same amount",
    "payment": "Same amount, different invoice",
    "near": "Amount within tolerance",
    "transposed": "Transposed digits",
    "invoice": "Same invoice, different amount",
}
