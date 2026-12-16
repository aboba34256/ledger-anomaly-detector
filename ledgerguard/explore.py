"""Looking around the ledger: find anything, open an account or a party, and
summarize the file by any column, the way IDEA's Summarize does.

Nothing here scores or flags. It answers "show me" questions quickly so the
tests have context.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .accounts import kinds
from .matching import norm_vendor, similarity

TEXT_FIELDS = ("entry_id", "line_id", "account", "vendor", "description", "reference", "posted_by", "approved_by")
_AMOUNT = re.compile(r"^\s*(?P<op>[<>]=?|=)?\s*\$?\s*(?P<a>[\d,]+(?:\.\d+)?)\s*(?:(?:-|to)\s*\$?\s*(?P<b>[\d,]+(?:\.\d+)?))?\s*$")

SUMMARY_FIELDS = {
    "account": "Account", "vendor": "Vendor or customer", "posted_by": "Preparer", "approved_by": "Approver",
    "source": "Source", "month": "Month", "weekday": "Day of week", "kind": "Account type", "risk_tier": "Risk tier",
}


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def parse_amount_query(query: str):
    """'4,999' exact dollars, '>10000', '<=500', '1000-5000' or '1,000 to 5,000'. None if it isn't an amount."""
    m = _AMOUNT.match(str(query or ""))
    if not m:
        return None
    a = _num(m["a"])
    if m["b"]:
        lo, hi = sorted((a, _num(m["b"])))
        return lambda s: (s >= lo) & (s <= hi)
    op = m["op"] or ""
    if op == ">":
        return lambda s: s > a
    if op == ">=":
        return lambda s: s >= a
    if op == "<":
        return lambda s: s < a
    if op == "<=":
        return lambda s: s <= a
    if "." in m["a"]:
        return lambda s: (s - a).abs() < 0.005
    return lambda s: np.floor(s + 1e-9) == a  # "4999" finds 4,999.00 through 4,999.99


def find(ledger: pd.DataFrame, scored: pd.DataFrame, query: str, limit: int = 500) -> dict:
    """Lines that match, and the accounts, parties and entries they fall in."""
    query = str(query or "").strip()
    empty = {"lines": ledger.head(0), "accounts": pd.DataFrame(), "parties": pd.DataFrame(),
             "entries": 0, "total": 0, "amount": 0.0, "kind": "text"}
    if not query:
        return empty
    test = parse_amount_query(query)
    if test is not None:
        mask = test(ledger["abs_amount"])
        kind = "amount"
    else:
        words = [w for w in query.split() if w]
        cols = [c for c in TEXT_FIELDS if c in ledger.columns]
        hay = ledger[cols].fillna("").astype(str).agg(" ".join, axis=1)
        mask = pd.Series(True, index=ledger.index)
        for word in words:
            mask &= hay.str.contains(re.escape(word), case=False, regex=True)
        kind = "text"
    hit = ledger.loc[mask]
    tiers = scored.set_index("line_id")["risk_tier"] if len(scored) else pd.Series(dtype=object)
    lines = hit.assign(risk_tier=hit["line_id"].map(tiers).fillna("")).sort_values("abs_amount", ascending=False)
    accounts = (hit.groupby("account").agg(lines=("line_id", "size"), amount=("abs_amount", "sum"))
                .sort_values("amount", ascending=False).reset_index()) if len(hit) else pd.DataFrame()
    parties = (hit.loc[hit["vendor"].fillna("").astype(str).str.strip() != ""]
               .groupby("vendor").agg(lines=("line_id", "size"), amount=("abs_amount", "sum"))
               .sort_values("amount", ascending=False).reset_index()) if len(hit) else pd.DataFrame()
    return {"lines": lines.head(limit), "accounts": accounts, "parties": parties,
            "entries": int(hit["entry_id"].nunique()), "total": int(len(hit)),
            "amount": float(hit["abs_amount"].sum()), "kind": kind}


def _flagged_ids(scored: pd.DataFrame) -> set:
    return set(scored["line_id"]) if len(scored) else set()


def account_detail(ledger: pd.DataFrame, scored: pd.DataFrame, account: str) -> dict:
    """Every line in one account with a running balance, plus month and party totals."""
    lines = ledger.loc[ledger["account"] == account].sort_values(["date", "entry_id", "line_id"]).copy()
    flagged = _flagged_ids(scored)
    lines["running_balance"] = lines["amount"].cumsum()
    lines["flagged"] = lines["line_id"].isin(flagged)
    month = lines["timestamp"].dt.to_period("M").astype(str)
    months = (lines.assign(month=month)
              .groupby("month").agg(lines=("line_id", "size"), debits=("debit", "sum"), credits=("credit", "sum"),
                                    net=("amount", "sum"), flagged=("flagged", "sum"))
              .reset_index())
    months["closing"] = months["net"].cumsum()
    parties = (lines.loc[lines["vendor"].fillna("").astype(str).str.strip() != ""]
               .groupby("vendor").agg(lines=("line_id", "size"), amount=("abs_amount", "sum"))
               .sort_values("amount", ascending=False).reset_index())
    sources = lines.groupby(lines["source"].fillna("(blank)")).agg(lines=("line_id", "size"),
                                                                  amount=("abs_amount", "sum")).reset_index()
    kind = kinds(lines.head(1)).iloc[0] if len(lines) else "other"
    return {"lines": lines, "months": months, "parties": parties, "sources": sources, "kind": kind,
            "net": float(lines["amount"].sum()), "debits": float(lines["debit"].sum()),
            "credits": float(lines["credit"].sum()), "flagged": int(lines["flagged"].sum())}


def lookalike_names(names, name: str, threshold: float = 88.0, limit: int = 8) -> pd.DataFrame:
    """Other parties whose cleaned-up name is close to this one."""
    target = norm_vendor(name)
    rows = []
    for other in pd.unique(pd.Series(list(names)).dropna().astype(str)):
        if other == name:
            continue
        score = similarity(target, norm_vendor(other))
        if score >= threshold:
            rows.append({"name": other, "similarity": round(float(score), 1)})
    frame = pd.DataFrame(rows, columns=["name", "similarity"])
    return frame.sort_values("similarity", ascending=False).head(limit)


def party_detail(ledger: pd.DataFrame, scored: pd.DataFrame, party: str) -> dict:
    """One vendor or customer: what they were paid or billed, when, through which accounts, and lookalikes."""
    lines = ledger.loc[ledger["vendor"].astype(str) == party].sort_values("date").copy()
    lines["flagged"] = lines["line_id"].isin(_flagged_ids(scored))
    by_account = (lines.groupby("account").agg(lines=("line_id", "size"), debits=("debit", "sum"),
                                                credits=("credit", "sum"))
                  .reset_index().sort_values("lines", ascending=False))
    refs = lines["reference"].fillna("").astype(str).str.strip()
    refs = refs.loc[refs != ""]
    repeated = refs.value_counts()
    month = lines["timestamp"].dt.to_period("M").astype(str)
    months = lines.assign(month=month).groupby("month").agg(lines=("line_id", "size"),
                                                          amount=("abs_amount", "sum")).reset_index()
    names = ledger["vendor"].dropna().astype(str).unique()
    return {
        "lines": lines, "by_account": by_account, "months": months,
        "first": lines["timestamp"].min() if len(lines) else None, "last": lines["timestamp"].max() if len(lines) else None,
        "documents": int(refs.nunique()), "reused_refs": repeated.loc[repeated > 2].head(10),
        "largest": float(lines["abs_amount"].max()) if len(lines) else 0.0,
        "median": float(lines["abs_amount"].median()) if len(lines) else 0.0,
        "preparers": lines["posted_by"].fillna("").astype(str).value_counts().head(5),
        "flagged": int(lines["flagged"].sum()), "lookalikes": lookalike_names(names, party),
    }


def summarize(ledger: pd.DataFrame, scored: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Count, total, debits, credits, largest and flagged lines for each group."""
    frame = ledger.copy()
    if "month" in by:
        frame["month"] = frame["timestamp"].dt.to_period("M").astype(str)
    if "weekday" in by:
        frame["weekday"] = frame["timestamp"].dt.day_name().str[:3]
    if "kind" in by:
        frame["kind"] = kinds(frame)
    if "risk_tier" in by:
        tiers = scored.set_index("line_id")["risk_tier"] if len(scored) else pd.Series(dtype=object)
        frame["risk_tier"] = frame["line_id"].map(tiers).fillna("Not flagged")
    for col in by:
        frame[col] = frame[col].fillna("(blank)").astype(str).replace("", "(blank)")
    frame["flagged"] = frame["line_id"].isin(_flagged_ids(scored))
    out = (frame.groupby(by).agg(lines=("line_id", "size"), entries=("entry_id", "nunique"),
                                 debits=("debit", "sum"), credits=("credit", "sum"), net=("amount", "sum"),
                                 largest=("abs_amount", "max"), flagged=("flagged", "sum"))
           .reset_index())
    total = float(frame["abs_amount"].sum()) or 1.0
    gross = frame.groupby(by)["abs_amount"].sum().reset_index(drop=True)
    out["share"] = (gross / total).round(4).values
    return out.sort_values(["debits", "credits"], ascending=False).reset_index(drop=True)


_FILLER = re.compile(r"\b(inv|invoice|ref|no|po|je|id|the|a|an|of|for|to)\b")


def description_pattern(text) -> str:
    """'Inv 49607 marketing' and 'Inv 50112 marketing' share the pattern 'inv # marketing'."""
    t = str(text or "").lower()
    t = re.sub(r"\d+([.,/-]\d+)*", "#", t)
    t = re.sub(r"[^a-z# ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t or "(blank)"


def description_groups(ledger: pd.DataFrame, scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descriptions grouped by pattern, and the patterns that turn up only once or twice for real money."""
    frame = ledger.assign(pattern=ledger["description"].map(description_pattern),
                          flagged=ledger["line_id"].isin(_flagged_ids(scored)))
    groups = (frame.groupby("pattern").agg(lines=("line_id", "size"), amount=("abs_amount", "sum"),
                                           accounts=("account", "nunique"), preparers=("posted_by", "nunique"),
                                           flagged=("flagged", "sum"), example=("description", "first"))
              .reset_index().sort_values("lines", ascending=False))
    typical = float(frame["abs_amount"].median() or 0)
    rare = groups.loc[(groups["lines"] <= 2) & (groups["amount"] >= typical * 2)].sort_values("amount", ascending=False)
    singles = frame.loc[frame["pattern"].isin(rare["pattern"])]
    return groups.reset_index(drop=True), singles.sort_values("abs_amount", ascending=False)
