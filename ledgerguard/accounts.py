"""What kind of account a line sits in: asset, liability, equity, revenue,
expense or suspense.

Names win over numbers, because charts of accounts number things differently.
When the name says nothing useful, the first digit decides (1 assets, 2
liabilities, 3 equity, 4 revenue, 5 to 9 expenses), which is the most common
layout in US charts of accounts.
"""
from __future__ import annotations

import re

import pandas as pd

KINDS = ("asset", "liability", "equity", "revenue", "expense", "suspense", "other")
PROFIT_AND_LOSS = {"revenue", "expense"}

_RULES = [
    ("suspense", r"suspense|clearing|in transit|wash|holding account|unallocated|unapplied"),
    ("liability", r"payable|accrued|accrual|liabilit|loan|debt|notes pay|deferred revenue|unearned|customer deposit"
                  r"|withholding|tax due"),
    ("expense", r"cost of|expense|wage|salar|payroll|rent\b|utilit|fees|insurance|suppl|travel|entertainment|marketing"
                r"|advertis|repair|maintenance|depreciat|amortiz|bad debt|freight|postage|telephone|bank charge|commission"
                r"|bonus|benefit|training|software|subscription|dues|licen[cs]e|meals|interest expense|tax expense"),
    ("revenue", r"revenue|sales|income|fee income|interest income|gain on|other income"),
    ("asset", r"cash|bank|receivable|inventor|prepaid|equipment|machinery|vehicle|building|land|property|furniture"
              r"|computer|asset|deposit|investment|goodwill|intangible|accumulated depreciation"),
    ("equity", r"equity|retained|capital|common stock|share|dividend|drawing|owner"),
]
_COMPILED = [(kind, re.compile(pattern)) for kind, pattern in _RULES]
_DIGIT = {"1": "asset", "2": "liability", "3": "equity", "4": "revenue", "5": "expense", "6": "expense",
          "7": "expense", "8": "expense", "9": "expense"}


def account_kind(number, name) -> str:
    text = str(name or "").strip().lower()
    for kind, pattern in _COMPILED:
        if text and pattern.search(text):
            if kind == "revenue" and "income tax" in text:
                return "expense"
            return kind
    digits = re.sub(r"\D", "", str(number or ""))
    return _DIGIT.get(digits[:1], "other")


def kinds(ledger: pd.DataFrame) -> pd.Series:
    """One kind per line, worked out once per distinct account."""
    number = ledger.get("account_number", ledger["account"]).astype(str)
    name = ledger.get("account_name", ledger["account"]).fillna("").astype(str)
    pairs = pd.DataFrame({"n": number, "m": name})
    lookup = {key: account_kind(*key) for key in pairs.drop_duplicates().itertuples(index=False, name=None)}
    return pd.Series([lookup[key] for key in pairs.itertuples(index=False, name=None)], index=ledger.index)


def is_payables(name) -> bool:
    text = str(name or "").lower()
    return "payable" in text and not re.search(r"payroll|tax|interest|dividend|wage|salar", text)


def is_receivables(name) -> bool:
    text = str(name or "").lower()
    return "receivable" in text and not re.search(r"note|interest|employee|tax|related", text)
