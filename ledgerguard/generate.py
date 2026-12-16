"""Synthetic journal for Hartwell Components, a private manufacturer.

The irregularities are planted, so evaluation.py can score the tests. Do not
describe the hit rate as a field result. Real journals are messier than this.

The file looks like an export: entry number, effective date, posting date,
account, debit, credit, preparer, approver, counterparty, source.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import _nth_weekday, us_federal_holidays

AP = ("21000", "Accounts Payable")
AR = ("12000", "Accounts Receivable")
CASH = ("10100", "Cash - Operating")
ACCRUED_PAY = ("22100", "Accrued Payroll")
ACCRUED = ("23100", "Accrued Liabilities")
SALES = ("40100", "Product Sales")
COGS = ("50100", "Cost of Goods Sold")
SALARIES = ("61100", "Salaries and Wages")
RENT = ("63100", "Rent Expense")
UTIL = ("64100", "Utilities")
FEES = ("65100", "Professional Fees")
SUPPLIES = ("66100", "Office Supplies")
TRAVEL = ("67100", "Travel and Entertainment")
MARKETING = ("68100", "Marketing")
REPAIRS = ("69100", "Repairs and Maintenance")
MISC = ("69500", "Miscellaneous Expense")
INSURANCE = ("65200", "Insurance Expense")
EQUIP = ("15100", "Machinery and Equipment")
SUSPENSE = ("69900", "Suspense")

# Each book of accounts belongs to one preparer, so "new account for this person"
# is not just the random tail of a shared queue.
AP_PROFILES = [
    (UTIL, ["ComEd", "Northern Illinois Gas"], 7.35, 0.20, "batch.ap"),
    (FEES, ["Baker Tilly Advisory"], 8.05, 0.50, "j.reid"),
    (SUPPLIES, ["Staples Business Advantage", "Uline Shipping Supplies"], 5.5, 0.65, "j.reid"),
    (TRAVEL, ["Egencia Travel"], 6.2, 0.50, "batch.ap"),
    (MARKETING, ["Hinge Marketing"], 7.3, 0.55, "batch.ap"),
    (REPAIRS, ["Motion Industries", "Grainger"], 6.5, 0.50, "j.reid"),
    (COGS, ["Fastenal Company", "MSC Industrial Supply", "Airgas USA"], 7.5, 0.40, "j.reid"),
    (MISC, ["Iron Mountain", "Cintas Corporation"], 6.1, 0.45, "batch.ap"),
]
CUSTOMERS = [
    "Northshore Medical", "Lakeshore Foods", "Pinnacle Packaging", "Westbrook Schools",
    "Harper Logistics", "Dome Manufacturing", "Civic Transit Authority", "Fielding Automotive",
]
APPROVERS = ("l.brooks", "r.nguyen", "a.okafor")

# name, share of planted lines, multiple, minimum, minimum file size
_SPECS = [
    ("duplicate", 0.12, 2, 0, 0),
    ("round_number", 0.06, 2, 0, 0),
    ("off_hours", 0.06, 2, 0, 0),
    ("threshold", 0.05, 2, 0, 0),
    ("split", 0.05, 6, 6, 800),
    ("outlier", 0.04, 1, 0, 0),
    ("self_approved", 0.05, 2, 0, 0),
    ("missing_approval", 0.04, 2, 0, 0),
    ("period_end", 0.04, 2, 0, 0),
    ("keyword", 0.035, 2, 0, 0),
    ("reversal", 0.04, 2, 0, 0),
    ("out_of_balance", 0.03, 2, 0, 0),
    ("rare_account", 0.025, 1, 0, 800),
    ("unusual_user", 0.03, 2, 0, 1500),
    ("backdated", 0.035, 2, 0, 0),
    ("manual_cash", 0.02, 1, 0, 800),
    ("blank_description", 0.025, 2, 0, 0),
    ("unusual_pairing", 0.02, 2, 0, 2000),
    ("sequence_gap", 0.01, 2, 2, 800),
    ("new_for_user", 0.01, 1, 1, 4000),
    ("rsf", 0.01, 2, 2, 2000),
    ("benford_vendor", 0.14, 2, 30, 2000),
    ("ending_digit", 0.10, 2, 40, 2000),
]


def _targets(n: int, rate: float) -> dict[str, int]:
    budget = int(round(n * rate))
    if budget < 8:
        return {}
    chosen = []
    for spec in _SPECS:
        name, share, mult, minimum, min_n = spec
        if n < min_n:
            continue
        if minimum and budget < minimum + 12:
            continue
        chosen.append(spec)
    if not chosen:
        return {}
    shares = np.array([c[1] for c in chosen], dtype=float)
    shares = shares / shares.sum()
    counts = {}
    for spec, share in zip(chosen, shares):
        name, _, mult, minimum, _min_n = spec
        raw = int(budget * float(share))
        raw = max(raw, minimum)
        raw -= raw % mult
        if raw < max(minimum, mult):
            raw = minimum if minimum and minimum % mult == 0 else mult
            if minimum and raw < minimum:
                raw = minimum
        counts[name] = int(raw)
    # Keep a few tests at a size the rule can actually see.
    if counts.get("split"):
        counts["split"] = 6
    if counts.get("unusual_pairing"):
        counts["unusual_pairing"] = 2 if counts["unusual_pairing"] < 4 else 4
    if counts.get("sequence_gap"):
        counts["sequence_gap"] = 2
    if counts.get("rsf"):
        counts["rsf"] = 2
    if counts.get("new_for_user"):
        counts["new_for_user"] = 1
    # A one-off account pair is itself a pairing hit. Keep these pairs common.
    if counts.get("rare_account"):
        counts["rare_account"] = 4
    if counts.get("manual_cash"):
        counts["manual_cash"] = max(4, counts["manual_cash"])
    guard = 0
    while sum(counts.values()) > max(budget, 1) and guard < 5000:
        guard += 1
        reducible = [c for c in chosen if counts.get(c[0], 0) - c[2] >= c[3] and c[0] not in
                     {"split", "sequence_gap", "rsf", "new_for_user"}]
        if not reducible:
            break
        name = max(reducible, key=lambda c: counts[c[0]])[0]
        mult = next(c[2] for c in chosen if c[0] == name)
        counts[name] -= mult
    return {k: v for k, v in counts.items() if v > 0}


def _business_days(year: int = 2025):
    holidays = us_federal_holidays([year])
    days = []
    for day in pd.bdate_range(f"{year}-01-01", f"{year}-12-31"):
        stamp = pd.Timestamp(day).normalize()
        if stamp not in holidays and stamp.day <= stamp.days_in_month - 3:
            days.append(stamp)
    return days


class _Book:
    def __init__(self, rng: np.random.Generator, days):
        self.rng = rng
        self.days = days
        self.entries: list[list[dict]] = []
        self.ref = 44820
        self._seq = 0
        self._used_amounts: set[float] = set()

    def approver(self, poster: str) -> str:
        pool = [name for name in APPROVERS if name != poster]
        return pool[int(self.rng.integers(0, len(pool)))]

    def day(self) -> pd.Timestamp:
        return self.days[int(self.rng.integers(0, len(self.days)))]

    def at(self, day, hour=None) -> pd.Timestamp:
        day = pd.Timestamp(day)
        clock = int(hour if hour is not None else self.rng.integers(8, 18))
        return day.normalize() + pd.Timedelta(int(clock), unit="h") + pd.Timedelta(int(self.rng.integers(0, 60)), unit="min")

    def posted(self, effective: pd.Timestamp, days_later: int = 0) -> pd.Timestamp:
        return (effective + pd.Timedelta(int(days_later), unit="D")).normalize()

    def next_ref(self, text: str) -> tuple[str, str]:
        self.ref += 1
        return f"Inv {self.ref} {text}", f"INV-{self.ref}"

    def clean_amount(self, mu: float, sigma: float) -> float:
        z = float(self.rng.normal())
        z = min(3.0, max(-2.5, z))
        amt = float(np.exp(mu + sigma * z))
        if 9000 <= amt < 10000:
            amt = 6200 + (amt - 9000) * 0.4
        cents = int(round(amt * 100))
        if amt >= 1000 and cents % 100_000 == 0:
            amt += 18.41
        if abs(amt - round(amt)) < 0.005:
            amt += 0.13
        return round(amt, 2)

    def add(self, lines: list[dict]) -> None:
        self.entries.append(lines)

    def pair(self, when, post, source, poster, approved, desc, debit, credit, amount,
             party, ref, labels, protected=False, gap=False) -> list[dict]:
        amount = round(float(amount), 2)
        self._seq += 1
        base = {
            "entry_key": f"e{self._seq:05d}",
            "timestamp": pd.Timestamp(when),
            "post_timestamp": pd.Timestamp(post),
            "source": source,
            "posted_by": poster,
            "approved_by": approved if approved else None,
            "description": desc,
            "vendor": party,
            "reference": ref,
            "protected": protected,
            "gap": gap,
        }
        out = []
        for side, account, label in (
            ("debit", debit, labels[0]),
            ("credit", credit, labels[1]),
        ):
            out.append({
                **base,
                "acct_no": account[0],
                "acct_name": account[1],
                "debit": amount if side == "debit" else None,
                "credit": amount if side == "credit" else None,
                "label": label,
            })
        return out

    def ap(self, when=None, amount=None, vendor=None, account=None, poster=None,
           labels=("clean", "clean"), source="AP", desc=None, ref=None, approved=None,
           protected=False, gap=False, post_days=0) -> list[dict]:
        if account is None:
            account, vendors, mu, sigma, owner = AP_PROFILES[int(self.rng.integers(0, len(AP_PROFILES)))]
            poster = poster or owner
            vendor = vendor or vendors[int(self.rng.integers(0, len(vendors)))]
            amount = self.clean_amount(mu, sigma) if amount is None else amount
        else:
            poster = poster or "j.reid"
            if amount is None:
                amount = self.clean_amount(6.8, 0.4)
        when = self.at(self.day()) if when is None else pd.Timestamp(when)
        text, number = self.next_ref(account[1].lower())
        lines = self.pair(
            when, self.posted(when, post_days), source, poster,
            self.approver(poster) if approved is None else approved,
            desc or text, account, AP, amount, vendor, ref or number, labels,
            protected=protected, gap=gap,
        )
        self.add(lines)
        return lines


def _protected(book: _Book, n: int) -> None:
    year = 2025
    months = range(1, 13) if n >= 800 else range(1, 5)
    for month in months:
        # First Tuesday, so rent is not a weekend, a holiday, or a period-end entry.
        day = _nth_weekday(year, month, 1, 1)
        when = book.at(day, hour=9)
        text, number = book.next_ref("rent")
        book.add(book.pair(
            when, book.posted(when), "GJ", "m.chen", book.approver("m.chen"),
            "Monthly rent, 400 West Hubbard", RENT, AP, 12000.00,
            "Hubbard Properties LLC", number, ("clean", "clean"), protected=True,
        ))
    saturdays = 6 if n >= 800 else 2
    for month in range(1, saturdays + 1):
        day = _nth_weekday(year, month, 5, 2)
        when = book.at(day, hour=10)
        text, number = book.next_ref("close")
        book.add(book.pair(
            when, book.posted(when), "GJ", "l.brooks", "r.nguyen",
            "Saturday close, unrecorded bank deposit", MISC, ACCRUED, round(640 + month * 17.35, 2),
            None, number, ("clean", "clean"), protected=True,
        ))
    if n >= 2000:
        for i in range(10):
            amount = round(float(np.exp(book.rng.normal(8.0, 0.15))), 2)
            amount = min(amount, 3400)
            if amount >= 1000 and int(round(amount * 100)) % 100_000 == 0:
                amount = round(2800 + i * 137.4, 2)
            day = book.day()
            book.ap(when=book.at(day, hour=11), amount=amount, vendor="Sentry Insurance",
                    account=INSURANCE, poster="j.reid", protected=True,
                    desc=f"Inv policy installment {i + 1}, workers compensation")
    if n >= 1500:
        # The controller and assistant controller do post, just not often enough
        # to look like the AP clerk. Give them a real book of small accruals.
        for poster, other in (("l.brooks", "r.nguyen"), ("r.nguyen", "l.brooks")):
            for i in range(16):
                amount = round(180 + i * 23.15 + (12 if poster == "r.nguyen" else 0), 2)
                when = book.at(book.day(), 11)
                text, number = book.next_ref("accrual")
                book.add(book.pair(
                    when, book.posted(when), "GJ", poster, other,
                    "Accrual for inbound freight", MISC, ACCRUED, amount,
                    None, number, ("clean", "clean"), protected=True,
                ))


def _plant(book: _Book, targets: dict[str, int]) -> None:
    def take(name):
        return targets.get(name, 0)

    for _ in range(take("duplicate") // 2):
        amount = round(float(book.rng.uniform(400, 4200)) + 0.44, 2)
        original = book.ap(amount=amount, vendor="Grainger", account=REPAIRS, poster="j.reid")
        when = original[0]["timestamp"] + (pd.Timedelta(2, unit="D") + pd.Timedelta(1, unit="h"))
        while when.dayofweek >= 5 or when.normalize() in us_federal_holidays([when.year]):
            when += (pd.Timedelta(1, unit="D") + pd.Timedelta(1, unit="h"))
        book.ap(when=when, amount=amount, vendor="Grainger", account=REPAIRS, poster="j.reid",
                labels=("duplicate", "duplicate"), ref=original[0]["reference"],
                desc=original[0]["description"])

    # Keep every round amount in March. The same figure in three different months
    # is treated as rent or a similar accrual and is not flagged.
    round_amounts = [4000.0, 5000.0, 6000.0, 7000.0, 8000.0, 4000.0, 5000.0, 7000.0]
    march = pd.Timestamp("2025-03-04")
    for i in range(take("round_number") // 2):
        when = book.at(march + pd.Timedelta(int(i), unit="D"), 14)
        while when.dayofweek >= 5:
            when += pd.Timedelta(1, unit="D")
        book.ap(when=when, amount=round_amounts[i % len(round_amounts)], vendor="Hinge Marketing",
                account=MARKETING, poster="batch.ap", source="GJ",
                labels=("round_number", "round_number"),
                desc="Marketing commitment, recorded at a round figure")

    for i in range(take("off_hours") // 2):
        if i % 2 == 0:
            month = (i % 12) + 1
            when = book.at(_nth_weekday(2025, month, 5, 2), hour=11)
        else:
            when = book.at(book.day(), hour=int(book.rng.choice([1, 2, 3, 22, 23])))
        book.ap(when=when, amount=round(float(book.rng.uniform(180, 2400)), 2),
                vendor="Staples Business Advantage", account=SUPPLIES, poster="j.reid",
                labels=("off_hours", "off_hours"))

    vendors = ["Brighton Legal Group", "Kessler Calibration", "Oak Street Printers",
               "Halvorsen Surveying", "Dune Electrical", "Marlow Staffing"]
    for i in range(take("threshold") // 2):
        amount = round(float(book.rng.uniform(9550, 9940)), 2)
        book.ap(when=book.at(book.day(), 13), amount=amount, vendor=vendors[i % len(vendors)],
                account=FEES, poster="j.reid", labels=("threshold", "threshold"),
                desc="Professional invoice coded just under the approval line")

    if take("split"):
        amounts = [9120.40, 9344.15, 9488.70]
        start = pd.Timestamp("2025-05-12 10:00:00")
        for offset, amount in enumerate(amounts):
            book.ap(when=start + (pd.Timedelta(int(offset), unit="D") + pd.Timedelta(2, unit="h")), amount=amount,
                    vendor="Fielding Fasteners", account=FEES, poster="j.reid",
                    labels=("split", "split"),
                    desc="Shop repair invoice")

    for _ in range(take("outlier")):
        amount = round(float(np.exp(7.35 + 0.20 * 5.6)) + 0.29, 2)
        book.ap(amount=amount, vendor="ComEd", account=UTIL, poster="batch.ap",
                labels=("outlier", "clean"), desc="Utility bill, amount outside the normal range")

    for _ in range(take("self_approved") // 2):
        book.ap(amount=round(float(book.rng.uniform(350, 2800)), 2), vendor="Uline Shipping Supplies",
                account=SUPPLIES, poster="j.reid", approved="j.reid",
                labels=("self_approved", "self_approved"))

    for _ in range(take("missing_approval") // 2):
        book.ap(amount=round(float(book.rng.uniform(11200, 13800)) + 0.41, 2), vendor="Baker Tilly Advisory",
                account=FEES, poster="j.reid", approved="",
                labels=("missing_approval", "missing_approval"),
                desc="Advisory invoice, approval not recorded")

    quarter_ends = [pd.Timestamp("2025-03-31"), pd.Timestamp("2025-06-30"),
                    pd.Timestamp("2025-09-30"), pd.Timestamp("2025-12-31")]
    for i in range(take("period_end") // 2):
        day = quarter_ends[i % len(quarter_ends)]
        book.ap(when=book.at(day, 16), amount=round(4200 + i * 137.65, 2), vendor=None,
                account=MISC, poster="m.chen", source="GJ", labels=("period_end", "period_end"),
                desc="Quarter-end accrual, freight in transit")

    phrases = [
        "Plug to balance the March freight accrual per management",
        "True-up posted as directed by the controller",
        "Write-off of the uncleared deposit",
        "Correction to force the reconciliation to balance",
    ]
    for i in range(take("keyword") // 2):
        book.ap(when=book.at(book.day(), 15), amount=round(1100 + i * 86.2, 2), vendor=None,
                account=MISC, poster="m.chen", source="GJ", labels=("keyword", "keyword"),
                desc=phrases[i % len(phrases)])

    for _ in range(take("reversal") // 2):
        amount = round(float(book.rng.uniform(800, 3600)) + 0.18, 2)
        original = book.ap(amount=amount, vendor="Airgas USA", account=COGS, poster="j.reid")
        when = original[0]["timestamp"] + (pd.Timedelta(4, unit="D") + pd.Timedelta(3, unit="h"))
        holidays = us_federal_holidays([int(when.year), int(when.year) + 1])
        while when.dayofweek >= 5 or when.day > when.days_in_month - 3 or when.normalize() in holidays:
            when += pd.Timedelta(1, unit="D")
        # Credit the expense and debit AP, the opposite of the original invoice.
        text, number = book.next_ref("reversal")
        lines = book.pair(
            when, book.posted(when), "GJ", "j.reid", book.approver("j.reid"),
            "Reversal of the Airgas invoice posted twice", COGS, AP, amount, "Airgas USA",
            number, ("clean", "clean"),
        )
        # pair() always debits the first account. Build the reversal by swapping sides.
        lines[0]["debit"], lines[0]["credit"] = None, amount
        lines[1]["debit"], lines[1]["credit"] = amount, None
        lines[0]["label"] = "reversal"
        lines[1]["label"] = "reversal"
        book.add(lines)

    for i in range(take("out_of_balance") // 2):
        debit_amt = round(3120.55 + i * 210.25, 2)
        credit_amt = round(debit_amt - 640.30, 2)
        when = book.at(book.day(), 11)
        text, number = book.next_ref("accrual")
        key_lines = book.pair(
            when, book.posted(when), "GJ", "m.chen", book.approver("m.chen"),
            text, MISC, AP, debit_amt, None, number, ("out_of_balance", "out_of_balance"),
        )
        key_lines[1]["credit"] = credit_amt
        book.add(key_lines)

    for i in range(take("rare_account")):
        book.ap(amount=round(1600 + i * 145.2, 2), vendor="Cintas Corporation", account=SUSPENSE,
                poster="m.chen", source="GJ", labels=("rare_account", "clean"),
                desc="Vendor bill parked pending an account code")

    for i in range(take("unusual_user") // 2):
        book.ap(when=book.at(book.day(), 15), amount=round(2200 + i * 260.4, 2), vendor=None,
                account=MISC, poster="k.walsh", source="GJ", labels=("unusual_user", "unusual_user"),
                desc="Entry prepared by the CFO")

    if take("backdated"):
        for i in range(take("backdated") // 2):
            when = book.at(book.day(), 14)
            post = pd.Timestamp(when.year, when.month, 1) + pd.offsets.MonthBegin(1) + pd.Timedelta(4, unit="D")
            book.ap(when=when, post_days=int((post.normalize() - when.normalize()).days),
                    amount=round(1880 + i * 96.15, 2),
                    vendor="FedEx Freight", account=COGS, poster="j.reid",
                    labels=("backdated", "backdated"),
                    desc="Freight invoice, effective date in the prior month")

    for i in range(take("manual_cash")):
        amount = round(6400 + i * 275.33, 2)
        when = book.at(book.day(), 11)
        text, number = book.next_ref("wire")
        book.add(book.pair(
            when, book.posted(when), "GJ", "r.nguyen", book.approver("r.nguyen"),
            "Wire recorded on a manual journal", CASH, SALES, amount,
            "Dome Manufacturing", number, ("manual_cash", "clean"),
        ))

    for i in range(take("blank_description") // 2):
        book.ap(amount=round(900 + i * 80.5, 2), vendor="Pitney Bowes", account=SUPPLIES,
                poster="j.reid", labels=("blank_description", "blank_description"), desc=".")

    for _ in range(take("unusual_pairing") // 2):
        when = book.at(book.day(), 16)
        text, number = book.next_ref("reclass")
        book.add(book.pair(
            when, book.posted(when), "GJ", "r.nguyen", "l.brooks",
            "Reclass between sales and payroll", SALES, SALARIES, round(3200.55, 2),
            None, number, ("unusual_pairing", "unusual_pairing"),
        ))

    if take("sequence_gap"):
        book.ap(amount=733.21, vendor="Waste Management", account=MISC, poster="batch.ap",
                labels=("sequence_gap", "sequence_gap"), gap=True,
                desc="Trash service, March")

    if take("new_for_user"):
        when = book.at(book.day(), 15)
        text, number = book.next_ref("deposit")
        # Credit AP, which already pairs with machinery, so the pair itself is ordinary.
        # Both lines are outside her usual book (she posts accruals, not asset purchases).
        book.add(book.pair(
            when, book.posted(when), "GJ", "a.okafor", book.approver("a.okafor"),
            "Press brake deposit, coded by the senior accountant", EQUIP, AP, 2240.33,
            "MSC Industrial Supply", number, ("new_for_user", "new_for_user"),
        ))

    if take("rsf"):
        book.ap(amount=42000.17, vendor="Sentry Insurance", account=INSURANCE, poster="j.reid",
                labels=("rsf", "rsf"), desc="Annual workers compensation premium")

    hale_lines = take("benford_vendor")
    # Both sides of each invoice carry the digit pattern.
    invoices = max(hale_lines // 2, 0)
    for i in range(invoices):
        lead = int(book.rng.choice([7, 8, 1, 2, 3, 4, 5, 6, 9],
                                   p=[0.46, 0.34, 0.03, 0.03, 0.03, 0.025, 0.025, 0.03, 0.03]))
        mag = (10, 100, 1000)[i % 3]
        amount = round(lead * mag + float(book.rng.uniform(1, max(mag - 1, 2))), 2)
        if 9000 <= amount < 10000:
            amount -= 800
        book.ap(amount=amount, vendor="Hale Advisory LLC", account=FEES, poster="j.reid",
                labels=("benford_vendor", "benford_vendor"),
                desc="Advisory invoice")

    digits = take("ending_digit")
    made = 0
    dollars = 520
    while made < digits:
        dollars += int(book.rng.integers(3, 9)) * 10
        if dollars % 1000 == 0 or dollars >= 8900:
            dollars = 520 + made * 30
        amount = float(dollars)
        book.ap(amount=amount, vendor=CUSTOMERS[made % len(CUSTOMERS)], account=SUPPLIES,
                poster="t.bruno", labels=("ending_digit", "ending_digit"),
                desc="Supplies invoice, whole-dollar amount")
        made += 2


def _filler(book: _Book, n: int) -> None:
    def count():
        return sum(len(entry) for entry in book.entries)

    guard = 0
    while count() + 2 <= n and guard < n + 10:
        guard += 1
        roll = float(book.rng.random())
        if roll < 0.46:
            book.ap()
        elif roll < 0.64:
            amount = book.clean_amount(8.2, 0.45)
            when = book.at(book.day(), 10)
            text, number = book.next_ref("shipment")
            customer = CUSTOMERS[int(book.rng.integers(0, len(CUSTOMERS)))]
            book.add(book.pair(
                when, book.posted(when), "AR", "s.patel", book.approver("s.patel"),
                text, AR, SALES, amount, customer, number, ("clean", "clean"),
            ))
        elif roll < 0.76:
            amount = book.clean_amount(8.0, 0.35)
            when = book.at(book.day(), 15)
            text, number = book.next_ref("receipt")
            customer = CUSTOMERS[int(book.rng.integers(0, len(CUSTOMERS)))]
            book.add(book.pair(
                when, book.posted(when), "AR", "s.patel", book.approver("s.patel"),
                f"Cash receipt {number}", CASH, AR, amount, customer, number, ("clean", "clean"),
            ))
        elif roll < 0.88:
            amount = round(float(np.exp(book.rng.normal(12.13, 0.015))), 2)
            if int(round(amount * 100)) % 100_000 == 0:
                amount += 214.18
            when = book.at(book.day(), 8)
            text, number = book.next_ref("payroll")
            book.add(book.pair(
                when, book.posted(when), "PR", "batch.pr", "l.brooks",
                "Biweekly payroll accrual", SALARIES, ACCRUED_PAY, amount,
                "ADP Payroll Services", number, ("clean", "clean"),
            ))
        elif roll < 0.95:
            amount = book.clean_amount(9.1, 0.35)
            book.ap(amount=amount, vendor="MSC Industrial Supply", account=EQUIP,
                    poster="m.chen", source="FA", desc="Machinery and tooling receipt")
        else:
            amount = book.clean_amount(7.2, 0.35)
            poster = "a.okafor" if book.rng.random() < 0.55 else "m.chen"
            when = book.at(book.day(), 16)
            text, number = book.next_ref("accrual")
            book.add(book.pair(
                when, book.posted(when), "GJ", poster, book.approver(poster),
                "Monthly accrual, inbound freight", MISC, ACCRUED, amount,
                None, number, ("clean", "clean"),
            ))

    if count() == n - 1:
        for entry in reversed(book.entries):
            if len(entry) == 2 and all(line["label"] == "clean" and not line["protected"] for line in entry):
                amount = entry[0]["debit"] or entry[1]["credit"]
                first = round(amount * 0.6, 2)
                second = round(amount - first, 2)
                extra = dict(entry[0])
                extra["debit"] = second
                extra["credit"] = None
                extra["acct_no"], extra["acct_name"] = SUPPLIES
                entry[0]["debit"] = first
                entry.append(extra)
                break
    if count() == n - 1:
        when = book.at(book.day(), 12)
        text, number = book.next_ref("petty")
        line = book.pair(
            when, book.posted(when), "AP", "j.reid", book.approver("j.reid"),
            text, SUPPLIES, AP, 42.18, "Staples Business Advantage", number, ("clean", "clean"),
        )[0]
        book.add([line])
    if count() != n:
        raise RuntimeError(f"Generator built {count()} lines, wanted {n}.")


def _frame(entries: list[list[dict]]):
    ordered = sorted(entries, key=lambda entry: (entry[0]["timestamp"], entry[0]["entry_key"]))
    number = 14820
    rows = []
    for entry in ordered:
        if any(line["gap"] for line in entry):
            number += 7
        entry_id = f"JE-2025-{number:06d}"
        number += 1
        for line in entry:
            rows.append({**line, "entry_id": entry_id})
    frame = pd.DataFrame(rows)
    frame.insert(0, "line_id", [f"L{i + 1:06d}" for i in range(len(frame))])
    ledger = pd.DataFrame({
        "entry_id": frame["entry_id"],
        "line_id": frame["line_id"],
        "effective_date": frame["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "posting_date": frame["post_timestamp"].dt.strftime("%Y-%m-%d"),
        "account": frame["acct_no"],
        "account_name": frame["acct_name"],
        "debit": frame["debit"],
        "credit": frame["credit"],
        "description": frame["description"],
        "source": frame["source"],
        "prepared_by": frame["posted_by"],
        "approved_by": frame["approved_by"],
        "counterparty": frame["vendor"],
        "reference": frame["reference"],
    })
    truth = pd.DataFrame({
        "line_id": frame["line_id"],
        "entry_id": frame["entry_id"],
        "injected_type": frame["label"].where(frame["label"].astype(str).str.len() > 0, "clean"),
    })
    return ledger, truth


DIFFICULTIES = ("easy", "standard", "hard")


def _plant_hard(book: _Book, n: int, fraud_rate: float) -> None:
    """Subtler plants, and ordinary activity that looks odd at first glance.

    - a bill re-keyed a few days later under a variant vendor name, with the
      amount nudged or two digits swapped and an invoice number with a suffix
    - the same bill paid twice under a padded invoice number and a variant name
    - splits that stay below the just-under band and carry ordinary text
    - a new preparer who runs a Saturday close every month (clean)
    """
    if fraud_rate <= 0:
        return
    k = max(2, n // 2500)
    variants = {"Motion Industries": "Motion Industries, Inc.", "Grainger": "GRAINGER INC",
                "Fastenal Company": "Fastenal Co.", "MSC Industrial Supply": "MSC Industrial Supply Co"}
    names = list(variants)
    for i in range(k):
        vendor = names[i % len(names)]
        account = REPAIRS if vendor in ("Motion Industries", "Grainger") else COGS
        amount = round(float(book.rng.uniform(2400, 8800)), 2)
        original = book.ap(amount=amount, vendor=vendor, account=account, poster="j.reid",
                           when=book.at(book.day(), 10))
        when = original[0]["timestamp"] + pd.Timedelta(int(book.rng.integers(2, 6)), unit="D") + pd.Timedelta(2, unit="h")
        while when.dayofweek >= 5:
            when += pd.Timedelta(1, unit="D")
        if i % 3 == 0:
            digits = f"{amount:.2f}".replace(".", "")
            pos = 1 + i % max(1, len(digits) - 3)
            swapped = digits[:pos] + digits[pos + 1] + digits[pos] + digits[pos + 2:]
            second = round(int(swapped) / 100, 2)
            if second == amount:
                second = round(amount * 1.009, 2)
        elif i % 3 == 1:
            second = round(amount * (1 + float(book.rng.choice([-1, 1])) * float(book.rng.uniform(0.003, 0.012))), 2)
        else:
            second = amount
        ref = original[0]["reference"]
        new_ref = ("000" + ref.split("-")[-1]) if second == amount else ref + "A"
        book.ap(when=when, amount=second, vendor=variants[vendor], account=account, poster="j.reid",
                labels=("near_duplicate", "near_duplicate"), ref=new_ref,
                desc=original[0]["description"])

    start = pd.Timestamp("2025-08-18 10:00:00")
    for offset in range(3):
        book.ap(when=start + (pd.Timedelta(int(offset), unit="D") + pd.Timedelta(1, unit="h")), amount=round(9050 + offset * 141.35, 2),
                vendor="Calder Mechanical", account=REPAIRS, poster="j.reid",
                labels=("split", "split"), desc="Repairs and maintenance, plant floor")

    for month in range(1, 13):
        day = _nth_weekday(2025, month, 5, 4)
        when = book.at(day, hour=9)
        text, number = book.next_ref("close")
        book.add(book.pair(
            when, book.posted(when), "GJ", "k.patel", "l.brooks",
            "Month-end close, freight accrual", MISC, ACCRUED, round(910 + month * 23.4, 2),
            None, number, ("clean", "clean"), protected=True,
        ))


def generate_ledger(n: int = 10_000, seed: int = 42, fraud_rate: float = 0.03,
                    difficulty: str = "standard"):
    """Return (ledger, truth). Truth maps line_id to the planted test, or 'clean'.

    ``difficulty`` is easy (no benign look-alikes), standard, or hard (subtle
    plants and more ordinary activity that looks odd).
    """
    if n < 20:
        raise ValueError("n has to be at least 20 lines.")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"difficulty must be one of {', '.join(DIFFICULTIES)}")
    rng = np.random.default_rng(seed)
    book = _Book(rng, _business_days())
    if difficulty != "easy":
        _protected(book, n)
    _plant(book, _targets(n, fraud_rate))
    if difficulty == "hard":
        _plant_hard(book, n, fraud_rate)
    _filler(book, n)
    return _frame(book.entries)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a synthetic Hartwell Components journal")
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraud-rate", type=float, default=0.03)
    parser.add_argument("--out", default="data/sample_ledger.csv")
    args = parser.parse_args()
    ledger, truth = generate_ledger(args.n, args.seed, args.fraud_rate)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(out, index=False)
    truth_path = out.with_name(out.stem + "_truth.csv")
    truth.to_csv(truth_path, index=False)
    planted = int((truth["injected_type"] != "clean").sum())
    print(f"Wrote {len(ledger):,} lines to {out} ({planted:,} planted lines). Truth: {truth_path}")


if __name__ == "__main__":
    main()


def prior_period_sample(n: int = 10_000, seed: int = 42, fraud_rate: float = 0.03,
                        difficulty: str = "standard"):
    """The same fictional company one year earlier, for period-over-period comparison."""
    ledger, truth = generate_ledger(n, seed + 500, fraud_rate, difficulty)
    # 52 weeks back keeps every weekday a weekday. A line that lands on a 2024
    # holiday or spills into 2025 goes back one more week.
    eff = pd.to_datetime(ledger["effective_date"]) - pd.Timedelta(364, unit="D")
    post = pd.to_datetime(ledger["posting_date"]) - pd.Timedelta(364, unit="D")
    holidays = us_federal_holidays([2024])
    nudge = eff.dt.normalize().isin(holidays) | (eff.dt.year > 2024)
    eff = eff.where(~nudge, eff - pd.Timedelta(7, unit="D"))
    post = post.where(~nudge, post - pd.Timedelta(7, unit="D"))
    ledger["effective_date"] = eff.dt.strftime("%Y-%m-%d %H:%M:%S")
    ledger["posting_date"] = post.dt.strftime("%Y-%m-%d")
    for frame in (ledger, truth):
        frame["entry_id"] = frame["entry_id"].str.replace("JE-2025-", "JE-2024-", regex=False)
    return ledger, truth
