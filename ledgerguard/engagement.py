"""Engagement setup: who, which period, which framework, and materiality.

The engagement drives the tests. Its approval limit, fiscal year-end, clearly
trivial threshold, authorized preparers and known recurring entries are passed
into the Config the detectors read.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import date

import pandas as pd

from .config import Config

FRAMEWORKS = {
    "PCAOB": "Public company, PCAOB AS 2401 and AS 2305",
    "AICPA": "Private company, AICPA AU-C 240 and AU-C 520",
}

# Common starting points. The percentage is a judgment, and the rationale is
# what a reviewer reads. These are typical ranges, not rules.
BENCHMARKS = {
    "Pre-tax income": {"low": 0.03, "high": 0.10, "default": 0.05,
                       "why": "Users of a profit-oriented entity focus on earnings."},
    "Revenue": {"low": 0.005, "high": 0.02, "default": 0.01,
                "why": "Earnings are volatile or near break-even, so revenue is the steadier base."},
    "Total assets": {"low": 0.005, "high": 0.02, "default": 0.01,
                     "why": "An asset-heavy entity, or one whose users look at the balance sheet."},
    "Total expenses": {"low": 0.005, "high": 0.02, "default": 0.01,
                       "why": "A nonprofit or cost-funded entity, where spending is what users track."},
    "Equity": {"low": 0.01, "high": 0.05, "default": 0.02,
               "why": "An investment or holding entity, where net assets matter most."},
}


@dataclass
class Materiality:
    benchmark: str = "Revenue"
    benchmark_amount: float = 0.0
    percent: float = 0.01
    pm_percent: float = 0.65
    trivial_percent: float = 0.05
    rationale: str = ""

    @property
    def overall(self) -> float:
        return round(self.benchmark_amount * self.percent, 0)

    @property
    def performance(self) -> float:
        return round(self.overall * self.pm_percent, 0)

    @property
    def trivial(self) -> float:
        return round(self.overall * self.trivial_percent, 0)

    def checks(self) -> list[str]:
        """Plain warnings when a choice sits outside the usual range."""
        out = []
        band = BENCHMARKS.get(self.benchmark)
        if band and not band["low"] <= self.percent <= band["high"]:
            out.append(f"{self.percent:.2%} of {self.benchmark.lower()} is outside the usual "
                       f"{band['low']:.1%} to {band['high']:.1%}. Say why in the rationale.")
        if not 0.50 <= self.pm_percent <= 0.75:
            out.append("Performance materiality is usually 50% to 75% of overall materiality.")
        if not 0.03 <= self.trivial_percent <= 0.05:
            out.append("The clearly trivial threshold is usually 3% to 5% of overall materiality.")
        if self.benchmark_amount <= 0:
            out.append("Enter a benchmark amount.")
        return out

    def summary(self) -> str:
        why = self.rationale.strip() or BENCHMARKS.get(self.benchmark, {}).get("why", "")
        return (f"Overall materiality is ${self.overall:,.0f}, {self.percent:.2%} of {self.benchmark.lower()} "
                f"(${self.benchmark_amount:,.0f}). Performance materiality is ${self.performance:,.0f} "
                f"({self.pm_percent:.0%}). Clearly trivial is ${self.trivial:,.0f} ({self.trivial_percent:.0%}). {why}")


@dataclass
class Engagement:
    client: str = "Hartwell Components, Inc."
    period_start: str = "2025-01-01"
    period_end: str = "2025-12-31"
    fiscal_year_end: str = "12-31"
    framework: str = "AICPA"
    prepared_by: str = ""
    reviewed_by: str = ""
    approval_limit: float = 10_000.0
    authorized_preparers: list = field(default_factory=list)
    known_recurring: list = field(default_factory=lambda: ["rent", "payroll", "depreciation"])
    materiality: Materiality = field(default_factory=Materiality)
    sample: bool = True

    @property
    def fye_month(self) -> int:
        try:
            return int(str(self.fiscal_year_end).split("-")[0])
        except ValueError:
            return 12

    @property
    def period_label(self) -> str:
        try:
            a = pd.Timestamp(self.period_start)
            b = pd.Timestamp(self.period_end)
            return f"{a:%b %d, %Y} to {b:%b %d, %Y}"
        except (ValueError, TypeError):
            return f"{self.period_start} to {self.period_end}"

    def to_config(self, base: Config | None = None) -> Config:
        base = base or Config()
        return replace(
            base,
            approval_limit=float(self.approval_limit),
            fiscal_year_end_month=self.fye_month,
            materiality=float(self.materiality.overall),
            performance_materiality=float(self.materiality.performance),
            trivial_threshold=float(self.materiality.trivial),
            authorized_preparers=tuple(p for p in self.authorized_preparers if str(p).strip()),
            known_recurring=tuple(w for w in self.known_recurring if str(w).strip()),
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)

    @classmethod
    def from_dict(cls, data: dict) -> "Engagement":
        data = dict(data or {})
        mat = Materiality(**{k: v for k, v in (data.pop("materiality", None) or {}).items()
                             if k in Materiality.__dataclass_fields__})
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(materiality=mat, **known)


def sample_engagement(ledger: pd.DataFrame | None = None) -> Engagement:
    """Hartwell Components, FY2025, with revenue taken from the sample ledger."""
    revenue = 0.0
    if ledger is not None and len(ledger):
        revenue = revenue_from_ledger(ledger)
    revenue = revenue or 120_000_000.0
    mat = Materiality(benchmark="Revenue", benchmark_amount=round(revenue, -3), percent=0.01,
                      pm_percent=0.65, trivial_percent=0.05,
                      rationale="Hartwell is a private manufacturer with thin margins. Revenue is the steadier base.")
    return Engagement(
        client="Hartwell Components, Inc. (fictional)", period_start="2025-01-01", period_end="2025-12-31",
        fiscal_year_end="12-31", framework="AICPA", prepared_by="", reviewed_by="",
        approval_limit=10_000.0,
        authorized_preparers=["s.patel", "j.reid", "batch.ap", "batch.pr", "m.chen", "a.okafor",
                              "r.nguyen", "l.brooks", "k.patel"],
        known_recurring=["rent", "payroll", "depreciation"],
        materiality=mat, sample=True,
    )


def revenue_from_ledger(ledger: pd.DataFrame) -> float:
    """Net credits to accounts named like revenue or sales."""
    label = (ledger["account"].fillna("") + " " + ledger.get("account_name", pd.Series("", index=ledger.index)).fillna("")).str.lower()
    revenue = label.str.contains("revenue|sales") & ~label.str.contains("cost of|expense|return|discount|tax")
    return float(-ledger.loc[revenue, "amount"].sum())


def today() -> str:
    return date.today().isoformat()
