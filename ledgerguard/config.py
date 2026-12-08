"""Thresholds for the journal-entry tests.

Weights live in ``detectors.RULE_WEIGHTS``. Change a threshold here, or from the
sidebar, and say what you used when you export the workbook.
"""
from dataclasses import dataclass, field


@dataclass
class Config:
    # Approval control
    approval_limit: float = 10_000.0
    threshold_band: float = 0.05          # just-under band, share of the limit
    split_min_fraction: float = 0.90      # each piece of a split must clear this share
    split_max_pieces: int = 4
    # Round amounts
    round_min: float = 1_000.0
    round_multiple: float = 1_000.0
    recurring_months: int = 3             # same amount in this many months is treated as recurring
    # Timing
    business_start: int = 7               # inclusive
    business_end: int = 19                # exclusive
    flag_holidays: bool = True
    duplicate_window_days: int = 7
    reversal_window_days: int = 45
    period_end_days: int = 3
    period_end_min: float = 2_500.0
    backdate_days: int = 5
    # Amount tests
    outlier_z: float = 4.0
    outlier_min_n: int = 20
    rsf_ratio: float = 10.0
    rsf_min_entries: int = 8
    rsf_min_amount: float = 1_000.0
    balance_tolerance: float = 1.0
    balance_min_share: float = 0.50
    gap_max: int = 25
    # Digit tests
    benford_min_n: int = 30
    benford_mad: float = 0.06             # line-level flag; Nigrini's 0.015 is shown on the chart
    benford_excess: float = 0.15
    benford_z: float = 2.58
    ending_min_n: int = 15
    ending_z: float = 4.0
    ending_min_amount: float = 500.0
    # Who and which account
    rare_min_rows: int = 200
    rare_account_max: int = 6
    rare_min_amount: float = 1_000.0
    rare_user_max: int = 12
    rare_user_min_amount: float = 1_000.0
    new_user_min_posts: int = 30
    new_account_min_posts: int = 30
    new_pair_max: int = 2
    pairing_min_account_entries: int = 25
    pairing_max_lines: int = 8
    # Isolation forest backstop
    isolation_enabled: bool = True
    isolation_min_n: int = 300
    isolation_percentile: float = 99.7
    isolation_min_z: float = 3.0
    # Optional keyword override. Empty means the built-in list.
    keyword_list: tuple = field(default_factory=tuple)
    # Score tiers
    high_threshold: float = 0.65
    medium_threshold: float = 0.40

    def __post_init__(self):
        if isinstance(self.keyword_list, list):
            self.keyword_list = tuple(self.keyword_list)
