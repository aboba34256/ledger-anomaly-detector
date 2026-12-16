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
    duplicate_weak_weight: float = 0.42   # same amount, different invoice number
    routine_off_hours_weeks: int = 4      # a pattern posted off-hours in this many weeks...
    routine_off_hours_share: float = 0.6  # ...and mostly off-hours is routine. 0 weeks turns it off.
    reversal_window_days: int = 45
    period_end_days: int = 3
    period_end_min: float = 2_500.0
    backdate_days: int = 5
    cutoff_days: int = 5                  # revenue in the last N days of a month...
    cutoff_reverse_days: int = 15         # ...reversed in the first N days of the next
    cutoff_min_amount: float = 1_000.0
    dormant_days: int = 120
    dormant_min_history: int = 3
    dormant_min_amount: float = 2_500.0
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
    isolation_percentile: float = 99.5
    isolation_min_z: float = 3.0
    # Model ensemble (isolation forest + local outlier factor + autoencoder)
    ml_lof: bool = True
    ml_autoencoder: bool = True
    # Fuzzy duplicates and vendors
    near_dup_tolerance: float = 0.015     # amounts within 1.5% count as near
    near_dup_min_amount: float = 1_000.0
    near_dup_window_days: int = 14
    vendor_match_score: float = 90.0      # token-set similarity, 0-100
    new_vendor_min: float = 5_000.0
    new_vendor_grace_days: int = 30       # vendors in the first month are not "new"
    # People and approvals
    first_weekend_history: int = 40       # weekday lines before a first weekend post matters
    authorized_preparers: tuple = field(default_factory=tuple)
    late_approval_days: int = 1
    bulk_approval_n: int = 25
    bulk_approval_minutes: int = 10
    # Descriptions and sensitive accounts
    sensitive_min: float = 1_000.0
    terse_max_words: int = 2
    # Engagement settings that change how hits are weighed
    fiscal_year_end_month: int = 12
    materiality: float = 0.0
    performance_materiality: float = 0.0
    trivial_threshold: float = 0.0        # lines under this are de-emphasised unless a control broke
    known_recurring: tuple = field(default_factory=tuple)   # description words, e.g. rent, payroll
    suppressions: tuple = field(default_factory=tuple)      # (rule, account, vendor) a reviewer marked expected
    # Optional keyword override. Empty means the built-in list.
    keyword_list: tuple = field(default_factory=tuple)
    # Score tiers
    high_threshold: float = 0.65
    medium_threshold: float = 0.40

    def __post_init__(self):
        for name in ("keyword_list", "authorized_preparers", "known_recurring"):
            value = getattr(self, name)
            if isinstance(value, (list, set)):
                setattr(self, name, tuple(value))
        if isinstance(self.suppressions, (list, set)):
            self.suppressions = tuple(tuple(item) for item in self.suppressions)
