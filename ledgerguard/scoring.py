"""Turn test hits into one score per line.

Score = 1 - product of (1 - weight) over the tests that fired. Extra tests
still raise the score, by less each time, and the score stays below 1.
A single mild test stays in Low. A control break, or two mild tests together,
moves the line up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .detectors import RULE_LABELS, RULE_WEIGHTS, run_all_detectors
from .ledger import coerce_ledger

# Tests that describe a broken control. These are never softened by the
# clearly-trivial threshold or the known-recurring list.
CONTROL_RULES = {
    "self_approved", "missing_approval", "out_of_balance", "unauthorized_preparer",
    "late_approval", "bulk_approval", "duplicate", "manual_cash",
}
# Tests that an ordinary recurring entry (rent, payroll, depreciation) trips.
ROUTINE_RULES = {
    "round_number", "off_hours", "period_end", "ending_digit", "threshold", "outlier",
    "isolation", "rare_account", "first_weekend", "near_duplicate", "terse_description",
}


def apply_adjustments(ledger: pd.DataFrame, flags: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, list[str]]:
    """Engagement settings that change a hit's weight, applied before scoring.

    - suppressions: (rule, account, vendor) the reviewer marked expected and recurring
    - known_recurring: description words for entries the team already understands
    - trivial_threshold: lines below it count at 60% unless a control broke
    Every change is written to the flag's ``adjustment`` column.
    """
    notes: list[str] = []
    if flags.empty:
        return flags, notes
    f = flags.copy()
    if "weight" not in f.columns:
        f["weight"] = f["rule"].map(RULE_WEIGHTS).fillna(0.25)
    f["base_weight"] = f["weight"].astype(float)
    f["adjustment"] = ""
    info = ledger.set_index("line_id")[["account", "vendor", "description", "abs_amount"]]
    meta = info.reindex(f["line_id"])
    if cfg.suppressions:
        # (rule, account, vendor[, line the reviewer marked]). The marked line keeps its flag.
        keys: dict = {}
        for item in cfg.suppressions:
            r, a, v = (str(x or "") for x in item[:3])
            keys.setdefault((r, a, v), set()).add(str(item[3]) if len(item) > 3 else "")
        acct = meta["account"].fillna("").astype(str).to_numpy()
        vend = meta["vendor"].fillna("").astype(str).to_numpy()
        drop = [(r, a, v) in keys and line not in keys[(r, a, v)]
                for r, a, v, line in zip(f["rule"], acct, vend, f["line_id"].astype(str))]
        if any(drop):
            notes.append(f"{sum(drop):,} hits were suppressed as expected and recurring by a reviewer.")
        f = f.loc[~pd.Series(drop, index=f.index)]
        meta = meta.loc[~pd.Series(drop, index=meta.index).to_numpy()]
    words = [w.strip().lower() for w in cfg.known_recurring if str(w).strip()]
    if words and len(f):
        desc = meta["description"].fillna("").astype(str).str.lower().to_numpy()
        known = np.array([any(w in d for w in words) for d in desc])
        soft = known & f["rule"].isin(ROUTINE_RULES).to_numpy()
        f.loc[soft, "weight"] = f.loc[soft, "weight"] * 0.5
        f.loc[soft, "adjustment"] = "known recurring, half weight"
        if soft.any():
            notes.append(f"{int(soft.sum()):,} hits on known recurring entries were counted at half weight.")
    if cfg.trivial_threshold > 0 and len(f):
        small = (meta["abs_amount"].fillna(0).to_numpy() < cfg.trivial_threshold)
        line_rules = f.groupby("line_id")["rule"].agg(set)
        has_control = f["line_id"].map(lambda i: bool(line_rules[i] & CONTROL_RULES)).to_numpy()
        soft = small & ~has_control
        f.loc[soft, "weight"] = f.loc[soft, "weight"] * 0.6
        f.loc[soft, "adjustment"] = (f.loc[soft, "adjustment"] + "; below clearly trivial").str.strip("; ")
    return f, notes


def score_entries(ledger: pd.DataFrame, flags: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    extra = ["rules", "rule_labels", "n_rules", "reasons", "breakdown", "risk_score", "risk_tier",
             "materiality_impact"]
    if flags.empty:
        return pd.DataFrame(columns=list(ledger.columns) + extra)

    f = flags.drop_duplicates(["line_id", "rule"]).copy()
    if f.empty:
        return pd.DataFrame(columns=list(ledger.columns) + extra)
    default = f["rule"].map(RULE_WEIGHTS).fillna(0.25).astype(float)
    if "weight" in f.columns:
        f["weight"] = pd.to_numeric(f["weight"], errors="coerce").fillna(default).astype(float)
    else:
        f["weight"] = default
    f["label"] = f["rule"].map(RULE_LABELS).fillna(f["rule"])
    f = f.sort_values(["line_id", "rule"])
    f["piece"] = (f["label"] + " (" + f["weight"].map(lambda w: f"{w:.2f}") + "): " + f["detail"].astype(str))
    f["keep"] = 1.0 - f["weight"]

    score = 1.0 - f.groupby("line_id")["keep"].prod()
    agg = f.groupby("line_id", sort=False).agg(
        rules=("rule", lambda s: ", ".join(s)),
        rule_labels=("label", lambda s: ", ".join(s)),
        n_rules=("rule", "nunique"),
        reasons=("detail", lambda s: " | ".join(s.astype(str))),
        breakdown=("piece", lambda s: " | ".join(s.astype(str))),
    )
    agg["risk_score"] = score.reindex(agg.index).astype(float)
    agg["risk_tier"] = np.select(
        [agg["risk_score"] >= cfg.high_threshold, agg["risk_score"] >= cfg.medium_threshold],
        ["High", "Medium"],
        default="Low",
    )
    agg = agg.reset_index()
    out = ledger.merge(agg, on="line_id", how="inner")
    pm = cfg.performance_materiality or cfg.materiality
    out["materiality_impact"] = out["abs_amount"] / pm if pm else np.nan
    return out.sort_values(["risk_score", "abs_amount"], ascending=False).reset_index(drop=True)


def analyze(df: pd.DataFrame, cfg: Config | None = None):
    """Return (ledger, flags, scored lines, notes)."""
    cfg = cfg or Config()
    ledger = coerce_ledger(df)
    notes = list(ledger.attrs.get("load_notes", []))
    flags = run_all_detectors(ledger, cfg, notes)
    flags, adjust_notes = apply_adjustments(ledger, flags, cfg)
    notes.extend(adjust_notes)
    scored = score_entries(ledger, flags, cfg)
    return ledger, flags, scored, notes
